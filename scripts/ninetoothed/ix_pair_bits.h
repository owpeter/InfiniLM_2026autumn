// Each 32-bit payload carries two BF16 bit patterns. Zero denotes an
// unused slot. Code 1 announces an escape or a dense column. The exceptional
// pair is sent separately, so even NaNs, signed zeros and padding round-trip.
// The receiver clears each consumed word. Before bank i can be reused, both
// ranks must exchange bank i+1 after finishing all reads from i on their
// streams. No completion of one word implies completion of a different word.
#pragma once
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__IVCOREX__) || defined(IX_PEER_PAIRS) || defined(IX_PEER_VOCAB)
#define IX_PAIR_INLINE __device__ __forceinline__
#else
#define IX_PAIR_INLINE inline
#endif

namespace pair_bits {
constexpr unsigned int mask = 0x42f642f6u;
IX_PAIR_INLINE unsigned int read(volatile unsigned int *ptr) {
    unsigned int word = *ptr, tries = 0;
    while (!word) {
        if (++tries == (1u << 27)) __builtin_trap();
        word = *ptr;
    }
    *ptr = 0;
    return word;
}

IX_PAIR_INLINE void put(volatile unsigned int *ptr, int pitch, unsigned int bits) {
    const unsigned int code = bits ^ mask;
    if (code < 2) ptr[pitch] = 1u + code;
    ptr[0] = code < 2 ? 1u : code;
}

IX_PAIR_INLINE unsigned int get(volatile unsigned int *ptr, int pitch) {
    const unsigned int code = read(ptr);
    return (code == 1 ? read(ptr + pitch) - 1u : code) ^ mask;
}

template<int Height>
IX_PAIR_INLINE void send(volatile unsigned int *ptr, int pitch, const unsigned int (&values)[Height]) {
    if constexpr (Height == 1) {
        put(ptr, pitch, values[0]);
    } else {
        bool same = (values[0] ^ mask) >= 2;
#pragma unroll
        for (int i = 1; i < Height; ++i) same = same && values[i] == values[0];
        ptr[0] = same ? (values[0] ^ mask) : 1u;
        if (!same) {
#pragma unroll
            for (int i = 0; i < Height; ++i)
                put(ptr + (1 + i) * pitch, Height * pitch, values[i]);
        }
    }
}

template<int Height>
IX_PAIR_INLINE void receive(volatile unsigned int *ptr, int pitch, unsigned int (&values)[Height]) {
    if constexpr (Height == 1) {
        values[0] = get(ptr, pitch);
    } else {
        const auto code = read(ptr);
        if (code == 1) {
#pragma unroll
            for (int i = 0; i < Height; ++i)
                values[i] = get(ptr + (1 + i) * pitch, Height * pitch);
        } else {
#pragma unroll
            for (int i = 0; i < Height; ++i) values[i] = code ^ mask;
        }
    }
}

// A dense run need not send an extra header before the first pair. For a
// second BF16 exponent in [64,191], bits 30 and 29 differ. XOR with mask
// makes these bits equal. Store just one copy and use bit 31 for the run
// flag. Low codes 0/1 and ALL other bit patterns use an exact escape word.
// The remaining Height-1 pairs use the ordinary 32-bit encoding. The last
// escape slot is 2*Height, within the existing mailbox allocation.
IX_PAIR_INLINE unsigned int first_code(unsigned int bits) {
    const unsigned int x = bits ^ mask;
    const unsigned int compact = (x & 0x3fffffffu) | ((x >> 1) & 0x40000000u);
    return (((x ^ (x << 1)) & 0x40000000u) || compact < 2u) ? 1u : compact;
}

IX_PAIR_INLINE unsigned int first_bits(unsigned int code) {
    const unsigned int x = (code & 0x3fffffffu) | ((code & 0x60000000u) << 1);
    return x ^ mask;
}

template<int Height>
IX_PAIR_INLINE void send_first(volatile unsigned int *ptr, int pitch,
                               const unsigned int (&values)[Height], bool same) {
    static_assert(Height >= 2 && Height <= 16);
    const auto code = first_code(values[0]);
    if (code == 1u) put(ptr + Height * pitch, Height * pitch, values[0]);
    ptr[0] = code | (same ? 0x80000000u : 0u);
    if (!same) {
#pragma unroll
        for (int i = 1; i < Height; ++i)
            put(ptr + i * pitch, Height * pitch, values[i]);
    }
}

template<int Height>
IX_PAIR_INLINE void receive_first(volatile unsigned int *ptr, int pitch, unsigned int (&values)[Height]) {
    static_assert(Height >= 2 && Height <= 16);
    const auto word = read(ptr);
    const auto code = word & 0x7fffffffu;
    values[0] = code == 1u ? get(ptr + Height * pitch, Height * pitch) : first_bits(code);
#pragma unroll
    for (int i = 1; i < Height; ++i)
        values[i] = (word & 0x80000000u) ? values[0] : get(ptr + i * pitch, Height * pitch);
}
} // namespace pair_bits
#undef IX_PAIR_INLINE
