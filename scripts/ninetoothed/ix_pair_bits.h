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
} // namespace pair_bits
#undef IX_PAIR_INLINE
