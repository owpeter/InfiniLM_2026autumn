// The 8-way split for a 2048-feature row always ends on a whole BF16 pair.
// These routines serve both the CoreX kernels and the host round-trip test.
#pragma once
#include "ix_pair_bits.h"

#if defined(IX_PEER_PAIRS)
#define IX_PANEL_INLINE __device__ __forceinline__
#else
#define IX_PANEL_INLINE inline
#endif

namespace prompt_pairs {
constexpr int features = 2048;
constexpr int ranks = 8;
constexpr int width = features / ranks;
#ifdef IX_PEER_PANEL256
constexpr int max_rows = 256;
#else
constexpr int max_rows = 128;
#endif
constexpr int maximum = max_rows * width;
constexpr int threads = 128;

constexpr bool eligible(unsigned long long count) {
    return count > 16 * features && count <= maximum * ranks && count % features == 0;
}

IX_PANEL_INLINE unsigned pack(const unsigned short *values, int i) {
    return static_cast<unsigned>(values[2 * i])
           | (static_cast<unsigned>(values[2 * i + 1]) << 16);
}

IX_PANEL_INLINE void unpack(unsigned short *values, int i, unsigned bits) {
    values[2 * i] = static_cast<unsigned short>(bits);
    values[2 * i + 1] = static_cast<unsigned short>(bits >> 16);
}

template<int Burst>
IX_PANEL_INLINE void push(volatile unsigned *mail, const unsigned short *values,
                          int pairs, int first, int step) {
    static_assert(Burst == 1 || Burst == 4 || Burst == 8 || Burst == 16);
#pragma unroll
    for (int j = 0; j < Burst; ++j) {
        const int i = first + j * step;
        if (i < pairs) pair_bits::put(mail + i, pairs, pack(values, i));
    }
}

template<int Burst>
IX_PANEL_INLINE void pull(volatile unsigned *mail, unsigned short *values,
                          int pairs, int first, int step) {
#pragma unroll
    for (int j = 0; j < Burst; ++j) {
        const int i = first + j * step;
        if (i < pairs) unpack(values, i, pair_bits::get(mail + i, pairs));
    }
}
} // namespace prompt_pairs
#undef IX_PANEL_INLINE
