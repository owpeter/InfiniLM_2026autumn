// View a flat sequence of BF16 pairs as equally sized bands. A peer owns
// one slice in *every* band. Compress only after checking the full 32-bit
// pattern in every band. Unequal bands retain the original element order.
#pragma once
#include "ix_prompt_pairs.h"
#if defined(IX_PEER_PAIRS)
#define IX_BANDS_INLINE __device__ __forceinline__
#else
#define IX_BANDS_INLINE inline
#endif
namespace ix_bands {
using Half = std::uint16_t;
using Word = unsigned int;
constexpr int peers = 8;

template<int H>
struct Stripe {
    static_assert(H == 4 || H == 8 || H == 16);
    Word pairs[H];

    // All strides and positions are in 32-bit pairs.
    IX_BANDS_INLINE void load(const Half *src, int pos, int step) {
#pragma unroll
        for (int h = 0; h < H; ++h) pairs[h] = prompt_pairs::pack(src, pos + h * step);
    }
    IX_BANDS_INLINE void store(Half *dst, int pos, int step) const {
#pragma unroll
        for (int h = 0; h < H; ++h) prompt_pairs::unpack(dst, pos + h * step, pairs[h]);
    }
    template<class Vote>
    IX_BANDS_INLINE void push(volatile Word *ptr, int pitch, Vote vote) const {
        bool same = true;
#pragma unroll
        for (int h = 1; h < H; ++h) same &= pairs[h] == pairs[0];
        pair_bits::send_first(ptr, pitch, pairs, vote(same) && same);
    }
    IX_BANDS_INLINE void pull(volatile Word *ptr, int pitch) {
        pair_bits::receive_first(ptr, pitch, pairs);
    }
};
} // namespace ix_bands
#undef IX_BANDS_INLINE
