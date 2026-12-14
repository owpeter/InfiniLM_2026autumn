// A scatter/gather packet covers one column within a 16 x 256 shard.
// Adjacent lanes still access consecutive addresses. All payload words
// announce their own readiness. Observing a header alone never publishes
// its payload, and each consumed word is explicitly cleared.
#pragma once
#include "ix_pair_bits.h"

#if defined(IX_PEER_VERTICAL)
#define IX_VERTICAL_INLINE __device__ __forceinline__
#else
#define IX_VERTICAL_INLINE inline
#endif

namespace vertical {
using Half = std::uint16_t;
using Word = unsigned int;
static_assert(sizeof(Word) == 2 * sizeof(Half));
constexpr int region = 8192;

template<int Height, bool First>
struct Packet {
    static_assert(Height == 4 || Height == 8 || Height == 16);
    static constexpr int count = Height / 2;
    static constexpr int pitch = 16 * 256 / Height;
    static_assert((2 * count + 1) * pitch <= region);
    Word pairs[count];

    IX_VERTICAL_INLINE void pack(const Half (&v)[Height]) {
#pragma unroll
        for (int i = 0; i < count; ++i)
            pairs[i] = Word(v[2 * i]) | (Word(v[2 * i + 1]) << 16);
    }

    IX_VERTICAL_INLINE void unpack(Half (&v)[Height]) const {
#pragma unroll
        for (int i = 0; i < count; ++i) {
            v[2 * i] = static_cast<Half>(pairs[i]);
            v[2 * i + 1] = static_cast<Half>(pairs[i] >> 16);
        }
    }

    // A warp vote may disable compression but cannot invent equality.
    // First uses a repeating two-row pattern, including ABAB. Mask copies
    // the first scalar to any omitted pair and sends other pairs verbatim.
    template<class Vote>
    IX_VERTICAL_INLINE void send(volatile Word *dst, Vote vote) const {
        if constexpr (First) {
            bool same = true;
#pragma unroll
            for (int i = 1; i < count; ++i)
                same &= pairs[i] == pairs[0];
            pair_bits::send_first(dst, pitch, pairs, vote(same) && same);
        } else {
            const Word base = pairs[0] & 0xffffu;
            const Word repeated = base | (base << 16);
            Word header = 0x80000000u | base;
#pragma unroll
            for (int i = 0; i < count; ++i) {
                const bool same = pairs[i] == repeated;
                if (!(vote(same) && same)) {
                    header |= 1u << (16 + i);
                    pair_bits::put(dst + (1 + i) * pitch, count * pitch, pairs[i]);
                }
            }
            dst[0] = header;
        }
    }

    IX_VERTICAL_INLINE void recv(volatile Word *src) {
        if constexpr (First) {
            pair_bits::receive_first(src, pitch, pairs);
        } else {
            const Word header = pair_bits::read(src);
            const Word repeated = (header & 0xffffu) | (header << 16);
#pragma unroll
            for (int i = 0; i < count; ++i)
                pairs[i] = (header & (1u << (16 + i)))
                    ? pair_bits::get(src + (1 + i) * pitch, count * pitch) : repeated;
        }
    }
};
} // namespace vertical
#undef IX_VERTICAL_INLINE
