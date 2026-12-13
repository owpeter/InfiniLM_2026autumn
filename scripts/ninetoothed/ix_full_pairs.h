// Exact TP8 full exchange for a 16 x 2048 activation tile. The column
// segments are contiguous pairs of BF16 bit patterns, not numeric casts.
#pragma once
#if defined(IX_PEER_FULL_HEIGHT)
#define IX_FULL_INLINE __host__ __device__ __forceinline__
#else
#define IX_FULL_INLINE constexpr
#endif

template<int H>
struct FullColumns {
    static_assert(H == 8 || H == 16);
    static constexpr int rows = 16;
    static constexpr int width = 2048;
    static constexpr int pitch = (rows / H) * (width / 2);
    // Reserve the header, the possible first-word escape, and a second
    // escape plane for each dense payload, even for highly unusual bits.
    static constexpr int words = (2 * H + 1) * pitch;
    static_assert(words <= 65536 && pitch % 128 == 0);
    static IX_FULL_INLINE int offset(int item, int i) {
        return (H * (item / (width / 2)) + i) * width + 2 * (item % (width / 2));
    }
};
#undef IX_FULL_INLINE
