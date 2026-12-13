#pragma once

#include <cstdint>
#include "ix_prompt_pairs.h"

#ifdef IX_PEER_PAIRS
#define IX_GROUP_INLINE __device__ __forceinline__
#else
#define IX_GROUP_INLINE inline
#endif

namespace ix_groups {
constexpr unsigned size = 4;
constexpr unsigned width = 2048;
constexpr unsigned rows = 4096;
constexpr unsigned pitch = width / size * rows;
constexpr unsigned lanes = 256;
constexpr unsigned neighbors = size - 1;
static_assert(width % (size * 2) == 0);

constexpr bool eligible(std::uint64_t count) {
    return count > 128 * width && count <= rows * width && count % width == 0;
}

// Index by relative XOR, not absolute sender. One slot per non-local
// neighbor in each direction. Distinct scatter/gather buffers are required
// because receiving all other contributions is not a global barrier.
struct alignas(128) Frame {
    std::uint16_t parts[size][pitch];
    // FP32 storage is opaque to transport. Only the two generated
    // NineToothed kernels interpret these words as floating point.
    std::uint32_t halves[2][pitch];
    volatile std::uint32_t words[2][neighbors][pitch];
    volatile std::uint32_t bridge[2 * pitch];
};

template<int Burst>
IX_GROUP_INLINE void put(volatile std::uint32_t *mail, const std::uint32_t *input,
                         int n, int first, int step) {
#pragma unroll
    for (int j = 0; j < Burst; ++j) {
        int i = first + j * step;
        if (i < n) pair_bits::put(mail + i, n, input[i]);
    }
}

template<int Burst>
IX_GROUP_INLINE void get(volatile std::uint32_t *mail, std::uint32_t *output,
                         int n, int first, int step) {
#pragma unroll
    for (int j = 0; j < Burst; ++j) {
        int i = first + j * step;
        if (i < n) output[i] = pair_bits::get(mail + i, n);
    }
}
} // namespace ix_groups
#undef IX_GROUP_INLINE
