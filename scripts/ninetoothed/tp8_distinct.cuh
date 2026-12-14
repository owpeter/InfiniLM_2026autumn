// Ephemeral work list for grouping equal rows of the current GEMM only.
// Occupies the unused activation tile until the gate projection starts.
#pragma once

#include <cstdio>

extern "C" int IX_MATCH_ROWS(void*, NineToothedTensor, NineToothedTensor,
                             NineToothedTensor, NineToothedTensor);

namespace ix_grouped {
static thread_local Count request_count = 0;
extern "C" Count ix_swap_prompt_requests(Count requests) noexcept {
    const Count previous = request_count;
    request_count = requests;
    return previous;
}
} // namespace ix_grouped

namespace {
__global__ void propose_rows(const int* ids, int n, int* keys, int* leaders) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    unsigned hash = 2166136261u;
#pragma unroll
    for (int slot = 0; slot < 10; ++slot)
        hash = (hash ^ static_cast<unsigned>(ids[row * 10 + slot])) * 16777619u;
    const int key = (hash ^ (hash >> 16)) & (ix_grouped::kBuckets - 1);
    keys[row] = key;
    // One representative per bucket. It always maps to itself, never to
    // another representative. Collisions can only reduce the hit rate.
    atomicMax(leaders + key, row);
}

__global__ void rank_distinct(const int* ids, const int* owners, int pairs, int rows,
                               int* ranks, int* sorted, int* experts, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) sorted[i] = 0;
    if (i < rows / 16) experts[i] = -1;
    if (i >= pairs) return;
    const int expert = ids[i];
    if (static_cast<unsigned>(expert) >= 512) {
        ranks[i] = -1;
        return;
    }
    // Equality of the entire hidden vector has already been checked by
    // NineToothed. Still compare this slot's expert, even on hash hits.
    const int other = owners[i / 10] * 10 + i % 10;
    if (other > i && other < pairs && ids[other] == expert)
        ranks[i] = -2 - other;
    else
        ranks[i] = atomicAdd(counts + expert, 1);
}

__global__ void invert_distinct(const int* ids, int pairs, int rows, const int* ranks,
                                 int* positions, int* sorted, const int* offsets) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    // Never overwrite ranks here: several blocks can read the same rank.
    const int rank = ranks[i];
    if (rank == -1) {
        positions[i] = rows - 1;
        return;
    }
    const int local = rank < -1 ? ranks[-2 - rank] : rank;
    const int row = offsets[ids[i]] + local;
    positions[i] = row;
    if (rank >= 0) sorted[row] = i;
}

int group_distinct(cudaStream_t s, std::uint64_t tokens, const void* hidden,
                   const int* ids, const ix_grouped::WideLayout& l, int* base) {
    using namespace ix_grouped;
    auto leaders = base + l.metadata;
    auto keys = leaders + kBuckets;
    auto owners = keys + tokens;
    auto ranks = owners + tokens;
    if (match_storage(tokens) > l.rows * 32) return -2;
    auto status = cudaMemsetAsync(leaders, 0, kBuckets * sizeof(int), s);
    if (status != cudaSuccess) return static_cast<int>(status);
    propose_rows<<<(tokens + 127) / 128, 128, 0, s>>>(ids, tokens, keys, leaders);
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t rows[]{tokens}, words[]{tokens, 1024}, buckets[]{kBuckets};
    std::int64_t flat[]{1}, stride[]{1024, 1};
    const int rc = IX_MATCH_ROWS(s, {const_cast<void*>(hidden), words, stride},
                                  {keys, rows, flat}, {leaders, buckets, flat}, {owners, rows, flat});
    if (rc) return rc;
    rank_distinct<<<(l.rows + 255) / 256, 256, 0, s>>>(ids, owners, l.pairs, l.rows, ranks,
        base + l.sorted, base + l.experts, base + l.offsets);
    return static_cast<int>(cudaGetLastError());
}

bool match_enabled(std::uint64_t tokens, const void* hidden) {
    if (!ix_grouped::can_match(tokens, ix_grouped::request_count)
        || reinterpret_cast<std::uintptr_t>(hidden) % alignof(int)) return false;
    static const bool enabled = [] {
        const char* choice = std::getenv("INFINILM_IX_EQUAL_ROWS");
        if (!choice || std::strcmp(choice, "1") != 0) return false;
        std::fprintf(stderr, "[ix-equal-rows] active\n");
        return true;
    }();
    return enabled;
}
} // namespace
