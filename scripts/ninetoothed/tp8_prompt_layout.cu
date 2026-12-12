// Private input layout for the TP8 NineToothed grouped prompt operators.
// The public InfiniOps MoeAlignBlockSize order and ABI are untouched.
#include "nt_parallel_prompt.h"
#include "ninetoothed.h"
#include <cuda_runtime.h>

extern "C" int launch_infinilm_tp_prompt_gate(void*, NineToothedTensor, NineToothedTensor,
    NineToothedTensor, NineToothedTensor, NineToothedTensor, NineToothedTensor);
extern "C" int launch_infinilm_tp_prompt_down(void*, NineToothedTensor, NineToothedTensor,
    NineToothedTensor, NineToothedTensor, NineToothedTensor);
extern "C" int launch_infinilm_tp_prompt_sum(void*, NineToothedTensor, NineToothedTensor,
    NineToothedTensor, NineToothedTensor);

namespace {
// Within one expert a row can be evaluated in any slot: the final kernel
// reads positions in the original per-token top-k order. No floats are
// atomically accumulated. The generic stable alignment op is not replaced.
__global__ void rank_pairs(const int* ids, int pairs, int rows,
                           int* ranks, int* sorted, int* experts, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The gate gathers all 16 rows of the final block. Point unused
    // lanes at token zero; no position ever selects those lanes.
    if (i < rows) sorted[i] = 0;
    if (i < rows / 16) experts[i] = -1;
    if (i < pairs) {
        const int e = ids[i];
        ranks[i] = static_cast<unsigned>(e) < 512 ? atomicAdd(counts + e, 1) : -1;
    }
}

__global__ void padded_offsets(int* offsets, int* experts, int* total) {
    __shared__ int scan[512];
    const int e = threadIdx.x;
    const int blocks = (offsets[e] + 15) / 16;
    scan[e] = blocks;
    __syncthreads();
    for (int k = 1; k < 512; k *= 2) {
        const int increment = e >= k ? scan[e - k] : 0;
        __syncthreads();
        scan[e] += increment;
        __syncthreads();
    }
    const int end = scan[e];
    offsets[e] = (end - blocks) * 16;
    for (int i = end - blocks; i < end; ++i) experts[i] = e;
    if (e == 511) *total = end * 16;
}

__global__ void invert_pairs(const int* ids, int pairs, int rows,
                             int* positions, int* sorted, const int* offsets) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int rank = positions[i];
    if (rank < 0) {
        positions[i] = rows - 1;
        return;
    }
    const int row = offsets[ids[i]] + rank;
    positions[i] = row;
    sorted[row] = i;
}
}

extern "C" int infinilm_nt_prompt_layout(int device, void* stream, std::uint64_t tokens,
                                         const void* ids, void* scratch) {
    using namespace infinilm::nt_prompt;
    if (tokens <= 64 || tokens > kLimit || !ids || !scratch) return -1;
    const Layout l(tokens);
    auto s = static_cast<cudaStream_t>(stream);
    auto positions = static_cast<int*>(scratch);
    auto sorted = positions + l.sorted;
    auto experts = positions + l.experts;
    auto offsets = positions + l.offsets;
    auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = cudaMemsetAsync(offsets, 0, 512 * sizeof(int), s);
    if (status != cudaSuccess) return static_cast<int>(status);
    rank_pairs<<<(l.rows + 255) / 256, 256, 0, s>>>(static_cast<const int*>(ids), l.pairs,
        l.rows, positions, sorted, experts, offsets);
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    padded_offsets<<<1, 512, 0, s>>>(offsets, experts, positions + l.total);
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    invert_pairs<<<(l.pairs + 255) / 256, 256, 0, s>>>(static_cast<const int*>(ids), l.pairs,
        l.rows, positions, sorted, offsets);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int infinilm_nt_parallel_prompt(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, void* output) {
    if (!hidden || !w13 || !w2 || !scores || !output) return -1;
    int rc = infinilm_nt_prompt_layout(device, stream, tokens, ids, scratch);
    if (rc) return rc;
    const infinilm::nt_prompt::Layout l(tokens);
    std::uint64_t hidden_shape[]{tokens, 2048}, route_shape[]{tokens, 10};
    std::uint64_t w13_shape[]{512, 128, 2048}, w2_shape[]{512, 2048, 64};
    std::uint64_t sorted_shape[]{l.rows}, expert_shape[]{l.blocks}, scalar_shape[]{1};
    std::uint64_t activated_shape[]{l.rows, 64}, projected_shape[]{l.rows, 2048};
    std::int64_t hidden_strides[]{2048, 1}, route_strides[]{10, 1}, flat_stride[]{1}, activation_strides[]{64, 1};
    std::int64_t w13_strides[]{262144, 2048, 1}, w2_strides[]{131072, 64, 1};
    auto base = static_cast<int*>(scratch);
    auto act = reinterpret_cast<std::uint16_t*>(base + l.metadata);
    NineToothedTensor positions{base, route_shape, route_strides};
    NineToothedTensor activated{act, activated_shape, activation_strides};
    NineToothedTensor projected{act + l.rows * 64, projected_shape, hidden_strides};
    NineToothedTensor sorted{base + l.sorted, sorted_shape, flat_stride};
    NineToothedTensor experts{base + l.experts, expert_shape, flat_stride};
    NineToothedTensor total{base + l.total, scalar_shape, flat_stride};
    rc = launch_infinilm_tp_prompt_gate(stream, {const_cast<void*>(hidden), hidden_shape, hidden_strides},
        {const_cast<void*>(w13), w13_shape, w13_strides}, sorted, experts, total, activated);
    if (rc) return rc;
    rc = launch_infinilm_tp_prompt_down(stream, activated, {const_cast<void*>(w2), w2_shape, w2_strides},
        experts, total, projected);
    if (rc) return rc;
    return launch_infinilm_tp_prompt_sum(stream, projected, positions,
        {const_cast<void*>(scores), route_shape, route_strides}, {output, hidden_shape, hidden_strides});
}
