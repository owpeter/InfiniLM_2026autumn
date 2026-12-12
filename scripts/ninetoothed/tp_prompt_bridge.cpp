#include "nt_expert_epilogue.h"
#include "infinilm_tp_prompt_map.h"
#include "infinilm_tp_prompt_gate.h"
#include "infinilm_tp_prompt_down.h"
#include "infinilm_tp_prompt_sum.h"
#include <cuda_runtime.h>

extern "C" int infinilm_nt_tp_prompt(int device, void* stream, const void* hidden,
        const void* w13, const void* w2, const void* scores, const void* sorted,
        const void* experts, const void* total, void* scratch, void* output) {
    using namespace infinilm::nt_tp_prompt;
    if (!hidden || !w13 || !w2 || !scores || !sorted || !experts || !total || !scratch || !output) return -1;
    const auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t hidden_shape[]{kTokens, 2048}, route_shape[]{kTokens, 10};
    std::uint64_t w13_shape[]{512, 256, 2048}, w2_shape[]{512, 2048, 128};
    std::uint64_t sorted_shape[]{kSorted}, expert_shape[]{kBlocks}, scalar_shape[]{1}, map_shape[]{kMapGrid};
    std::uint64_t activated_shape[]{kRows, 128}, projected_shape[]{kRows, 2048};
    std::int64_t hidden_strides[]{2048, 1}, route_strides[]{10, 1}, flat_stride[]{1}, activation_strides[]{128, 1};
    std::int64_t w13_strides[]{524288, 2048, 1}, w2_strides[]{262144, 128, 1};

    auto* positions_data = static_cast<std::int32_t*>(scratch);
    auto* map_data = positions_data + kPairs;
    auto* activated_data = reinterpret_cast<std::uint16_t*>(map_data + kMapGrid);
    auto* projected_data = activated_data + kRows * 128;
    NineToothedTensor positions{positions_data, route_shape, route_strides};
    NineToothedTensor activated{activated_data, activated_shape, activation_strides};
    NineToothedTensor projected{projected_data, projected_shape, hidden_strides};
    NineToothedTensor sorted_ids{const_cast<void*>(sorted), sorted_shape, flat_stride};
    NineToothedTensor expert_ids{const_cast<void*>(experts), expert_shape, flat_stride};
    NineToothedTensor count{const_cast<void*>(total), scalar_shape, flat_stride};
    int rc = launch_infinilm_tp_prompt_map(stream, sorted_ids, count, positions, {map_data, map_shape, flat_stride});
    if (rc) return rc;
    rc = launch_infinilm_tp_prompt_gate(stream, {const_cast<void*>(hidden), hidden_shape, hidden_strides},
        {const_cast<void*>(w13), w13_shape, w13_strides}, sorted_ids, expert_ids, count, activated);
    if (rc) return rc;
    rc = launch_infinilm_tp_prompt_down(stream, activated, {const_cast<void*>(w2), w2_shape, w2_strides},
        expert_ids, count, projected);
    if (rc) return rc;
    return launch_infinilm_tp_prompt_sum(stream, projected, positions,
        {const_cast<void*>(scores), route_shape, route_strides}, {output, hidden_shape, hidden_strides});
}
