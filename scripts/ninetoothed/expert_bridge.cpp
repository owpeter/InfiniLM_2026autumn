#include "nt_expert_epilogue.h"
#include "infinilm_moe_shared_gate.h"
#include "infinilm_moe_shared_add.h"
#include "infinilm_delta_gated_norm.h"
#include "infinilm_tp_expert_gate.h"
#include "infinilm_tp_expert_down.h"
#ifdef INFINILM_TP8_TILED_DIRECT
#include "ix_g4k256w1f.h"
#include "ix_d128k64w4.h"
#ifdef INFINILM_TP8_DOWN16
#include "ix_down4_nk_n128k16w2.h"
#endif
#endif
#include "infinilm_tp_expert_sum.h"
#include "infinilm_packed_shared_router.h"
#include <cuda_runtime.h>

extern "C" int infinilm_nt_shared_router(int device, void* stream, std::uint64_t tokens,
        const void* packed, void* ids, void* activated, void* logits, void* scores) {
    if (!tokens || tokens > 16 || !packed || !ids || !activated || !logits || !scores) return -1;
    const auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t input_shape[]{tokens, 672}, route_shape[]{tokens, 10};
    std::uint64_t act_shape[]{tokens, 64}, logit_shape[]{tokens, 1};
    std::int64_t input_strides[]{672, 1}, route_strides[]{10, 1}, act_strides[]{64, 1}, logit_strides[]{1, 1};
    return launch_infinilm_packed_shared_router(stream, {const_cast<void*>(packed), input_shape, input_strides},
        {ids, route_shape, route_strides}, {activated, act_shape, act_strides},
        {logits, logit_shape, logit_strides}, {scores, route_shape, route_strides});
}

extern "C" int infinilm_nt_tp_experts(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores, const void* ids,
        void* scratch, void* output) {
    if (!tokens || tokens > kMaxDirectTpExpertTokens || !hidden || !w13 || !w2 || !scores || !ids || !scratch || !output) return -1;
    const auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    const auto pairs = tokens * 10;
    std::uint64_t hidden_shape[]{tokens, 2048}, route_shape[]{tokens, 10};
    std::uint64_t w13_shape[]{512, 128, 2048}, w2_shape[]{512, 2048, 64};
    std::uint64_t gate_shape[]{pairs, 128}, expert_shape[]{pairs, 2048};
    std::int64_t hidden_strides[]{2048, 1}, route_strides[]{10, 1}, gate_strides[]{128, 1};
    std::int64_t w13_strides[]{262144, 2048, 1}, w2_strides[]{131072, 64, 1};
    NineToothedTensor route{const_cast<void*>(ids), route_shape, route_strides};
    NineToothedTensor gated{scratch, gate_shape, gate_strides};
    NineToothedTensor experts{static_cast<std::uint16_t*>(scratch) + pairs * 128, expert_shape, hidden_strides};
    auto gate = launch_infinilm_tp_expert_gate;
    auto down = launch_infinilm_tp_expert_down;
#ifdef INFINILM_TP8_TILED_DIRECT
#ifdef INFINILM_TP8_TILED_B16_ONLY
    if (tokens == 16)
#endif
    {
        gate = launch_ix_g4k256w1f;
#ifdef INFINILM_TP8_DOWN16
        down = tokens == 16 ? launch_ix_down4_nk_n128k16w2 : launch_ix_d128k64w4;
#else
        down = launch_ix_d128k64w4;
#endif
    }
#endif
    int rc = gate(stream, {const_cast<void*>(hidden), hidden_shape, hidden_strides},
        {const_cast<void*>(w13), w13_shape, w13_strides}, route, gated);
    if (rc) return rc;
    rc = down(stream, gated, {const_cast<void*>(w2), w2_shape, w2_strides}, route, experts);
    if (rc) return rc;
    return launch_infinilm_tp_expert_sum(stream, experts, {const_cast<void*>(scores), route_shape, route_strides},
        {output, hidden_shape, hidden_strides});
}

extern "C" int infinilm_nt_expert_epilogue(int device, void* stream, std::uint64_t tokens,
        const void* routed, const void* shared, const void* logits, void* output) {
    if (!tokens || tokens > 16 || !routed || !shared || !logits || !output) return -1;
    const auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t shape[] = {tokens, 2048}, gate_shape[] = {tokens, 1};
    std::int64_t strides[] = {2048, 1}, gate_strides[] = {1, 1};
    NineToothedTensor destination{output, shape, strides};
    int rc = launch_infinilm_moe_shared_gate(stream,
        {const_cast<void*>(shared), shape, strides},
        {const_cast<void*>(logits), gate_shape, gate_strides}, destination);
    if (rc) return rc;
    return launch_infinilm_moe_shared_add(stream, {const_cast<void*>(routed), shape, strides}, destination);
}

extern "C" int infinilm_nt_delta_norm(int device, void* stream, std::uint64_t rows, float epsilon,
        const void* delta, const void* gate, const void* weight, void* output) {
    if (!rows || rows > 128 || !delta || !gate || !weight || !output) return -1;
    const auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t shape[] = {rows, 128}, vector_shape[] = {128}, scalar_shape[] = {1};
    std::int64_t strides[] = {128, 1}, vector_strides[] = {1}, scalar_strides[] = {1};
    double scalar = epsilon;
    return launch_infinilm_delta_gated_norm(stream,
        {const_cast<void*>(delta), shape, strides}, {const_cast<void*>(gate), shape, strides},
        {const_cast<void*>(weight), vector_shape, vector_strides}, {&scalar, scalar_shape, scalar_strides},
        {output, shape, strides});
}
