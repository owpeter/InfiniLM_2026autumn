#include "nt_expert_epilogue.h"
#include "infinilm_moe_shared_epilogue.h"
#include "infinilm_delta_gated_norm.h"
#include <cuda_runtime.h>

extern "C" int infinilm_nt_expert_epilogue(int device, void* stream, std::uint64_t tokens,
        const void* routed, const void* shared, const void* logits, void* output) {
    if (!tokens || tokens > 16 || !routed || !shared || !logits || !output) return -1;
    const auto status = cudaSetDevice(device);
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t shape[] = {tokens, 2048}, gate_shape[] = {tokens, 1};
    std::int64_t strides[] = {2048, 1}, gate_strides[] = {1, 1};
    return launch_infinilm_moe_shared_epilogue(stream,
        {const_cast<void*>(routed), shape, strides}, {const_cast<void*>(shared), shape, strides},
        {const_cast<void*>(logits), gate_shape, gate_strides}, {output, shape, strides});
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
