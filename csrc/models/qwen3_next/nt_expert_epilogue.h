#pragma once
#include <cstdint>

// Private ABI between the optional AOT library and the Qwen3-Next model.
// Each matrix is contiguous BF16 [tokens, 2048], and logits is [tokens, 1].
extern "C" int infinilm_nt_expert_epilogue(int device, void* stream, std::uint64_t tokens,
    const void* routed, const void* shared, const void* logits, void* output);

extern "C" int infinilm_nt_delta_norm(int device, void* stream, std::uint64_t rows, float epsilon,
        const void* delta, const void* gate, const void* weight, void* output);
