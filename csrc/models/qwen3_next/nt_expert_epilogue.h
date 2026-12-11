#pragma once
#include <cstdint>

// Private ABI between the optional AOT library and the Qwen3-Next model.
// Each matrix is contiguous BF16 [tokens, 2048], and logits is [tokens, 1].
extern "C" int infinilm_nt_expert_epilogue(int device, void* stream, std::uint64_t tokens,
    const void* routed, const void* shared, const void* logits, void* output);

extern "C" int infinilm_nt_delta_norm(int device, void* stream, std::uint64_t rows, float epsilon,
        const void* delta, const void* gate, const void* weight, void* output);

// Contiguous packed projection [tokens,800], outputs [tokens,10/128/1/10].
extern "C" int infinilm_nt_shared_router(int device, void* stream, std::uint64_t tokens,
        const void* packed, void* ids, void* activated, void* logits, void* scores);

// Qwen TP4, EP1. The caller owns tokens * 10 * (256 + 2048) BF16 scratch elements.
inline constexpr std::uint64_t kMaxDirectTpExpertTokens = 64;
extern "C" int infinilm_nt_tp_experts(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores, const void* ids,
        void* scratch, void* output);
