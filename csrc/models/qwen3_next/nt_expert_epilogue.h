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

namespace infinilm::nt_tp_prompt {
inline constexpr std::uint64_t kTokens = 512, kPairs = kTokens * 10;
inline constexpr std::uint64_t kBound = kPairs + 513 * 15;
inline constexpr std::uint64_t kSorted = (kBound + 3) / 4 * 4;
inline constexpr std::uint64_t kBlocks = (kBound + 15) / 16, kRows = kBlocks * 16;
inline constexpr std::uint64_t kMapGrid = (kSorted + 255) / 256 * 256;
inline constexpr std::uint64_t kScratchElements = 2 * (kPairs + kMapGrid) + kRows * (128 + 2048);
}

extern "C" int infinilm_nt_tp_prompt(int device, void* stream, const void* hidden,
        const void* w13, const void* w2, const void* scores, const void* sorted,
        const void* experts, const void* total, void* scratch, void* output);
