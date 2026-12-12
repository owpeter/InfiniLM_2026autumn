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
// Limit the grouped path to short prompts. Large dense groups benefit from
// the native GEMM provider, particularly when routing is concentrated.
inline constexpr std::uint64_t kMaxTokens = 1024;
inline constexpr bool supports(std::uint64_t tokens) {
    return tokens > kMaxDirectTpExpertTokens && tokens <= kMaxTokens;
}

// Mirrors prepare_runner_input for 512 local experts and 16-row blocks.
// The extra expert is the sentinel. Positions and the map grid are int32,
// followed by BF16 activated and projected rows in the same allocation.
struct Layout {
    std::uint64_t pairs, sorted, blocks, map_grid;
    explicit constexpr Layout(std::uint64_t tokens)
        : pairs(tokens * 10),
          sorted((pairs + 513 * 15 + 3) / 4 * 4),
          blocks((pairs + 513 * 15 + 15) / 16),
          map_grid((sorted + 255) / 256 * 256) {}
    constexpr std::uint64_t rows() const { return blocks * 16; }
    constexpr std::uint64_t scratch_elements() const {
        return 2 * (pairs + map_grid) + rows() * (128 + 2048);
    }
};
static_assert((kMaxDirectTpExpertTokens + 1) * 10 >= 513);
}

extern "C" int infinilm_nt_tp_grouped(int device, void* stream, std::uint64_t tokens, const void* hidden,
        const void* w13, const void* w2, const void* scores, const void* sorted,
        const void* experts, const void* total, void* scratch, void* output);
