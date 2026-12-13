#pragma once
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace infinilm::ix {
// Experimental dispatch is explicit and identical for accuracy and timing.
// It never selects a model, sampling policy, or cache configuration.
enum Feature : unsigned {
    DecodeMix = 1,
    MatchExperts = 2,
    PromptMix = 4,
    PackedDelta = 8,
    TpVocab = 16,
    KeyedTopK = 32,
    VectorTopK = 64,
    LastRows = 128
};

inline bool enabled(Feature f) {
    static const auto flags = [] {
        const auto *s = std::getenv("INFINILM_IX_KERNELS");
        if (!s) return 0u;
        char *end = nullptr;
        const auto value = std::strtoul(s, &end, 0);
        if (end == s || *end || value > 255 || (value & KeyedTopK && value & VectorTopK))
            throw std::invalid_argument("invalid INFINILM_IX_KERNELS dispatch");
        return static_cast<unsigned>(value);
    }();
    return (flags & f) != 0;
}

// 128 gate/up values and 2,048 projected values per route. Matching also
// needs 64 activations and int32 plan, members and launch anchors.
inline constexpr std::uint64_t scratch_width = 128 + 2048 + 64 + 2 * (1 + 16 + 64);
} // namespace infinilm::ix

// Private ABI for the optional AOT library. All vectors and matrices are
// contiguous BF16 except top-k ids/indices (int32), weights and g/beta (FP32).
extern "C" int ix_route(void *stream, std::uint64_t n, const void *packed,
                       void *ids, void *activated, void *logit, void *scores, int mode);
extern "C" int ix_project(void *stream, std::uint64_t n, const void *x, const void *gate,
                         const void *down, const void *ids, const void *scores,
                         const void *shared, const void *logit, void *scratch,
                         void *out, int grouped);
extern "C" int ix_merge(void *stream, std::uint64_t n, const void *routed,
                       const void *shared, const void *logit, void *out);
extern "C" int ix_vocab(void *stream, std::uint64_t n, const void *gathered, void *logits);
extern "C" int ix_delta(void *stream, std::uint64_t n, std::uint64_t rows,
                       const void *packed, const void *weight, void *state,
                       const void *cu, const void *in, const void *out,
                       const void *a_log, const void *bias, void *qkv, void *g,
                       void *beta, void *z);

namespace infinilm::ix {
// One contiguous workspace in bytes. QKV, Z and raw recurrence occupy
// 2048 BF16 entries. G, beta and the ten reusable statistics use FP32.
inline constexpr std::uint64_t head_scratch_floats = 1024 + 4 + 4 + 10;
} // namespace infinilm::ix
extern "C" int ix_head_step(void *stream, std::uint64_t rows, std::uint64_t slots, float eps,
                            const void *packed, const void *taps, void *history, const void *cu,
                            const void *first, const void *last, const void *logs, const void *bias,
                            void *state, const void *weight, void *scratch, void *out);
extern "C" int ix_stream(void *stream, std::uint64_t rows,
                         const void *x, const void *matrix, const void *taps, void *state,
                         const void *in, const void *out, const void *logs, const void *bias,
                         void *g, void *beta, void *packed);
