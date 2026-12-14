#pragma once

#include "nt_parallel_prompt.h"

namespace ix_grouped {
using infinilm::nt_prompt::Count;
using infinilm::nt_prompt::Layout;
// A wider row tile requires more padding. These cutoffs ensure that even
// the worst case fits in the existing scratch. Never select a tile using
// the number or values of expert IDs.
inline constexpr Count min_tokens(Count m) {
    return m == 16 ? 65 : m == 32 ? 128 : 2048;
}

inline const char* select(Count n) {
    static const char* short_plan = std::getenv("INFINILM_IX_GROUPED_SHORT");
    static const char* medium = std::getenv("INFINILM_IX_GROUPED_MEDIUM");
    static const char* large = std::getenv("INFINILM_IX_GROUPED_LARGE");
    static const char* longest = std::getenv("INFINILM_IX_GROUPED_V4");
    return n < 128 ? short_plan : n < 2048 ? medium : n < 8192 ? large : longest;
}

// Only the measured plans have been checked against a two-slice fold.
inline bool can_mix(Count n, const char* plan) {
    if (!plan || n < 1024 || n > infinilm::nt_prompt::kLimit) return false;
    return std::strcmp(plan, n < 2048 ? "m16ki1a128" : "m64ki5a256") == 0;
}

// Only lengths with positive margins on both rank orders and both routing
// patterns have been checked through the complete split and BF16 reductions.
inline bool can_split(Count n, const char* plan) {
    if (!plan || (n != 512 && n != 1024 && n != 2048 && n != 3072)) return false;
    return std::strcmp(plan, n < 2048 ? "m16ki1a128" : "m64ki5a256") == 0;
}

// Never pay for a cross-request equality pass on a single request or
// single-token decode. Matching only changes the local projection plan.
inline constexpr bool can_match(Count tokens, Count requests) {
    return tokens >= 512 && tokens <= infinilm::nt_prompt::kLimit
        && requests >= 2 && requests <= tokens / 2;
}

// The projection library owns the worker-local metadata. Neither inputs
// nor tensor addresses survive a forward, including on early returns.
extern "C" Count ix_swap_prompt_requests(Count requests) noexcept;
class RequestScope {
public:
    explicit RequestScope(Count requests) noexcept : previous_(ix_swap_prompt_requests(requests)) {}
    ~RequestScope() { ix_swap_prompt_requests(previous_); }
    RequestScope(const RequestScope &) = delete;
    RequestScope &operator=(const RequestScope &) = delete;
private:
    Count previous_;
};

inline constexpr Count kBuckets = 32768;
// Leaders, keys, owners and per-route immutable ranks, in int32 units.
inline constexpr Count match_storage(Count n) { return kBuckets + 12 * n; }

// rank_pairs initializes a table of rows/16 expert IDs even for larger tiles.
// Only the first rows/m of those entries are read by the new AOT kernels.
struct WideLayout {
    Count pairs, rows, sorted, experts, offsets, total, metadata;
    explicit constexpr WideLayout(Count n, Count m)
        : pairs(n * 10), rows(Layout::align(pairs + 512 * (m - 1), m) + m),
          sorted(Layout::align(pairs, 4)), experts(sorted + rows),
          offsets(Layout::align(experts + rows / 16, 4)), total(offsets + 512),
          metadata(Layout::align(total + 1, 64)) {}
    constexpr Count elements() const { return 2 * metadata + rows * (64 + 1024); }
};
}

// Optional synchronous consumer. It must enqueue all reads of the current
// projected plane on the producer stream before returning. Positions and
// projected storage are borrowed, and the next down tile reuses the latter.
using IxPromptPlane = int (*)(void* context, void* stream, unsigned plane,
                              std::uint64_t padded, const void* positions, const void* projected);

extern "C" int ix_visit_prompt_planes(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, IxPromptPlane consume, void* context);

// Extra entry points in the optional fused prompt build.
extern "C" int ix_prompt_can_mix(std::uint64_t tokens);
extern "C" int ix_mixed_prompt(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores, const void* ids,
        const void* shared, const void* logit, void* scratch, void* output);

// The callback consumes one complete n x 1024 BF16 view in-place, on the
// specified stream. Its lifetime ends before this function returns.
using IxReducePlane = int (*)(void* context, void* stream, unsigned plane,
                              void* data, std::uint64_t elements);
extern "C" int ix_prompt_can_split(std::uint64_t tokens);
extern "C" int ix_split_prompt(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores, const void* ids,
        const void* shared, const void* logit, void* scratch, void* planes, void* output,
        IxReducePlane reduce, void* context);
