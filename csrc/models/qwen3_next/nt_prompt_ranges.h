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
