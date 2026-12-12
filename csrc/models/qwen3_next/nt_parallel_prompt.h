#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace infinilm::nt_prompt {
using Count = std::uint64_t;
inline constexpr Count kLimit = 16384;

// The optional private layout applies only to the TP8 expert AOT kernels.
// Keep the original dispatch available for a per-size A/B comparison.
inline bool use_parallel(Count tokens) {
    if (tokens <= 64 || tokens > kLimit) return false;
    static const unsigned modes = [] {
        const char* mode = std::getenv("INFINILM_IX_NT_PROMPT");
        if (!mode || std::strcmp(mode, "both") == 0) return 3u;
        if (std::strcmp(mode, "short") == 0) return 1u;
        if (std::strcmp(mode, "long") == 0) return 2u;
        return 0u;
    }();
    return (modes & (tokens <= 1024 ? 1u : 2u)) != 0;
}

// Each of 512 experts needs at most 15 padding rows. Reserve another
// 16-row zero tile for invalid IDs. All metadata arrays start on a
// 16-byte boundary, and the BF16 activations start on a 256-byte boundary.
struct Layout {
    Count pairs, rows, blocks, sorted, experts, offsets, total, metadata;
    static constexpr Count align(Count n, Count k) { return (n+k-1)/k*k; }
    explicit constexpr Layout(Count n)
        : pairs(n*10), rows(align(pairs+512*15,16)+16), blocks(rows/16),
          sorted(align(pairs,4)), experts(sorted+rows), offsets(align(experts+blocks,4)),
          total(offsets+512), metadata(align(total+1,64)) {}
    constexpr Count elements() const { return metadata*2 + rows*(64+2048); }
};
}

extern "C" int infinilm_nt_parallel_prompt(int device, void* stream, std::uint64_t tokens,
        const void* hidden, const void* w13, const void* w2, const void* scores,
        const void* ids, void* scratch, void* output);
