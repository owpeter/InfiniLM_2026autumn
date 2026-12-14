#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace infinilm::engine::distributed {
// Limit any extra metadata collectives to a single TP forward. All ranks
// enter with the same input descriptor, and only the globally summed flag
// table can close the window early. No activation is reused between calls.
class PromptCodecScope {
public:
    explicit PromptCodecScope(std::size_t requests) : previous_(enabled_), previous_band_(band_rows_) {
        static const bool configured = [] {
            const auto *v = std::getenv("INFINILM_IX_MEDIUM_CODEC");
            return v && std::strcmp(v, "1") == 0;
        }();
        enabled_ = configured && requests == 16;
        band_rows_ = requests == 16 && !configured ? pending : 0;
    }
    ~PromptCodecScope() {
        enabled_ = previous_;
        band_rows_ = previous_band_;
    }
    PromptCodecScope(const PromptCodecScope &) = delete;
    PromptCodecScope &operator=(const PromptCodecScope &) = delete;

    static bool candidate(std::size_t rows) {
        return enabled_ && rows >= 512 && rows < 4096 && rows % 16 == 0;
    }

    static void observe(std::size_t rows, std::uint64_t sent, std::uint64_t total) {
        // Trying compression on a dense activation costs one extra metadata
        // exchange. Use the original ordered tree for the remaining layers.
        if (candidate(rows) && sent > total / 4) enabled_ = false;
    }

    // The band transport is a separate plan. Ask at most once, using the
    // globally reduced flags from a real reduction. No rank-local decisions.
    static bool probeBands(std::size_t rows) {
        return band_rows_ == pending && rows >= 512 && rows < 4096 && rows % 16 == 0;
    }
    static void observeBands(std::size_t rows, std::uint64_t sent, std::uint64_t total) {
        if (!probeBands(rows)) return;
        // With any nonzero flag at least one extra vector is sent. A dense
        // result closes the window even when the first collective fell back.
        band_rows_ = total == rows * 2048 && sent == total / 16 ? rows : 0;
    }
    static bool useBands(std::size_t rows) { return rows > pending && band_rows_ == rows; }

private:
    static constexpr std::size_t pending = 1;
    static inline thread_local bool enabled_ = false;
    static inline thread_local std::size_t band_rows_ = 0;
    bool previous_;
    std::size_t previous_band_;
};
} // namespace infinilm::engine::distributed
