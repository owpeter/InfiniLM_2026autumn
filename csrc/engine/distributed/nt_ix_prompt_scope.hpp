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
    explicit PromptCodecScope(std::size_t requests) : previous_(enabled_) {
        static const bool configured = [] {
            const auto *v = std::getenv("INFINILM_IX_MEDIUM_CODEC");
            return v && std::strcmp(v, "1") == 0;
        }();
        enabled_ = configured && requests == 16;
    }
    ~PromptCodecScope() { enabled_ = previous_; }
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

private:
    static inline thread_local bool enabled_ = false;
    bool previous_;
};
} // namespace infinilm::engine::distributed
