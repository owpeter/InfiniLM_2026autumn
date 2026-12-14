#pragma once

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace infinilm::ix {
// Only private, fully overwritten operands of the current decode step.
// No model outputs, residuals, KV pages or recurrent states occupy a slot.
enum class Temporary : std::size_t {
    Ids, Scores, Activation, Logit, Experts, Decay, Beta, Recurrent, Gated, RowExperts, RowDelta,
    AttnPartial, ExpertPartial, Count
};

inline bool reuse_partials(const char *mode) {
    return mode && !std::strncmp(mode, "out-", 4);
}

inline bool use_workspace(std::size_t rows, const char *mode) {
    if (!mode || !std::strcmp(mode, "off")) return false;
    const bool partials = reuse_partials(mode);
    if (partials) mode += 4;
    if (!std::strcmp(mode, "single") || !std::strcmp(mode, "row") ||
        !std::strcmp(mode, "delta") || !std::strcmp(mode, "tight")) return rows == 1;
    if (partials) throw std::invalid_argument("output reuse requires a single-row workspace");
    if (!std::strcmp(mode, "batch")) return rows == 16;
    if (!std::strcmp(mode, "both")) return rows == 1 || rows == 16;
    throw std::invalid_argument("invalid INFINILM_IX_DECODE_STORAGE");
}

// One fully overwritten row of expert metadata and gates. Offsets
// are in bytes, relative to the allocation. Keep 256-byte spacing
// before each operand, including the existing gated/down scratch ABI.
template<std::size_t ScratchWidth>
struct RowExpertLayout {
    static_assert(ScratchWidth >= 128 + 2048 && ScratchWidth <= 65536);
    static constexpr std::size_t projection = 0;
    static constexpr std::size_t ids = 1536;
    static constexpr std::size_t scores = ids + 256;
    static constexpr std::size_t act = scores + 256;
    static constexpr std::size_t logit = act + 256;
    static constexpr std::size_t scratch = logit + 256;
    static constexpr std::size_t bytes = scratch + 2 * 10 * ScratchWidth;
    static_assert(ids >= 672 * 2 && scores >= ids + 10 * 4 && act >= scores + 10 * 4);
    static_assert(logit >= act + 64 * 2 && scratch >= logit + 2 && bytes % 4 == 0);
};

// Single stream projection followed by a packed recurrent step. All
// offsets are bytes. Keep the FP32 gates disjoint from both BF16 buffers.
struct RowDeltaLayout {
    static constexpr std::size_t z = 1024 * 2;
    static constexpr std::size_t g = 3328;
    static constexpr std::size_t beta = g + 256;
    static constexpr std::size_t scratch = beta + 256;
    static constexpr std::size_t bytes = scratch + 512 * 2;
    static_assert(z + 512 * 2 <= 1544 * 2 && g >= 1544 * 2);
    static_assert(beta >= g + 4 * 4 && scratch >= beta + 4 * 4);
    static_assert((z | g | beta | scratch | bytes) % 256 == 0);
};

// One worker, one Runtime and one stream. Writes of the next layer are
// ordered after all reads by the preceding layer. Borrowed handles prevent
// reuse. Never store a view into these slots beyond the kernel call chain.
template<class Tensor, class Shape>
class StepWorkspace {
    static inline thread_local StepWorkspace *active_ = nullptr;
    StepWorkspace *previous_;
    const void *owner_;
    std::size_t rows_;
    bool compact_, delta_, partials_;
    std::array<Tensor, static_cast<std::size_t>(Temporary::Count)> slots_{};
    std::size_t hits_ = 0;

public:
    StepWorkspace(const void *owner, std::size_t rows, bool compact = false, bool delta = false,
                  bool partials = false) noexcept
        : previous_(active_), owner_(owner), rows_(rows),
          compact_(compact && rows == 1), delta_(delta && rows == 1), partials_(partials && rows == 1) {
        active_ = (owner && (rows == 1 || rows == 16)) ? this : nullptr;
    }
    StepWorkspace(const StepWorkspace &) = delete;
    StepWorkspace &operator=(const StepWorkspace &) = delete;
    ~StepWorkspace() { active_ = previous_; }

    std::size_t hits() const noexcept { return hits_; }

    static bool active(const void *owner, std::size_t rows) {
        return active_ && active_->owner_ == owner && active_->rows_ == rows;
    }

    static bool row_experts(const void *owner, std::size_t rows) {
        return active(owner, rows) && active_->compact_;
    }

    static bool row_delta(const void *owner, std::size_t rows) {
        return active(owner, rows) && active_->delta_;
    }

    static bool partials(const void *owner) {
        return active(owner, 1) && active_->partials_;
    }

    template<class Runtime, class DType>
    static Tensor get(Runtime &runtime, std::size_t rows, Temporary slot, const Shape &shape, DType dtype) {
        if (!active(&runtime, rows))
            return Tensor::empty(runtime, shape, dtype);
        auto &t = active_->slots_.at(static_cast<std::size_t>(slot));
        if (!t) {
            t = Tensor::empty(runtime, shape, dtype);
        } else {
            if (t.use_count() != 1 || t->shape() != shape || t->dtype() != dtype ||
                t->device() != runtime.device() || !t->is_contiguous())
                return Tensor::empty(runtime, shape, dtype);
            ++active_->hits_;
        }
        return t;
    }
};
} // namespace infinilm::ix

#ifdef INFINILM_NT_IX_DECODE_STORAGE
#include "runtime/tensor.hpp"
namespace infinilm::ix {
using DecodeWorkspace = StepWorkspace<runtime::Tensor, runtime::Shape>;
}
#endif
