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
    Ids, Scores, Activation, Logit, Experts, Decay, Beta, Recurrent, Gated, Count
};

inline bool use_workspace(std::size_t rows, const char *mode) {
    if (!mode || !std::strcmp(mode, "off")) return false;
    if (!std::strcmp(mode, "single")) return rows == 1;
    if (!std::strcmp(mode, "batch")) return rows == 16;
    if (!std::strcmp(mode, "both")) return rows == 1 || rows == 16;
    throw std::invalid_argument("invalid INFINILM_IX_DECODE_STORAGE");
}

// One worker, one Runtime and one stream. Writes of the next layer are
// ordered after all reads by the preceding layer. Borrowed handles prevent
// reuse. Never store a view into these slots beyond the kernel call chain.
template<class Tensor, class Shape>
class StepWorkspace {
    static inline thread_local StepWorkspace *active_ = nullptr;
    StepWorkspace *previous_;
    const void *owner_;
    std::size_t rows_;
    std::array<Tensor, static_cast<std::size_t>(Temporary::Count)> slots_{};
    std::size_t hits_ = 0;

public:
    StepWorkspace(const void *owner, std::size_t rows) noexcept
        : previous_(active_), owner_(owner), rows_(rows) {
        active_ = (owner && (rows == 1 || rows == 16)) ? this : nullptr;
    }
    StepWorkspace(const StepWorkspace &) = delete;
    StepWorkspace &operator=(const StepWorkspace &) = delete;
    ~StepWorkspace() { active_ = previous_; }

    std::size_t hits() const noexcept { return hits_; }

    static bool active(const void *owner, std::size_t rows) {
        return active_ && active_->owner_ == owner && active_->rows_ == rows;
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
