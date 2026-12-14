// CPU timestamps only. A separate diagnostic build may turn these on with
// INFINILM_IX_SUBMIT_CLOCK=1. No event, stream query or synchronization.
#pragma once
#ifdef INFINILM_NT_IX_SUBMIT_CLOCK
#include "nt_ix_launch_trace.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace infinilm::ix_submit {
class Span {
    int rank_;
    std::size_t requests_;
    std::size_t tokens_;
    std::array<long long, 7> ns_{};
    static bool enabled() {
        static const bool active = [] {
            const auto *p = std::getenv("INFINILM_IX_SUBMIT_CLOCK");
            return p && p[0] == '1' && p[1] == '\0';
        }();
        return active;
    }
public:
    explicit Span(int rank, std::size_t requests = 0, std::size_t tokens = 0)
        : rank_(rank), requests_(requests), tokens_(tokens) { mark(0); }
    void mark(unsigned slot) noexcept {
        if (!enabled()) return;
        ns_[slot] = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        if (rank_ >= 0 && slot == 3) launch_trace.begin(ns_[slot]);
        if (rank_ >= 0 && slot == 4) launch_trace.finish(ns_[slot]);
    }
    void emit() noexcept {
        if (!enabled()) return;
        mark(6);
        if (rank_ >= 0) launch_trace.emit(rank_);
        std::fprintf(stderr, "IX_SUBMIT %d %zu %zu %lld %lld %lld %lld %lld %lld %lld\n",
                     rank_, requests_, tokens_, ns_[0], ns_[1], ns_[2], ns_[3], ns_[4], ns_[5], ns_[6]);
    }
};
} // namespace infinilm::ix_submit

#define IX_SUBMIT_SPAN(...) ::infinilm::ix_submit::Span ix_submit_timer(__VA_ARGS__)
#define IX_SUBMIT_MARK(i) ix_submit_timer.mark(i)
#define IX_SUBMIT_EMIT() ix_submit_timer.emit()
#else
#define IX_SUBMIT_SPAN(...) ((void)0)
#define IX_SUBMIT_MARK(i) ((void)0)
#define IX_SUBMIT_EMIT() ((void)0)
#endif
