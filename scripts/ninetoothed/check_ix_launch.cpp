// Diagnostic submit-clock boundaries. Standalone, independent of the GPU SDK.
#include "engine/nt_ix_submit_clock.hpp"
#include "models/qwen3_next/nt_ix_phase.hpp"
#include <cassert>
#include <thread>
#include <vector>

#ifdef INFINILM_NT_IX_SUBMIT_CLOCK
static void exercise(int rank) {
    using infinilm::ix_submit::launch_trace;
    assert(!launch_trace.active && launch_trace.counter == 0);
    for (int step = 0; step < 33; ++step) {
        IX_SUBMIT_SPAN(rank);
        IX_SUBMIT_MARK(1);
        IX_SUBMIT_MARK(2);
        IX_SUBMIT_MARK(3);
        for (int i = 0; i < 48; ++i) {
            IX_PHASE_LAYER();
            IX_PHASE_MARK("topk");
            IX_PHASE_MARK("expert");
            IX_PHASE_MARK("block");
        }
        IX_SUBMIT_MARK(4);
        assert(!launch_trace.active);
        assert(launch_trace.used == (step % 16 == 0 ? 192u : 0u));
        if (launch_trace.used) {
            auto last = launch_trace.begin_ns;
            for (unsigned i = 0; i < launch_trace.used; ++i) {
                assert(launch_trace.points[i].at >= last);
                last = launch_trace.points[i].at;
            }
            assert(last <= launch_trace.end_ns);
        }
        IX_SUBMIT_EMIT();
        assert(launch_trace.used == 0);
    }
}
#endif

int main() {
#ifdef INFINILM_NT_IX_SUBMIT_CLOCK
    std::vector<std::thread> group;
    for (int i = 0; i < 8; ++i) group.emplace_back(exercise, i);
    for (auto &worker : group) worker.join();
    assert(infinilm::ix_submit::launch_trace.counter == 0);
#else
    IX_SUBMIT_SPAN(-1, 1, 1);
    IX_PHASE_LAYER();
    IX_PHASE_MARK("block");
    IX_SUBMIT_EMIT();
#endif
}
