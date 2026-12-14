// Sample host submission only. No event records, device polling or synchronization.
// Active solely in the submit-clock build, with its existing runtime opt-in.
#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#if defined(__linux__)
#include <sched.h>
#include <time.h>
#endif

namespace infinilm::ix_submit {
struct LaunchTrace {
    struct Point { const char *name; long long at; };
    // Qwen3-Next has 48 layers. Overflows leave an explicit invalid trace.
    std::array<Point, 1024> points{};
    std::size_t used = 0;
    unsigned long long counter = 0;
    bool active = false;
    int initial_cpu = -1;
    int final_cpu = -1;
    long long initial_thread_time = 0;
    long long elapsed_thread_time = 0;
    long long begin_ns = 0;
    long long end_ns = 0;

    static int cpu() noexcept {
#if defined(__linux__)
        return sched_getcpu();
#else
        return -1;
#endif
    }

    static long long worker_time() noexcept {
#if defined(__linux__)
        timespec t{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0)
            return 1000000000LL * t.tv_sec + t.tv_nsec;
#endif
        return 0;
    }

    void begin(long long stamp) noexcept {
        used = 0;
        active = (counter++ % 16) == 0;
        if (!active) return;
        begin_ns = stamp;
        initial_cpu = cpu();
        initial_thread_time = worker_time();
    }

    void record(const char *name) noexcept {
        if (!active || used >= points.size()) return;
        const auto t = std::chrono::steady_clock::now().time_since_epoch();
        points[used++] = {name, std::chrono::duration_cast<std::chrono::nanoseconds>(t).count()};
    }

    void finish(long long stamp) noexcept {
        if (!active) return;
        elapsed_thread_time = worker_time() - initial_thread_time;
        final_cpu = cpu();
        end_ns = stamp;
        active = false;
    }

    void emit(int rank) noexcept {
        if (!used) return;
        // Serialize only after the normal worker interval has ended. One
        // stdio call prevents interleaving other ranks on the same file.
        char buffer[32768];
        std::size_t offset = 0;
        long long last = begin_ns;
        for (std::size_t i = 0; i < used; ++i) {
            const auto &p = points[i];
            const int n = std::snprintf(buffer + offset, sizeof(buffer) - offset,
                                        " %s:%lld", p.name, p.at - last);
            if (n < 0 || static_cast<std::size_t>(n) >= sizeof(buffer) - offset) {
                std::fprintf(stderr, "IX_HOST overflow\n");
                used = 0;
                return;
            }
            offset += static_cast<std::size_t>(n);
            last = p.at;
        }
        std::fprintf(stderr, "IX_HOST %d %lld %lld %d %d %lld %zu%s tail:%lld\n",
                     rank, begin_ns, end_ns, initial_cpu, final_cpu, elapsed_thread_time,
                     used, buffer, end_ns - last);
        used = 0;
    }
};
inline thread_local LaunchTrace launch_trace;
} // namespace infinilm::ix_submit
