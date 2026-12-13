#include "nt_ix_phase.hpp"
#ifdef INFINILM_NT_IX_PHASE_CLOCK
#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace infinilm::ix_clock {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int capacity = 80;
struct Record {
    const char *name = nullptr;
    int layer = -1;
    cudaEvent_t event = nullptr;
    std::int64_t host_ns = 0;
};
struct Frame {
    void *stream;
    int device, ordinal, first;
    std::size_t requests, longest, tokens = 0;
    int index = -1, count = 0;
    bool valid = true;
    std::array<Record, capacity> data{};
    bool selected() const {
        return index < 0 || index == 48 || (index >= first && index < first + 4);
    }
    void mark(const char *name) {
        if (!valid || !selected()) return;
        if (count == capacity) {
            valid = false;
            return;
        }
        auto &row = data[count++];
        row.name = name;
        row.layer = index;
        valid = cudaEventRecord(row.event, static_cast<cudaStream_t>(stream)) == cudaSuccess;
        row.host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }
    void report() {
        // No intermediate wait inside transformer layers. Only the end of a
        // sampled forward is synchronized. Its latency is never scored.
        if (!valid || index != 48 || count < 3 || !tokens ||
            cudaEventSynchronize(data[count - 1].event) != cudaSuccess)
            throw std::runtime_error("incomplete phase sample");
        std::ostringstream log;
        log << "IX_PHASE " << device << ' ' << ordinal << ' ' << requests << ' '
            << longest << ' ' << tokens << ' ' << first << ' ' << data[0].host_ns;
        for (int i = 0; i < count; ++i) {
            const auto &row = data[i];
            float ms = 0;
            if (i && cudaEventElapsedTime(&ms, data[i-1].event, row.event) != cudaSuccess)
                throw std::runtime_error("could not read phase events");
            log << ' ' << row.layer << ',' << row.name << ','
                << (row.host_ns - data[0].host_ns) << ',' << ms * 1000.0f;
        }
        log << " END\n";
        std::fputs(log.str().c_str(), stderr);
    }
    ~Frame() {
        for (const auto &r : data)
            if (r.event) cudaEventDestroy(r.event);
    }
};
thread_local Frame *active = nullptr;
thread_local int serial = 0, sampled = 0, prompts = 0;
}

Forward::Forward(void *stream, int device, std::size_t requests, std::size_t longest) {
    const auto mode = std::getenv("INFINILM_IX_PHASE_CLOCK");
    if (!mode || std::strcmp(mode, "1") != 0) return;
    if (active) throw std::logic_error("nested phase sample");
    const int n = serial++;
    const bool prompt = longest > 1;
    if (!prompt && (n % 8 != 3)) return;
    const int first = 4 * (prompt ? (prompts++ * 5 + 1) % 12 : sampled++ % 12);
    active = new Frame{stream, device, n, first, requests, longest};
    for (auto &r : active->data) {
        if (cudaEventCreate(&r.event) != cudaSuccess) {
            active->valid = false;
            break;
        }
    }
    active->mark("begin");
}

Forward::~Forward() {
    if (!active) return;
    active->mark("end");
    try {
        active->report();
    } catch (...) {
        std::fprintf(stderr, "IX_PHASE_FAILED %d %d\n", active->device, active->ordinal);
    }
    delete active;
    active = nullptr;
}

void layer() {
    if (!active) return;
    ++active->index;
    active->mark("layer");
}

void stamp(const char *name) {
    if (active) active->mark(name);
}

void head(std::size_t tokens) {
    if (!active) return;
    if (active->index != 47) active->valid = false;
    active->index = 48;
    active->tokens = tokens;
    active->mark("stack");
}
}
#endif
