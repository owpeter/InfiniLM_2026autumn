// Aggregate a small, rotating subset of layers in diagnostic binaries only.
#pragma once
#ifdef INFINILM_NT_IX_PHASE_CLOCK
#include <cstddef>
namespace infinilm::ix_clock {
class Forward {
public:
    Forward(void *stream, int device, std::size_t requests, std::size_t longest);
    ~Forward();
    Forward(const Forward &) = delete;
    Forward &operator=(const Forward &) = delete;
};
void layer();
void stamp(const char *name);
void head(std::size_t tokens);
}
#define IX_PHASE_LAYER() ::infinilm::ix_clock::layer()
#define IX_PHASE_MARK(name) ::infinilm::ix_clock::stamp(name)
#elif defined(INFINILM_NT_IX_SUBMIT_CLOCK)
#include "../../engine/nt_ix_launch_trace.hpp"
#define IX_PHASE_LAYER() ::infinilm::ix_submit::launch_trace.record("layer")
#define IX_PHASE_MARK(name) ::infinilm::ix_submit::launch_trace.record(name)
#else
#define IX_PHASE_LAYER() ((void)0)
#define IX_PHASE_MARK(name) ((void)0)
#endif
