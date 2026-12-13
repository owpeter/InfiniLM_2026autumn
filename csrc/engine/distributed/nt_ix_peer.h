#pragma once
#include <cstdint>

// Private InfiniLM bridge. One group is owned by one TP8 communicator set.
// Each rank submits in collective order to a single stream. Group creation
// and release run outside graph capture while all rank workers are quiescent.
extern "C" int ix_peer_create(const int *devices, void **group);
extern "C" void ix_peer_release(void *group);
extern "C" int ix_peer_sum(void *group, int rank, void *stream, std::uint64_t count,
                           const void *src, void *dst, int variant, int stripes);
extern "C" int ix_peer_vocab(void *group, int rank, void *stream, std::uint64_t rows,
                             const void *src, void *dst, int stripes);
extern "C" int ix_peer_sum_norm(void *group, int rank, void *stream, void *row, void *residual,
                                const void *weight, float epsilon, int stripes);
