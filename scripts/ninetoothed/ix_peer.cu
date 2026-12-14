// CoreX stream transport for the NineToothed sum8 AOT. No arithmetic on
// activations here. The payloads are copied bit-for-bit to peer staging rows.
#include "nt_ix_peer.h"
#include "ix_column_tiles.h"
#ifdef IX_PEER_BULK
#include "ix_bulk.h"
#endif
#include <cuda_runtime.h>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#ifdef IX_PEER_GROUPS
#include "ix_groups.h"
#endif
#include "peer_tiles.inc"
#if defined(IX_PEER_COREX)
#include <device/corex_tools.cuh>
#endif

namespace {
constexpr int ranks = 8;
constexpr int capacity = 16 * 2048;
#ifdef IX_PEER_PANEL256
// Keep the original 32768 stride for the short sum8 and peer-norm AOTs.
// Large shards use their own 65536-stride table and independent storage.
constexpr int panel_pitch = 2 * capacity;
#else
constexpr int panel_pitch = capacity;
#endif
constexpr int lanes = 128;

#ifdef IX_PEER_VOCAB
constexpr int vocab = 18992;
#endif
#ifdef IX_PEER_ROW_THREADS
#include "ix_row_epoch.h"
#endif
struct alignas(128) Stage {
#ifdef IX_PEER_ROW_EPOCH
    volatile unsigned row_slots[ranks][row_epoch::words];
#endif
#ifdef IX_PEER_GROUPS
    ix_groups::Frame groups;
#endif
#ifdef IX_PEER_BULK
    ix_bulk::Frame bulk;
#endif
#ifdef IX_PEER_VOCAB
    volatile std::uint32_t scores[ranks][33 * (vocab / 2)];
#endif
    std::uint16_t data[ranks][capacity];
#ifdef IX_PEER_COLUMNS
    std::uint16_t reduced[capacity / ranks];
#endif
#ifdef IX_PEER_PROMPT_BURST
#ifdef IX_PEER_PANEL256
    std::uint16_t panels[ranks][panel_pitch];
#endif
    volatile std::uint32_t words[ranks][2 * panel_pitch];
#else
    volatile std::uint32_t words[ranks][capacity];
#endif
};

struct Mailboxes {
    Stage *buffer[ranks];
};

struct alignas(64) Rank {
    unsigned int sequence = 0;
#ifdef IX_PEER_ROW_THREADS
    unsigned int rows = 0;
#endif
};

struct Group {
    Mailboxes boxes{};
    Rank state[ranks]{};
    int device[ranks]{};
    bool enabled[ranks][ranks]{};
};

// Each block is paired with its counterpart by XOR. A block only ever
// waits for the peer it has just published to. Both ranks publish first.
// We use two alternating slots: a writer cannot publish round i+2 until
// every rank has published i+1, after its reduction of i has finished.
enum class Phase { Full, Scatter, Gather };

#ifndef IX_PEER_COLUMN_THREADS
#define IX_PEER_COLUMN_THREADS 128
#endif

template<Phase phase>
constexpr int column_workers = phase == Phase::Full ? lanes : IX_PEER_COLUMN_THREADS;

#ifdef IX_PEER_PAIR_COLUMNS
template<Phase phase>
constexpr int pair_workers = column_workers<phase>;
#else
template<Phase phase>
constexpr int pair_workers = lanes;
#endif

#ifdef IX_PEER_WARP_RUNS
__device__ __forceinline__ bool repeated_tile(bool same) {
#ifdef IX_PEER_VOTE
    const int all = __all_sync(0xffffffffffffffffull, static_cast<int>(same));
    // Only a lane that compared its own raw values equal may encode a run.
    return (all != 0) && same;
#else
    unsigned int unanimous = same;
#pragma unroll
    for (int step = 1; step < warpSize; step <<= 1)
        unanimous &= __shfl_xor_sync(0xffffffffffffffffull, unanimous, step);
    return unanimous != 0;
#endif
}
#endif

template<int Stripes, Phase phase>
__global__ void publish(Mailboxes peers, int rank, const std::uint16_t *src, int n,
                        unsigned int seq, std::uint16_t *output) {
    const int stripe = static_cast<int>(blockIdx.x) % Stripes;
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const unsigned int bank = seq & 1u;
    // Scatter sends the destination rank's slice. Gather publishes our
    // completed local slice and places incoming slices at their final offsets.
    // Distinct tagged regions let a fast peer enter gather before local
    // scatter has drained its receive slots.
    constexpr int begin = phase == Phase::Gather ? capacity / ranks : 0;
    const auto *input = src + (phase == Phase::Scatter ? other * n : 0);
    auto &dest = peers.buffer[other][bank];
    auto &local = peers.buffer[rank][bank];
    const int first = stripe * lanes + static_cast<int>(threadIdx.x);
    if (other == rank) {
        if constexpr (phase == Phase::Gather) return;
        for (int i = first; i < n; i += Stripes * lanes) local.data[other][i] = input[i];
        return;
    }
    // ivcore11 lacks a system-scope membar instruction. Each aligned
    // 32-bit store carries its own nonzero tag and one BF16 payload.
    // Never infer completion from a separate flag or from a neighbouring
    // word. Clear every consumed word so shorter batches and tag wrap are safe.
    const auto tag = (seq % 65535u + 1u) << 16;
#if defined(IX_PEER_COREX)
    // The CoreX descriptors carry the warp-uniform base, the byte offset varies
    // by lane. Do not reuse a waiting lane's cached copy of a receive word.
    auto send = __build_desc(readfirstlane(const_cast<std::uint32_t *>(&dest.words[rank][begin])));
    auto recv = __build_desc(readfirstlane(const_cast<std::uint32_t *>(&local.words[other][begin])));
    typeTraits<4> access;
    for (int i = first; i < n; i += Stripes * lanes) {
        unsigned int payload = tag | static_cast<unsigned int>(input[i]);
        access.vStore<storeCG>(payload, send, i * 4, 0);
    }
#else
    for (int i = first; i < n; i += Stripes * lanes)
        dest.words[rank][begin + i] = tag | static_cast<unsigned int>(input[i]);
#endif
    for (int i = first; i < n; i += Stripes * lanes) {
        unsigned int loops = 0;
#if defined(IX_PEER_COREX)
        auto word = access.vFetch<loadCV>(recv, i * 4, 0);
#else
        auto word = local.words[other][begin + i];
#endif
        while ((word & 0xffff0000u) != tag) {
            if (++loops == (1u << 27)) {
#ifdef IX_PEER_TRAP
                __builtin_trap();
#else
                assert(false && "BI-V150 peer rendezvous timed out");
#endif
                return;
            }
#if defined(IX_PEER_COREX)
            word = access.vFetch<loadCV>(recv, i * 4, 0);
#else
            word = local.words[other][begin + i];
#endif
        }
        if constexpr (phase == Phase::Gather) {
            output[other * n + i] = static_cast<std::uint16_t>(word);
        } else {
            local.data[other][i] = static_cast<std::uint16_t>(word);
        }
#if defined(IX_PEER_COREX)
        unsigned int zero = 0;
        access.vStore<storeCG>(zero, recv, i * 4, 0);
#else
        local.words[other][begin + i] = 0;
#endif
    }
}

template<Phase phase>
int exchange(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x, int n,
             unsigned int epoch, int stripes, std::uint16_t *out) {
    switch (stripes) {
        case 1: publish<1, phase><<<ranks, lanes, 0, stream>>>(boxes, rank, x, n, epoch, out); break;
        case 2: publish<2, phase><<<ranks * 2, lanes, 0, stream>>>(boxes, rank, x, n, epoch, out); break;
        case 4: publish<4, phase><<<ranks * 4, lanes, 0, stream>>>(boxes, rank, x, n, epoch, out); break;
        default: publish<8, phase><<<ranks * 8, lanes, 0, stream>>>(boxes, rank, x, n, epoch, out); break;
    }
    return static_cast<int>(cudaGetLastError());
}

#ifdef IX_PEER_VERTICAL
#include "ix_vertical.h"
struct ColumnVote {
    __device__ __forceinline__ bool operator()(bool same) const {
#ifdef IX_PEER_VOTE
        return repeated_tile(same);
#else
        return same;
#endif
    }
};
#endif

#ifdef IX_PEER_COLUMNS
// Reversible column runs. Each lane compares raw BF16 bits, including signed
// zero and NaN payloads, and sends either one repeated value or every value.
// Decoding always restores all 16 rows before the same FP32 tree is launched.
__device__ __forceinline__ unsigned int read_tagged(volatile unsigned int *word, unsigned int tag) {
    unsigned int v = *word;
    unsigned int spins = 0;
    while ((v & 0x7fff0000u) != tag) {
        if (++spins == (1u << 27)) __builtin_trap();
        v = *word;
    }
    *word = 0;
    return v;
}

template<int Stripes, Phase phase>
__global__ void columns(Mailboxes peers, int rank, const std::uint16_t *src, unsigned int seq,
                        std::uint16_t *output) {
    constexpr int width = phase == Phase::Full ? 2048 : 256;
    constexpr int stride = phase == Phase::Gather ? width : 2048;
#ifdef IX_PEER_VERTICAL
    static_assert(phase != Phase::Full && width == 256);
    constexpr int offset = phase == Phase::Gather ? vertical::region : 0;
    static_assert(2 * vertical::region <= capacity);
#else
    constexpr int offset = phase == Phase::Gather ? 4096 : 0;
#endif
    constexpr int threads = column_workers<phase>;
    constexpr int height = phase == Phase::Full ? 16 : ColumnTile<Stripes, threads, false>::height;
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const int first = (static_cast<int>(blockIdx.x) % Stripes) * threads + static_cast<int>(threadIdx.x);
    auto &local = peers.buffer[rank][seq & 1u];
    auto &peer = peers.buffer[other][seq & 1u];
    const auto *input = src + (phase == Phase::Scatter ? other * width : 0);
#ifndef IX_PEER_VERTICAL
    constexpr unsigned int run = 0x80000000u;
    const auto tag = (seq % 32767u + 1u) << 16;
#endif
    for (int item = first; item < (16 / height) * width; item += Stripes * threads) {
        const int row = item / width * height;
        const int col = item % width;
        const int entry = row * width + col;
        const int start = row * stride + col;
        std::uint16_t values[height];
#ifdef IX_PEER_VERTICAL
#pragma unroll
        for (int i = 0; i < height; ++i) values[i] = input[start + i * stride];
        if (other != rank) {
            vertical::Packet<height, IX_PEER_VERTICAL == 2> packet;
            packet.pack(values);
            packet.send(&peer.words[rank][offset + item], ColumnVote{});
            packet.recv(&local.words[other][offset + item]);
            packet.unpack(values);
        }
#else
        bool same = true;
#pragma unroll
        for (int i = 0; i < height; ++i) {
            values[i] = input[start + i * stride];
            same = same && values[i] == values[0];
        }
#ifdef IX_PEER_WARP_RUNS
        // Keep the dense fallback coalesced even when only some columns
        // repeat. All lanes enter here because width is a multiple of 128.
        same = repeated_tile(same);
#endif
        if (other != rank) {
            auto *send = &peer.words[rank][offset + entry];
            auto *recv = &local.words[other][offset + entry];
            send[0] = tag | (same ? run : 0u) | values[0];
            if (!same) {
#pragma unroll
                for (int i = 1; i < height; ++i) send[i * width] = tag | values[i];
            }
            const unsigned int word = read_tagged(recv, tag);
            values[0] = static_cast<std::uint16_t>(word);
#pragma unroll
            for (int i = 1; i < height; ++i) {
                values[i] = (word & run) ? values[0]
                                         : static_cast<std::uint16_t>(read_tagged(recv + i * width, tag));
            }
        }
#endif
#pragma unroll
        for (int i = 0; i < height; ++i) {
            if constexpr (phase == Phase::Gather) {
                output[(row + i) * 2048 + other * width + col] = values[i];
            } else {
                local.data[other][entry + i * width] = values[i];
            }
        }
    }
}

template<Phase phase>
int transport(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x,
              unsigned int epoch, int stripes, std::uint16_t *out) {
    switch (stripes) {
        case 1: columns<1, phase><<<ranks, column_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
        case 2: columns<2, phase><<<ranks * 2, column_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
        case 4: columns<4, phase><<<ranks * 4, column_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
        default: columns<8, phase><<<ranks * 8, column_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif

#if defined(IX_PEER_PAIRS) || defined(IX_PEER_VOCAB)
#include "ix_pair_bits.h"
#endif
#ifdef IX_PEER_PROMPT_BURST
#include "ix_prompt_pairs.h"
static_assert(panel_pitch == prompt_pairs::maximum && ranks == prompt_pairs::ranks);

#ifdef IX_PEER_FULL_HEIGHT
#include "ix_full_pairs.h"
// Broadcast to all seven peers in one exchange before the local sum8.
// All columns are reconstructed for every input and every rank. A dense
// column sends every word. XOR partners use the same block and stripe order.
template<int Stripes>
__global__ void full_exchange(Mailboxes boxes, int rank, const std::uint16_t *src, unsigned epoch) {
    constexpr int h = IX_PEER_FULL_HEIGHT;
    using Tile = FullColumns<h>;
    static_assert(Tile::words <= 2 * panel_pitch && Tile::pitch % (Stripes * lanes) == 0);
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const int first = (static_cast<int>(blockIdx.x) % Stripes) * lanes + static_cast<int>(threadIdx.x);
    auto &local = boxes.buffer[rank][epoch & 1u];
    auto &peer = boxes.buffer[other][epoch & 1u];
    for (int item = first; item < Tile::pitch; item += Stripes * lanes) {
        unsigned int values[h];
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const int at = Tile::offset(item, i);
            values[i] = static_cast<unsigned int>(src[at]) | (static_cast<unsigned int>(src[at + 1]) << 16);
        }
        if (other != rank) {
#ifdef IX_PEER_FULL_RAW
            pair_bits::send(&peer.words[rank][item], Tile::pitch, values);
            pair_bits::receive(&local.words[other][item], Tile::pitch, values);
#else
            unsigned same = 1;
#pragma unroll
            for (int i = 1; i < h; ++i) same &= values[i] == values[0];
#ifdef IX_PEER_VOTE
            same = repeated_tile(same != 0);
#endif
            pair_bits::send_first(&peer.words[rank][item], Tile::pitch, values, same != 0);
            pair_bits::receive_first(&local.words[other][item], Tile::pitch, values);
#endif
        }
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const int at = Tile::offset(item, i);
            local.data[other][at] = static_cast<std::uint16_t>(values[i]);
            local.data[other][at + 1] = static_cast<std::uint16_t>(values[i] >> 16);
        }
    }
}

int full_transfer(Mailboxes boxes, int rank, cudaStream_t s, const std::uint16_t *x, unsigned epoch, int stripes) {
    switch (stripes) {
        case 1: full_exchange<1><<<ranks, lanes, 0, s>>>(boxes, rank, x, epoch); break;
        case 2: full_exchange<2><<<ranks * 2, lanes, 0, s>>>(boxes, rank, x, epoch); break;
        case 4: full_exchange<4><<<ranks * 4, lanes, 0, s>>>(boxes, rank, x, epoch); break;
        default: full_exchange<8><<<ranks * 8, lanes, 0, s>>>(boxes, rank, x, epoch); break;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif

// Split once between ranks in flat order. Each thread posts its whole
// burst before consuming the corresponding peer words. Scatter and gather
// use disjoint slots. An escaped pair has a matching secondary slot.
// The local shard already occupies its final destination during gather.
template<int Stripes, bool Gather>
__global__ void prompt_transfer(Mailboxes boxes, int rank, const std::uint16_t *source,
                                int shard, unsigned seq, std::uint16_t *out) {
    constexpr int step = Stripes * prompt_pairs::threads;
    constexpr int burst = IX_PEER_PROMPT_BURST;
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const int first = static_cast<int>(blockIdx.x) % Stripes * prompt_pairs::threads
                    + static_cast<int>(threadIdx.x);
    auto &local = boxes.buffer[rank][seq & 1u];
    auto &peer = boxes.buffer[other][seq & 1u];
    const auto *input = Gather ? source : source + other * shard;
#ifdef IX_PEER_PANEL256
    auto *target = Gather ? out + other * shard : local.panels[other];
#else
    auto *target = Gather ? out + other * shard : local.data[other];
#endif
    if (rank == other) {
        if constexpr (!Gather) {
            for (int k = first; k < shard; k += step) target[k] = input[k];
        }
        return;
    }
    const int pairs = shard / 2;
    constexpr int base = Gather ? panel_pitch : 0;
    for (int i = first; i < pairs; i += burst * step) {
        prompt_pairs::push<burst>(peer.words[rank] + base, input, pairs, i, step);
        prompt_pairs::pull<burst>(local.words[other] + base, target, pairs, i, step);
    }
}

template<bool Gather>
int send_prompt(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *src,
                int shard, unsigned seq, int stripes, std::uint16_t *out) {
    const int blocks = ranks * stripes;
    constexpr int threads = prompt_pairs::threads;
    switch (stripes) {
        case 1: prompt_transfer<1, Gather><<<blocks, threads, 0, stream>>>(boxes, rank, src, shard, seq, out); break;
        case 2: prompt_transfer<2, Gather><<<blocks, threads, 0, stream>>>(boxes, rank, src, shard, seq, out); break;
        case 4: prompt_transfer<4, Gather><<<blocks, threads, 0, stream>>>(boxes, rank, src, shard, seq, out); break;
        default: prompt_transfer<8, Gather><<<blocks, threads, 0, stream>>>(boxes, rank, src, shard, seq, out); break;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif

#if defined(IX_PEER_PAIRS)
template<int Stripes, Phase phase>
__global__ void pairs(Mailboxes peers, int rank, const std::uint16_t *src, unsigned int seq,
                      std::uint16_t *output) {
    constexpr int width = phase == Phase::Full ? 2048 : 256;
    constexpr int stride = phase == Phase::Gather ? width : 2048;
    constexpr int offset = phase == Phase::Gather ? 8192 : 0;
    constexpr int threads = pair_workers<phase>;
    using Tile = ColumnTile<Stripes, threads, true>;
    constexpr int height = phase == Phase::Full ? 1 : Tile::height;
    constexpr int pitch = phase == Phase::Full ? width / 2 : Tile::pitch;
    static_assert(pitch * (1 + 2 * height) <= 8192);
    static_assert(offset + 8192 <= capacity);
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const int first = (static_cast<int>(blockIdx.x) % Stripes) * threads + static_cast<int>(threadIdx.x);
    auto &local = peers.buffer[rank][seq & 1u];
    auto &peer = peers.buffer[other][seq & 1u];
    const auto *input = src + (phase == Phase::Scatter ? other * width : 0);
    for (int item = first; item < pitch; item += Stripes * threads) {
        const int row = item / (width / 2) * height;
        const int col = item % (width / 2) * 2;
        unsigned int values[height];
#pragma unroll
        for (int i = 0; i < height; ++i) {
            const int at = (row + i) * stride + col;
            values[i] = static_cast<unsigned int>(input[at]) | (static_cast<unsigned int>(input[at + 1]) << 16);
        }
        if (other != rank) {
#ifdef IX_PEER_FIRST
            if constexpr (phase != Phase::Full) {
                unsigned int same = 1;
#pragma unroll
                for (int i = 1; i < height; ++i) same &= values[i] == values[0];
#ifdef IX_PEER_WARP_RUNS
                same = repeated_tile(same != 0);
#endif
                pair_bits::send_first(&peer.words[rank][offset + item], pitch, values, same != 0);
                pair_bits::receive_first(&local.words[other][offset + item], pitch, values);
            } else
#endif
            {
                pair_bits::send(&peer.words[rank][offset + item], pitch, values);
                pair_bits::receive(&local.words[other][offset + item], pitch, values);
            }
        }
#pragma unroll
        for (int i = 0; i < height; ++i) {
            auto *dst = phase == Phase::Gather ? output + (row + i) * 2048 + other * width + col
                                               : local.data[other] + (row + i) * width + col;
            dst[0] = static_cast<std::uint16_t>(values[i]);
            dst[1] = static_cast<std::uint16_t>(values[i] >> 16);
        }
    }
}

#if defined(IX_PEER_ROW_GROUP)
// Combine consecutive XOR partners of each stripe into one block. The XOR
// between two ranks is symmetric, so both publishers agree on the block
// that owns each word. Every thread publishes to every partner in its
// group before it polls any of them. No dependency on other blocks, and
// at most as many blocks as the existing one-partner row exchange.
template<int Stripes, int GroupSize>
__global__ void publish_row(Mailboxes peers, int rank, const std::uint16_t *src, unsigned int seq) {
    static_assert(GroupSize >= 1 && GroupSize <= ranks && ranks % GroupSize == 0);
    constexpr int pitch = 2048 / 2;
    constexpr int stride = Stripes * lanes;
    static_assert(pitch % stride == 0);
    const int start = (static_cast<int>(blockIdx.x) / Stripes) * GroupSize;
    const int first = (static_cast<int>(blockIdx.x) % Stripes) * lanes + static_cast<int>(threadIdx.x);
    auto &local = peers.buffer[rank][seq & 1u];
    // Source rows need only be BF16-aligned. Do not assume 32-bit alignment.
    for (int i = first; i < pitch; i += stride) {
        const auto bits = static_cast<unsigned int>(src[i * 2]) |
                          (static_cast<unsigned int>(src[i * 2 + 1]) << 16);
#pragma unroll
        for (int d = 0; d < GroupSize; ++d) {
            const int other = rank ^ (start + d);
            if (other != rank) {
                auto &peer = peers.buffer[other][seq & 1u];
                pair_bits::put(&peer.words[rank][i], pitch, bits);
            }
        }
        if (!start) {
            local.data[rank][i * 2] = static_cast<std::uint16_t>(bits);
            local.data[rank][i * 2 + 1] = static_cast<std::uint16_t>(bits >> 16);
        }
    }
    for (int i = first; i < pitch; i += stride) {
#pragma unroll
        for (int d = 0; d < GroupSize; ++d) {
            const int other = rank ^ (start + d);
            if (other == rank) continue;
            const auto bits = pair_bits::get(&local.words[other][i], pitch);
            local.data[other][i * 2] = static_cast<std::uint16_t>(bits);
            local.data[other][i * 2 + 1] = static_cast<std::uint16_t>(bits >> 16);
        }
    }
}

template<int Stripes>
int transfer_row(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x,
                 unsigned int epoch) {
    constexpr int group = IX_PEER_ROW_GROUP;
    publish_row<Stripes, group><<<ranks / group * Stripes, lanes, 0, stream>>>(boxes, rank, x, epoch);
    return static_cast<int>(cudaGetLastError());
}
#endif

#ifdef IX_PEER_ROW_THREADS
// Publish the full stripe before polling. Both sides of an XOR link
// agree on every owner, and no block waits for a different link.
template<int Stripes>
__global__ void burst_row(Mailboxes boxes, int rank, const std::uint16_t *src,
                          unsigned epoch, unsigned row) {
    constexpr int pitch = row_epoch::pitch;
    constexpr int threads = IX_PEER_ROW_THREADS;
    constexpr int step = threads * Stripes;
    static_assert(pitch % step == 0);
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const int first = (static_cast<int>(blockIdx.x) % Stripes) * threads + static_cast<int>(threadIdx.x);
    auto *data = boxes.buffer[rank][epoch & 1u].data[other];
    if (other == rank) {
#pragma unroll
        for (int i = first; i < pitch; i += step) {
            data[2 * i] = src[2 * i];
            data[2 * i + 1] = src[2 * i + 1];
        }
        return;
    }
#ifdef IX_PEER_ROW_EPOCH
    // This channel is disjoint from the variable-size exchanges. Counts
    // of sum and sum-norm rows both advance the same row counter.
    auto *send = boxes.buffer[other][row & 1u].row_slots[rank];
    auto *recv = boxes.buffer[rank][row & 1u].row_slots[other];
    const unsigned expected = row_epoch::phase(row);
#else
    auto *send = boxes.buffer[other][epoch & 1u].words[rank];
    auto *recv = boxes.buffer[rank][epoch & 1u].words[other];
#endif
#pragma unroll
    for (int i = first; i < pitch; i += step) {
        const unsigned bits = static_cast<unsigned>(src[2 * i]) | (static_cast<unsigned>(src[2 * i + 1]) << 16);
#ifdef IX_PEER_ROW_EPOCH
        row_epoch::post(send + i, expected, bits);
#else
        pair_bits::put(send + i, pitch, bits);
#endif
    }
#pragma unroll
    for (int i = first; i < pitch; i += step) {
#ifdef IX_PEER_ROW_EPOCH
        const unsigned bits = row_epoch::poll(recv + i, expected);
#else
        const unsigned bits = pair_bits::get(recv + i, pitch);
#endif
        data[2 * i] = static_cast<std::uint16_t>(bits);
        data[2 * i + 1] = static_cast<std::uint16_t>(bits >> 16);
    }
}

int send_row(Group *g, int rank, cudaStream_t s, const std::uint16_t *x, unsigned epoch, int stripes) {
    const unsigned row = g->state[rank].rows++;
    constexpr int t = IX_PEER_ROW_THREADS;
    switch (stripes) {
        case 1: burst_row<1><<<ranks, t, 0, s>>>(g->boxes, rank, x, epoch, row); break;
        case 2: burst_row<2><<<ranks * 2, t, 0, s>>>(g->boxes, rank, x, epoch, row); break;
        case 4: burst_row<4><<<ranks * 4, t, 0, s>>>(g->boxes, rank, x, epoch, row); break;
        default: burst_row<8><<<ranks * 8, t, 0, s>>>(g->boxes, rank, x, epoch, row); break;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif

template<Phase phase>
int pair_transfer(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x,
                  unsigned int epoch, int stripes, std::uint16_t *out) {
#if defined(IX_PEER_ROW_GROUP)
    if constexpr (phase == Phase::Full) {
        switch (stripes) {
            case 1: return transfer_row<1>(boxes, rank, stream, x, epoch);
            case 2: return transfer_row<2>(boxes, rank, stream, x, epoch);
            case 4: return transfer_row<4>(boxes, rank, stream, x, epoch);
            default: return transfer_row<8>(boxes, rank, stream, x, epoch);
        }
    }
#endif
    switch (stripes) {
        case 1: pairs<1, phase><<<ranks, pair_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
        case 2: pairs<2, phase><<<ranks * 2, pair_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
        case 4: pairs<4, phase><<<ranks * 4, pair_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
        default: pairs<8, phase><<<ranks * 8, pair_workers<phase>, 0, stream>>>(boxes, rank, x, epoch, out); break;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif

#if defined(IX_PEER_VOCAB)
// All ranks retain all vocabulary scores. The model's existing NineToothed
// layout kernel subsequently transposes these rank-major shards back to rows.
template<int Height, int Stripes>
__global__ void publish_scores(Mailboxes peers, int rank, const std::uint16_t *src,
                               std::uint16_t *dst, unsigned int epoch) {
    constexpr int pitch = vocab / 2;
    static_assert(Height == 1 || Height == 16);
    const int other = rank ^ (static_cast<int>(blockIdx.x) / Stripes);
    const int first = (static_cast<int>(blockIdx.x) % Stripes) * lanes + static_cast<int>(threadIdx.x);
    auto &local = peers.buffer[rank][epoch & 1u];
    auto &peer = peers.buffer[other][epoch & 1u];
    for (int pair = first; pair < pitch; pair += lanes * Stripes) {
        unsigned int values[Height];
#pragma unroll
        for (int i = 0; i < Height; ++i) {
            const int at = i * vocab + 2 * pair;
            values[i] = static_cast<unsigned int>(src[at]) | (static_cast<unsigned int>(src[at + 1]) << 16);
        }
        if (other != rank) {
            pair_bits::send(&peer.scores[rank][pair], pitch, values);
            pair_bits::receive(&local.scores[other][pair], pitch, values);
        }
#pragma unroll
        for (int i = 0; i < Height; ++i) {
            const int at = (other * Height + i) * vocab + 2 * pair;
            dst[at] = static_cast<std::uint16_t>(values[i]);
            dst[at + 1] = static_cast<std::uint16_t>(values[i] >> 16);
        }
    }
}

template<int Height>
int send_scores(Mailboxes boxes, int rank, cudaStream_t s, const std::uint16_t *x,
                std::uint16_t *y, unsigned int epoch, int stripes) {
    switch (stripes) {
        case 1: publish_scores<Height, 1><<<ranks, lanes, 0, s>>>(boxes, rank, x, y, epoch); break;
        case 2: publish_scores<Height, 2><<<ranks * 2, lanes, 0, s>>>(boxes, rank, x, y, epoch); break;
        case 4: publish_scores<Height, 4><<<ranks * 4, lanes, 0, s>>>(boxes, rank, x, y, epoch); break;
        case 8: publish_scores<Height, 8><<<ranks * 8, lanes, 0, s>>>(boxes, rank, x, y, epoch); break;
        default: return -3;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif

#ifdef IX_PEER_BULK
static_assert(ranks == ix_bulk::ranks && ix_bulk::elements == 2);

#ifdef IX_PEER_BANDS
#include "ix_bands.h"
struct BandVote {
    __device__ __forceinline__ bool operator()(bool same) const {
#ifdef IX_PEER_VOTE
        return repeated_tile(same);
#else
        return same;
#endif
    }
};

// Every publication, including an escaped first element, is independently
// acknowledged by clearing its word. A receiver does not rely on visibility
// of a neighboring stripe. The two phases have disjoint storage.
template<bool Gather>
__global__ void band_transfer(Mailboxes boxes, int rank, const std::uint16_t *src,
                              int span, unsigned epoch, unsigned stripes, std::uint16_t *out) {
    using Stripe = ix_bands::Stripe<IX_PEER_BANDS>;
    constexpr int phase = Gather ? 1 : 0;
    const int other = rank ^ static_cast<int>(blockIdx.x / stripes);
    const int first = static_cast<int>((blockIdx.x % stripes) * blockDim.x + threadIdx.x);
    const int step = static_cast<int>(stripes * blockDim.x);
    auto &local = boxes.buffer[rank][epoch & 1u].bulk;
    auto &peer = boxes.buffer[other][epoch & 1u].bulk;
    const int read_step = Gather ? span : ranks * span;
    const int write_step = Gather ? ranks * span : span;
    const auto *input = Gather ? src : src + 2 * other * span;
    auto *target = Gather ? out + 2 * other * span : local.parts[other];
    if (other == rank) {
        for (int i = first; i < span; i += step) {
            Stripe stripe;
            stripe.load(input, i, read_step);
            stripe.store(target, i, write_step);
        }
        return;
    }
    auto *send = peer.words[phase][rank];
    auto *recv = local.words[phase][other];
    for (int i = first; i < span; i += step) {
        Stripe stripe;
        stripe.load(input, i, read_step);
        stripe.push(send + i, span, BandVote{});
    }
    for (int i = first; i < span; i += step) {
        Stripe stripe;
        stripe.pull(recv + i, span);
        stripe.store(target, i, write_step);
    }
}

int band_panels(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x,
                unsigned n, unsigned epoch, int variant, unsigned stripes, void *output) {
    constexpr int h = IX_PEER_BANDS;
    static_assert(ix_bands::peers == ranks && ix_bulk::pitch % (2 * h) == 0);
    static_assert((2 * h + 1) * (ix_bulk::pitch / (2 * h)) <= ix_bulk::slots);
    unsigned shard = n / ranks;
    // n is a multiple of h full rows. Each slice ends on a warp boundary.
    int span = static_cast<int>(shard / (2 * h));
    auto &frame = boxes.buffer[rank][epoch & 1u].bulk;
    band_transfer<false><<<ranks * stripes, ix_bulk::lanes, 0, stream>>>(
        boxes, rank, x, span, epoch, stripes, nullptr);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t sizes[]{ranks, shard};
    std::int64_t strides[]{ix_bulk::pitch, 1};
    int rc = bulk_kernels[variant](stream, {frame.parts, sizes, strides}, {frame.middle, sizes + 1, strides + 1});
    if (rc) return rc;
    band_transfer<true><<<ranks * stripes, ix_bulk::lanes, 0, stream>>>(
        boxes, rank, frame.middle, span, epoch, stripes, static_cast<std::uint16_t *>(output));
    return static_cast<int>(cudaGetLastError());
}
#endif

// ivcore11 has no system-scope membar. Every published pair is its own
// completion word, including on the fully dense scatter and gather.
// Issue the whole local stripe first to amortize peer round trips.
template<bool Gather>
__global__ void exchange_panels(Mailboxes boxes, int rank, const std::uint16_t *src,
                                unsigned shard, unsigned epoch, unsigned stripes, std::uint16_t *out) {
    constexpr unsigned phase = Gather ? 1u : 0u;
    const int other = rank ^ static_cast<int>(blockIdx.x / stripes);
    const int first = static_cast<int>((blockIdx.x % stripes) * blockDim.x + threadIdx.x);
    const int step = static_cast<int>(stripes * blockDim.x);
    auto &local = boxes.buffer[rank][epoch & 1u].bulk;
    auto &peer = boxes.buffer[other][epoch & 1u].bulk;
    const auto *input = Gather ? src : src + other * shard;
    auto *dest = Gather ? out + other * shard : local.parts[other];
    const int pairs = static_cast<int>(shard / ix_bulk::elements);
    if (rank == other) {
        if constexpr (!Gather) {
            for (int i = first; i < pairs; i += step)
                prompt_pairs::unpack(dest, i, prompt_pairs::pack(input, i));
        }
        return;
    }
    auto *send = peer.words[phase][rank];
    auto *recv = local.words[phase][other];
    constexpr int burst = IX_PEER_PROMPT_BURST;
    for (int i = first; i < pairs; i += burst * step)
        prompt_pairs::push<burst>(send, input, pairs, i, step);
    for (int i = first; i < pairs; i += burst * step)
        prompt_pairs::pull<burst>(recv, dest, pairs, i, step);
}

int bulk_panels(Mailboxes boxes, int rank, cudaStream_t stream, const std::uint16_t *x,
                unsigned n, unsigned epoch, int variant, unsigned stripes, void *output) {
    const unsigned shard = n / ranks;
    auto &frame = boxes.buffer[rank][epoch & 1u].bulk;
    auto *y = static_cast<std::uint16_t *>(output);
    auto *own = y + rank * shard;
    exchange_panels<false><<<ranks * stripes, ix_bulk::lanes, 0, stream>>>(
        boxes, rank, x, shard, epoch, stripes, nullptr);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    std::uint64_t sizes[]{ranks, shard};
    std::int64_t strides[]{ix_bulk::pitch, 1};
    // No write to output occurs before all local input reads have finished.
    int rc = bulk_kernels[variant](stream, {frame.parts, sizes, strides}, {own, sizes + 1, strides + 1});
    if (rc) return rc;
    exchange_panels<true><<<ranks * stripes, ix_bulk::lanes, 0, stream>>>(
        boxes, rank, own, shard, epoch, stripes, y);
    return static_cast<int>(cudaGetLastError());
}
#endif

#ifdef IX_PEER_GROUPS
#include "ix_group_exchange.cuh"
#endif

void dispose(Group *g) {
    if (!g) return;
    int prev = -1;
    cudaGetDevice(&prev);
    // The caller has quiesced all streams. Preserve pre-existing peer links
    // (in particular those enabled by IXCCL itself).
    for (int i = 0; i < ranks; ++i) {
        if (cudaSetDevice(g->device[i]) != cudaSuccess) continue;
        for (int j = 0; j < ranks; ++j)
            if (g->enabled[i][j]) cudaDeviceDisablePeerAccess(g->device[j]);
        if (g->boxes.buffer[i]) cudaFree(g->boxes.buffer[i]);
    }
    if (prev >= 0) cudaSetDevice(prev);
    delete g;
}
} // namespace

extern "C" int ix_peer_create(const int *devices, void **group) {
    if (!devices || !group) return -1;
    *group = nullptr;
    int prev, n = 0;
    if (cudaGetDevice(&prev) != cudaSuccess || cudaGetDeviceCount(&n) != cudaSuccess) return -2;
    for (int i = 0; i < ranks; ++i) {
        if (devices[i] < 0 || devices[i] >= n) return -3;
        for (int j = 0; j < i; ++j) if (devices[i] == devices[j]) return -4;
    }
    auto *g = new (std::nothrow) Group{};
    if (!g) return -5;
    for (int i = 0; i < ranks; ++i) g->device[i] = devices[i];
    auto fail = [&](cudaError_t err) {
        dispose(g);
        cudaSetDevice(prev);
        cudaGetLastError();
        return static_cast<int>(err);
    };
    for (int i = 0; i < ranks; ++i) {
        auto err = cudaSetDevice(devices[i]);
        if (err != cudaSuccess) return fail(err);
        for (int j = 0; j < ranks; ++j) {
            if (i == j) continue;
            int supported = 0;
            err = cudaDeviceCanAccessPeer(&supported, devices[i], devices[j]);
            if (err != cudaSuccess || !supported)
                return fail(err == cudaSuccess ? cudaErrorInvalidDevice : err);
            err = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (err == cudaSuccess) g->enabled[i][j] = true;
            else if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else return fail(err);
        }
        void *p = nullptr;
        err = cudaMalloc(&p, 2 * sizeof(Stage));
        if (err != cudaSuccess) return fail(err);
        g->boxes.buffer[i] = static_cast<Stage *>(p);
        err = cudaMemset(p, 0, 2 * sizeof(Stage));
        if (err != cudaSuccess) return fail(err);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return fail(err);
    }
    if (cudaSetDevice(prev) != cudaSuccess) return fail(cudaErrorInvalidDevice);
    *group = g;
    return 0;
}

extern "C" void ix_peer_release(void *group) {
    dispose(static_cast<Group *>(group));
}

extern "C" int ix_peer_sum(void *group, int rank, void *stream, std::uint64_t count,
                           const void *src, void *dst, int variant, int stripes) {
    bool supported = count <= capacity;
#ifdef IX_PEER_GROUPS
    supported = supported || ix_groups::eligible(count);
#endif
#ifdef IX_PEER_BULK
    supported = supported || ix_bulk::eligible(count);
#endif
#ifdef IX_PEER_PROMPT_BURST
    supported = supported || prompt_pairs::eligible(count);
#endif
    if (!group || rank < 0 || rank >= ranks || !count || !supported || count % 8
        || !src || !dst || (reinterpret_cast<std::uintptr_t>(src) & 1)
        || variant < 0 || variant >= static_cast<int>(sizeof(kernels)/sizeof(kernels[0]))
        || (stripes != 1 && stripes != 2 && stripes != 4 && stripes != 8)) return -1;
    auto *g = static_cast<Group *>(group);
    auto &counter = g->state[rank].sequence;
    // Guard wraparound even if stripe counts change over the group lifetime.
    if (counter == ~0u) return -2;
    const unsigned int epoch = ++counter;
    auto s = static_cast<cudaStream_t>(stream);
    auto *x = static_cast<const std::uint16_t *>(src);
    auto *base = &g->boxes.buffer[rank][epoch & 1u].data[0][0];
#ifdef IX_PEER_GROUPS
    if (ix_groups::eligible(count))
        return group_panels(g->boxes, rank, s, x, static_cast<unsigned>(count), epoch, variant, stripes, dst);
#endif
#ifdef IX_PEER_BULK
#ifdef IX_PEER_BANDS
    if (ix_bulk::eligible(count) && count % (ix_bulk::width * IX_PEER_BANDS) == 0)
        return band_panels(g->boxes, rank, s, x, static_cast<unsigned>(count), epoch, variant, stripes, dst);
#endif
    if (ix_bulk::eligible(count))
        return bulk_panels(g->boxes, rank, s, x, static_cast<unsigned>(count), epoch, variant, stripes, dst);
#endif
    std::int64_t strides[]{capacity, 1}, flat[]{1};
#ifdef IX_PEER_PROMPT_BURST
    if (count > capacity) {
        const int shard = static_cast<int>(count / ranks);
        auto *y = static_cast<std::uint16_t *>(dst);
        auto *own = y + rank * shard;
        int rc = send_prompt<false>(g->boxes, rank, s, x, shard, epoch, stripes, nullptr);
        if (rc) return rc;
        std::uint64_t shape[]{ranks, count / ranks}, output[]{count / ranks};
#ifdef IX_PEER_PANEL256
        auto *panel = &g->boxes.buffer[rank][epoch & 1u].panels[0][0];
        std::int64_t pitch[]{panel_pitch, 1};
        rc = panel_kernels[variant](stream, {panel, shape, pitch}, {own, output, flat});
#else
        rc = kernels[variant](stream, {base, shape, strides}, {own, output, flat});
#endif
        if (rc) return rc;
        return send_prompt<true>(g->boxes, rank, s, own, shard, epoch, stripes, y);
    }
#endif
#if defined(IX_PEER_SCATTER)
    // A short final batch needs exactly rows * 256 values per destination.
    // Scatter completes all input reads before the output can alias it.
    // The existing column path for 16 rows and single-row path stay intact.
    if (count > 2048 && count < capacity && count % 2048 == 0) {
        const int chunk = static_cast<int>(count / ranks);
        auto *y = static_cast<std::uint16_t *>(dst);
        auto *local = y + rank * chunk;
        int rc = exchange<Phase::Scatter>(g->boxes, rank, s, x, chunk, epoch, stripes, nullptr);
        if (rc) return rc;
        std::uint64_t shape[]{ranks, count / ranks}, output[]{count / ranks};
        rc = kernels[variant](stream, {base, shape, strides}, {local, output, flat});
        if (rc) return rc;
        return exchange<Phase::Gather>(g->boxes, rank, s, local, chunk, epoch, stripes, y);
    }
#endif
#if defined(IX_PEER_COLUMNS)
    if (count == capacity) {
#if defined(IX_PEER_FULL_HEIGHT)
        int rc = full_transfer(g->boxes, rank, s, x, epoch, stripes);
        if (rc) return rc;
        std::uint64_t shape[]{ranks, count}, output[]{count};
        return kernels[variant](stream, {base, shape, strides}, {dst, output, flat});
#elif defined(IX_PEER_SCATTER)
        constexpr int chunk = capacity / ranks;
        auto *middle = g->boxes.buffer[rank][epoch & 1u].reduced;
#ifdef IX_PEER_PAIR_COLUMNS
        int rc = pair_transfer<Phase::Scatter>(g->boxes, rank, s, x, epoch, stripes, nullptr);
#else
        int rc = transport<Phase::Scatter>(g->boxes, rank, s, x, epoch, stripes, nullptr);
#endif
        if (rc) return rc;
        std::uint64_t shape[]{ranks, chunk}, output[]{chunk};
        rc = kernels[variant](stream, {base, shape, strides}, {middle, output, flat});
        if (rc) return rc;
#ifdef IX_PEER_PAIR_COLUMNS
        return pair_transfer<Phase::Gather>(g->boxes, rank, s, middle, epoch, stripes,
                                            static_cast<std::uint16_t *>(dst));
#else
        return transport<Phase::Gather>(g->boxes, rank, s, middle, epoch, stripes,
                                        static_cast<std::uint16_t *>(dst));
#endif
#else
        int rc = transport<Phase::Full>(g->boxes, rank, s, x, epoch, stripes, nullptr);
        if (rc) return rc;
        std::uint64_t shape[]{ranks, count}, output[]{count};
        return kernels[variant](stream, {base, shape, strides}, {dst, output, flat});
#endif
    }
#elif defined(IX_PEER_SCATTER)
    // The first publication completes before any write to the user's buffer,
    // so exact input/output aliasing remains safe on all ranks. Each rank
    // reduces 1/8 of the columns in exactly the same FP32 order as Full.
    if (count == capacity) {
        constexpr int chunk = capacity / ranks;
        auto *y = static_cast<std::uint16_t *>(dst);
        auto *local = y + rank * chunk;
        int rc = exchange<Phase::Scatter>(g->boxes, rank, s, x, chunk, epoch, stripes, nullptr);
        if (rc) return rc;
        std::uint64_t shape[]{ranks, chunk}, output[]{chunk};
        rc = kernels[variant](stream, {base, shape, strides}, {local, output, flat});
        if (rc) return rc;
        return exchange<Phase::Gather>(g->boxes, rank, s, local, chunk, epoch, stripes, y);
    }
#endif
#ifdef IX_PEER_PAIRS
    const int rc = count == 2048
#ifdef IX_PEER_ROW_THREADS
        ? send_row(g, rank, s, x, epoch, stripes)
#else
        ? pair_transfer<Phase::Full>(g->boxes, rank, s, x, epoch, stripes, nullptr)
#endif
        : exchange<Phase::Full>(g->boxes, rank, s, x, static_cast<int>(count), epoch, stripes, nullptr);
#else
    int rc = exchange<Phase::Full>(g->boxes, rank, s, x, static_cast<int>(count), epoch, stripes, nullptr);
#endif
    if (rc) return rc;
    std::uint64_t shape[]{ranks, count}, output[]{count};
    return kernels[variant](stream, {base, shape, strides}, {dst, output, flat});
}

#ifdef IX_PEER_OWNED_NORM
// A compact row shard always belongs to this TP rank for the entire
// stack. Only the normalized hidden state is replicated. No caller may
// inspect a full residual from a subset of the row-shard buffers.
extern "C" int ix_peer_owned_norm(void *group, int rank, void *stream, void *hidden, void *pair,
                                  const void *weight, float epsilon, int stripes, int packed) {
    if (!group || rank < 0 || rank >= ranks || !hidden || !pair || !weight ||
        hidden == pair || hidden == weight || pair == weight || !(epsilon > 0.f) ||
        (stripes != 1 && stripes != 2 && stripes != 4 && stripes != 8) ||
        (packed != 0 && packed != 1)) return -1;
    constexpr int shard = 2 * 2048;
    static_assert(capacity == ranks * shard && panel_pitch == capacity);
    auto *g = static_cast<Group *>(group);
    auto &counter = g->state[rank].sequence;
    if (counter == ~0u) return -2;
    const auto epoch = ++counter;
    auto s = static_cast<cudaStream_t>(stream);
    auto *y = static_cast<std::uint16_t *>(hidden);
    auto *local = y + rank * shard;
    // No rank writes its own normalized rows until it has posted every
    // partial and finished reading the old hidden state on this stream.
    int rc = packed ? send_prompt<false>(g->boxes, rank, s, y, shard, epoch, stripes, nullptr)
                    : exchange<Phase::Scatter>(g->boxes, rank, s, y, shard, epoch, stripes, nullptr);
    if (rc) return rc;
    auto *base = &g->boxes.buffer[rank][epoch & 1u].data[0][0];
    std::uint64_t shape[]{ranks, shard}, rows[]{2, 2048}, one[]{1};
    std::int64_t strides[]{capacity, 1}, flat[]{2048, 1};
    double eps = epsilon;
    rc = launch_ix5_ownednorm_2048_8(stream, {base, shape, strides}, {pair, rows, flat},
                                      {const_cast<void *>(weight), rows + 1, flat + 1},
                                      {&eps, one, flat + 1}, {local, rows, flat});
    if (rc) return rc;
    return packed ? send_prompt<true>(g->boxes, rank, s, local, shard, epoch, stripes, y)
                  : exchange<Phase::Gather>(g->boxes, rank, s, local, shard, epoch, stripes, y);
}
#endif

#ifdef IX_PEER_NORM
// A single 2048-element row already has all eight partials in this bank.
// Consume them before the next stream operation can reuse the same bank.
extern "C" int ix_peer_sum_norm(void *group, int rank, void *stream, void *row, void *residual,
                                const void *weight, float epsilon, int stripes) {
    if (!group || rank < 0 || rank >= ranks || !row || !residual || !weight ||
        row == residual || row == weight || residual == weight || !(epsilon > 0.f) ||
        (stripes != 1 && stripes != 2 && stripes != 4 && stripes != 8)) return -1;
    auto *g = static_cast<Group *>(group);
    auto &counter = g->state[rank].sequence;
    if (counter == ~0u) return -2;
    const auto epoch = ++counter;
    auto s = static_cast<cudaStream_t>(stream);
    const auto *x = static_cast<const std::uint16_t *>(row);
#ifdef IX_PEER_ROW_THREADS
    const int rc = send_row(g, rank, s, x, epoch, stripes);
#elif defined(IX_PEER_PAIRS)
    const int rc = pair_transfer<Phase::Full>(g->boxes, rank, s, x, epoch, stripes, nullptr);
#else
    const int rc = exchange<Phase::Full>(g->boxes, rank, s, x, 2048, epoch, stripes, nullptr);
#endif
    if (rc) return rc;
    auto *base = &g->boxes.buffer[rank][epoch & 1u].data[0][0];
    std::uint64_t shape[]{ranks, 2048}, one[]{1};
    std::int64_t strides[]{capacity, 1};
    double eps = epsilon;
    return launch_ix5_peernorm_2048_8(stream, {base, shape, strides}, {residual, shape + 1, strides + 1},
                                       {const_cast<void *>(weight), shape + 1, strides + 1},
                                       {&eps, one, strides + 1}, {row, shape + 1, strides + 1});
}
#endif

#ifdef IX_PEER_VOCAB
extern "C" int ix_peer_vocab(void *group, int rank, void *stream, std::uint64_t n,
                             const void *src, void *dst, int stripes) {
    if (!group || rank < 0 || rank >= ranks || (n != 1 && n != 16)
        || !src || !dst || src == dst) return -1;
    auto *g = static_cast<Group *>(group);
    auto &counter = g->state[rank].sequence;
    if (counter == ~0u) return -2;
    auto *x = static_cast<const std::uint16_t *>(src);
    auto *y = static_cast<std::uint16_t *>(dst);
    const auto epoch = ++counter;
    if (n == 1) return send_scores<1>(g->boxes, rank, static_cast<cudaStream_t>(stream), x, y, epoch, stripes);
    return send_scores<16>(g->boxes, rank, static_cast<cudaStream_t>(stream), x, y, epoch, stripes);
}
#endif
