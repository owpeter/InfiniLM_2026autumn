#pragma once
#include <array>
#include <atomic>
#include <cstdint>

namespace infinilm::ix_input {
// Test-only switch. The controller changes the arm only between complete,
// synchronous generate calls. Workers record actual decisions by device.
class PacketTrial {
    struct alignas(64) Slot {
        std::atomic<std::uint64_t> calls{0}, used{0};
    };
    std::array<Slot, 8> slots;
    std::atomic<int> arm{-1};

public:
    int current() const { return arm.load(std::memory_order_acquire); }
    int select(int next, std::uint64_t* out) {
        if (!out || next < -1 || next > 1) return -2;
        for (unsigned i = 0; i < slots.size(); ++i) {
            out[2*i] = slots[i].calls.exchange(0);
            out[2*i+1] = slots[i].used.exchange(0);
        }
        return arm.exchange(next);
    }
    void count(unsigned device, bool applied) {
        auto& s = slots.at(device);
        (applied ? s.used : s.calls).fetch_add(1, std::memory_order_relaxed);
    }
};
inline PacketTrial packet_trial;
}  // namespace infinilm::ix_input
