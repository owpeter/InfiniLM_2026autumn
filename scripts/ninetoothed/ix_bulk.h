#pragma once

#include <cstdint>

// Flat TP8 slices are contiguous even for an odd number of rows.
// Keep the collective layout independent of token lengths and routing.
namespace ix_bulk {
constexpr unsigned ranks = 8;
constexpr unsigned width = 2048;
constexpr unsigned limit = 4096;
constexpr unsigned pitch = width / ranks * limit;
constexpr unsigned lanes = 256;
constexpr unsigned elements = 8; // one 128-bit transaction
static_assert((width / ranks) % elements == 0);

constexpr bool eligible(std::uint64_t count) {
    return count > 128 * width && count <= limit * width && count % width == 0;
}

struct alignas(128) Frame {
    std::uint16_t parts[ranks][pitch];
    std::uint16_t result[ranks * pitch];
    // A rank has exactly one writer per phase and slot. Zero is never sent.
    alignas(128) volatile std::uint32_t ready[2][ranks];
};
} // namespace ix_bulk
