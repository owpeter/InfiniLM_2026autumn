// Host side of the optional NineToothed packed input expansion.
// Each region starts at a 128-byte boundary. Compact only the three int64
// vectors and retain a lossless fallback for values outside signed int32.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace infinilm::ix_input {
struct Column {
    const void *data;
    std::size_t count;
};

using Fields = std::array<Column, 10>;
constexpr std::size_t prefix = 3;
constexpr std::size_t max_tokens = 16384;
constexpr std::size_t max_requests = 32;
constexpr std::size_t max_blocks = 128;
constexpr std::size_t aligned(std::size_t n) {
    return (n + 31u) & ~std::size_t(31u);
}

struct Packet {
    std::array<std::size_t, 10> offset{};
    std::vector<std::int32_t> data;

    // Tokens, positions, KV slots, past lengths, total lengths, prompt offsets,
    // cumulative KV lengths, block table, initial and final recurrent slots.
    bool build(const Fields &src) {
        const auto tokens = src[0].count, n = src[3].count;
        if (!n || n > max_requests || tokens < n || tokens > max_tokens
            || src[1].count != tokens || src[2].count != tokens || src[4].count != n
            || src[5].count != n + 1 || src[6].count != n + 1
            || !src[7].count || src[7].count > n * max_blocks || src[7].count % n
            || src[8].count != n || src[9].count != n) return false;
        std::size_t count = 0;
        for (std::size_t i = 0; i < src.size(); ++i) {
            if (!src[i].data) return false;
            offset[i] = count;
            count += aligned(src[i].count);
        }
        data.assign(count, 0);
        for (std::size_t i = 0; i < prefix; ++i) {
            auto *dest = data.data() + offset[i];
            auto *raw = static_cast<const std::byte *>(src[i].data);
            for (std::size_t j = 0; j < tokens; ++j) {
                std::int64_t value;
                std::memcpy(&value, raw + j * sizeof(value), sizeof(value));
                if (value < std::numeric_limits<std::int32_t>::min()
                    || value > std::numeric_limits<std::int32_t>::max()) return false;
                dest[j] = static_cast<std::int32_t>(value);
            }
        }
        for (std::size_t i = prefix; i < src.size(); ++i)
            std::memcpy(data.data() + offset[i], src[i].data, src[i].count * sizeof(std::int32_t));
        return true;
    }
};
} // namespace infinilm::ix_input
