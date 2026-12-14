#include "ix_row_epoch.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>

int main() {
    static_assert(sizeof(unsigned) == 4);
    using namespace row_epoch;
    constexpr unsigned guard = 0xdeadbeef;
    std::array<std::array<unsigned, words + 2>, 2> storage{};
    for (auto &bank : storage) bank.front() = bank.back() = guard;
    std::array<unsigned, pitch> data{};
    unsigned row = 0, transfers = 0;
    auto exchange = [&](unsigned stripes, unsigned threads) {
        auto &bank = storage[row & 1u];
        auto *base = bank.data() + 1;
        const auto expected = phase(row);
        ++row;
        const auto step = stripes * threads;
        for (unsigned first = 0; first < step; ++first) {
            for (unsigned i = first; i < pitch; i += step) {
                assert(marker(base[i]) != expected);
                post(base + i, expected, data[i]);
            }
            for (unsigned i = first; i < pitch; i += step) {
                assert(marker(base[i]) == expected);
                assert(poll(base + i, expected) == data[i]);
                assert(marker(base[i]) == expected);
                assert(base[i + pitch] == 0 && base[i + 2 * pitch] == 0);
                ++transfers;
            }
        }
        assert(bank.front() == guard && bank.back() == guard);
    };
    // Exercise every bit pattern in each half, including all NaN payloads,
    // ordinary and nested escape sentinels and their immediate neighbors.
    constexpr unsigned partners[]{0, 1, 0x3f80, 0x4000, 0x42f6, 0x7f80, 0x8000, 0xfffe, 0xffff};
    for (unsigned high : {0u, 16u}) {
        for (auto other : partners) {
            for (unsigned start = 0; start < 65536; start += pitch) {
                for (unsigned i = 0; i < pitch; ++i)
                    data[i] = ((start + i) << high) | (other << (16 - high));
                exchange(1u << (row % 4), (row & 4u) ? 128 : 64);
            }
        }
    }
    std::mt19937 rng(176);
    constexpr unsigned special[]{flag, flag - 1, flag + 1, pair_bits::mask, pair_bits::mask ^ 1u,
                                 0, 0x80000000u, 0xffc17fffu, ~0u};
    for (unsigned i = 0; i < 4096; ++i) {
        for (auto &word : data) word = rng() % 3 ? rng() : special[rng() % 9];
        exchange(1u << (rng() % 4), (rng() & 1u) ? 128 : 64);
    }
    assert(transfers == row * pitch);
    std::printf("row_epoch %u rounds %u exact pairs\n", row, transfers);
}
