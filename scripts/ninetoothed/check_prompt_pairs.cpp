// CPU check of the exact lane mapping used by prompt_transfer.
#include "ix_prompt_pairs.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

template<int Burst>
void check() {
    using namespace prompt_pairs;
    constexpr unsigned guard = 0xbadcafeu;
    std::vector<unsigned> slots(2 * maximum + 2);
    std::vector<unsigned short> input(maximum), output(maximum + 2);
    slots.front() = slots.back() = guard;
    std::uint32_t seed = 307;
    unsigned cases = 0;
    for (int rows = 17; rows <= max_rows; ++rows) {
        const int shard = rows * width;
        const int pairs = shard / 2;
        assert(eligible(rows * features));
        for (int i = 0; i < pairs; ++i) {
            seed = seed * 1664525u + 1013904223u;
            unsigned value = seed;
            if (i % 17 < 2) value = pair_bits::mask ^ (i % 17);
            if (i % 17 == 2) value = 0x80000000u;
            if (i % 17 == 3) value = 0xff807fc7u;
            unpack(input.data(), i, value);
            assert(pack(input.data(), i) == value);
        }
        for (int stripes : {1, 2, 4, 8}) {
            const int step = stripes * threads;
            for (int phase = 0; phase < 2; ++phase) {
                auto *mail = slots.data() + 1 + phase * maximum;
                std::fill(output.begin(), output.end(), 0x5511u);
                for (int first = 0; first < step; ++first) {
                    for (int i = first; i < pairs; i += Burst * step) {
                        for (int j = i; j < std::min(pairs, i + Burst * step); j += step)
                            assert(!mail[j] && !mail[j + pairs]);
                        push<Burst>(mail, input.data(), pairs, i, step);
                    }
                }
                assert(std::none_of(mail, mail + pairs, [](unsigned v) { return v == 0; }));
                for (int first = step - 1; first >= 0; --first)
                    for (int i = first; i < pairs; i += Burst * step)
                        pull<Burst>(mail, output.data() + 1, pairs, i, step);
                assert(std::equal(input.begin(), input.begin() + shard, output.begin() + 1));
                assert(output[0] == 0x5511u && output[shard + 1] == 0x5511u);
                assert(slots.front() == guard && slots.back() == guard);
                assert(std::all_of(slots.begin() + 1, slots.end() - 1, [](unsigned v) { return !v; }));
                ++cases;
            }
        }
    }
    std::printf("burst %d, %u panel checks passed\n", Burst, cases);
}

int main() {
    using namespace prompt_pairs;
    static_assert(!eligible(0) && !eligible(16 * features) && eligible(17 * features));
    static_assert(!eligible(17 * features + 1) && !eligible((max_rows + 1) * features) && eligible(max_rows * features));
    check<1>();
    check<4>();
    check<8>();
    check<16>();
}
