// CPU layout check for the two disjoint, alternating TP8 panel exchanges.
#include "ix_bulk.h"
#include "ix_prompt_pairs.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

template<int Burst>
void exercise(unsigned rows, unsigned stripes) {
    using namespace ix_bulk;
    const int n = static_cast<int>(rows * (width / ranks));
    const int pairs = n / elements;
    const int step = static_cast<int>(stripes * lanes);
    std::vector<unsigned> mail(n + 2);
    std::vector<unsigned short> data(n), destination(n, 13);
    for (int p = 0; p < pairs; ++p) {
        unsigned value = p % 9 < 2 ? pair_bits::mask ^ (p % 9) : (0x9e3779b9u * p) ^ rows;
        prompt_pairs::unpack(data.data(), p, value);
    }
    for (int i = 0; i < pairs; ++i)
        if (i % (step * Burst) < step)
            prompt_pairs::push<Burst>(mail.data() + 1, data.data(), pairs, i, step);
    assert(!mail[0] && !mail[n + 1]);
    for (int i = pairs - 1; i >= 0; --i)
        if (i % (step * Burst) < step)
            prompt_pairs::pull<Burst>(mail.data() + 1, destination.data(), pairs, i, step);
    assert(data == destination);
    assert(std::all_of(mail.begin(), mail.end(), [](auto x) { return x == 0; }));
}

int main() {
    using namespace ix_bulk;
    static_assert(sizeof(Frame) == ranks * pitch * (sizeof(std::uint16_t) + 2 * sizeof(std::uint32_t)));
    static_assert(!eligible(128 * width) && !eligible(limit * width + 1));
    static_assert(eligible(129 * width) && eligible(4096 * width));
    unsigned cases = 0;
    for (unsigned rows = 1; rows <= limit + 1; ++rows) {
        assert(eligible(rows * width) == (rows > 128 && rows <= limit));
        assert(!eligible(rows * width + 1));
        if (!eligible(rows * width)) continue;
        const auto shard = rows * (width / ranks);
        assert(shard <= pitch && shard % elements == 0);
        assert((ranks - 1) * shard + shard == rows * width);
        if (rows >= 133 && rows < limit - 2 && rows % 256 && rows % 256 != 255) continue;
        for (unsigned stripes : {1u, 2u, 4u, 8u}) {
            if (rows == 129 || rows == 4095 || rows == 4096 || rows == 2047) {
                exercise<4>(rows, stripes);
                exercise<8>(rows, stripes);
            }
            for (unsigned step : {1u, elements}) {
                const unsigned count = shard / step;
                std::vector<unsigned char> coverage(count);
                for (unsigned stripe = 0; stripe < stripes; ++stripe)
                    for (unsigned lane = 0; lane < lanes; ++lane)
                        for (unsigned k = stripe * lanes + lane; k < count; k += lanes * stripes)
                            ++coverage[k];
                assert(std::all_of(coverage.begin(), coverage.end(), [](auto v) { return v == 1; }));
                ++cases;
            }
            for (unsigned rank = 0; rank < ranks; ++rank) {
                unsigned writes[ranks]{};
                for (unsigned b = 0; b < ranks * stripes; ++b) ++writes[rank ^ (b / stripes)];
                for (auto value : writes) assert(value == stripes);
            }
        }
    }
    std::printf("checked %u bulk stripe layouts\n", cases);
}
