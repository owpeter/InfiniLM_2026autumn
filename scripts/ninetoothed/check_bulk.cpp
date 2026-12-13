// CPU layout check for the two disjoint, alternating TP8 panel exchanges.
#include "ix_bulk.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using namespace ix_bulk;
    static_assert(sizeof(Frame) == 2 * ranks * pitch * sizeof(std::uint16_t) + 128);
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
