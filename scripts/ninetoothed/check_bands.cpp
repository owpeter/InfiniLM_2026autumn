// Check lossless scatter and inverse gather for every rank and both
// mailbox banks. Reduction is deliberately the identity in this CPU test.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "ix_bands.h"

using namespace ix_bands;
static std::mt19937 rng(182);
struct Vote {
    int kind;
    bool operator()(bool same) const { return kind == 0 ? same : kind == 1; }
};

template<int H>
std::size_t check() {
    constexpr int limit = 4096 * 2048;
    constexpr int max_span = limit / (2 * H * peers);
    constexpr int slots = max_span * (2 * H + 1);
    constexpr Word marker = 0x12345678u;
    std::vector<Word> mailbox[2];
    for (auto &m : mailbox) {
        m.resize(slots + 2);
        m.front() = m.back() = marker;
    }
    std::size_t count = 0;
    std::vector<Half> x(limit), y(limit), parts(limit / peers);
    int epoch = 0;
    for (int rows : {144, 256, 512, 528, 1024, 1536, 2048, 4080, 4096}) {
        const int n = rows * 2048;
        const int span = n / (2 * H * peers);
        assert(span % 128 == 0);
        for (int trial = 0; trial < 6; ++trial, ++epoch) {
            for (int i = 0; i < n; ++i) {
                const int stripe = i / (n / H);
                const int offset = i % (n / H);
                Half val = static_cast<Half>(rng());
                if (trial == 1 || (trial == 2 && offset % 113)) val = static_cast<Half>(offset + epoch);
                if (trial == 3) val = 0x42f6 ^ ((i % 2 == 0) && ((stripe ^ (i / 2)) & 1));
                if (trial == 4) val = (i & 1) ? 0xfff1 : 0x8000;
                if (trial == 5 && stripe && offset % 103) val = x[offset];
                x[i] = val;
            }
            std::fill_n(y.data(), n, Half{0x5a5a});
            for (int rank = 0; rank < peers; ++rank) {
                auto &buf = mailbox[epoch & 1];
                auto *mail = buf.data() + 1;
                for (int gather = 0; gather < 2; ++gather) {
                    const auto *input = gather ? parts.data() : x.data() + rank * 2 * span;
                    auto *output = gather ? y.data() + rank * 2 * span : parts.data();
                    for (int i = 0; i < span; ++i) {
                        Stripe<H> tx;
                        tx.load(input, i, gather ? span : peers * span);
                        tx.push(mail + i, span, Vote{(rank + epoch + gather) % 3});
                    }
                    for (int i = span - 1; i >= 0; --i) {
                        assert(mail[i]);
                        Stripe<H> rx;
                        rx.pull(mail + i, span);
                        rx.store(output, i, gather ? peers * span : span);
                    }
                    assert(buf.front() == marker && buf.back() == marker);
                    assert(std::all_of(mail, mail + slots, [](Word w) { return w == 0; }));
                    if (!gather) {
                        for (int h = 0; h < H; ++h) {
                            const auto *src = input + h * 2 * peers * span;
                            assert(std::equal(src, src + 2 * span, output + h * 2 * span));
                        }
                    }
                }
            }
            assert(std::equal(x.data(), x.data() + n, y.data()));
            count += n;
        }
    }
    return count;
}

int main() {
    auto n = check<4>() + check<8>() + check<16>();
    std::printf("verified %zu BF16 values for band scatter and gather\n", n);
}
