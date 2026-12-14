// CPU packet test. Use the same code as the device sender and receiver,
// including all escape slots, and interleave different heights and modes.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include "ix_vertical.h"
#include "ix_column_tiles.h"

using namespace vertical;
struct Vote {
    int mode;
    bool operator()(bool same) const { return mode == 0 ? same : mode == 1; }
};

constexpr int guards = 32;
constexpr Word canary = 0xf5a5dead;
using Bank = std::array<Word, region * 2 + 2 * guards>;
static Bank banks[2];
static std::mt19937 rnd(180);
static unsigned samples = 0;

template<int Height, bool First>
void check(Bank &bank, int epoch) {
    using Pack = Packet<Height, First>;
    static_assert(Pack::pitch == ColumnTile<16 / Height * 2, 128, false>::pitch);
    Half values[2][Pack::pitch][Height];
    const int mode = (epoch / 12) % 3;
    const int kind = (epoch / 36) % 8;
    for (int part = 0; part < 2; ++part) {
        for (int i = 0; i < Pack::pitch; ++i) {
            auto &v = values[part][i];
            for (int j = 0; j < Height; ++j) {
                const Half v0 = static_cast<Half>(i + 73 * epoch + 4096 * part);
                v[j] = static_cast<Half>(rnd());
                if (kind == 1) v[j] = v0;
                if (kind == 2) v[j] = v0 ^ (j & 1 ? 0x8000 : 0);
                if (kind == 3 && j != (i % Height)) v[j] = v0;
                if (kind == 4) v[j] = (j & 1) ? 0x42f6 : (0x42f6u ^ ((j + i) / 2 % 2));
                if (kind == 5) v[j] = (j & 1) ? (i & 1 ? 0x7fc1u : 0xff80u) : (i & 2 ? 0x8000u : 0u);
                if (kind == 6 && (j == 0 || ((i >> (j / 2)) & 1))) v[j] = 0;
                if (kind == 7) v[j] = (j & 1) ? 0x4000u : v0;
            }
            Pack tx;
            tx.pack(v);
            auto *dst = bank.data() + guards + part * region + i;
            tx.send(dst, Vote{mode});
            assert(dst[0]);
            for (int j = 1; j < region / Pack::pitch; ++j) {
                if (!First && kind == 1 && mode != 2) assert(!dst[j * Pack::pitch]);
                if (First && kind == 7 && mode != 2) assert(!dst[j * Pack::pitch]);
            }
        }
    }
    for (int part = 1; part >= 0; --part) {
        for (int k = 0; k < Pack::pitch; ++k) {
            int i = k * 477 % Pack::pitch;
            Pack rx;
            rx.recv(bank.data() + guards + part * region + i);
            Half got[Height];
            rx.unpack(got);
            for (int j = 0; j < Height; ++j) {
                assert(got[j] == values[part][i][j]);
                ++samples;
            }
        }
    }
    for (int j = 0; j < static_cast<int>(bank.size()); ++j)
        assert(bank[j] == (j < guards || j >= guards + 2 * region ? canary : 0));
}

int main() {
    for (auto &b : banks) {
        for (int i = 0; i < guards; ++i) b[i] = b[b.size() - 1 - i] = canary;
    }
    for (int epoch = 0; epoch < 12 * 3 * 8 * 4; ++epoch) {
        auto &b = banks[epoch % 2];
        switch ((epoch / 2 + epoch % 2) % 6) {
            case 0: check<4, false>(b, epoch); break;
            case 1: check<8, false>(b, epoch); break;
            case 2: check<16, false>(b, epoch); break;
            case 3: check<4, true>(b, epoch); break;
            case 4: check<8, true>(b, epoch); break;
            case 5: check<16, true>(b, epoch); break;
        }
    }
    assert(samples == 9437184u);
    std::printf("verified %u reconstructed BF16 values and cleared mailboxes\n", samples);
}
