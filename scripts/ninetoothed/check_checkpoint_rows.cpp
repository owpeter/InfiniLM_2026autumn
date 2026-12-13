// CPU-only reference and guard checks for strided TP8 checkpoint views.
#include "runtime/tensor/ix_checkpoint.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using infinilm::runtime::ix_checkpoint::pack_rows;
using Shape = std::vector<std::size_t>;
using Strides = std::vector<std::ptrdiff_t>;

int main() {
    std::mt19937 gen(89713);
    std::size_t cases = 0;
    for (std::size_t elem : {1, 2, 4, 8}) {
        for (auto shape : {Shape{1, 1}, Shape{7, 19}, Shape{63, 127}, Shape{2048, 64}, Shape{128, 256}}) {
            const auto rows = shape[0], width = shape[1];
            for (std::size_t pad : {0, 3}) {
                const auto pitch = width * 8 + pad;
                const auto size = rows * width * elem;
                std::vector<std::byte> src(19 + rows * pitch * elem);
                for (auto &v : src) v = std::byte(gen() & 255u);
                const auto saved = src;
                for (std::size_t rank = 0; rank < 8; ++rank) {
                    std::vector<std::byte> out(23 + size, std::byte{0xce});
                    const auto offset = 19 + rank * width * elem;
                    const auto span = ((rows - 1) * pitch + width) * elem;
                    const Strides steps{static_cast<std::ptrdiff_t>(pitch), 1};
                    const auto attempt = [&](std::size_t capacity, std::size_t available) {
                        return pack_rows(out.data() + 11, capacity, src.data() + offset, available, shape, steps, elem);
                    };
                    assert(attempt(size, span));
                    for (std::size_t j = 0; j < out.size(); ++j) {
                        if (j < 11 || j >= size + 11) assert(out[j] == std::byte{0xce});
                        else {
                            const auto r = (j - 11) / (width * elem);
                            const auto c = (j - 11) % (width * elem);
                            assert(out[j] == src[offset + r * pitch * elem + c]);
                        }
                    }
                    for (int i = 0; i < 2; ++i) {
                        bool stopped = false;
                        try { attempt(size - i, span - (1 - i)); }
                        catch (const std::out_of_range &) { stopped = true; }
                        assert(stopped);
                    }
                    ++cases;
                }
                assert(saved == src);
            }
        }
    }
    std::byte x[16] = {}, y[16] = {};
    for (auto strides : {Strides{}, Strides{3, 0}, Strides{3, 2}, Strides{-1, 1}, Strides{1, 1}})
        assert(!pack_rows(x, 16, y, 16, Shape{2, 2}, strides, 2));
    for (auto shape : {Shape{}, Shape{3}, Shape{1, 2, 3}, Shape{0, 1}, Shape{3, 0}})
        assert(!pack_rows(x, 16, y, 16, shape, Strides{4, 1}, 1));
    bool overflow = false;
    try {
        pack_rows(x, 16, y, 16, Shape{2, 1}, Strides{std::numeric_limits<std::ptrdiff_t>::max(), 1}, 4);
    } catch (const std::overflow_error &) { overflow = true; }
    assert(overflow);
    std::printf("PASS %zu row gathers, %zu guard rejections and 11 fallback/overflow tests\n", cases, cases * 2);
}
