#include "../../csrc/models/qwen3_next/nt_decode_workspace.hpp"
#include <cassert>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

namespace {
using Shape = std::vector<std::size_t>;
struct Runtime {
    int index;
    int calls = 0;
    int device() const { return index; }
};

struct Data {
    Shape dims;
    int kind, index;
    bool dense = true;
    const Shape &shape() const { return dims; }
    int dtype() const { return kind; }
    int device() const { return index; }
    bool is_contiguous() const { return dense; }
};

struct Tensor : std::shared_ptr<Data> {
    static Tensor empty(Runtime &r, const Shape &s, int kind) {
        ++r.calls;
        Tensor t;
        t.reset(new Data{s, kind, r.index});
        return t;
    }
};

using namespace infinilm::ix;
using Work = StepWorkspace<Tensor, Shape>;

void exercise(int rank) {
    Runtime r{rank}, other{rank};
    for (auto n : {1u, 16u}) {
        auto take = [&](Temporary slot) { return Work::get(r, n, slot, {n, 10}, 4); };
        assert(!Work::active(&r, n));
        std::weak_ptr<Data> previous;
        for (int forward = 0; forward < 12; ++forward) {
            assert(previous.expired());
            Work step(&r, n);
            assert(Work::active(&r, n));
            assert(!Work::active(&other, n));
            assert(!Work::active(&r, n + 1));
            assert(!Work::row_experts(&r, n));
            {
                assert(!Work::row_delta(&r, n));
                Work compact(&r, n, true, true);
                assert(Work::row_delta(&r, n) == (n == 1));
                assert(!Work::row_delta(&r, n + 1));
                assert(!Work::row_delta(&other, n));
                assert(Work::row_experts(&r, n) == (n == 1));
                assert(!Work::row_experts(&other, n));
                if (n == 1) {
                    using Row = infinilm::ix::RowExpertLayout<2402>;
                    static_assert(Row::bytes == 50600 && Row::scratch == 2560);
                    for (int j = 0; j < 48; ++j) {
                        auto a = Work::get(r, n, Temporary::RowExperts, {1, Row::bytes / 4}, 4);
                        assert(a);
                    }
                    assert(compact.hits() == 47);
                    using Delta = infinilm::ix::RowDeltaLayout;
                    static_assert(Delta::bytes == 4864 && Delta::scratch == 3840);
                    for (int j = 0; j < 36; ++j) {
                        auto a = Work::get(r, n, Temporary::RowDelta, {Delta::bytes / 2}, 2);
                        auto b = Work::get(r, n, Temporary::Gated, {1, 1, 512}, 2);
                        assert(a && b && a != b);
                    }
                    assert(compact.hits() == 117);
                }
            }
            assert(!Work::row_experts(&r, n));
            assert(!Work::row_delta(&r, n));
            {
                Work staged(&r, n, true, true, true);
                assert(Work::partials(&r) == (n == 1) && !Work::partials(&other));
                Tensor hidden;
                if (n == 1) {
                    for (int j = 0; j < 48; ++j) {
                        auto attention = take(Temporary::AttnPartial);
                        assert(attention && attention != hidden);
                        hidden = std::move(attention);
                        auto result = j == 47 ? Tensor::empty(r, {1, 10}, 4) : take(Temporary::ExpertPartial);
                        assert(result && result != hidden);
                        hidden = std::move(result);
                    }
                    assert(staged.hits() == 93 && hidden.use_count() == 1);
                }
            }
            assert(!Work::partials(&r));
            const int begin = r.calls;
            for (int layer = 0; layer < 48; ++layer) {
                auto ids = take(Temporary::Ids);
                auto scores = take(Temporary::Scores);
                assert(ids != scores);
                if (layer) assert(previous.lock() == ids);
                previous = ids;
                if (!layer) {
                    assert(take(Temporary::Ids) != ids); // live owner
                    assert(Work::get(other, n, Temporary::Scores, {n, 10}, 4) != scores);
                }
            }
            assert(r.calls - begin == 3 && step.hits() == 94);
            const auto *original = previous.lock().get();
            assert(Work::get(r, n, Temporary::Ids, {n, 11}, 4).get() != original);
            assert(Work::get(r, n, Temporary::Ids, {n, 10}, 7).get() != original);
            previous.lock()->dense = false;
            assert(take(Temporary::Ids).get() != original);
            previous.lock()->dense = true;
            ++r.index;
            assert(take(Temporary::Ids).get() != original);
            --r.index;
            assert(step.hits() == 94);
            try {
                Work nested(nullptr, n);
                assert(!Work::active(&r, n));
                auto fresh = take(Temporary::Ids);
                assert(previous.lock() != fresh);
                Work enabled(&other, n);
                assert(!Work::active(&r, n) && Work::active(&other, n));
                throw 1;
            } catch (int) {}
            assert(Work::active(&r, n));
            auto recovered = take(Temporary::Ids);
            assert(previous.lock() == recovered && step.hits() == 95);
        }
        assert(previous.expired());
    }
}
} // namespace

int main() {
    for (unsigned n = 0; n < 256; ++n) {
        using infinilm::ix::use_workspace;
        assert(!use_workspace(n, nullptr) && !use_workspace(n, "off"));
        assert(use_workspace(n, "single") == (n == 1));
        assert(use_workspace(n, "row") == (n == 1));
        assert(use_workspace(n, "delta") == (n == 1));
        assert(use_workspace(n, "tight") == (n == 1));
        for (auto *v : {"out-single", "out-row", "out-delta", "out-tight"}) {
            assert(infinilm::ix::reuse_partials(v));
            assert(use_workspace(n, v) == (n == 1));
        }
        assert(use_workspace(n, "batch") == (n == 16));
        assert(use_workspace(n, "both") == (n == 1 || n == 16));
    }
    bool rejected = false;
    try { (void)infinilm::ix::use_workspace(1, "all"); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
    for (auto *v : {"out-both", "out-batch", "out-off", "out-out-row"}) {
        try { (void)infinilm::ix::use_workspace(1, v); assert(false); }
        catch (const std::invalid_argument &) {}
    }
    std::array<std::thread, 8> workers;
    for (int i = 0; i < 8; ++i) workers[i] = std::thread(exercise, i);
    for (auto &w : workers) w.join();
    std::puts("step workspace: 8 workers x 2 sizes x 12 forwards x 48 layers");
}
