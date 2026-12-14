// No provider or device is required for the per-forward policy.
#include "nt_ix_prompt_scope.hpp"
#include <cassert>
#include <thread>
#include <initializer_list>

using infinilm::engine::distributed::PromptCodecScope;

static void checkBands() {
    assert(!PromptCodecScope::probeBands(512));
    for (auto requests : {0, 1, 15, 16, 17, 64}) {
        PromptCodecScope scope(requests);
        for (std::size_t rows = 0; rows <= 16384; ++rows) {
            bool eligible = requests == 16 && rows >= 512 && rows < 4096 && rows % 16 == 0;
            assert(PromptCodecScope::probeBands(rows) == eligible);
            assert(!PromptCodecScope::candidate(rows) && !PromptCodecScope::useBands(rows));
        }
    }
    for (std::size_t n = 512; n < 4096; n += 16) {
        auto total = 2048 * n;
        for (auto sent : {total, total / 4, total / 16 + 1, total / 16 - 1, total / 16}) {
            PromptCodecScope scope(16);
            PromptCodecScope::observeBands(n, sent, total);
            bool active = sent == total / 16;
            assert(!PromptCodecScope::probeBands(n) && PromptCodecScope::useBands(n) == active);
            assert(!PromptCodecScope::useBands(n + 16));
            PromptCodecScope::observeBands(n, total / 16, total);
            {
                PromptCodecScope other(1);
                assert(!PromptCodecScope::probeBands(n) && !PromptCodecScope::useBands(n));
            }
            assert(PromptCodecScope::useBands(n) == active);
        }
    }
    PromptCodecScope parent(16);
    PromptCodecScope::observeBands(512, 65536, 1048576);
    std::thread worker([] {
        assert(!PromptCodecScope::useBands(512));
        PromptCodecScope local(16);
        assert(PromptCodecScope::probeBands(512));
        PromptCodecScope::observeBands(512, 0, 0);
        assert(!PromptCodecScope::useBands(512));
    });
    worker.join();
    assert(PromptCodecScope::useBands(512));
}

int main() {
    const auto *configured = std::getenv("INFINILM_IX_MEDIUM_CODEC");
    if (!configured || std::strcmp(configured, "1")) {
        checkBands();
        return 0;
    }
    assert(!PromptCodecScope::candidate(512));
    for (auto n : {0, 1, 8, 15, 17}) {
        PromptCodecScope scope(n);
        assert(!PromptCodecScope::candidate(512));
    }
    {
        PromptCodecScope scope(16);
        assert(!PromptCodecScope::candidate(16) && !PromptCodecScope::candidate(496));
        assert(PromptCodecScope::candidate(512) && !PromptCodecScope::candidate(513));
        assert(!PromptCodecScope::probeBands(512));
        assert(PromptCodecScope::candidate(4080) && !PromptCodecScope::candidate(4096));
        std::thread worker([] {
            assert(!PromptCodecScope::candidate(512));
            PromptCodecScope other(16);
            PromptCodecScope::observe(512, 1024, 1024);
            assert(!PromptCodecScope::candidate(512));
        });
        worker.join();
        assert(PromptCodecScope::candidate(512));
        PromptCodecScope::observe(512, 256, 1024);
        assert(PromptCodecScope::candidate(512));
        {
            PromptCodecScope inner(1);
            assert(!PromptCodecScope::candidate(512));
        }
        assert(PromptCodecScope::candidate(512));
        PromptCodecScope::observe(512, 257, 1024);
        assert(!PromptCodecScope::candidate(512));
    }
    assert(!PromptCodecScope::candidate(512));
    PromptCodecScope reset(16);
    assert(PromptCodecScope::candidate(512));
}
