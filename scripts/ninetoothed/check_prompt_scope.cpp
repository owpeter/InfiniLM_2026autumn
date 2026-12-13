// No provider or device is required for the per-forward policy.
#include "nt_ix_prompt_scope.hpp"
#include <cassert>
#include <thread>
#include <initializer_list>

using infinilm::engine::distributed::PromptCodecScope;

int main() {
    assert(!PromptCodecScope::candidate(512));
    for (auto n : {0, 1, 8, 15, 17}) {
        PromptCodecScope scope(n);
        assert(!PromptCodecScope::candidate(512));
    }
    {
        PromptCodecScope scope(16);
        assert(!PromptCodecScope::candidate(16) && !PromptCodecScope::candidate(496));
        assert(PromptCodecScope::candidate(512) && !PromptCodecScope::candidate(513));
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
