#include "../../csrc/engine/nt_ix_input_packet.hpp"

#include "../../csrc/engine/nt_ix_packet_trial.hpp"
#include <thread>
#include <cassert>
#include <iostream>
#include <random>

using namespace infinilm::ix_input;

int main() {
    std::uint64_t log[16]{};
    assert(packet_trial.current() == -1);
    assert(packet_trial.select(-2, log) == -2 && packet_trial.select(0, nullptr) == -2);
    assert(packet_trial.select(0, log) == -1);
    for (int next : {1, 1, 0, -1}) {
        const int old = packet_trial.current();
        std::array<std::thread, 8> workers;
        for (unsigned i = 0; i < workers.size(); ++i) workers[i] = std::thread([i] {
            for (int step = 0; step < 4096; ++step) {
                packet_trial.count(i, false);
                if (packet_trial.current() == 1) packet_trial.count(i, true);
            }
        });
        for (auto &worker : workers) worker.join();
        assert(packet_trial.select(next, log) == old);
        for (int i = 0; i < 16; i += 2) {
            assert(log[i] == 4096 && log[i+1] == (old ? 4096U : 0U));
        }
    }
    assert(packet_trial.select(-1, log) == -1);
    for (auto value : log) assert(!value);
    std::mt19937 rng(115);
    int checks = 0;
    for (std::size_t n = 1; n <= max_requests; ++n) {
        for (std::size_t t : {n, n + 1, n * 32, n * 255, n * 256 + 1, max_tokens}) {
            std::array<std::vector<std::int64_t>, prefix> values;
            std::array<std::vector<std::int32_t>, 7> meta;
            Fields src{};
            for (std::size_t i = 0; i < prefix; ++i) {
                auto &v = values[i];
                v.resize(t);
                for (auto &x : v) x = static_cast<std::int32_t>(rng());
                v[0] = i == 0 ? std::numeric_limits<std::int32_t>::min()
                              : i == 1 ? std::numeric_limits<std::int32_t>::max() : -1;
                src[i] = {v.data(), t};
            }
            for (std::size_t i = 0; i < meta.size(); ++i) {
                auto &v = meta[i];
                v.resize(i == 4 ? n * max_blocks : n + (i == 2 || i == 3));
                for (auto &x : v) x = static_cast<std::int32_t>(rng());
                src[prefix + i] = {v.data(), v.size()};
            }
            Packet packet;
            assert(packet.build(src));
            assert(packet.offset[prefix] == 3 * aligned(t));
            for (std::size_t i = 0; i < src.size(); ++i) {
                assert(packet.offset[i] % 32 == 0);
                for (std::size_t j = 0; j < aligned(src[i].count); ++j) {
                    auto y = packet.data.at(packet.offset[i] + j);
                    if (j >= src[i].count) assert(y == 0);
                    else if (i < prefix) assert(y == values[i][j]);
                    else assert(y == meta[i - prefix][j]);
                }
            }
            auto invalid = [&](std::size_t slot, Column field) {
                auto broken = src;
                broken[slot] = field;
                assert(!packet.build(broken));
            };
            for (std::size_t i = 0; i < src.size(); ++i) {
                invalid(i, {nullptr, src[i].count});
                invalid(i, {src[i].data, 0});
                invalid(i, {src[i].data, std::numeric_limits<std::size_t>::max()});
            }
            for (auto &v : values) {
                auto saved = v.back();
                v.back() = std::int64_t{1} << 31;
                assert(!packet.build(src));
                v.back() = -(std::int64_t{1} << 31) - 1;
                assert(!packet.build(src));
                v.back() = saved;
            }
            assert(packet.build(src));
            ++checks;
        }
    }
    std::cout << checks << " signed packed input layouts passed\n";
}
