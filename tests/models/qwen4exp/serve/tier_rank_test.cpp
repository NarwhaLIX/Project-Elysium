#include "basalt/core/rls_cache_policy.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"
#include "basalt/models/qwen4exp/decode/phase_sampler.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>

namespace {
using basalt::models::qwen4exp::serve::Swap;
using basalt::models::qwen4exp::serve::SwapRankInput;
using basalt::models::qwen4exp::serve::SwapRanker;
using basalt::models::qwen4exp::serve::SwapRankSnapshot;

constexpr int kLayers = 40, kExperts = 256;   // Qwen4-35B-A3B

struct Fixture {
    int layers, experts;
    std::vector<float> usage;
    std::vector<int32_t> res, profile, peer;
    std::vector<uint8_t> protected_experts;

    Fixture(int l, int e)
        : layers(l), experts(e), usage((size_t) l * e), res(usage.size(), -1), profile(usage.size()) {}

    SwapRankInput input() const { return {layers, experts, usage, res, profile, peer, protected_experts}; }
};

struct LegacyEntry { float usage; int32_t rank, layer, expert; };

// The original across and once passes. The once pass visits the table again after the cap.
void legacy_global(const SwapRankInput& input, std::vector<Swap>& swaps, size_t once_room = 0) {
    const bool once = once_room != 0;
    std::vector<LegacyEntry> cand, vict;
    std::vector<uint8_t> taken;
    if (once) {
        taken.resize(input.res.size());
        for (const Swap& s : swaps) taken[(size_t) s.lout * input.experts + s.out] = 1;
    }
    for (int64_t l = 0; l < input.layers; ++l) {
        for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
            const size_t i = (size_t) (l * input.experts + e);
            if (!input.protected_experts.empty() && input.protected_experts[i]) continue;
            const float u = input.usage[i];
            const bool on_peer = !input.peer.empty() && input.peer[i] >= 0;
            if (input.res[i] >= 0) {
                if (!once || (!taken[i] && u < 1.5f - 1.0f))
                    vict.push_back({u, input.profile[i], (int32_t) l, e});
            } else if (once ? (u >= 1.0f && u < 1.5f && !on_peer) : u >= 1.5f) {
                cand.push_back({!once && on_peer ? u - 10.0f : u, input.profile[i], (int32_t) l, e});
            }
        }
    }
    size_t pairs = std::min(cand.size(), vict.size());
    if (once) pairs = std::min(pairs, once_room);
    if (pairs == 0) return;
    auto key = [](const LegacyEntry& x) { return std::make_tuple(x.rank, x.layer, x.expert); };
    std::sort(cand.begin(), cand.end(), [&](const LegacyEntry& a, const LegacyEntry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    });
    std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) pairs, vict.end(), [&](const LegacyEntry& a,
                                                                                         const LegacyEntry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    });
    const float margin = once ? 1.0f : 1.5f;
    for (size_t i = 0; i < pairs; ++i) {
        if (cand[i].usage < vict[i].usage + margin) break;
        swaps.push_back({cand[i].usage - vict[i].usage, cand[i].layer, cand[i].expert, vict[i].expert, vict[i].layer});
    }
    if (!once) std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

void legacy_layer(const SwapRankInput& input, float promote_load, std::vector<Swap>& swaps) {
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < input.layers; ++l) {
        cand.clear();
        vict.clear();
        const size_t off = (size_t) l * input.experts;
        float margin = 10.0f;
        if (promote_load > 0.0f && !input.peer.empty()) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
                all += input.usage[off + e];
                if (input.res[off + e] < 0 && input.peer[off + e] >= 0) on += input.usage[off + e];
            }
            if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
            const size_t i = off + e;
            if (!input.protected_experts.empty() && input.protected_experts[i]) continue;
            const float u = input.usage[i];
            if (input.res[i] < 0) {
                if (u >= 2.0f) cand.emplace_back(!input.peer.empty() && input.peer[i] >= 0 ? u - margin : u, e);
            } else vict.emplace_back(u, e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

bool legacy_rank(const SwapRankInput& input, bool across, float promote_load, size_t base, size_t cap,
                 std::vector<Swap>& swaps) {
    swaps.clear();
    if (across) legacy_global(input, swaps);
    else legacy_layer(input, promote_load, swaps);
    const bool saturated = swaps.size() >= base * 2;
    if (swaps.size() > cap) swaps.resize(cap);
    if (across && swaps.size() < base) legacy_global(input, swaps, std::min(base - swaps.size(), size_t{16}));
    return saturated;
}

bool same(const Swap& a, const Swap& b) {
    return std::bit_cast<uint32_t>(a.gain) == std::bit_cast<uint32_t>(b.gain) &&
           a.layer == b.layer && a.in == b.in && a.out == b.out && a.lout == b.lout;
}

struct Comparison {
    SwapRanker ranker;
    std::vector<Swap> got;
    int comparisons = 0;

    bool check(const Fixture& f, const char* name, size_t base, float promote_load = 0.0f) {
        const auto input = f.input();
        for (bool across : {false, true}) {
            for (size_t boost : {size_t{1}, size_t{4}}) {
                const size_t cap = base * boost;
                std::vector<Swap> want;
                const bool old_sat = legacy_rank(input, across, promote_load, base, cap, want);
                const bool new_sat = across ? ranker.across(input, base, cap, 2 * base, got) :
                                              ranker.by_layer(input, promote_load, cap, 2 * base, got);
                ++comparisons;
                if (old_sat == new_sat && std::equal(want.begin(), want.end(), got.begin(), got.end(), same)) continue;
                std::printf("tier rank mismatch: %s comparison %d across=%d cap=%zu base=%zu swaps=%zu/%zu sat=%d/%d\n",
                            name, comparisons, (int) across, cap, base, want.size(), got.size(), (int) old_sat, (int) new_sat);
                return false;
            }
        }
        return true;
    }
};

// A snapshot matches the tables it took and nothing else: one changed bit in any of them, or a size, breaks it.
bool snapshot_checks(const Fixture& f) {
    SwapRankSnapshot snap;
    if (snap.matches(f.input())) {
        std::printf("tier rank snapshot: an empty snapshot matched\n");
        return false;
    }
    snap.take(f.input());
    if (!snap.matches(f.input())) {
        std::printf("tier rank snapshot: the tables it took do not match\n");
        return false;
    }
    const auto differs = [&](const char* what, auto change) {
        Fixture g = f;
        change(g);
        if (!snap.matches(g.input())) return true;
        std::printf("tier rank snapshot: a changed %s matched\n", what);
        return false;
    };
    const size_t k = f.usage.size() / 2;
    return differs("usage sign", [&](Fixture& g) { g.usage[k] = -g.usage[k]; }) &&
           differs("usage bit", [&](Fixture& g) { g.usage[k] = std::nextafter(g.usage[k], 1e30f); }) &&
           differs("residency", [&](Fixture& g) { g.res[k] = g.res[k] < 0 ? 0 : -1; }) &&
           differs("profile rank", [&](Fixture& g) { ++g.profile[k]; }) &&
           differs("peer table", [&](Fixture& g) { g.peer.assign(g.usage.size(), -1); }) &&
           differs("protected table", [&](Fixture& g) { g.protected_experts.assign(g.usage.size(), 0); }) &&
           differs("geometry", [&](Fixture& g) { g.layers = 1; g.experts = (int) g.usage.size(); });
}

void randomize(Fixture& f, std::mt19937& rng, unsigned kind, unsigned resident_percent, bool with_peer) {
    if (with_peer) f.peer.resize(f.res.size(), -1);
    for (size_t i = 0; i < f.usage.size(); ++i) {
        f.res[i] = rng() % 100 < resident_percent ? (int32_t) i : -1;
        if (with_peer) f.peer[i] = f.res[i] < 0 && rng() % 7 == 0 ? (int32_t) i : -1;
        f.profile[i] = (int32_t) (rng() % 8);
        const unsigned x = rng() % 1000;
        if (kind == 0) f.usage[i] = x < 800 ? (float) (x % 5) * 0.25f : (float) (x % 200) * 0.125f;
        else if (kind == 1) f.usage[i] = (float) (x % 17) * 0.25f;
        else f.usage[i] = std::generate_canonical<float, 24>(rng) * 30.0f;
    }
}

void benchmark(const std::vector<Fixture>& tables) {
    using Clock = std::chrono::steady_clock;
    constexpr int passes = 8;
    SwapRanker ranker;
    std::vector<Swap> current;
    (void) ranker.across(tables.front().input(), 96, 384, 192, current);
    auto sample = [&](bool fast) {
        size_t checksum = 0;
        const auto begin = Clock::now();
        for (int pass = 0; pass < passes; ++pass) {
            for (const Fixture& table : tables) {
                const auto input = table.input();
                if (fast) {
                    const bool sat = ranker.across(input, 96, 384, 192, current);
                    checksum += current.size() + (size_t) sat;
                    if (!current.empty()) checksum += (size_t) current.front().in;
                } else {
                    std::vector<Swap> old;
                    const bool sat = legacy_rank(input, true, 0.0f, 96, 384, old);
                    checksum += old.size() + (size_t) sat;
                    if (!old.empty()) checksum += (size_t) old.front().in;
                }
            }
        }
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / (passes * tables.size());
        return std::pair{us, checksum};
    };
    const auto old1 = sample(false), fast1 = sample(true), fast2 = sample(true), old2 = sample(false);
    std::printf("tier rank %dx%d (across, base 96, cap 384): %.2f -> %.2f us/call, checksums %zu/%zu\n",
                kLayers, kExperts, (old1.first + old2.first) / 2, (fast1.first + fast2.first) / 2,
                old1.second + old2.second, fast1.second + fast2.second);
}

bool fail_msg(const char* what) { std::printf("FAIL %s\n", what); return false; }

bool deferred_usage_checks() {
    using basalt::core::ExpertDispatch;
    using basalt::core::RlsCachePolicy;
    constexpr int L = 2, E = 32, K = 4;
    ExpertDispatch d; d.n_expert = E; d.usage.assign((size_t) (L * E), 0.0f); d.pending_weight = 0.75f;
    RlsCachePolicy rls_spec(L, E), rls_ar(L, E);
    for (int l = 0; l < L; ++l) for (int row = 0; row < 6; ++row) for (int j = 0; j < K; ++j)
        d.pending_routes.push_back({l, row, (l * 13 + row * 5 + j) % E});
    basalt::core::commit_usage(d, 2, &rls_spec);
    if (!d.pending_routes.empty() || d.pending_weight != 1.0f ||
        std::fabs(std::accumulate(d.usage.begin(), d.usage.end(), 0.0f) - (float) (L * 2 * K) * 0.75f) > 1e-5f)
        return fail_msg("D-12 solo commit");
    for (int l = 0; l < L; ++l) for (int row = 0; row < 2; ++row) {
        int32_t re[K]; for (int j = 0; j < K; ++j) re[j] = (l * 13 + row * 5 + j) % E;
        rls_ar.update_layer(l, re, nullptr, K);
    }
    for (int l = 0; l < L; ++l) for (int e = 0; e < E; ++e)
        if (std::bit_cast<uint64_t>(rls_spec.score(l, e)) != std::bit_cast<uint64_t>(rls_ar.score(l, e)))
            return fail_msg("D-12 AR vs SpecDec RLS invariance");
    d.usage.assign((size_t) (L * E), 0.0f); d.pending_weight = 0.5f;
    for (int row = 0; row < 8; ++row) for (int j = 0; j < K; ++j) d.pending_routes.push_back({0, row, row * K + j});
    const std::pair<int, int> spans[2] = {{0, 1}, {4, 3}};
    basalt::core::commit_usage_ranges(d, spans);
    for (int row = 0; row < 8; ++row) for (int j = 0; j < K; ++j)
        if (d.usage[(size_t) (row * K + j)] != ((row == 0 || (row >= 4 && row <= 6)) ? 0.5f : 0.0f))
            return fail_msg("D-12 multi-slot spans");
    d.usage.assign((size_t) (L * E), 0.0f); d.pending_weight = 0.25f;
    for (int j = 0; j < K; ++j) d.pending_routes.push_back({0, 0, j});
    basalt::core::discard_pending_routes(d); d.pending_routes.push_back({1, 0, 7}); basalt::core::commit_usage(d, 0);
    if (std::accumulate(d.usage.begin(), d.usage.end(), 0.0f) != 0.0f) return fail_msg("D-12 abort leak");
    d.pending_routes.push_back({1, 0, 9}); d.pending_routes.push_back({1, 1, 10}); basalt::core::commit_usage(d, 2);
    return (d.usage[E + 9] == 1.0f && d.usage[E + 10] == 1.0f && d.usage[0] == 0.0f && d.usage[E + 7] == 0.0f) ||
           fail_msg("D-12 post-abort T=2 window");
}

bool prompt_seed_residual_checks() {
    using basalt::core::RlsCachePolicy; using basalt::models::qwen4exp::serve::sync_rls_scores;
    constexpr int E = 256, K = 10; RlsCachePolicy rls(1, E);
    std::vector<float> usage(E, 0.0f), seed, scores, buggy; std::vector<int32_t> res(E, -1), prof(E, 0);
    for (int e = 0; e < E; ++e) prof[e] = e;
    for (int e = 200; e < 232; ++e) res[e] = e - 200;
    for (int e = 0; e < 32; ++e) usage[(size_t) e] = 17.0f;
    seed = usage;
    int32_t w1[K]; for (int j = 0; j < K; ++j) { w1[j] = 100 + j; usage[(size_t) w1[j]] += 1.0f; }
    rls.update_layer(0, w1, nullptr, K); sync_rls_scores(rls, usage, buggy);
    if (!(buggy[100] > 50.0f && buggy[0] == 0.0f)) return fail_msg("seed residual negative control");
    sync_rls_scores(rls, usage, scores, 0.0, seed);
    if (std::fabs(scores[100] - 1.0f) > 1e-4f || std::fabs(scores[0] - 17.0f) > 1e-4f ||
        std::fabs(std::accumulate(scores.begin(), scores.end(), 0.0f) - 554.0f) > 1e-2f) return fail_msg("Turn-1 W1");
    SwapRanker ranker; std::vector<Swap> swaps;
    ranker.by_layer({1, E, usage, res, prof, {}, {}, scores}, 0.0f, 8, 0, swaps);
    if (swaps.empty() || swaps[0].in >= 32) return fail_msg("Turn-1 W1 swap prefers prompt seed");
    for (int s = 0; s < 200; ++s) { int32_t ra[K]; for (int j = 0; j < K; ++j) ra[j] = (s * K + j) % 32; rls.update_layer(0, ra, nullptr, K); }
    for (float& v : usage) v *= 0.3f;
    for (int e = 64; e < 96; ++e) usage[(size_t) e] += 17.0f;
    seed = usage; rls.reset(); sync_rls_scores(rls, usage, scores, 0.0, seed);
    if (scores[64] < 17.0f || scores[64] <= scores[0]) return fail_msg("Turn-2 pre-W1 Topic B seed");
    for (int j = 0; j < K; ++j) usage[(size_t) w1[j]] += 1.0f;
    rls.update_layer(0, w1, nullptr, K); sync_rls_scores(rls, usage, scores, 0.0, seed);
    if (std::fabs(scores[100] - (seed[100] + 1.0f)) > 1e-4f || std::fabs(scores[64] - seed[64]) > 1e-4f)
        return fail_msg("Turn-2 W1 residual");
    for (size_t i = 0; i < (size_t) E; ++i) { usage[i] *= 0.85f; seed[i] *= 0.85f; }
    sync_rls_scores(rls, usage, scores, 0.0, seed);
    if (std::fabs(std::accumulate(scores.begin(), scores.end(), 0.0f) - std::accumulate(usage.begin(), usage.end(), 0.0f)) > 1e-2f)
        return fail_msg("Turn-2 decay mass");
    seed[150] = 5.0f; usage[150] = -0.0f; sync_rls_scores(rls, usage, scores, 0.0, seed);
    for (float v : scores) if (v == 0.0f && std::signbit(v)) return fail_msg("seed residual -0.0f");
    return true;
}

bool rls_soak_and_snapshot_checks() {
    using basalt::core::RlsCachePolicy; using basalt::models::qwen4exp::serve::sync_rls_scores;
    constexpr int E = 256, K = 8, C = 64; RlsCachePolicy rls(1, E);
    std::vector<float> usage(E, 0.0f), scores(E, 0.0f), raw(E, 0.0f);
    std::vector<int32_t> res(E, -1), prof(E, 0), peer(E, -1);
    for (int e = 0; e < C; ++e) res[e] = e;
    for (int e = 0; e < E; ++e) prof[e] = e;
    int32_t re[K];
    for (int step = 0; step < 1000; ++step) {
        for (int j = 0; j < K; ++j) { re[j] = ((step * K) % C + j) % C; usage[(size_t) re[j]] += 1.0f; }
        rls.update_layer(0, re, nullptr, K);
        if ((step + 1) % 4 == 0) for (float& v : usage) v *= 0.85f;
    }
    double max_raw_a = 0.0; for (int e = 0; e < E; ++e) max_raw_a = std::max(max_raw_a, rls.score(0, e));
    peer[64] = 0; int first_swap_win = -1, hit_75_step = -1, peer_promos = 0, raw_peer_promos = 0, hits = 0, total_q = 0;
    std::vector<Swap> swaps, raw_swaps; SwapRanker ranker;
    for (int step = 0; step < 500; ++step) {
        re[0] = (step % 2 == 0) ? 64 : (65 + (step * 7) % 63);
        for (int j = 1; j < K; ++j) re[j] = 65 + ((step * (K - 1)) % 63 + j - 1) % 63;
        for (int j = 0; j < K; ++j) { hits += res[(size_t) re[j]] >= 0; ++total_q; usage[(size_t) re[j]] += 1.0f; }
        rls.update_layer(0, re, nullptr, K);
        if ((step + 1) % 4 == 0) {
            sync_rls_scores(rls, usage, scores); for (int e = 0; e < E; ++e) raw[e] = (float) rls.score(0, e);
            if (peer[64] >= 0) {
                ranker.by_layer({1, E, usage, res, prof, peer, {}, raw}, 0.0f, 16, 0, raw_swaps);
                for (const Swap& s : raw_swaps) raw_peer_promos += (s.in == 64);
            }
            const SwapRankInput in{1, E, usage, res, prof, peer, {}, scores};
            if (in.rank_scores().data() != scores.data()) return fail_msg("E2C-2 rank_scores span parity");
            ranker.by_layer(in, 0.0f, 16, 0, swaps);
            if (!swaps.empty() && first_swap_win < 0) first_swap_win = (step + 1) / 4;
            for (const Swap& s : swaps) {
                const int32_t sl = res[(size_t) s.out]; if (sl < 0) continue;
                if (peer[(size_t) s.in] >= 0) { ++peer_promos; peer[(size_t) s.in] = -1; }
                res[(size_t) s.out] = -1; res[(size_t) s.in] = sl;
            }
            for (float& v : usage) v *= 0.85f;
        }
        if (hit_75_step < 0) {
            int dom_b_res = 0; for (int e = 64; e < 128; ++e) dom_b_res += res[(size_t) e] >= 0;
            if (dom_b_res * 100 >= 75 * C) hit_75_step = step + 1;
        }
    }
    if (first_swap_win < 0 || first_swap_win > 32 || hit_75_step < 0 || hit_75_step > 120 ||
        peer_promos <= 0 || raw_peer_promos != 0) return fail_msg("R-08 soak/calibration gate");
    std::vector<uint8_t> prot(E, 0); res[64] = -1; res[0] = 0; prot[64] = 1;
    ranker.by_layer({1, E, usage, res, prof, {}, prot, scores}, 0.0f, 16, 0, swaps);
    for (const Swap& s : swaps) if (s.in == 64 || s.out == 64) return fail_msg("E2C-2 protected_experts");
    RlsCachePolicy cold(1, 8);
    std::vector<float> cu = {-0.0f, -3.0f, std::numeric_limits<float>::quiet_NaN(), 5.5f, 0.0f, 1.0f, 2.0f, 0.0f}, cs;
    sync_rls_scores(cold, cu, cs);
    if (cs[3] != 5.5f || cs[0] != 0.0f || cs[1] != 0.0f || cs[2] != 0.0f) return fail_msg("E2C-2 cold seed copy");
    for (float v : cs) if (v == 0.0f && std::signbit(v)) return fail_msg("E2C-2 cold -0.0f");
    for (float v : scores) if (v == 0.0f && std::signbit(v)) return fail_msg("E2C-2 warm -0.0f");
    SwapRankSnapshot snap; const SwapRankInput base_in{1, E, usage, res, prof, {}, {}, scores}; snap.take(base_in);
    std::vector<float> scores2 = scores; scores2[64] = std::nextafter(scores2[64], 1e30f);
    if (!snap.matches(base_in) || snap.matches({1, E, usage, res, prof, {}, {}, scores2})) return fail_msg("E2C-2 snapshot");
    std::printf("rls soak: raw_max_a=%.2f first_swap_win=%d hit_75_step=%d peer_promos=%d raw_peer_promos=%d hit=%.1f%%\n",
                max_raw_a, first_swap_win, hit_75_step, peer_promos, raw_peer_promos, 100.0 * hits / std::max(1, total_q));
    return true;
}

bool phase_sampler_apply_checks() {
    struct TestParams { float temperature = 0.0f; bool greedy = true; int top_k = 0; const float* logit_bias = nullptr; };
    auto needs_exact = [](const TestParams& sp, int vocab) {
        return sp.logit_bias != nullptr || (!sp.greedy && sp.temperature > 0.0f && ((sp.top_k > 0 && sp.top_k < vocab) ? sp.top_k : vocab) > 64);
    };
    basalt::models::qwen4exp::PhaseSampler ps; ps.reset(0.6f, 99);
    TestParams sp{0.0f, true, 0, nullptr};
    if (needs_exact(sp, 151936)) return fail_msg("D-10(e) pre-apply greedy");
    ps.apply(sp);
    if (sp.temperature != 0.6f || sp.greedy || !needs_exact(sp, 151936)) return fail_msg("D-10(e) think_temp=0.6");
    ps.reset(0.0f, 99); TestParams sp0{0.8f, false, 0, nullptr}; ps.apply(sp0);
    if (sp0.temperature != 0.0f || !sp0.greedy || needs_exact(sp0, 151936)) return fail_msg("D-10(e) think_temp=0.0");
    const int32_t close = 99; TestParams ans{0.7f, false, 40, nullptr};
    if (!ps.observe(&close, 1) || ps.active()) return fail_msg("D-10(e) close tag");
    ps.apply(ans);
    return (ans.temperature == 0.7f && !ans.greedy) || fail_msg("D-10(e) post-</think>");
}

bool pending_rls_queue_parity_checks() {
    using basalt::core::ExpertDispatch;
    using basalt::core::RlsCachePolicy;
    // Test both L=1 consecutive windows with identical tok_row=0 (must NOT coalesce across windows!) and L=4 multi-slot spans.
    for (int L : {1, 4}) {
        constexpr int E = 64, K = 8;
        ExpertDispatch d_imm, d_q;
        d_imm.n_expert = d_q.n_expert = E;
        d_imm.usage.assign((size_t) (L * E), 0.0f);
        d_q.usage.assign((size_t) (L * E), 0.0f);
        RlsCachePolicy rls_imm(L, E), rls_q(L, E);
        std::vector<std::pair<int32_t, int32_t>> q_rows;
        std::vector<int32_t> q_ids;
        for (int w = 0; w < 8; ++w) {
            const int n_rows = (w < 4) ? 1 : 6;
            const float wt = (w % 2 == 0) ? 1.0f : 0.75f;
            d_imm.pending_weight = d_q.pending_weight = wt;
            for (int l = 0; l < L; ++l) {
                for (int row = 0; row < n_rows; ++row) {
                    for (int j = 0; j < K; ++j) {
                        const int32_t ex = (w * 11 + l * 7 + row * 5 + j * 3) % E;
                        d_imm.pending_routes.push_back({l, row, ex});
                        d_q.pending_routes.push_back({l, row, ex});
                    }
                }
            }
            std::pair<int, int> spans[2];
            size_t n_sp = 0;
            if (n_rows == 1) {
                spans[n_sp++] = {0, 1};
            } else {
                spans[n_sp++] = {0, 2};
                spans[n_sp++] = {3, 2};
            }
            basalt::core::commit_usage_ranges(d_imm, {spans, n_sp}, &rls_imm);
            basalt::core::commit_usage_ranges_with(d_q, {spans, n_sp}, [&](int32_t layer, const int32_t* ids, int n) {
                if (layer < 0 || layer >= rls_q.n_layers() || n <= 0) return;
                q_rows.emplace_back(layer, (int32_t) n);
                q_ids.insert(q_ids.end(), ids, ids + n);
            });
        }
        size_t off = 0;
        for (const auto& [layer, count] : q_rows) {
            rls_q.update_layer(layer, q_ids.data() + off, nullptr, count);
            off += (size_t) count;
        }
        if (off != q_ids.size() || d_imm.usage != d_q.usage) return fail_msg("pending RLS queue usage parity");
        for (int l = 0; l < L; ++l) {
            if (rls_imm.step(l) != rls_q.step(l)) return fail_msg("pending RLS queue step count parity");
            for (int e = 0; e < E; ++e) {
                if (std::bit_cast<uint64_t>(rls_imm.score(l, e)) != std::bit_cast<uint64_t>(rls_q.score(l, e)) ||
                    std::bit_cast<uint64_t>(rls_imm.score_before(l, e)) != std::bit_cast<uint64_t>(rls_q.score_before(l, e)))
                    return fail_msg("pending RLS queue bit-identical score parity");
            }
        }
    }
    return true;
}

bool one_hit_cold_miss_churn_checks() {
    using basalt::core::RlsCachePolicy;
    using basalt::models::qwen4exp::serve::sync_rls_scores;
    // 1. Direct steady-state L=60, E=512 churn scenario: 300+ 1-hit cold misses spiked to 10.15f by kGammaFast*U_l/S_l.
    {
        constexpr int L = 60, E = 512;
        std::vector<float> usage((size_t) L * E, 0.0f), scores((size_t) L * E, 0.0f);
        std::vector<int32_t> res((size_t) L * E, -1), prof((size_t) L * E, 0);
        for (int l = 0; l < L; ++l) {
            const size_t off = (size_t) l * E;
            for (int e = 0; e < E; ++e) prof[off + e] = e;
            // Warm resident experts [0..255] with steady-state scores in [2.0, 5.0] (not dead).
            for (int e = 0; e < 256; ++e) {
                res[off + e] = e;
                usage[off + e] = 5.0f;
                scores[off + e] = 2.0f + (float) (e % 32) * 0.1f;
            }
            // Six 1-hit cold misses per layer (360 total across L=60) spiked to 10.15f by RLS!
            for (int e = 256; e < 262; ++e) {
                usage[off + e] = 1.0f;
                scores[off + e] = 10.15f;
            }
        }
        SwapRanker ranker;
        std::vector<Swap> swaps;
        const SwapRankInput in{L, E, usage, res, prof, {}, {}, scores};
        const bool sat = ranker.across(in, /*base=*/96, /*cap=*/384, /*saturation=*/192, swaps);
        if (sat || !swaps.empty()) return fail_msg("1-hit cold miss must not enter cand_ or saturate across()");
        const bool sat_bl = ranker.by_layer(in, 0.0f, 384, 192, swaps);
        if (sat_bl || !swaps.empty()) return fail_msg("1-hit cold miss must not enter by_layer()");

        // Dead victims (< 0.5f) allow at most once_cap=16 one-hit fills and STILL must not trigger saturation.
        for (int l = 0; l < 24; ++l) scores[(size_t) l * E + 0] = 0.0f;
        const bool sat_once = ranker.across(in, /*base=*/96, /*cap=*/384, /*saturation=*/192, swaps);
        if (sat_once || swaps.size() > 16) return fail_msg("1-hit cold miss once_ fill must stay capped <= 16 and unsaturated");
    }
    // 2. End-to-end RlsCachePolicy + sync_rls_scores steady-state U_l ~ 1,380 with 1-hit misses vs multi-hit promotions.
    {
        constexpr int E = 256, C = 128, K = 10;
        RlsCachePolicy rls(1, E);
        std::vector<float> usage(E, 0.0f), scores(E, 0.0f);
        std::vector<int32_t> res(E, -1), prof(E, 0);
        for (int e = 0; e < E; ++e) prof[e] = e;
        for (int e = 0; e < C; ++e) res[e] = e;
        int32_t re[K];
        // Realistic bursty resident routing (~20 tokens per adapt_every=4 windows -> U_l ~ 1,330, high fast weight).
        for (int step = 0; step < 300; ++step) {
            const int hot_base = ((step / 8) * K) % C;
            for (int j = 0; j < K; ++j) {
                re[j] = (hot_base + j) % C;
                usage[(size_t) re[j]] += 1.0f;
            }
            rls.update_layer(0, re, nullptr, K);
            if ((step + 1) % 20 == 0) for (float& v : usage) v *= 0.85f;
        }
        // Inject 10 brand-new 1-hit cold misses (usage == 1.0f) so RLS spikes their calibrated score well above 1.5f.
        for (int j = 0; j < K; ++j) {
            re[j] = 160 + j;
            usage[(size_t) re[j]] = 1.0f;
        }
        rls.update_layer(0, re, nullptr, K);
        sync_rls_scores(rls, usage, scores);
        if (!(scores[160] > 5.0f)) {
            std::printf("FAIL end-to-end 1-hit cold miss spike setup (scores[160]=%.3f th0=%.3f)\n",
                        scores[160], rls.theta(0)[0]);
            return false;
        }
        SwapRanker ranker;
        std::vector<Swap> swaps;
        const SwapRankInput in1{1, E, usage, res, prof, {}, {}, scores};
        const bool sat1 = ranker.across(in1, 4, 16, 8, swaps);
        if (sat1) return fail_msg("end-to-end 1-hit misses must not saturate");
        for (const Swap& s : swaps)
            if (s.in >= 160 && s.in < 170) return fail_msg("end-to-end 1-hit miss must not evict warm resident");
        ranker.by_layer(in1, 0.0f, 16, 8, swaps);
        for (const Swap& s : swaps)
            if (s.in >= 160 && s.in < 170) return fail_msg("end-to-end 1-hit miss must not enter by_layer()");

        // Now give experts {200, 201} genuine multi-hit usage (>= 2.0f) where 201 is hotter in RLS than 200 despite lower raw usage.
        usage[200] = 4.0f;
        usage[201] = 2.0f;
        int32_t m1[K];
        for (int j = 0; j < K; ++j) m1[j] = (j == 0) ? 200 : ((j * 7) % C);
        rls.update_layer(0, m1, nullptr, K);
        for (int s = 0; s < 5; ++s) {
            for (int j = 0; j < K; ++j) re[j] = (s * K + j) % C;
            rls.update_layer(0, re, nullptr, K);
        }
        int32_t m2[K];
        for (int j = 0; j < K; ++j) m2[j] = (j == 0) ? 201 : ((j * 11) % C);
        rls.update_layer(0, m2, nullptr, K);
        rls.update_layer(0, m2, nullptr, K);
        sync_rls_scores(rls, usage, scores);
        if (!(scores[201] > scores[200])) return fail_msg("multi-hit RLS ranking setup");
        const SwapRankInput in2{1, E, usage, res, prof, {}, {}, scores};
        ranker.across(in2, 4, 16, 8, swaps);
        if (swaps.empty() || swaps[0].in != 201) return fail_msg("multi-hit expert must be ranked/promoted first by RLS across()");
        ranker.by_layer(in2, 0.0f, 16, 8, swaps);
        if (swaps.empty() || swaps[0].in != 201) return fail_msg("multi-hit expert must be ranked/promoted first by RLS by_layer()");
    }
    // 3. Exercise sync_rls_scores() heap fallback branch when E > 1024.
    {
        constexpr int E = 1100;
        RlsCachePolicy rls(1, E);
        std::vector<float> usage(E, 0.0f), scores;
        const int32_t ids[4] = {0, 512, 1024, 1099};
        for (int32_t e : ids) usage[(size_t) e] = 4.0f;
        rls.update_layer(0, ids, nullptr, 4);
        sync_rls_scores(rls, usage, scores);
        if (scores.size() != (size_t) E || std::fabs(scores[1099] - 4.0f) > 1e-4f || scores[1050] != 0.0f)
            return fail_msg("sync_rls_scores E > 1024 heap fallback");
    }
    return true;
}
}  // namespace

int main() {
    Comparison compare;
    if (!compare.check(Fixture(0, 0), "empty geometry", 96)) return 1;
    Fixture ties(kLayers, kExperts);
    for (size_t i = 0; i < ties.usage.size(); ++i) {
        ties.res[i] = i % 2 == 0 ? (int32_t) i : -1;
        ties.usage[i] = i % 2 == 0 ? 0.0f : 10.0f;
    }
    for (size_t cap : {0u, 1u, 16u, 96u, 128u})
        if (!compare.check(ties, "ties across all keys except ID", cap)) return 1;
    Fixture full = ties;
    std::fill(full.res.begin(), full.res.end(), 0);
    if (!compare.check(full, "full cache", 96)) return 1;
    for (size_t n : {191u, 192u, 193u}) {
        Fixture f = ties;
        for (size_t i = 1 + 2 * n; i < f.usage.size(); i += 2) f.usage[i] = 0;
        if (!compare.check(f, "saturation boundary", 96)) return 1;
    }
    Fixture once = ties;
    once.peer.resize(once.res.size(), -1);
    for (size_t i = 0; i < once.usage.size(); ++i) {
        if (once.res[i] < 0) {
            once.usage[i] = i % 3 == 0 ? 1.0f : std::nextafter(1.5f, 0.0f);
            if (i % 3 == 0) once.peer[i] = (int32_t) i;
        } else once.usage[i] = i % 4 == 0 ? 0.5f : 0.25f;
    }
    once.usage[1] = 3.0f;
    for (size_t base : {1u, 3u, 96u})
        if (!compare.check(once, "once fill excludes main victims, peer misses and warm residents", base)) return 1;
    Fixture returning(1, 8);
    returning.res = {0, 1, 2, 3, -1, -1, -1, -1};
    returning.usage = {0.0f, 0.125f, 0.25f, 0.375f, 40.0f, 6.0f, 1.49f, 1.375f};
    returning.protected_experts = {1, 0, 0, 0, 1, 0, 1, 0};
    for (size_t base : {1u, 3u})
        if (!compare.check(returning, "returning experts excluded before pairing, saturation and once fill", base))
            return 1;
    Fixture boundary(1, 8);
    boundary.res = {1, 1, 1, 1, -1, -1, -1, -1};
    boundary.usage = {0.0f, 1.0f, 1.0f, 2.0f, std::nextafter(2.5f, 0.0f), 2.5f, 1.5f, 1e20f};
    if (!compare.check(boundary, "representable neighbors at the exact gain threshold", 4)) return 1;

    std::mt19937 rng(0x701ace);
    std::vector<Fixture> bench_tables;
    for (unsigned i = 0; i < 256; ++i) {
        Fixture f(i % 2 == 0 ? kLayers : 1 + (int) (rng() % 9), i % 2 == 0 ? kExperts : 1 + (int) (rng() % 41));
        constexpr unsigned residency[] = {0, 5, 35, 65, 95, 100};
        constexpr size_t base[] = {0, 1, 6, 16, 27, 96, 129};
        randomize(f, rng, i % 3, residency[i % 6], i % 4 != 0);
        if (!compare.check(f, "random table", base[i % 7], i % 3 == 0 ? 1.0f : 0.0f)) return 1;
        if (i % 2 == 0 && bench_tables.size() < 16) {
            randomize(f, rng, 0, 45, false);
            f.peer.clear();
            bench_tables.push_back(std::move(f));
        }
    }
    if (!snapshot_checks(bench_tables.front())) return 1;
    if (!deferred_usage_checks() || !prompt_seed_residual_checks()) return 1;
    if (!rls_soak_and_snapshot_checks() || !phase_sampler_apply_checks()) return 1;
    if (!pending_rls_queue_parity_checks() || !one_hit_cold_miss_churn_checks()) return 1;
    benchmark(bench_tables);
    std::printf("tier rank: %d ordered parity comparisons passed\n", compare.comparisons);
    return 0;
}
