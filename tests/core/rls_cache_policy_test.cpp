// tests/core/rls_cache_policy_test.cpp - Wave E2b Track 1 CPU unit tests for RLS_ExactC_v05,
// symmetric PSD Joseph-form covariance stability, >= 1.10x multiplicative hysteresis, promote_ratio >= 2.0,
// and zero-IO per-layer layer_step_clock[l] Belady Shield TTL accuracy.
#include "basalt/core/rls_cache_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using basalt::core::RlsCachePolicy;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

bool is_spd_3x3(const double* P) {
    for (int i = 0; i < 9; ++i)
        if (!std::isfinite(P[i])) return false;
    for (int a = 0; a < 3; ++a) {
        if (P[a * 3 + a] < RlsCachePolicy::kDiagFloor - 1e-12) return false;
        for (int b = a + 1; b < 3; ++b)
            if (std::fabs(P[a * 3 + b] - P[b * 3 + a]) > 1e-12) return false;
    }
    const double tr = P[0] + P[4] + P[8];
    if (tr > RlsCachePolicy::kTraceCap + 1e-9) return false;
    // Sylvester's criterion: all three leading principal minors > 0 iff symmetric 3x3 is SPD.
    const double m1 = P[0];
    const double m2 = P[0] * P[4] - P[1] * P[3];
    const double m3 = P[0] * (P[4] * P[8] - P[5] * P[7]) -
                      P[1] * (P[3] * P[8] - P[5] * P[6]) +
                      P[2] * (P[3] * P[7] - P[4] * P[6]);
    return m1 > 0.0 && m2 > 0.0 && m3 > 0.0;
}

void test_exact_step_equations() {
    constexpr int E = 32;
    RlsCachePolicy pol(2, E);
    CHECK(pol.step(0) == 0);
    const double* th0 = pol.theta(0);
    const double* p0 = pol.cov_p(0);
    CHECK(std::fabs(th0[0] - 0.30) < 1e-12 && std::fabs(th0[1] - 0.55) < 1e-12 && std::fabs(th0[2] - 0.15) < 1e-12);
    CHECK(is_spd_3x3(p0));

    // Step 0: active experts {3, 7} with equal weights (default 0.5 each).
    const int32_t act0[2] = {3, 7};
    pol.update_layer(0, act0, nullptr, 2);
    CHECK(pol.step(0) == 1);
    // At step 0, cf = 1-gf, cs = 1-gs, cw = 1-gw, sc = 1.0 -> ff/cf = 1, fs/cs = 1, fw/cw = 0.5.
    const double expected_s0 = 1.0 * (0.30 * 1.0 + 0.55 * 1.0 + 0.15 * 0.5);
    CHECK(std::fabs(pol.score(0, 3) - expected_s0) < 1e-12);
    CHECK(std::fabs(pol.score(0, 7) - expected_s0) < 1e-12);
    CHECK(pol.score(0, 0) == 0.0);
    CHECK(pol.score(1, 3) == 0.0);   // layer 1 untouched

    // Step 1: deterministic negatives at step=1 are (13 + 29*neg) % 32 -> {13, 10, 7, 4}; 7 is skipped if active.
    const int32_t act1[2] = {3, 11};
    pol.update_layer(0, act1, nullptr, 2);
    CHECK(pol.step(0) == 2);
    const double* th1 = pol.theta(0);
    CHECK(std::fabs((th1[0] + th1[1] + th1[2]) - 1.0) < 1e-12);
    CHECK(is_spd_3x3(pol.cov_p(0)));
    // Expert 3 hit twice in a row -> strictly highest score; expert 11 hit once recently > expert 7 decayed once.
    CHECK(pol.score(0, 3) > pol.score(0, 11));
    CHECK(pol.score(0, 11) > pol.score(0, 7));
    CHECK(pol.score(0, 7) > pol.score(0, 0));
}

void test_joseph_psd_5000_steps() {
    constexpr int L = 2, E = 128;
    RlsCachePolicy pol(L, E);
    Lcg rng{0x123456789abcdef0ull};
    for (int step = 0; step < 5000; ++step) {
        int32_t ids[10];
        float w[10];
        float wsum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = rng.next();
            ids[i] = (step / 500) % 2 == 0 ? (int32_t) (u % 24) : (int32_t) (24 + (u % 32));
            w[i] = 0.05f + (float) (rng.next() % 100) * 0.01f;
            wsum += w[i];
        }
        // Inject duplicate and -1 dropped entry to verify safe handling.
        ids[8] = ids[0];
        w[8] = 0.05f;
        ids[9] = -1;
        w[9] = 0.0f;
        for (int i = 0; i < 9; ++i) w[i] /= (wsum + 0.05f);

        pol.update_layer(0, ids, w, 10);
        const double* th = pol.theta(0);
        const double* P = pol.cov_p(0);
        CHECK(std::isfinite(th[0]) && std::isfinite(th[1]) && std::isfinite(th[2]));
        CHECK(std::fabs((th[0] + th[1] + th[2]) - 1.0) < 1e-9);
        CHECK(th[0] > 0.0 && th[1] > 0.0 && th[2] > 0.0);
        if (!is_spd_3x3(P)) {
            std::fprintf(stderr, "FAIL: non-SPD P at step %d\n", step);
            CHECK(false);
            break;
        }
    }
}

void test_regime_shift_belady_trace() {
    constexpr int E = 128, C = 16, K = 8, kSteps = 2400;
    Lcg rng{424242};

    // Build deterministic trace: recurring hot core + regime shifts every 800 tokens + cyclical scan bursts (> C).
    std::vector<std::vector<int32_t>> trace(kSteps, std::vector<int32_t>(K));
    for (int t = 0; t < kSteps; ++t) {
        const int regime = t / 800;                // 3 distinct hot-expert regimes
        const int hot_base = regime * 24;
        std::vector<int32_t> picks;
        picks.reserve(K);
        const auto add_unique = [&](int32_t e) {
            e = (e % E + E) % E;
            if (std::find(picks.begin(), picks.end(), e) == picks.end()) picks.push_back(e);
        };
        if (t % 3 == 0) {
            // Periodic multi-session / scan burst touching 24 transient cold experts (larger than cache C=16).
            const int scan_base = 72 + ((t * 5) % 48);
            for (int j = 0; j < 4; ++j) add_unique(hot_base + (int32_t) (rng.next() % 14));
            for (int j = 0; j < 4; ++j) add_unique(scan_base + j);
        } else {
            for (int j = 0; j < 6; ++j) add_unique(hot_base + (int32_t) (rng.next() % 14));
            for (int j = 0; j < 2; ++j) add_unique(72 + (int32_t) (rng.next() % 56));
        }
        while ((int) picks.size() < K) add_unique((int32_t) (rng.next() % E));
        trace[(size_t) t] = std::move(picks);
    }

    // 1. Pure LRU baseline.
    int64_t lru_misses = 0;
    {
        std::vector<int32_t> slots(C, -1);
        std::vector<int64_t> stamp(E, 0);
        int64_t tick = 0;
        for (int t = 0; t < kSteps; ++t) {
            ++tick;
            for (int32_t e : trace[(size_t) t]) {
                stamp[(size_t) e] = tick;
                if (std::find(slots.begin(), slots.end(), e) != slots.end()) continue;
                ++lru_misses;
                int v = -1;
                for (int s = 0; s < C; ++s) {
                    if (slots[(size_t) s] < 0) { v = s; break; }
                    if (stamp[(size_t) slots[(size_t) s]] == tick) continue;
                    if (v < 0 || stamp[(size_t) slots[(size_t) s]] < stamp[(size_t) slots[(size_t) v]]) v = s;
                }
                if (v >= 0) slots[(size_t) v] = e;
            }
        }
    }

    // 2. Static slow EWMA (gamma = 0.995, no hysteresis) baseline.
    int64_t ewma_misses = 0;
    {
        std::vector<int32_t> slots(C, -1);
        std::vector<double> ew(E, 0.0);
        std::vector<int64_t> stamp(E, 0);
        int64_t tick = 0;
        for (int t = 0; t < kSteps; ++t) {
            ++tick;
            for (double& x : ew) x *= 0.995;
            for (int32_t e : trace[(size_t) t]) {
                ew[(size_t) e] += 0.005;
                stamp[(size_t) e] = tick;
            }
            for (int32_t e : trace[(size_t) t]) {
                if (std::find(slots.begin(), slots.end(), e) != slots.end()) continue;
                ++ewma_misses;
                int v = -1;
                for (int s = 0; s < C; ++s) {
                    if (slots[(size_t) s] < 0) { v = s; break; }
                    if (stamp[(size_t) slots[(size_t) s]] == tick) continue;
                    if (v < 0 || ew[(size_t) slots[(size_t) s]] < ew[(size_t) slots[(size_t) v]]) v = s;
                }
                if (v >= 0 && (slots[(size_t) v] < 0 || ew[(size_t) e] > ew[(size_t) slots[(size_t) v]]))
                    slots[(size_t) v] = e;
            }
        }
    }

    // 3. RLS_ExactC_v05 + default-ON 1.10x multiplicative admission hysteresis.
    int64_t rls_misses = 0;
    {
        RlsCachePolicy pol(1, E);
        std::vector<int32_t> slots(C, -1);
        std::vector<int64_t> stamp(E, 0);
        int64_t tick = 0;
        for (int t = 0; t < kSteps; ++t) {
            ++tick;
            const auto& ids = trace[(size_t) t];
            pol.advance_layer_clock(0, 1);
            pol.update_layer(0, ids.data(), nullptr, (int) ids.size());
            for (int32_t e : ids) stamp[(size_t) e] = tick;
            for (int32_t e : ids) {
                if (std::find(slots.begin(), slots.end(), e) != slots.end()) continue;
                ++rls_misses;
                int v = -1;
                for (int s = 0; s < C; ++s) {
                    if (slots[(size_t) s] < 0) { v = s; break; }
                    if (stamp[(size_t) slots[(size_t) s]] == tick) continue;
                    if (v < 0 || pol.score(0, slots[(size_t) s]) < pol.score(0, slots[(size_t) v])) v = s;
                }
                if (v >= 0 && pol.allows_admit(0, e, slots[(size_t) v], RlsCachePolicy::kDefaultAdmitRatio))
                    slots[(size_t) v] = e;
            }
        }
    }

    std::printf("rls_cache_policy_test: misses over %d lookups -> LRU=%lld, static-EWMA=%lld, RLS+1.10x=%lld\n",
                kSteps * K, (long long) lru_misses, (long long) ewma_misses, (long long) rls_misses);
    CHECK(rls_misses < lru_misses);
    CHECK(rls_misses < ewma_misses);
}

void test_promote_ratio_and_belady_shield() {
    constexpr int L = 48, E = 128;
    RlsCachePolicy pol(L, E);

    // Build clear score separation: expert 1 hot, expert 2 warm, expert 3 cold.
    for (int t = 0; t < 30; ++t) {
        if (t % 3 == 0) {
            const int32_t ids[2] = {1, 2};
            pol.update_layer(0, ids, nullptr, 2);
        } else {
            const int32_t ids[1] = {1};
            pol.update_layer(0, ids, nullptr, 1);
        }
    }
    const double s1 = pol.score(0, 1);
    const double s2 = pol.score(0, 2);
    CHECK(s1 > s2 * 1.10);
    // Warm admission (1.10x) admits expert 1 over expert 2; verify promote_ratio >= 2.0 is stricter.
    const double ratio = s1 / s2;
    CHECK(pol.allows_admit(0, 1, 2, RlsCachePolicy::kDefaultAdmitRatio));
    CHECK(pol.allows_admit(0, 1, 2, ratio * 0.95));
    CHECK(!pol.allows_admit(0, 1, 2, std::max(RlsCachePolicy::kDefaultPromoteRatio, ratio * 1.05)));
    // Empty slot always admits regardless of ratio.
    CHECK(pol.allows_admit(0, 3, -1, RlsCachePolicy::kDefaultPromoteRatio));

    // Per-layer Belady Shield TTL accuracy: shield layer 0 experts {2, 17} with TTL=8.
    const int32_t shield[2] = {2, 17};
    pol.set_belady_shield(0, shield, 2, /*ttl_steps=*/8);
    CHECK(pol.layer_clock(0) == 0);
    CHECK(pol.is_protected(0, 2) && pol.is_protected(0, 17));
    CHECK(!pol.is_protected(0, 1) && !pol.is_protected(1, 2));

    // Tick layers 1..47 200 times each: layer 0's clock MUST NOT move and its shield MUST survive!
    for (int step = 0; step < 200; ++step)
        for (int l = 1; l < L; ++l) pol.advance_layer_clock(l, 1);
    CHECK(pol.layer_clock(0) == 0);
    CHECK(pol.layer_clock(1) == 200 && pol.layer_clock(47) == 200);
    CHECK(pol.is_protected(0, 2) && pol.is_protected(0, 17));
    // Shield blocks eviction of expert 2 even against much hotter expert 1.
    CHECK(!pol.allows_admit(0, 1, 2, RlsCachePolicy::kDefaultAdmitRatio));

    // Shorter TTL never shortens an existing shield deadline.
    pol.set_belady_shield(0, shield, 1, /*ttl_steps=*/2);
    CHECK(pol.protect_until(0, 2) == 8);

    // Tick layer 0 seven times: still protected at clock == 7.
    for (int t = 0; t < 7; ++t) {
        pol.advance_layer_clock(0, 1);
        CHECK(pol.is_protected(0, 2) && pol.is_protected(0, 17));
        CHECK(!pol.allows_admit(0, 1, 2, RlsCachePolicy::kDefaultAdmitRatio));
    }
    // 8th tick on layer 0 expires the TTL=8 shield exactly!
    pol.advance_layer_clock(0, 1);
    CHECK(pol.layer_clock(0) == 8);
    CHECK(!pol.is_protected(0, 2) && !pol.is_protected(0, 17));
    CHECK(pol.allows_admit(0, 1, 2, RlsCachePolicy::kDefaultAdmitRatio));

    // Reset clears scores, clocks, and shields cleanly.
    pol.set_belady_shield(0, shield, 2, 16);
    pol.reset();
    CHECK(pol.step(0) == 0 && pol.layer_clock(0) == 0 && !pol.is_protected(0, 2) && pol.score(0, 1) == 0.0);
}

void test_w1_2_rotated_positive_sampling() {
    constexpr int E = 512;
    // Sweep n_u in {0, 1, 31, 32, 33, 64, 128, 512} plus out-of-range bad IDs {-1, E, INT32_MAX}.
    {
        RlsCachePolicy sweep(1, E);
        const int nus[] = {0, 1, 31, 32, 33, 64, 128, 512};
        for (int nu : nus) {
            std::vector<int32_t> ids;
            ids.reserve((size_t) nu + 3);
            ids.push_back(-1);
            for (int i = 0; i < nu; ++i) ids.push_back(i);
            ids.push_back(E);
            ids.push_back(2147483647);
            sweep.update_layer(0, ids.data(), nullptr, (int) ids.size());
            const double* th = sweep.theta(0);
            CHECK(std::fabs((th[0] + th[1] + th[2]) - 1.0) < 1e-9);
            CHECK(is_spd_3x3(sweep.cov_p(0)));
        }
    }
    // W1-2 bias proof (seed 0x41A20001u): identical [0..31] weights, distinct [32..63] weights.
    // Unrotated [0..31] prefix sampling produces identical theta; rotated sampling must diverge > 1e-4.
    RlsCachePolicy pol_uniform(1, E), pol_hi_skew(1, E);
    Lcg rng{0x41A20001u};
    std::vector<int32_t> ids(64);
    std::vector<float> w_unif(64), w_skew(64);
    for (int i = 0; i < 64; ++i) ids[(size_t) i] = i;
    for (int step = 0; step < 48; ++step) {
        for (int i = 0; i < 32; ++i) {
            const float v = 0.004f + 0.001f * (float) (rng.next() % 5);
            w_unif[(size_t) i] = v;
            w_skew[(size_t) i] = v;
        }
        for (int i = 32; i < 64; ++i) {
            w_unif[(size_t) i] = 0.005f;
            w_skew[(size_t) i] = 0.95f + 0.01f * (float) (rng.next() % 5);
        }
        pol_uniform.update_layer(0, ids.data(), w_unif.data(), 64);
        pol_hi_skew.update_layer(0, ids.data(), w_skew.data(), 64);
    }
    const double* ta = pol_uniform.theta(0);
    const double* tb = pol_hi_skew.theta(0);
    const double diff = std::fabs(ta[0] - tb[0]) + std::fabs(ta[1] - tb[1]) + std::fabs(ta[2] - tb[2]);
    CHECK(diff > 1e-4);
    CHECK(std::fabs((tb[0] + tb[1] + tb[2]) - 1.0) < 1e-9);
    CHECK(is_spd_3x3(pol_hi_skew.cov_p(0)));
}

void test_r08_aged_domain_shift_soak() {
    constexpr int E = 512, C = 64, K = 8;
    RlsCachePolicy pol(1, E);
    Lcg rng{0x41A20001u};
    std::vector<int32_t> slots(C, -1);
    std::vector<int64_t> stamp(E, 0);
    int64_t tick = 0;
    auto run_step = [&](int base_lo) -> int {
        ++tick;
        int32_t ids[K];
        for (int i = 0; i < K; ++i) ids[i] = base_lo + (int32_t) (rng.next() % 64);
        pol.advance_layer_clock(0, 1);
        pol.update_layer(0, ids, nullptr, K);
        for (int i = 0; i < K; ++i) stamp[(size_t) ids[i]] = tick;
        int hits = 0;
        for (int i = 0; i < K; ++i) {
            const int32_t e = ids[i];
            if (std::find(slots.begin(), slots.end(), e) != slots.end()) {
                ++hits;
                continue;
            }
            int v = -1;
            for (int s = 0; s < C; ++s) {
                if (slots[(size_t) s] < 0) { v = s; break; }
                if (stamp[(size_t) slots[(size_t) s]] == tick) continue;
                if (v < 0 || pol.score(0, slots[(size_t) s]) < pol.score(0, slots[(size_t) v])) v = s;
            }
            if (v >= 0 && pol.allows_admit(0, e, slots[(size_t) v], RlsCachePolicy::kDefaultAdmitRatio, /*pre_touch=*/true))
                slots[(size_t) v] = e;
        }
        return hits;
    };
    for (int t = 0; t < 1000; ++t) {
        (void) run_step(0);
        if ((t & 63) == 0) CHECK(is_spd_3x3(pol.cov_p(0)));
    }
    int b_hits_win = 0, b_lookups_win = 0;
    for (int t = 0; t < 1000; ++t) {
        const int h = run_step(64);
        if (t >= 120 && t < 240) {
            b_hits_win += h;
            b_lookups_win += K;
        }
        if ((t & 63) == 0) CHECK(is_spd_3x3(pol.cov_p(0)));
    }
    const double hit_rate = (double) b_hits_win / (double) b_lookups_win;
    CHECK(hit_rate >= 0.75);
}

void test_w4_c3a_pre_touch_anti_thrash() {
    constexpr int E = 64;
    RlsCachePolicy pol(1, E);
    // Warm resident B=1 at step 0; let B decay one step via expert 3; then unseen 1st-touch miss A=2 at step 2.
    const int32_t b[1] = {1}, other[1] = {3}, a[1] = {2};
    pol.update_layer(0, b, nullptr, 1);
    pol.update_layer(0, other, nullptr, 1);
    pol.update_layer(0, a, nullptr, 1);
    // Legacy post-touch allows_admit(pre_touch=false) sees A boosted above decayed B; pre_touch=true blocks 1st-touch thrash!
    CHECK(pol.allows_admit(0, 2, 1, RlsCachePolicy::kDefaultAdmitRatio, /*pre_touch=*/false));
    CHECK(!pol.allows_admit(0, 2, 1, RlsCachePolicy::kDefaultAdmitRatio, /*pre_touch=*/true));
    CHECK(pol.score_before(0, 2) == 0.0 && pol.score_before(0, 1) > 0.0);
    // Cold untouched victim (expert 9, score_before == 0.0) always admits immediately under pre_touch=true.
    CHECK(pol.allows_admit(0, 2, 9, RlsCachePolicy::kDefaultAdmitRatio, /*pre_touch=*/true));
    // 2nd touch of A at step 3 (while B decayed further) allows pre_touch admission fairly.
    pol.update_layer(0, a, nullptr, 1);
    CHECK(pol.allows_admit(0, 2, 1, RlsCachePolicy::kDefaultAdmitRatio, /*pre_touch=*/true));
    // reset() zeroes prev_score_ cleanly and admits at step <= 1.
    pol.reset();
    CHECK(pol.score_before(0, 1) == 0.0 && pol.score_before(0, 2) == 0.0);
    pol.update_layer(0, b, nullptr, 1);
    CHECK(pol.allows_admit(0, 2, 1, RlsCachePolicy::kDefaultAdmitRatio, /*pre_touch=*/true));
}

void test_lazy_decay_renorm_parity() {
    constexpr int L = 2, E = 64, kSteps = 3700;
    struct EagerRef {
        int L = 0, E = 0;
        double ewma = RlsCachePolicy::kEwmaGamma;
        std::vector<double> ff, fs, fw, sc, prev, cf, cs, cw, scale, th, P;
        std::vector<int64_t> step;
        static void reset_tp(double* t, double* p) {
            t[0] = 0.30; t[1] = 0.55; t[2] = 0.15;
            for (int i = 0; i < 9; ++i) p[i] = 0.0;
            p[0] = p[4] = p[8] = 1.0 / 3.0;
        }
        EagerRef(int l, int e) : L(l), E(e), ff((size_t) l * e), fs((size_t) l * e), fw((size_t) l * e),
            sc((size_t) l * e), prev((size_t) l * e), cf((size_t) l), cs((size_t) l), cw((size_t) l),
            scale((size_t) l), th((size_t) l * 3), P((size_t) l * 9), step((size_t) l) {
            for (int i = 0; i < L; ++i) reset_tp(&th[(size_t) i * 3], &P[(size_t) i * 9]);
        }
        void reset_layer(int layer) {
            const size_t l = (size_t) layer, off = l * (size_t) E;
            std::fill_n(ff.data() + off, (size_t) E, 0.0);
            std::fill_n(fs.data() + off, (size_t) E, 0.0);
            std::fill_n(fw.data() + off, (size_t) E, 0.0);
            std::fill_n(sc.data() + off, (size_t) E, 0.0);
            std::fill_n(prev.data() + off, (size_t) E, 0.0);
            cf[l] = cs[l] = cw[l] = scale[l] = 0.0;
            step[l] = 0;
            reset_tp(&th[l * 3], &P[l * 9]);
        }
        void update_layer(int layer, const int32_t* experts, const float* weights, int n) {
            const size_t l = (size_t) layer, off = l * (size_t) E;
            double* f = ff.data() + off;
            double* s = fs.data() + off;
            double* w = fw.data() + off;
            double* so = sc.data() + off;
            double* t = th.data() + l * 3;
            double* p = P.data() + l * 9;
            std::copy_n(so, (size_t) E, prev.data() + off);
            std::vector<int32_t> ue;
            std::vector<double> uw;
            if (experts && n > 0) {
                for (int i = 0; i < n; ++i) {
                    const int32_t e = experts[i];
                    if (e < 0 || e >= E) continue;
                    const double wi = (weights && std::isfinite(weights[i]) && weights[i] > 0.0f) ? (double) weights[i] : 0.0;
                    bool seen = false;
                    for (size_t j = 0; j < ue.size(); ++j)
                        if (ue[j] == e) { if (weights) uw[j] += wi; seen = true; break; }
                    if (!seen) { ue.push_back(e); uw.push_back(wi); }
                }
            }
            const int nu = (int) ue.size();
            const int64_t st = step[l];
            if (st > 0) {
                const double inv_lam = 1.0 / RlsCachePolicy::kForgetLambda;
                for (int i = 0; i < 9; ++i) p[i] *= inv_lam;
                const double tr0 = p[0] + p[4] + p[8];
                if (!std::isfinite(tr0) || tr0 <= 0.0) reset_tp(t, p);
                else if (tr0 > RlsCachePolicy::kTraceCap) {
                    const double sf = RlsCachePolicy::kTraceCap / tr0;
                    for (int i = 0; i < 9; ++i) p[i] *= sf;
                }
                const double icf = 1.0 / (cf[l] > 1e-6 ? cf[l] : 1e-6);
                const double ics = 1.0 / (cs[l] > 1e-6 ? cs[l] : 1e-6);
                const double icw = 1.0 / (cw[l] > 1e-6 ? cw[l] : 1e-6);
                int32_t upd[40]; int n_upd = 0;
                if (nu <= 32) { for (int i = 0; i < nu; ++i) upd[n_upd++] = ue[(size_t) i]; }
                else {
                    const size_t rot = (size_t) (st % (int64_t) nu);
                    for (int k = 0; k < 32; ++k) upd[n_upd++] = ue[(((size_t) k * (size_t) nu) / 32u + rot) % (size_t) nu];
                }
                const int n_pos = n_upd;
                for (int neg = 0; neg < 4 && n_upd < 40; ++neg) {
                    const int32_t cand = (int32_t) ((st * 13LL + (int64_t) neg * 29LL) % (int64_t) E);
                    bool pos = false;
                    for (int i = 0; i < nu && !pos; ++i) pos = (ue[(size_t) i] == cand);
                    if (!pos) upd[n_upd++] = cand;
                }
                for (int ui = 0; ui < n_upd; ++ui) {
                    const int32_t e = upd[ui];
                    const double y = ui < n_pos ? 1.0 : 0.0;
                    const double x[3] = {f[e] * icf, s[e] * ics, w[e] * icw};
                    if (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < 1e-12) continue;
                    const double Px[3] = {p[0] * x[0] + p[1] * x[1] + p[2] * x[2],
                                          p[3] * x[0] + p[4] * x[1] + p[5] * x[2],
                                          p[6] * x[0] + p[7] * x[1] + p[8] * x[2]};
                    const double xPx = x[0] * Px[0] + x[1] * Px[1] + x[2] * Px[2];
                    const double inv_d = 1.0 / (1.0 + (xPx > 0.0 ? xPx : 0.0));
                    const double k[3] = {Px[0] * inv_d, Px[1] * inv_d, Px[2] * inv_d};
                    const double err = y - (t[0] * x[0] + t[1] * x[1] + t[2] * x[2]);
                    double sth = 0.0;
                    for (int a = 0; a < 3; ++a) { t[a] = std::clamp(t[a] + k[a] * err, RlsCachePolicy::kThetaMin, RlsCachePolicy::kThetaMax); sth += t[a]; }
                    if (sth > 1e-9) { const double is = 1.0 / sth; t[0] *= is; t[1] *= is; t[2] *= is; }
                    double A[9], AP[9], Pn[9];
                    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) A[a * 3 + b] = (a == b ? 1.0 : 0.0) - k[a] * x[b];
                    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) AP[a * 3 + b] = A[a * 3] * p[b] + A[a * 3 + 1] * p[3 + b] + A[a * 3 + 2] * p[6 + b];
                    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Pn[a * 3 + b] = AP[a * 3] * A[b * 3] + AP[a * 3 + 1] * A[b * 3 + 1] + AP[a * 3 + 2] * A[b * 3 + 2] + k[a] * k[b];
                    for (int a = 0; a < 3; ++a) {
                        for (int b = a; b < 3; ++b) p[a * 3 + b] = p[b * 3 + a] = 0.5 * (Pn[a * 3 + b] + Pn[b * 3 + a]);
                        if (p[a * 3 + a] < RlsCachePolicy::kDiagFloor) p[a * 3 + a] = RlsCachePolicy::kDiagFloor;
                    }
                }
                const double tr = p[0] + p[4] + p[8];
                if (tr > RlsCachePolicy::kTraceCap) { const double sf = RlsCachePolicy::kTraceCap / tr; for (int i = 0; i < 9; ++i) p[i] *= sf; }
                for (int a = 0; a < 3; ++a) if (p[a * 3 + a] < RlsCachePolicy::kDiagFloor) p[a * 3 + a] = RlsCachePolicy::kDiagFloor;
            }
            for (int e = 0; e < E; ++e) { f[e] *= RlsCachePolicy::kGammaFast; s[e] *= RlsCachePolicy::kGammaSlow; w[e] *= RlsCachePolicy::kGammaWeight; }
            const double def_w = nu > 0 ? 1.0 / (double) nu : 0.0;
            for (int i = 0; i < nu; ++i) {
                const int32_t e = ue[(size_t) i];
                const double wi = weights ? uw[(size_t) i] : def_w;
                f[e] += 1.0 - RlsCachePolicy::kGammaFast;
                s[e] += 1.0 - RlsCachePolicy::kGammaSlow;
                w[e] += (1.0 - RlsCachePolicy::kGammaWeight) * wi;
            }
            cf[l] = cf[l] * RlsCachePolicy::kGammaFast + (1.0 - RlsCachePolicy::kGammaFast);
            cs[l] = cs[l] * RlsCachePolicy::kGammaSlow + (1.0 - RlsCachePolicy::kGammaSlow);
            cw[l] = cw[l] * RlsCachePolicy::kGammaWeight + (1.0 - RlsCachePolicy::kGammaWeight);
            scale[l] = scale[l] * ewma + 1.0;
            step[l] = st + 1;
            const double a0 = scale[l] * t[0] / (cf[l] > 1e-6 ? cf[l] : 1e-6);
            const double a1 = scale[l] * t[1] / (cs[l] > 1e-6 ? cs[l] : 1e-6);
            const double a2 = scale[l] * t[2] / (cw[l] > 1e-6 ? cw[l] : 1e-6);
            for (int e = 0; e < E; ++e) so[e] = a0 * f[e] + a1 * s[e] + a2 * w[e];
        }
        double score(int layer, int e) const { return sc[(size_t) layer * (size_t) E + (size_t) e]; }
        double score_before(int layer, int e) const { return prev[(size_t) layer * (size_t) E + (size_t) e]; }
        bool allows_admit(int layer, int in, int v, double ratio, bool pre_touch) const {
            if (v < 0) return true;
            if (pre_touch) {
                if (step[(size_t) layer] <= 1) return true;
                const double pv = score_before(layer, v);
                return pv <= 0.0 || score_before(layer, in) > pv * ratio;
            }
            if (step[(size_t) layer] == 0) return true;
            return score(layer, in) > score(layer, v) * ratio;
        }
    };

    RlsCachePolicy pol(L, E);
    EagerRef ref(L, E);
    Lcg rng{0x9e3779b97f4a7c15ull};
    double max_sc_err = 0.0, max_prev_err = 0.0, max_th_err = 0.0, max_p_err = 0.0;
    int64_t subnormals = 0;
    for (int t = 0; t < kSteps; ++t) {
        if (t == 700) {
            pol.reset_layer(1);
            ref.reset_layer(1);
            for (int e = 0; e < E; ++e) {
                CHECK(pol.score(1, e) == 0.0 && pol.score_before(1, e) == 0.0);
                CHECK(std::fabs(pol.score(0, e) - ref.score(0, e)) < 1e-11);
                CHECK(std::fabs(pol.score_before(0, e) - ref.score_before(0, e)) < 1e-11);
            }
        }
        for (int l = 0; l < L; ++l) {
            // Exercise empty updates at t=0, t=1 (layer 1) and right on exact renorm boundary t=516 (0.8^516 < 1e-50).
            if ((t == 0 && l == 1) || (t == 1 && l == 1) || (t == 516 && l == 1)) {
                pol.update_layer(l, nullptr, nullptr, 0);
                ref.update_layer(l, nullptr, nullptr, 0);
            } else if ((t % 127) == 5 && l == 0) {
                // Exercise n_u > 32 stride-rotation parity (40 unique experts).
                int32_t wide_ids[40];
                float wide_w[40];
                for (int i = 0; i < 40; ++i) {
                    wide_ids[i] = i;
                    wide_w[i] = 0.01f + 0.002f * (float) ((i + t) % 13);
                }
                pol.update_layer(l, wide_ids, wide_w, 40);
                ref.update_layer(l, wide_ids, wide_w, 40);
            } else {
                int32_t ids[10];
                float w[10];
                float wsum = 0.0f;
                // Keep expert 56 touched once at t=0 (and untouched across 7 renorms to exercise <1e-250 flush); [57..63] never touched.
                const int pool_n = (t == 0) ? 57 : 52;
                for (int i = 0; i < 8; ++i) {
                    ids[i] = (t == 0 && i == 7) ? 56 : (int32_t) (rng.next() % (uint32_t) pool_n);
                    w[i] = 0.05f + 0.02f * (float) (rng.next() % 50);
                    wsum += w[i];
                }
                ids[8] = ids[0];
                w[8] = 0.03f;
                ids[9] = -1;
                w[9] = 0.0f;
                for (int i = 0; i < 9; ++i) w[i] /= (wsum + 0.03f);
                const bool use_w = (t % 2) == 1;
                pol.update_layer(l, ids, use_w ? w : nullptr, 10);
                ref.update_layer(l, ids, use_w ? w : nullptr, 10);
            }
            const double* pt = pol.theta(l);
            const double* pp = pol.cov_p(l);
            for (int a = 0; a < 3; ++a) max_th_err = std::max(max_th_err, std::fabs(pt[a] - ref.th[(size_t) l * 3 + a]));
            for (int a = 0; a < 9; ++a) max_p_err = std::max(max_p_err, std::fabs(pp[a] - ref.P[(size_t) l * 9 + a]));
            if ((t & 63) == 0 || t == 516 || t == 1032) CHECK(is_spd_3x3(pp));
            for (int e = 0; e < E; ++e) {
                const double ps = pol.score(l, e), pb = pol.score_before(l, e);
                if (std::fpclassify(ps) == FP_SUBNORMAL || std::fpclassify(pb) == FP_SUBNORMAL) ++subnormals;
                max_sc_err = std::max(max_sc_err, std::fabs(ps - ref.score(l, e)));
                max_prev_err = std::max(max_prev_err, std::fabs(pb - ref.score_before(l, e)));
            }
            // Spot-check allows_admit(pre_touch=false/true) parity on renorm boundaries and periodic steps.
            if ((t & 63) == 0 || t == 515 || t == 516 || t == 517 || t == 1032) {
                for (bool pt_flag : {false, true}) {
                    for (int in_e : {0, 17, 56, 60}) {
                        for (int v_e : {1, 25, 56, 61}) {
                            const double s_in = pt_flag ? ref.score_before(l, in_e) : ref.score(l, in_e);
                            const double s_v = pt_flag ? ref.score_before(l, v_e) : ref.score(l, v_e);
                            if (std::fabs(s_in - s_v * RlsCachePolicy::kDefaultAdmitRatio) > 1e-9)
                                CHECK(pol.allows_admit(l, in_e, v_e, RlsCachePolicy::kDefaultAdmitRatio, pt_flag) ==
                                      ref.allows_admit(l, in_e, v_e, RlsCachePolicy::kDefaultAdmitRatio, pt_flag));
                        }
                    }
                }
            }
        }
    }
    // Verify NaN / +/-Inf / negative weights are sanitized cleanly without corrupting scores, P, or hysteresis.
    {
        RlsCachePolicy bad_pol(1, 16);
        const int32_t bad_ids[4] = {1, 2, 3, 4};
        const float bad_w[4] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(), -10.0f};
        bad_pol.update_layer(0, bad_ids, bad_w, 4);
        const int32_t ok_ids[2] = {1, 5};
        const float ok_w[2] = {0.5f, 0.5f};
        bad_pol.update_layer(0, ok_ids, ok_w, 2);
        for (int e = 0; e < 16; ++e) {
            CHECK(std::isfinite(bad_pol.score(0, e)) && bad_pol.score(0, e) >= 0.0);
            CHECK(std::isfinite(bad_pol.score_before(0, e)) && bad_pol.score_before(0, e) >= 0.0);
        }
        CHECK(is_spd_3x3(bad_pol.cov_p(0)));
        CHECK(!bad_pol.allows_admit(0, 4, 1, RlsCachePolicy::kDefaultAdmitRatio, false));
    }
    std::printf("rls_cache_policy_test: %d-step lazy-decay renorm parity max_score=%.3e max_before=%.3e max_th=%.3e max_P=%.3e subnormals=%lld\n",
                kSteps, max_sc_err, max_prev_err, max_th_err, max_p_err, (long long) subnormals);
    CHECK(max_sc_err < 1e-11);
    CHECK(max_prev_err < 1e-11);
    CHECK(max_th_err < 1e-11);
    CHECK(max_p_err < 1e-11);
    CHECK(subnormals == 0);
}

}  // namespace

int main() {
    test_exact_step_equations();
    test_joseph_psd_5000_steps();
    test_regime_shift_belady_trace();
    test_promote_ratio_and_belady_shield();
    test_w1_2_rotated_positive_sampling();
    test_w4_c3a_pre_touch_anti_thrash();
    test_r08_aged_domain_shift_soak();
    test_lazy_decay_renorm_parity();
    std::printf("rls_cache_policy_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
