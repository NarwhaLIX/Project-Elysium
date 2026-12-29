// tests/spec/leaf_shedding_mc_test.cpp - W6-02b SSD-only leaf shedding (S3-07) & W6-02a verify helpers tests:
// (1) 50K Monte Carlo D_TV < 0.010 with forced mid-verify SSD leaf shedding (Leviathan & Gumbel-Max);
// (2) S3-07 RAM/VRAM/Peer non-shedding, root 0 & forced-grammar protection, parent-preserved & non-renumbering;
// (3) Exact M=1 == M=4 == M=8 trajectory lockstep under position-keyed Gumbel-Max with forced mid-verify shedding;
// (4) W6-02a 3-tier survival-ranked SSD miss sort, root lookahead row selector, and 64-entry SpecQuarantineRing.
#include "basalt/spec/leaf_shedding.hpp"

#include "../../src/kernels/cuda/gumbel_fgs.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::spec;
using basalt::kernels::gumbel_fgs_pick;
using basalt::kernels::gumbel_splitmix64;

int g_fail = 0;
void check(bool ok, const std::string& msg) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str());
    if (!ok) ++g_fail;
}

constexpr int kV = 6;

// Non-uniform Markov transition matrix P[prev][next] (exact target) and mismatched draft Q[prev][next].
void build_markov_tables(double P[kV][kV], double Q[kV][kV]) {
    const double raw_p[kV][kV] = {
        {0.34, 0.24, 0.16, 0.12, 0.09, 0.05},
        {0.11, 0.37, 0.21, 0.14, 0.10, 0.07},
        {0.18, 0.10, 0.32, 0.19, 0.13, 0.08},
        {0.08, 0.17, 0.14, 0.35, 0.16, 0.10},
        {0.13, 0.09, 0.22, 0.11, 0.31, 0.14},
        {0.25, 0.15, 0.12, 0.10, 0.12, 0.26},
    };
    const double raw_q[kV][kV] = {
        {0.22, 0.33, 0.15, 0.14, 0.08, 0.08},
        {0.19, 0.25, 0.26, 0.12, 0.11, 0.07},
        {0.14, 0.18, 0.24, 0.21, 0.12, 0.11},
        {0.15, 0.12, 0.20, 0.26, 0.18, 0.09},
        {0.17, 0.14, 0.16, 0.16, 0.22, 0.15},
        {0.18, 0.21, 0.16, 0.14, 0.14, 0.17},
    };
    for (int i = 0; i < kV; ++i) {
        double sp = 0.0, sq = 0.0;
        for (int j = 0; j < kV; ++j) { sp += raw_p[i][j]; sq += raw_q[i][j]; }
        for (int j = 0; j < kV; ++j) { P[i][j] = raw_p[i][j] / sp; Q[i][j] = raw_q[i][j] / sq; }
    }
}

int sample_cat(const double* probs, int n, std::mt19937_64& rng) {
    const double u = std::generate_canonical<double, 53>(rng);
    double c = 0.0;
    for (int i = 0; i < n; ++i) { c += probs[i]; if (u < c) return i; }
    return n - 1;
}

double compute_dtv(const double* emp, const double* ref, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::fabs(emp[i] - ref[i]);
    return 0.5 * s;
}

// Simulate F_{<=u}-measurable mid-verify SSD leaf shedding across L layers with adversarial draft-dependent routing:
// token t's routed experts and SSD tier depend directly on draft[0..t] (odd draft[t] hits SSD 65% vs even 5%).
uint32_t run_forced_mid_verify_shed(const int32_t* draft, int T, int n_layers, int top_k, double budget,
                                    uint64_t route_seed, const float* surv_probs, int& total_shed_out) {
    LeafShedState st{};
    st.init_chain(T, surv_probs, 0u);
    const LeafShedConfig cfg{n_layers, budget, 0.5};
    std::vector<int32_t> tok_exp((size_t) T * (size_t) top_k, 0);
    std::vector<uint8_t> tok_tier((size_t) T * (size_t) top_k, kTierVram);

    for (int l = 0; l < n_layers; ++l) {
        uint64_t prefix_h = route_seed ^ ((uint64_t) l * 0x9E3779B97F4A7C15ULL);
        for (int t = 0; t < T; ++t) {
            prefix_h = gumbel_splitmix64(prefix_h ^ ((uint64_t) draft[t] + 0xA5A5A5A5ULL) ^ ((uint64_t) t << 32));
            const uint32_t ssd_pct = (t == 0) ? 0u : ((draft[t] & 1) ? 65u : 5u);
            for (int k = 0; k < top_k; ++k) {
                const uint64_t h = gumbel_splitmix64(prefix_h ^ (uint64_t) k);
                tok_exp[(size_t) t * (size_t) top_k + (size_t) k] = (int32_t) (h % 64u);
                const uint32_t r = (uint32_t) ((h >> 16) % 100u);
                tok_tier[(size_t) t * (size_t) top_k + (size_t) k] = (r < ssd_pct) ? kTierSsd : kTierRam;
            }
        }
        (void) shed_ssd_leaves(st, cfg, l, tok_exp.data(), tok_tier.data(), top_k);
    }
    total_shed_out += st.shed_count;
    return st.active_mask;
}

// Unconditional Leviathan maximal coupling draw for parent row u (exact marginal P regardless of whether u+1 is shed).
int32_t leviathan_pick(const double* pu, const double* qu, int32_t d, std::mt19937_64& rng) {
    const double alpha = (qu[d] > 0.0) ? std::min(1.0, pu[d] / qu[d]) : 1.0;
    if (std::generate_canonical<double, 53>(rng) < alpha) return d;
    double res[kV]{}, z = 0.0;
    for (int v = 0; v < kV; ++v) { res[v] = std::max(0.0, pu[v] - qu[v]); z += res[v]; }
    for (int v = 0; v < kV; ++v) res[v] = (z > 0.0) ? (res[v] / z) : pu[v];
    return sample_cat(res, kV, rng);
}

void test_mc_50k_dtv_leviathan_and_gumbel() {
    double P[kV][kV]{}, Q[kV][kV]{};
    build_markov_tables(P, Q);

    // Exact analytical marginals of a 4-step Markov rollout starting from anchor x0 = 0.
    constexpr int kSteps = 4;
    constexpr int kTrials = 50000;
    constexpr int kWin = 5;
    double exact_marg[kSteps][kV]{};
    for (int v = 0; v < kV; ++v) exact_marg[0][v] = P[0][v];
    for (int s = 1; s < kSteps; ++s)
        for (int u = 0; u < kV; ++u)
            for (int v = 0; v < kV; ++v) exact_marg[s][v] += exact_marg[s - 1][u] * P[u][v];

    const float surv[kWin] = {1.0f, 0.72f, 0.45f, 0.25f, 0.12f};
    const int ids[kV] = {0, 1, 2, 3, 4, 5};

    // 1. 50K Monte Carlo: Unconditional Leviathan + adversarial draft-dependent SSD shedding + parent_preserved_accept.
    {
        std::mt19937_64 rng(0x501EA71AULL);
        uint64_t counts[kSteps][kV]{};
        int total_shed = 0, shed_windows = 0, total_windows = 0, multi_acc = 0;
        for (int ep = 0; ep < kTrials; ++ep) {
            int pos = 0;
            int32_t cur = 0;
            while (pos < kSteps) {
                const int T = std::min(kWin, kSteps - pos + 1);
                int32_t draft[kWin]{}, picks[kWin]{}, emitted[kWin]{};
                draft[0] = cur;
                for (int u = 1; u < T; ++u) draft[u] = sample_cat(Q[draft[u - 1]], kV, rng);

                const int prev_shed = total_shed;
                const uint32_t mask = run_forced_mid_verify_shed(
                    draft, T, 8, 4, 10.0, ((uint64_t) ep << 8) ^ (uint64_t) pos ^ 0x1111ULL, surv, total_shed);
                ++total_windows;
                if (total_shed > prev_shed) ++shed_windows;

                // Unconditional Leviathan draw at every surviving parent u (sentinel -999 on shed nodes), then
                // production parent_preserved_accept().
                for (int u = 0; u < T; ++u) {
                    if (((mask >> u) & 1u) == 0u) { picks[u] = -999; continue; }
                    picks[u] = (u + 1 < T) ? leviathan_pick(P[draft[u]], Q[draft[u]], draft[u + 1], rng)
                                           : sample_cat(P[draft[u]], kV, rng);
                }
                const int n_emit = parent_preserved_accept(draft, picks, T, mask, emitted);
                if (n_emit > 1) ++multi_acc;
                for (int i = 0; i < n_emit && pos < kSteps; ++i) {
                    counts[pos][emitted[i]]++;
                    cur = emitted[i];
                    ++pos;
                }
            }
        }
        double max_dtv = 0.0;
        for (int s = 0; s < kSteps; ++s) {
            double emp[kV]{};
            for (int v = 0; v < kV; ++v) emp[v] = (double) counts[s][v] / (double) kTrials;
            max_dtv = std::max(max_dtv, compute_dtv(emp, exact_marg[s], kV));
        }
        std::printf("  Leviathan 50K MC w/ forced SSD shedding: max_D_TV=%.6f (shed_windows=%d/%d, multi_accepts=%d, shed_leaves=%d)\n",
                    max_dtv, shed_windows, total_windows, multi_acc, total_shed);
        check(max_dtv < 0.010 && shed_windows > total_windows / 4 && multi_acc > 10000 && total_shed > 0,
              "50K MC Leviathan + forced mid-verify SSD leaf shedding: D_TV < 0.010");
    }

    // 2. 50K Monte Carlo: Gumbel-Max + shed_ssd_leaves + parent_preserved_accept.
    {
        std::mt19937_64 rng(0x60BBE150ULL);
        uint64_t counts[kSteps][kV]{};
        int total_shed = 0, shed_windows = 0, total_windows = 0, multi_acc = 0;
        for (int ep = 0; ep < kTrials; ++ep) {
            const uint64_t seed = gumbel_splitmix64((uint64_t) ep + 0x9988776655ULL);
            int pos = 0;
            int32_t cur = 0;
            while (pos < kSteps) {
                const int T = std::min(kWin, kSteps - pos + 1);
                int32_t draft[kWin]{}, picks[kWin]{}, accepted[kWin]{};
                draft[0] = cur;
                for (int u = 1; u < T; ++u) draft[u] = sample_cat(Q[draft[u - 1]], kV, rng);

                const int prev_shed = total_shed;
                const uint32_t mask = run_forced_mid_verify_shed(
                    draft, T, 8, 4, 10.0, ((uint64_t) ep << 8) ^ (uint64_t) pos ^ 0x2222ULL, surv, total_shed);
                ++total_windows;
                if (total_shed > prev_shed) ++shed_windows;

                // Only surviving nodes run target Gumbel-Max; shed nodes get sentinel -999 (must never be read!).
                for (int u = 0; u < T; ++u) {
                    if ((mask >> u) & 1u) picks[u] = gumbel_fgs_pick(ids, P[draft[u]], kV, seed, (uint64_t) (pos + u));
                    else picks[u] = -999;
                }
                const int keep = parent_preserved_accept(draft, picks, T, mask, accepted);
                if (keep > 1) ++multi_acc;
                for (int i = 0; i < keep && pos < kSteps; ++i) {
                    counts[pos][accepted[i]]++;
                    cur = accepted[i];
                    ++pos;
                }
            }
        }
        double max_dtv = 0.0;
        for (int s = 0; s < kSteps; ++s) {
            double emp[kV]{};
            for (int v = 0; v < kV; ++v) emp[v] = (double) counts[s][v] / (double) kTrials;
            max_dtv = std::max(max_dtv, compute_dtv(emp, exact_marg[s], kV));
        }
        std::printf("  Gumbel-Max 50K MC w/ forced SSD shedding: max_D_TV=%.6f (shed_windows=%d/%d, multi_accepts=%d, shed_leaves=%d)\n",
                    max_dtv, shed_windows, total_windows, multi_acc, total_shed);
        check(max_dtv < 0.010 && shed_windows > total_windows / 4 && multi_acc > 10000 && total_shed > 0,
              "50K MC Gumbel-Max + shed_ssd_leaves + parent_preserved_accept: D_TV < 0.010");
    }
}

void test_s3_07_invariants_and_tree_non_renumbering() {
    constexpr int T = 6, K = 4, L = 48;
    const float low_surv[T] = {1.0f, 0.0001f, 0.0001f, 0.0001f, 0.0001f, 0.0001f};
    std::vector<int32_t> exps((size_t) T * K);
    for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) exps[(size_t) t * K + k] = t * 10 + k;

    // 1. S3-07: RAM (1), VRAM (0), Peer (3), Dropped (255) NEVER shed even with budget_misses == 0.0!
    for (uint8_t tier : {kTierVram, kTierRam, kTierPeer, kTierDropped}) {
        LeafShedState st{};
        init_chain(st, T, low_surv, 0u);
        std::vector<uint8_t> tiers((size_t) T * K, tier);
        for (int l = 0; l < L; ++l)
            (void) shed_ssd_leaves(st, {L, 0.0, 0.5}, l, exps.data(), tiers.data(), K);
        check(st.active_mask == ((1u << T) - 1u) && st.shed_count == 0,
              "S3-07 non-SSD tier=" + std::to_string((int) tier) + " NEVER shed (budget=0.0, 48 layers)");
    }

    // 2. SSD leaf whose SSD experts are ALL shared with active root 0 has delta_miss == 0 -> NEVER shed.
    {
        LeafShedState st{};
        st.init_chain(3, low_surv, 0u);
        int32_t shared_exp[3 * 2] = {7, 9, 7, 9, 7, 9};
        uint8_t shared_tier[3 * 2] = {kTierSsd, kTierSsd, kTierSsd, kTierSsd, kTierSsd, kTierSsd};
        const uint32_t m = shed_ssd_leaves(st, {L, 0.0, 0.5}, 0, shared_exp, shared_tier, 2);
        check(m == 0x7u && st.shed_count == 0, "S3-07 zero-delta shared SSD leaf NOT shed");
    }

    // 3. Root 0 NEVER shed even when every root expert is SSD and budget == 0.0; leaves with unique SSD ARE shed.
    {
        LeafShedState st{};
        st.init_chain(T, low_surv, 0u);
        std::vector<uint8_t> ssd((size_t) T * K, kTierSsd);
        const uint32_t m = shed_ssd_leaves(st, {L, 0.0, 0.5}, 0, exps.data(), ssd.data(), K);
        check(m == 1u && st.shed_count == T - 1, "Root 0 NEVER shed while unprotected SSD leaves shed cleanly");
    }

    // 4. Forced-grammar nodes AND all their ancestors NEVER shed; unprotected sibling subtree shed w/o renumbering!
    // Tree: 0 -> 1 -> 3 (node 3 forced-grammar!), 0 -> 2 -> 4 (unprotected SSD), 1 -> 5 (unprotected SSD).
    {
        const int32_t parents[6] = {-1, 0, 0, 1, 2, 1};
        const float probs[6] = {1.0f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f};
        const uint32_t forced_grammar_mask = (1u << 3);   // protects node 3 -> closes upward to 1 and 0!
        LeafShedState st{};
        init_tree(st, 6, parents, probs, forced_grammar_mask);
        check(st.protected_mask == ((1u << 0) | (1u << 1) | (1u << 3)),
              "init_tree closes forced_grammar_mask upward to ancestors {0,1,3}");

        std::vector<uint8_t> ssd((size_t) 6 * K, kTierSsd);
        const uint32_t m = shed_ssd_leaves(st, {L, 0.0, 0.5}, 0, exps.data(), ssd.data(), K);
        // Slots 2, 4, 5 shed; slots 0, 1, 3 stay at their exact original bit indices (never renumbered!).
        const uint32_t expect = (1u << 0) | (1u << 1) | (1u << 3);
        check(m == expect && st.shed_count == 3 && st.parent[3] == 1 && st.parent[1] == 0,
              "Protected forced-grammar path {0,1,3} NEVER shed; sibling {2,4,5} shed w/o slot renumbering");
    }

    // 5. Parent-preserved boundary: child u+1 matches target_picks[u], child u+1 was shed -> parent u stays active,
    //    emits target_picks[u] as bonus token and stops at keep = u + 1.
    {
        const int32_t draft[5] = {10, 20, 30, 40, 50};
        const int32_t picks[5] = {20, 30, -999, -999, -999};   // nodes 2,3,4 shed
        const uint32_t active_mask = (1u << 0) | (1u << 1);    // parent 1 active, child 2 shed
        int32_t acc[5]{};
        const int keep = parent_preserved_accept(draft, picks, 5, active_mask, acc);
        check(keep == 2 && acc[0] == 20 && acc[1] == 30,
              "parent_preserved_accept keeps active parent u=1 bonus pick when matched child u+1=2 was shed");
    }
}

void test_m1_m4_m8_trajectory_lockstep() {
    double P[kV][kV]{}, Q[kV][kV]{};
    build_markov_tables(P, Q);
    const int ids[kV] = {0, 1, 2, 3, 4, 5};
    constexpr int kSeeds = 64, kLen = 64;

    // Context-dependent target probability distribution p(· | hist_hash, pos) to test true stateful trajectories.
    auto target_probs = [&](uint64_t hist_hash, int pos, double out[kV]) {
        const int base = (int) (hist_hash % (uint64_t) kV);
        const int alt = (int) ((hist_hash / (uint64_t) kV + (uint64_t) pos) % (uint64_t) kV);
        double s = 0.0;
        for (int v = 0; v < kV; ++v) {
            out[v] = 0.65 * P[base][v] + 0.35 * P[alt][v];
            s += out[v];
        }
        for (int v = 0; v < kV; ++v) out[v] /= s;
    };

    auto rollout = [&](uint64_t seed, int M, int& shed_sum) -> std::vector<int32_t> {
        std::vector<int32_t> seq;
        seq.reserve(kLen);
        std::mt19937_64 drng(seed ^ ((uint64_t) M * 0xD1B54A32D192ED03ULL));
        uint64_t h = 0x123456789ABCDEF0ULL;
        int32_t cur = 0;
        const float surv[8] = {1.0f, 0.80f, 0.60f, 0.42f, 0.28f, 0.18f, 0.11f, 0.06f};

        while ((int) seq.size() < kLen) {
            const int rem = kLen - (int) seq.size();
            const int T = std::min(M, rem);
            int32_t draft[8]{}, picks[8]{}, acc[8]{};
            uint64_t h_at[8]{};
            draft[0] = cur;
            h_at[0] = h;
            for (int u = 1; u < T; ++u) {
                draft[u] = sample_cat(Q[draft[u - 1]], kV, drng);
                h_at[u] = gumbel_splitmix64(h_at[u - 1] ^ (uint64_t) (draft[u] + 1));
            }
            uint32_t mask = (1u << T) - 1u;
            if (T > 1) {
                mask = run_forced_mid_verify_shed(
                    draft, T, 12, 4, 14.0, seed ^ ((uint64_t) seq.size() << 12) ^ (uint64_t) M, surv, shed_sum);
            }
            for (int u = 0; u < T; ++u) {
                if ((mask >> u) & 1u) {
                    double p[kV]{};
                    target_probs(h_at[u], (int) seq.size() + u, p);
                    picks[u] = gumbel_fgs_pick(ids, p, kV, seed, (uint64_t) (seq.size() + (size_t) u));
                } else {
                    picks[u] = -777;
                }
            }
            const int keep = parent_preserved_accept(draft, picks, T, mask, acc);
            for (int i = 0; i < keep && (int) seq.size() < kLen; ++i) {
                seq.push_back(acc[i]);
                cur = acc[i];
                h = gumbel_splitmix64(h ^ (uint64_t) (cur + 1));
            }
        }
        return seq;
    };

    int mismatches = 0, shed_m4 = 0, shed_m8 = 0;
    for (int s = 0; s < kSeeds; ++s) {
        const uint64_t seed = gumbel_splitmix64(0xCAFE0000ULL + (uint64_t) s);
        const auto t1 = rollout(seed, 1, shed_m4);
        const auto t4 = rollout(seed, 4, shed_m4);
        const auto t8 = rollout(seed, 8, shed_m8);
        if (t1 != t4 || t1 != t8) ++mismatches;
    }
    std::printf("  Lockstep M=1==M=4==M=8 (%d seeds x %d tok): mismatches=%d, shed(M4)=%d, shed(M8)=%d\n",
                kSeeds, kLen, mismatches, shed_m4, shed_m8);
    check(mismatches == 0 && shed_m4 > 0 && shed_m8 > 0,
          "Exact M=1 == M=4 == M=8 trajectory lockstep (0 mismatches) w/ forced mid-verify SSD leaf shedding");
}

void test_w6_02a_helpers() {
    // 1. 3-tier survival-ranked NVMe sort order: (survival_bucket(min_tok), file_id, byte_offset, orig_idx)
    check(survival_bucket(0) == 0 && survival_bucket(1) == 0 && survival_bucket(2) == 1 &&
          survival_bucket(3) == 1 && survival_bucket(4) == 2 && survival_bucket(9) == 2,
          "W6-02a survival_bucket(min_tok): <=1 -> 0, <=3 -> 1, >=4 -> 2");

    std::vector<SsdMissKey> keys = {
        {10, 5, 0, 100, 0},   // bucket 2, file 0, off 100
        {11, 2, 1, 50,  1},   // bucket 1, file 1, off 50
        {12, 1, 2, 200, 2},   // bucket 0, file 2, off 200
        {13, 0, 1, 300, 3},   // bucket 0, file 1, off 300
        {14, 1, 1, 100, 4},   // bucket 0, file 1, off 100  <-- first!
        {15, 3, 0, 900, 5},   // bucket 1, file 0, off 900
        {16, 4, 0, 100, 6},   // bucket 2, file 0, off 100 (orig_idx tie-break after 0)
        {17, 2, 0, 400, 7},   // bucket 1, file 0, off 400
    };
    sort_ssd_misses(keys.data(), (int) keys.size());
    const int expect_exp[8] = {14, 13, 12, 17, 15, 11, 10, 16};
    bool sort_ok = true;
    for (int i = 0; i < 8; ++i) if (keys[(size_t) i].expert != expect_exp[i]) sort_ok = false;
    check(sort_ok, "W6-02a sort_ssd_misses orders by (survival_bucket, file_id, byte_offset, orig_idx)");

    // 2. Root lookahead row selection
    const float probs[6] = {1.0f, 0.55f, 0.90f, 0.30f, 0.85f, 0.85f};
    const uint32_t active = (1u << 0) | (1u << 1) | (1u << 3) | (1u << 4) | (1u << 5);  // node 2 shed!
    int rows[4]{};
    const int nr = select_root_lookahead_rows(active, probs, 6, 0.50f, rows, 4);
    check(nr == 4 && rows[0] == 0 && rows[1] == 4 && rows[2] == 5 && rows[3] == 1,
          "W6-02a select_root_lookahead_rows: root 0 first, excludes shed(2) & <min_surv(3), desc surv + slot tie-break");
    int rows2[2]{};
    const int nr2 = select_root_lookahead_rows(active, probs, 6, 0.50f, rows2, 2);
    check(nr2 == 2 && rows2[0] == 0 && rows2[1] == 4, "W6-02a select_root_lookahead_rows respects max_out=2");

    // 3. 64-entry SpecQuarantineRing
    SpecQuarantineRing qr;
    check(!qr.stage(0, 42, 0, 1u) && qr.size() == 0, "W6-02a SpecQuarantineRing rejects tok0 (unquarantined)");
    // Fill all 64 slots: slot 0..63 with mixed min_tok_idx in {1, 2, 3, 5}.
    for (int i = 0; i < SpecQuarantineRing::kCapacity; ++i) {
        const int mt = (i == 7) ? 5 : ((i % 3) + 1);  // entry (layer=0, exp=7) has deepest min_tok_idx=5
        qr.stage(0, i, mt, 1u << mt);
    }
    check(qr.size() == 64, "W6-02a SpecQuarantineRing fills to capacity 64");
    // Deduplicate existing (0, 5): lowers min_tok_idx from 3 to 1 and ORs tok_mask (stripping bit 0).
    check(qr.stage(0, 5, 1, (1u << 0) | (1u << 1)) && qr.size() == 64,
          "W6-02a SpecQuarantineRing deduplicates existing (layer, expert)");
    // 65th distinct entry MUST evict deepest min_tok_idx (expert 7, min_tok_idx=5)!
    check(qr.stage(1, 99, 2, 1u << 2) && qr.size() == 64,
          "W6-02a SpecQuarantineRing stages 65th entry by evicting deepest min_tok_idx");
    bool has_7 = false, has_99 = false, mask5_clean = false;
    for (int i = 0; i < SpecQuarantineRing::kCapacity; ++i) {
        const auto& e = qr.entries()[i];
        if (e.valid && e.layer == 0 && e.expert == 7) has_7 = true;
        if (e.valid && e.layer == 1 && e.expert == 99) has_99 = true;
        if (e.valid && e.layer == 0 && e.expert == 5 && e.min_tok_idx == 1 && (e.tok_mask & 1u) == 0u) mask5_clean = true;
    }
    check(!has_7 && has_99 && mask5_clean,
          "W6-02a SpecQuarantineRing evicted deepest min_tok=5, kept new (1,99), stripped bit0 on dedup");

    // commit(n_commit=2): promotes ONLY min_tok_idx < 2 (i.e. min_tok_idx == 1), clears ring!
    std::vector<SpecQuarantineRing::Entry> promoted;
    const int np = qr.commit(2, promoted);
    bool promo_ok = (np > 0 && np == (int) promoted.size() && qr.size() == 0);
    for (const auto& e : promoted) {
        if (e.min_tok_idx < 1 || e.min_tok_idx >= 2 || (e.tok_mask & 0x3u) == 0u) promo_ok = false;
    }
    check(promo_ok, "W6-02a SpecQuarantineRing::commit(2) promotes ONLY min_tok_idx < 2 and clears ring");

    // commit(1): since quarantine holds strictly min_tok_idx >= 1, n_commit=1 promotes 0 entries!
    qr.stage(2, 10, 1, 1u << 1);
    qr.stage(2, 11, 2, 1u << 2);
    const int np1 = qr.commit(1, promoted);
    check(np1 == 0 && promoted.empty() && qr.size() == 0,
          "W6-02a SpecQuarantineRing::commit(1) promotes 0 tok1+ entries and clears ring");
}

void test_non_uniform_surv_order_and_quarantine_260_wrap() {
    const float surv[4] = {1.0f, 0.85f, 0.51f, 0.15f};
    const int32_t ex[4] = {0, 1, 2, 3};
    const uint8_t tr[4] = {kTierVram, kTierSsd, kTierSsd, kTierSsd};
    LeafShedState st_nu, st_uni, st_fg;
    st_nu.init_chain(4, surv, 0u); st_uni.init_chain(4, nullptr, 0u); st_fg.init_chain(4, surv, 1u << 3);
    check(shed_ssd_leaves(st_nu, {4, 6.0, 0.5}, 0, ex, tr, 1) == 0b0111u &&
              shed_ssd_leaves(st_uni, {4, 6.0, 0.5}, 0, ex, tr, 1) == 0b1111u &&
              shed_ssd_leaves(st_fg, {4, 6.0, 0.5}, 0, ex, tr, 1) == 0b1111u,
          "Non-uniform surv [1.0,0.85,0.51,0.15] sheds slot 3 before slot 1; uniform & forced_grammar preserve slot 3");
    auto run_wrap = [&]() {
        SpecQuarantineRing q; bool ok = true; std::vector<SpecQuarantineRing::Entry> p; std::vector<int32_t> ids;
        for (int i = 0; i < 260; ++i) {
            const int mt = (i % 4) + 1;
            ok = ok && q.stage(i / 64, i, mt, 1u << mt) && q.size() == std::min(i + 1, SpecQuarantineRing::kCapacity);
        }
        q.commit(2, p); ok = ok && !p.empty() && q.size() == 0;
        for (const auto& e : p) { ok = ok && e.min_tok_idx == 1; ids.push_back(e.expert); }
        return std::pair<bool, std::vector<int32_t>>{ok, std::move(ids)};
    };
    const auto [ok1, ids1] = run_wrap(); const auto [ok2, ids2] = run_wrap();
    check(ok1 && ok2 && ids1 == ids2, "SpecQuarantineRing 260-wrap cyclic eviction + commit() determinism");
}

void test_shed_late_layer_sunk_cost_guard() {
    // 1. Late-layer sunk-cost guard: with budget_misses > 0, layers l >= (L + 1) / 2 NEVER shed.
    {
        constexpr int T = 3, K = 4, L = 48;
        const float surv[T] = {1.0f, 0.40f, 0.40f};
        std::vector<int32_t> ex((size_t) T * K);
        std::vector<uint8_t> tr((size_t) T * K, kTierSsd);
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) ex[(size_t) t * K + k] = t * 10 + k;

        LeafShedState st{};
        st.init_chain(T, surv, 0u);
        const LeafShedConfig cfg{L, (double) K * 2.0, 0.5};   // budget = 8.0 -> thresh = 3.2 < dm = 4 (non-vacuous)
        const uint32_t m24 = shed_ssd_leaves(st, cfg, 24, ex.data(), tr.data(), K);
        const uint32_t m47 = shed_ssd_leaves(st, cfg, 47, ex.data(), tr.data(), K);
        check(m24 == 0b111u && m47 == 0b111u && st.shed_count == 0,
              "Sunk-cost guard: budget>0 never sheds at l=24 or l=47 of L=48 (dm=4, surv=0.40, thresh=3.2)");

        // Same config at l=23 (< (L+1)/2) DOES shed, proving l=24/47 protection is non-vacuous.
        LeafShedState st_pre{};
        st_pre.init_chain(T, surv, 0u);
        const uint32_t m23 = shed_ssd_leaves(st_pre, cfg, 23, ex.data(), tr.data(), K);
        check(m23 == 0b001u && st_pre.shed_count == 2,
              "Sunk-cost guard boundary: L=48 sheds at l=23 with dm=4, surv=0.40, budget=8.0");

        // Odd L=47 -> (L+1)/2 == 24: l=24 never sheds, while l=23 sheds.
        LeafShedState st_odd{};
        st_odd.init_chain(T, surv, 0u);
        const LeafShedConfig cfg_odd{47, (double) K * 2.0, 0.5};
        const uint32_t mo24 = shed_ssd_leaves(st_odd, cfg_odd, 24, ex.data(), tr.data(), K);
        const uint32_t mo23 = shed_ssd_leaves(st_odd, cfg_odd, 23, ex.data(), tr.data(), K);
        check(mo24 == 0b111u && mo23 == 0b001u && st_odd.shed_count == 2,
              "Sunk-cost guard odd L=47: l=24 preserves, l=23 sheds (dm=4, surv=0.40, budget=8.0)");

        // budget_misses == 0.0 still bypasses sunk-cost guard for immediate-shed tests.
        LeafShedState st_zero{};
        st_zero.init_chain(T, surv, 0u);
        const uint32_t mz47 = shed_ssd_leaves(st_zero, {L, 0.0, 0.5}, 47, ex.data(), tr.data(), K);
        check(mz47 == 0b001u && st_zero.shed_count == 2,
              "budget_misses==0.0 still sheds at l=47 (immediate-shed semantics preserved)");
    }

    // 2. surv == 1.0 with dm = K = 8 and budget_misses = 2 * K = 16.0 NEVER sheds at any layer l = 0..47.
    {
        constexpr int T = 4, K = 8, L = 48;
        const float surv1[T] = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<int32_t> ex((size_t) T * K);
        std::vector<uint8_t> tr((size_t) T * K, kTierSsd);
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) ex[(size_t) t * K + k] = t * 16 + k;

        LeafShedState st{};
        st.init_chain(T, surv1, 0u);
        const LeafShedConfig cfg{L, 16.0, 0.5};
        for (int l = 0; l < L; ++l)
            (void) shed_ssd_leaves(st, cfg, l, ex.data(), tr.data(), K);
        check(st.active_mask == 0b1111u && st.shed_count == 0,
              "surv==1.0 with dm=K=8, budget=16.0 never sheds across all 48 layers (0.0% kills)");
    }

    // 3. est_future = min(avg_rate * rem_layers, dm * rem_frac) genuinely shrinks with layer depth l.
    {
        constexpr int T = 2, K = 4, L = 48;
        const float surv[T] = {1.0f, 0.45f};   // thresh = 0.45 * 16.0 = 7.2
        const int32_t ex[T * K] = {0, 1, 2, 3, 10, 11, 12, 13};
        const uint8_t tr[T * K] = {kTierVram, kTierVram, kTierVram, kTierVram, kTierSsd, kTierSsd, kTierSsd, kTierSsd};
        LeafShedState st0{}, st23{};
        st0.init_chain(T, surv, 0u);
        st23.init_chain(T, surv, 0u);
        const LeafShedConfig cfg{L, 16.0, 0.5};
        // At l=0: rem_frac=1.0, avg_rate*47=47 > 4 -> est_future=4 -> exp_cost=8.0 > 7.2 -> sheds.
        // At l=23: rem_frac=25/48, dm*rem_frac=2.083 -> exp_cost <= 6.083 <= 7.2 -> preserves!
        const uint32_t m0 = shed_ssd_leaves(st0, cfg, 0, ex, tr, K);
        const uint32_t m23 = shed_ssd_leaves(st23, cfg, 23, ex, tr, K);
        check(m0 == 0b01u && m23 == 0b11u,
              "est_future shrinks with l: dm=4, surv=0.45 sheds at l=0 (8.0>7.2) but preserves at l=23 (<=6.08<=7.2)");
    }
}

}  // namespace

int main() {
    std::printf("leaf_shedding_mc_test\n");
    test_mc_50k_dtv_leviathan_and_gumbel();
    test_s3_07_invariants_and_tree_non_renumbering();
    test_m1_m4_m8_trajectory_lockstep();
    test_w6_02a_helpers();
    test_non_uniform_surv_order_and_quarantine_260_wrap();
    test_shed_late_layer_sunk_cost_guard();
    std::printf(g_fail ? "leaf_shedding_mc_test: %d FAILED\n" : "leaf_shedding_mc_test: ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
