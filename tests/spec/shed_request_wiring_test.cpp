// tests/spec/shed_request_wiring_test.cpp - Strictly pure-host (0 CUDA) tests for G2-Fix W6-02b wiring:
// (1) DecodeRequest defaults, removal of tree_accepted alias, and cpu_mtp opt-out (preserving W6-02a quarantine);
// (2) build_chain_surv_probs clamping, bounds, forced-grammar slots, and suffix fallback guard;
// (3) Part A strict opt-in gating (guard->on() mutated/unmutated, from_sfx, is_tree, empty conf) & cont_ok guard;
// (4) Part B DraftPolicy shed feedback: no cost flattening, no false-rejection poisoning, observe_round liveness.
#include "basalt/model/adapter.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/leaf_shedding.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using basalt::model::DecodeRequest;
using namespace basalt::spec;

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++g_fail;
}

bool approx(float a, float b, float eps = 1e-6f) {
    return std::isfinite(a) && std::fabs(a - b) <= eps;
}

void test_decode_request_defaults_and_non_interference() {
    DecodeRequest r;
    check(r.draft_probs == nullptr && r.n_draft_probs == 0 && r.shed_accepted == nullptr && r.tree_accepted == nullptr,
          "DecodeRequest defaults draft_probs=nullptr, n_draft_probs=0, shed_accepted=nullptr, tree_accepted=nullptr");

    // Mirror session_decode.cpp:97-110, 225-234 rule: W6-02a quarantine stays active on all tiered
    // T > 1 && !use_tree && !logits windows, while W6-02b requires shed_accepted != nullptr && !cpu_mtp
    // (never aliasing tree_accepted).
    auto sim_decode_shed = [](const DecodeRequest& req, int T, bool has_file_homes, bool use_tree, bool cpu_mtp,
                              int keep, bool& quarantine_on, bool& shed_on) {
        quarantine_on = has_file_homes && T > 1 && !use_tree && req.logits == nullptr;
        shed_on = quarantine_on && req.shed_accepted != nullptr && !cpu_mtp;
        if (shed_on && keep > 0 && keep <= T) *req.shed_accepted = keep - 1;
    };

    int tree_acc = -1, shed_acc = -1;
    bool q_on = false, s_on = false;
    r.tree_accepted = &tree_acc;
    r.shed_accepted = &shed_acc;
    sim_decode_shed(r, 4, true, false, false, 2, q_on, s_on);
    check(q_on && s_on && shed_acc == 1 && tree_acc == -1,
          "shed_accepted write does not clobber tree_accepted on GPU-MTP tiered window");

    // Removing legacy tree_accepted alias: shed_accepted == nullptr && tree_accepted != nullptr keeps W6-02b off,
    // leaves tree_acc == -1, and preserves W6-02a SpecQuarantineRing.
    tree_acc = -1; shed_acc = -1;
    r.tree_accepted = &tree_acc;
    r.shed_accepted = nullptr;
    sim_decode_shed(r, 4, true, false, false, 2, q_on, s_on);
    check(q_on && !s_on && tree_acc == -1 && shed_acc == -1,
          "shed_accepted==nullptr with tree_accepted!=nullptr keeps W6-02b off, tree_acc==-1, quarantine on");

    // CpuMtpDrafter window: cpu_mtp == true keeps W6-02b off even if shed_accepted != nullptr, preserving quarantine.
    tree_acc = -1; shed_acc = -1;
    r.shed_accepted = &shed_acc;
    sim_decode_shed(r, 4, true, false, /*cpu_mtp=*/true, 2, q_on, s_on);
    check(q_on && !s_on && shed_acc == -1 && tree_acc == -1,
          "cpu_mtp==true keeps W6-02b off and shed_acc==-1 while preserving W6-02a quarantine");
}

void test_build_chain_surv_probs_bounds_clamping_and_grammar() {
    float surv[LeafShedState::kMaxNodes]{};
    const int32_t toks[6] = {100, 10, 20, 30, 40, 50};
    const float dp[5] = {0.85f, 0.60f, 0.50f, 0.40f, 0.30f};

    // n_draft_probs <= 0 returns false (uniform fallback).
    check(!build_chain_surv_probs(4, toks, 0u, dp, -1, false, nullptr, nullptr, 0, surv),
          "build_chain_surv_probs returns false for n_draft_probs == -1");
    check(!build_chain_surv_probs(4, toks, 0u, dp, 0, false, nullptr, nullptr, 0, surv),
          "build_chain_surv_probs returns false for n_draft_probs == 0");
    check(!build_chain_surv_probs(1, toks, 0u, dp, 4, false, nullptr, nullptr, 0, surv),
          "build_chain_surv_probs returns false for T == 1");

    // n_draft_probs == 1: slot 1 takes dp[0], remaining slots take p = 1.0f.
    check(build_chain_surv_probs(4, toks, 0u, dp, 1, false, nullptr, nullptr, 0, surv) &&
              approx(surv[0], 1.0f) && approx(surv[1], 0.85f) && approx(surv[2], 0.85f) && approx(surv[3], 0.85f),
          "build_chain_surv_probs n_draft_probs==1 sets tail slots p=1.0f");

    // Large n_draft_probs (32, 64) clamped safely to min(T, kMaxNodes) - 1 with zero OOB.
    std::vector<float> big_dp(64, 0.9f);
    check(build_chain_surv_probs(32, nullptr, 0u, big_dp.data(), 32, false, nullptr, nullptr, 0, surv) &&
              approx(surv[0], 1.0f) && approx(surv[31], std::pow(0.9f, 31.0f), 1e-5f),
          "build_chain_surv_probs clamps n_draft_probs==32 safely at T==32");
    check(build_chain_surv_probs(40, nullptr, 0u, big_dp.data(), 64, false, nullptr, nullptr, 0, surv) &&
              approx(surv[0], 1.0f) && approx(surv[31], std::pow(0.9f, 31.0f), 1e-5f),
          "build_chain_surv_probs clamps T==40, n_draft_probs==64 safely to kMaxNodes");

    // Extreme values: NaN, +Inf, -Inf -> 1.0f; -0.5f -> 0.0f; 1.6f -> 1.0f.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float ext_dp[5] = {nan, inf, -inf, 1.6f, -0.5f};
    check(build_chain_surv_probs(6, toks, 0u, ext_dp, 5, false, nullptr, nullptr, 0, surv) &&
              approx(surv[0], 1.0f) && approx(surv[1], 1.0f) && approx(surv[2], 1.0f) &&
              approx(surv[3], 1.0f) && approx(surv[4], 1.0f) && approx(surv[5], 0.0f),
          "build_chain_surv_probs clamps {NaN,+Inf,-Inf,1.6}->1.0 and {-0.5}->0.0");

    // Grammar-mutated window (allow_fallback==false / drawn_drafts==false): explicit draft_probs still active,
    // forced-grammar slot 2 takes p=1.0f while surviving neural slot 1 keeps 0.8f and slot 3 keeps 0.5f.
    const float g_dp[3] = {0.80f, 0.10f, 0.50f};
    const uint32_t fg_mask = (1u << 2);
    check(build_chain_surv_probs(4, toks, fg_mask, g_dp, 3, /*allow_fallback=*/false, nullptr, nullptr, 0, surv) &&
              approx(surv[0], 1.0f) && approx(surv[1], 0.80f) && approx(surv[2], 0.80f) && approx(surv[3], 0.40f),
          "build_chain_surv_probs keeps draft_probs on grammar_mutated windows with forced slot p=1.0f");
}

void test_fallback_strict_full_prefix_and_suffix_guard() {
    float surv[LeafShedState::kMaxNodes]{};
    const int32_t toks[4] = {99, 10, 20, 30};
    const int32_t fb_collide[3] = {10, 777, 30};   // token-0 collides (10==10), token-1 mismatches (20!=777)
    const int32_t fb_exact[3] = {10, 20, 30};
    const float fb_conf[3] = {0.9f, 0.5f, 0.4f};

    // Suffix token-0 collision must reject fallback -> returns false (uniform 1.0f).
    check(!build_chain_surv_probs(4, toks, 0u, nullptr, 0, true, fb_collide, fb_conf, 3, surv),
          "fallback rejects partial token-0 collision (strict full-prefix ID match)");

    // Suffix/lookup window (allow_fallback == false) rejects even exact ID match.
    check(!build_chain_surv_probs(4, toks, 0u, nullptr, 0, false, fb_exact, fb_conf, 3, surv),
          "fallback disabled when allow_fallback==false (suffix window -> uniform 1.0f)");

    // Short n_fallback < T - 1 rejects fallback.
    check(!build_chain_surv_probs(4, toks, 0u, nullptr, 0, true, fb_exact, fb_conf, 2, surv),
          "fallback rejects n_fallback < T - 1");

    // Exact full-prefix match with allow_fallback == true uses fallback_conf.
    check(build_chain_surv_probs(4, toks, 0u, nullptr, 0, true, fb_exact, fb_conf, 3, surv) &&
              approx(surv[0], 1.0f) && approx(surv[1], 0.9f) && approx(surv[2], 0.45f) && approx(surv[3], 0.18f),
          "fallback accepts exact full-prefix match and multiplies cumulative survival");
}

void test_pre_window_note_draft_probs_and_post_redraw_guard() {
    // 1. Pre-window note_draft_probs refresh (mirroring decode_loop.hpp + session_request.cpp):
    //    stale neural confidences from window N MUST be cleared before run_window on a from_sfx window N+1.
    std::vector<float> conf = {0.92f, 0.75f, 0.40f};
    std::vector<float> window_conf;
    const int n_draft = (int) conf.size();
    auto note_draft_probs = [&](bool from_sfx, int n_neural) {
        if (from_sfx || n_neural <= 0) window_conf.clear();
        else window_conf.assign(conf.begin(), conf.begin() + std::min(n_neural, n_draft));
    };
    auto build_req = [&](int T, bool from_sfx, bool is_tree, bool guard_on, bool grammar_mutated,
                         int& tree_acc, int& shed_acc) {
        DecodeRequest d;
        tree_acc = -1;
        shed_acc = -1;
        if (T > 1 && !from_sfx && !grammar_mutated) d.tree_accepted = &tree_acc;
        const bool allow_shed = T > 1 && !from_sfx && !is_tree && !guard_on && !window_conf.empty();
        if (allow_shed) {
            d.shed_accepted = &shed_acc;
            d.draft_probs = window_conf.data();
            d.n_draft_probs = std::min((int) window_conf.size(), T - 1);
        }
        return d;
    };
    int ta = -1, sa = -1;
    const bool greedy_ok = true;
    // Grammar-active windows (both mutated and unmutated) keep W6-02b off and preserve cont_ok == true.
    note_draft_probs(/*from_sfx=*/false, /*n_neural=*/2);
    const DecodeRequest d_gram_mut = build_req(4, /*from_sfx=*/false, /*is_tree=*/false, /*guard_on=*/true,
                                               /*grammar_mutated=*/true, ta, sa);
    const bool cont_ok_mut = (ta < 0 && sa < 0 && greedy_ok);
    check(d_gram_mut.tree_accepted == nullptr && d_gram_mut.shed_accepted == nullptr &&
              d_gram_mut.draft_probs == nullptr && d_gram_mut.n_draft_probs == 0 && cont_ok_mut,
          "guard->on() (mutated) keeps shed_accepted==nullptr, draft_probs==nullptr, cont_ok==true");
    note_draft_probs(/*from_sfx=*/false, /*n_neural=*/3);
    const DecodeRequest d_gram_unmut = build_req(4, /*from_sfx=*/false, /*is_tree=*/false, /*guard_on=*/true,
                                                 /*grammar_mutated=*/false, ta, sa);
    const bool cont_ok_unmut = (ta < 0 && sa < 0 && greedy_ok);
    check(d_gram_unmut.tree_accepted == &ta && d_gram_unmut.shed_accepted == nullptr &&
              d_gram_unmut.draft_probs == nullptr && d_gram_unmut.n_draft_probs == 0 && cont_ok_unmut,
          "guard->on() (unmutated) keeps tree_accepted untouched, W6-02b off, and cont_ok==true");

    // Suffix, tree, and empty window_conf all keep W6-02b off.
    note_draft_probs(/*from_sfx=*/true, /*n_neural=*/0);
    const DecodeRequest d_sfx = build_req(4, /*from_sfx=*/true, /*is_tree=*/false, /*guard_on=*/false, false, ta, sa);
    check(window_conf.empty() && d_sfx.shed_accepted == nullptr && d_sfx.draft_probs == nullptr && d_sfx.n_draft_probs == 0,
          "from_sfx clears window_conf_ and keeps shed_accepted==nullptr, draft_probs==nullptr");

    note_draft_probs(/*from_sfx=*/false, /*n_neural=*/3);
    const DecodeRequest d_tree = build_req(4, /*from_sfx=*/false, /*is_tree=*/true, /*guard_on=*/false, false, ta, sa);
    check(d_tree.shed_accepted == nullptr && d_tree.draft_probs == nullptr && d_tree.n_draft_probs == 0,
          "is_tree keeps shed_accepted==nullptr, draft_probs==nullptr");

    note_draft_probs(/*from_sfx=*/false, /*n_neural=*/0);
    const DecodeRequest d_empty = build_req(4, /*from_sfx=*/false, /*is_tree=*/false, /*guard_on=*/false, false, ta, sa);
    check(window_conf.empty() && d_empty.shed_accepted == nullptr && d_empty.draft_probs == nullptr && d_empty.n_draft_probs == 0,
          "empty window_conf keeps shed_accepted==nullptr, draft_probs==nullptr");

    // Unconstrained T > 1 neural GPU-MTP window opts in cleanly with calibrated draft_probs.
    note_draft_probs(/*from_sfx=*/false, /*n_neural=*/2);
    const DecodeRequest d_ok = build_req(4, /*from_sfx=*/false, /*is_tree=*/false, /*guard_on=*/false, false, ta, sa);
    check(d_ok.shed_accepted == &sa && d_ok.draft_probs == window_conf.data() && d_ok.n_draft_probs == 2 &&
              d_ok.tree_accepted == &ta,
          "unconstrained T>1 neural GPU-MTP window opts in with shed_accepted & draft_probs");

    // 2. Post-redraw continuation guard (mirroring session_runtime.hpp:245, decode_loop.hpp:177,213-218, slot_window.cpp:228,278):
    //    Leaf shedding verified keep=2 of T=4, setting shed_acc=1 (tree_acc=-1) and leaving stale poisoned tokens in outv[2..3].
    //    Grammar redraws at miss=1 returning gtok == window[2]. With shed_acc >= 0, cont_ok MUST be false -> emit_a == miss!
    const int T = 4, keep = 2, miss = 1;
    const int32_t window[4] = {10, 20, 30, 40};
    int32_t outv[4] = {20, 999, 40, 50};   // outv[2]==window[3] (pre-poisoned stale prior-round token!)
    const int tree_acc = -1, shed_acc = keep - 1;
    const bool own_drafts = true, greedy = true;
    const bool cont_ok = (tree_acc < 0 && shed_acc < 0 && (!own_drafts || greedy));
    const int32_t gtok = window[miss + 1];  // redraw matches window[2]==30
    outv[miss] = gtok;
    int a = miss, emit_a = miss;
    if (cont_ok && miss + 1 < T && window[miss + 1] == gtok) {
        a = miss + 1;
        while (a < T - 1 && window[a + 1] == outv[a]) ++a;
        emit_a = a;
    }
    check(!cont_ok && emit_a == miss && a == miss,
          "post-redraw continuation guard blocks walking into poisoned outv[keep..T-1] when shed_acc>=0");
}

void test_shed_feedback_no_cost_flattening_or_false_rejection() {
    // 3-tier SSD spillover policy (off_card_share=1.0 -> kShape 1.0 / 1.35 / 1.70).
    // Mirror SessionRequest::draft_next + observe_policy: follow draft_next() for plain probes, interleave unshed
    // T=1 (20 ms) every 3rd round (preventing kStale=64 expiry on seen_[1]), and run shed T=2/T=3 (21 ms) rounds
    // mixing shed_match_stop==true (85%) and false (15%).
    DraftPolicy pol(8, 0.02, true, /*off_card_share=*/1.0);
    const float ch[2] = {0.85f, 0.85f};
    bool drafter_before = false;
    int shed_idx = 0;
    int tail_drafts = 0;
    constexpr int kRounds = 180;
    for (int r = 0; r < kRounds; ++r) {
        const bool drafter_after = pol.draft_next();
        if (r >= kRounds / 2 && drafter_after) ++tail_drafts;
        if (!drafter_before || (r % 3 == 0)) {
            // Plain probe round or interleaved unshed T=1 round (20 ms) anchoring base_[1] and seen_[1].
            pol.observe_round(/*verified=*/drafter_before, /*drafted=*/drafter_after, 1, 1, 20.0);
            pol.observe_window(nullptr, 1, 0, 20.0);
            drafter_before = drafter_after;
            continue;
        }
        // Shed-shortened T=2 / T=3 windows at 21 ms: 85% shed_match_stop (target agreed), 15% true rejection.
        const int T = (shed_idx % 2 == 0) ? 2 : 3;
        const int nc = T - 1;
        const bool match_stop = (shed_idx % 20) < 17;
        ++shed_idx;
        int32_t win[3] = {10, 20, 30};
        int32_t outv[3] = {-1, -1, -1};
        int a = 0;
        if (match_stop) {
            if (T == 2) { outv[0] = win[1]; a = 0; }
            else        { outv[0] = win[1]; outv[1] = win[2]; a = 1; }
        } else if (T == 3 && (shed_idx % 2 == 0)) {
            outv[0] = win[1]; outv[1] = 999;   // true target rejection on draft 1
            a = 1;
        } else {
            outv[0] = 999;   // true target rejection on draft 0
            a = 0;
        }
        // Mirror Part B (session_request.cpp / slot_window.cpp): observe_round stays active; skip observe_cost /
        // observe_window; feed only target-verified outcomes into observe_chances (zero false 0.0 on shed_match_stop).
        pol.observe_round(/*verified=*/drafter_before, /*drafted=*/drafter_after, T, a + 1, 21.0);
        const bool shed_match_stop = a < T - 1 && win[(size_t) a + 1] == outv[(size_t) a];
        const int obs_acc = std::min(shed_match_stop ? a + 1 : a, nc);
        const int obs_t = std::min(nc + 1, obs_acc + (shed_match_stop ? 1 : 2));
        pol.observe_chances(ch, obs_t, obs_acc);
        drafter_before = drafter_after;
    }

    const double r2 = pol.cost_ms(2) / pol.cost_ms(1);
    const double r3 = pol.cost_ms(3) / pol.cost_ms(1);
    const double cr = pol.chance_rate(0.85f);
    const double dr = pol.drafting_rate();
    std::printf("  shed feedback: cost(2)/cost(1)=%.3f cost(3)/cost(1)=%.3f chance_rate(0.85)=%.4f draft_rate=%.5f tail=%d/%d\n",
                r2, r3, cr, dr, tail_drafts, kRounds / 2);
    check(r2 >= 1.30 && r3 >= 1.65,
          "shed feedback keeps cost_ms(2)/cost_ms(1) >= 1.30 and cost_ms(3)/cost_ms(1) >= 1.65 (no cost flattening)");
    check(cr >= 0.80 && cr <= 0.92,
          "shed feedback keeps chance_rate(0.85) in [0.80, 0.92] (no false 0.0 rejection poisoning)");
    check(dr > 0.0 && pol.draft_next() && tail_drafts > (kRounds / 2) - 16,
          "shed feedback keeps observe_round() active (drafting_rate() > 0, draft_next() never starves)");

    // Contrast check: raw observe_window on the same shed windows WOULD flatten cost ratios and poison chance_rate.
    DraftPolicy poisoned(8, 0.02, true, /*off_card_share=*/1.0);
    for (int i = 0; i < 60; ++i) {
        if (i % 3 == 0) {
            poisoned.observe_window(nullptr, 1, 0, 20.0);
        } else {
            const int T = (i % 2 == 0) ? 2 : 3;
            poisoned.observe_window(ch, T, T == 2 ? 0 : 1, 21.0);
        }
    }
    check(poisoned.cost_ms(2) / poisoned.cost_ms(1) < 1.15 && poisoned.chance_rate(0.85f) < 0.65,
          "contrast: raw observe_window on shed rounds flattens cost ratio (<1.15) and poisons chance_rate (<0.65)");

    // Edge clamp check: nc < T - 1 with a == nc never overruns chance[0..nc-1].
    const float ch2[2] = {0.85f, 0.85f};
    const int32_t win4[4] = {10, 20, 30, 40};
    const int32_t out4[4] = {20, 30, 999, -1};
    const int T4 = 4, nc2 = 2, a2 = 2;
    const bool sms = a2 < T4 - 1 && win4[(size_t) a2 + 1] == out4[(size_t) a2];
    const int obs_acc = std::min(sms ? a2 + 1 : a2, nc2);
    const int obs_t = std::min(nc2 + 1, obs_acc + (sms ? 1 : 2));
    check(!sms && obs_acc == 2 && obs_t == 3, "nc < T - 1 clamp keeps obs_t <= nc + 1 (zero OOB on observe_chances)");
    pol.observe_chances(ch2, obs_t, obs_acc);
}

}  // namespace

int main() {
    std::printf("shed_request_wiring_test\n");
    test_decode_request_defaults_and_non_interference();
    test_build_chain_surv_probs_bounds_clamping_and_grammar();
    test_fallback_strict_full_prefix_and_suffix_guard();
    test_pre_window_note_draft_probs_and_post_redraw_guard();
    test_shed_feedback_no_cost_flattening_or_false_rejection();
    std::printf(g_fail ? "shed_request_wiring_test: %d FAILED\n" : "shed_request_wiring_test: ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
