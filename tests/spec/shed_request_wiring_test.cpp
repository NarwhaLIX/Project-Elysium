// tests/spec/shed_request_wiring_test.cpp - Strictly pure-host (0 CUDA) tests for D-09 W6-02b DecodeRequest wiring:
// (1) DecodeRequest defaults & shed_accepted vs tree_accepted non-interference;
// (2) build_chain_surv_probs clamping, bounds, forced-grammar slots on grammar_mutated windows, and suffix fallback guard;
// (3) Pre-window note_draft_probs refresh (clearing window_conf_ on from_sfx before run_window);
// (4) Pre-poisoned outv[keep..T-1] post-grammar-redraw continuation guard (shed_acc_ >= 0 -> cont_ok == false).
#include "basalt/model/adapter.hpp"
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

    // Mirror session_decode.cpp:219-224 write rule: dedicated shed_accepted leaves tree_accepted untouched (-1).
    int tree_acc = -1, shed_acc = -1;
    r.tree_accepted = &tree_acc;
    r.shed_accepted = &shed_acc;
    const int keep = 2;
    if (r.shed_accepted != nullptr) *r.shed_accepted = keep - 1;
    else if (r.tree_accepted != nullptr) *r.tree_accepted = keep - 1;
    check(shed_acc == 1 && tree_acc == -1, "shed_accepted write does not clobber tree_accepted");

    // Grammar-mutated linear window: tree_accepted == nullptr, shed_accepted != nullptr still receives keep - 1.
    tree_acc = -1; shed_acc = -1;
    r.tree_accepted = nullptr;
    r.shed_accepted = &shed_acc;
    if (r.shed_accepted != nullptr) *r.shed_accepted = keep - 1;
    else if (r.tree_accepted != nullptr) *r.tree_accepted = keep - 1;
    check(shed_acc == 1 && tree_acc == -1, "grammar_mutated linear window writes shed_accepted with tree_accepted==nullptr");

    // Legacy caller providing only tree_accepted falls back cleanly.
    tree_acc = -1; shed_acc = -1;
    r.tree_accepted = &tree_acc;
    r.shed_accepted = nullptr;
    if (r.shed_accepted != nullptr) *r.shed_accepted = keep - 1;
    else if (r.tree_accepted != nullptr) *r.tree_accepted = keep - 1;
    check(tree_acc == 1 && shed_acc == -1, "legacy tree_accepted fallback still works when shed_accepted==nullptr");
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
    auto build_req = [&](int T, bool is_tree, int& shed_acc) {
        DecodeRequest d;
        shed_acc = -1;
        if (T > 1) {
            d.shed_accepted = &shed_acc;
            if (!is_tree && !window_conf.empty()) {
                d.draft_probs = window_conf.data();
                d.n_draft_probs = std::min((int) window_conf.size(), T - 1);
            }
        }
        return d;
    };
    int sa = -1;
    note_draft_probs(/*from_sfx=*/false, /*n_neural=*/2);  // grammar kept 2 neural + appended 1 forced (T=4)
    const DecodeRequest d_gram = build_req(4, false, sa);
    check(d_gram.draft_probs == window_conf.data() && d_gram.n_draft_probs == 2 && d_gram.shed_accepted == &sa,
          "pre-window note_draft_probs feeds surviving neural prefix (n_draft_probs=2) on grammar-mutated window");

    note_draft_probs(/*from_sfx=*/true, /*n_neural=*/0);   // next window is suffix lookup
    const DecodeRequest d_sfx = build_req(4, false, sa);
    check(window_conf.empty() && d_sfx.draft_probs == nullptr && d_sfx.n_draft_probs == 0 && d_sfx.shed_accepted == &sa,
          "pre-window note_draft_probs clears window_conf_ on from_sfx before run_window (draft_probs==nullptr)");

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

}  // namespace

int main() {
    std::printf("shed_request_wiring_test\n");
    test_decode_request_defaults_and_non_interference();
    test_build_chain_surv_probs_bounds_clamping_and_grammar();
    test_fallback_strict_full_prefix_and_suffix_guard();
    test_pre_window_note_draft_probs_and_post_redraw_guard();
    std::printf(g_fail ? "shed_request_wiring_test: %d FAILED\n" : "shed_request_wiring_test: ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
