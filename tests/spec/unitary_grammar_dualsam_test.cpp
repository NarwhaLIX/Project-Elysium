// tests/spec/unitary_grammar_dualsam_test.cpp - Unitary Grammar (50 OpenCode JSON schemas, multi-token BPE
// prefix rejection, think_close EOS exclusion, Terminal-Gk skip, REAL 20K MC Guard::redraw + Gumbel-FGS D_TV < 0.010)
// and AgSpecDualFormSAM (verbatim + unified-diff + <think> unevictability + pinned copy field).
#include "basalt/model/adapter.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include "../../src/kernels/cuda/gumbel_fgs.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace basalt::program::grammar;
using basalt::model::DecodeRequest;
using basalt::spec::SuffixDrafter;

bool fail(const char* msg) { std::fprintf(stderr, "FAIL: %s\n", msg); return false; }

PackVocab make_byte_vocab() {
    std::vector<std::string> bytes(129);
    for (int c = 0; c < 128; ++c) bytes[(size_t) c] = std::string(1, (char) c);
    bytes[128] = "";
    PackVocab pv;
    pv.vocab = std::make_shared<Vocab>(std::move(bytes), std::vector<int32_t>{128});
    return pv;
}

PackVocab make_multitoken_bpe_vocab() {
    std::vector<std::string> bytes(129);
    for (int c = 0; c < 128; ++c) bytes[(size_t) c] = std::string(1, (char) c);
    bytes[128] = "";
    // Overlapping multi-byte BPE tokens: "to", "too", "tool", "\"tool\"", "fast", "exact", "</think>"
    const char* extra[] = {"to", "too", "tool", "\"tool\"", "fast", "exact", "</think>"};
    for (const char* s : extra) bytes.emplace_back(s);
    PackVocab pv;
    pv.think_close = (int32_t) (bytes.size() - 1);   // put think_close in end_ids too to test EOS exclusion!
    pv.vocab = std::make_shared<Vocab>(std::move(bytes), std::vector<int32_t>{128, pv.think_close});
    return pv;
}

bool is_valid_json_object(std::string_view s) {
    size_t i = 0;
    auto skip_ws = [&] { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; };
    auto parse_str = [&]() -> bool {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        while (i < s.size() && s[i] != '"') { if (s[i] == '\\' && ++i >= s.size()) return false; ++i; }
        if (i >= s.size()) return false;
        ++i; return true;
    };
    auto parse_val = [&](auto& self) -> bool {
        skip_ws(); if (i >= s.size()) return false;
        if (s[i] == '"') return parse_str();
        if (s[i] == '{') {
            ++i; skip_ws(); if (i < s.size() && s[i] == '}') { ++i; return true; }
            for (;;) {
                skip_ws();
                if (!parse_str()) return false;
                skip_ws();
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                if (!self(self)) return false;
                skip_ws();
                if (i >= s.size()) return false;
                if (s[i] == '}') { ++i; return true; }
                if (s[i] != ',') return false;
                ++i;
            }
        }
        if (s[i] == '[') {
            ++i; skip_ws(); if (i < s.size() && s[i] == ']') { ++i; return true; }
            for (;;) {
                if (!self(self)) return false;
                skip_ws();
                if (i >= s.size()) return false;
                if (s[i] == ']') { ++i; return true; }
                if (s[i] != ',') return false;
                ++i;
            }
        }
        if (s.substr(i, 4) == "true") { i += 4; return true; }
        if (s.substr(i, 5) == "false") { i += 5; return true; }
        if (s.substr(i, 4) == "null") { i += 4; return true; }
        if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
            if (s[i] == '-') ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            if (i < s.size() && s[i] == '.') { ++i; while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i; }
            return true;
        }
        return false;
    };
    skip_ws();
    if (i >= s.size() || s[i] != '{' || !parse_val(parse_val)) return false;
    skip_ws(); return i == s.size();
}

std::vector<std::string> build_50_opencode_schemas() {
    static const char* kTools[50] = {
        "read_file", "write_file", "edit_file", "patch_file", "delete_file", "list_dir", "glob_search", "grep_search",
        "ripgrep", "find_symbol", "bash_exec", "shell_run", "git_status", "git_diff", "git_commit", "git_log",
        "git_branch", "git_checkout", "git_blame", "git_stash", "cmake_build", "ctest_run", "pytest_run", "cargo_test",
        "npm_test", "lint_check", "format_code", "type_check", "doc_search", "web_fetch", "http_get", "http_post",
        "sql_query", "json_parse", "yaml_parse", "env_read", "proc_list", "port_check", "disk_usage", "mem_info",
        "gpu_status", "nvcc_time", "nsys_trace", "bench_run", "diff_apply", "ast_parse", "dep_graph", "todo_list",
        "note_save", "task_done",
    };
    std::vector<std::string> out; out.reserve(50);
    for (int i = 0; i < 50; ++i) {
        const std::string name = kTools[i];
        if (i % 3 == 0) out.push_back(R"({"type":"object","properties":{"tool":{"const":")" + name + R"("},"path":{"type":"string","minLength":2,"maxLength":8},"line":{"type":"integer"}},"required":["tool","path","line"],"additionalProperties":false})");
        else if (i % 3 == 1) out.push_back(R"({"type":"object","properties":{"tool":{"const":")" + name + R"("},"flag":{"type":"boolean"},"count":{"type":"integer"}},"required":["tool","flag","count"],"additionalProperties":false})");
        else out.push_back(R"({"type":"object","properties":{"tool":{"const":")" + name + R"("},"mode":{"enum":["fast","exact"]},"tag":{"type":"string","minLength":1,"maxLength":6}},"required":["tool","mode","tag"],"additionalProperties":false})");
    }
    return out;
}

bool test_50_opencode_schemas_and_bpe_and_real_mc() {
    const PackVocab pv = make_byte_vocab();
    const auto schemas = build_50_opencode_schemas();
    const int V = (int) pv.vocab->size();
    std::mt19937 rng(2026); std::normal_distribution<float> nd(0.0f, 1.0f);
    uint64_t total_skips = 0; int valid_json_count = 0, exact_match_count = 0;

    for (size_t si = 0; si < schemas.size(); ++si) {
        std::vector<std::vector<float>> step_logits(96, std::vector<float>(V));
        for (int p = 0; p < 96; ++p) {
            for (int v = 0; v < V; ++v) step_logits[(size_t) p][(size_t) v] = nd(rng);
            step_logits[(size_t) p][(size_t) 'a'] += 1.2f; step_logits[(size_t) p][(size_t) '1'] += 1.0f;
            step_logits[(size_t) p][(size_t) '"'] += 0.8f; step_logits[(size_t) p][(size_t) 128] += 1.5f;
        }
        const std::string gjson = R"({"kind":"json_schema","schema":)" + schemas[si] + "}";
        Guard g_ref(pv), g_uni(pv); std::string err; std::vector<float> no_bias;
        if (!g_ref.begin(gjson, nullptr, 0, err) || !g_uni.begin(gjson, nullptr, 0, err)) return fail(err.c_str());

        auto greedy_mask_draw = [&](const std::vector<float>& lg, const uint32_t* mask, size_t nw, int32_t& out_tok) {
            float bv = -1e30f; int32_t bi = -1;
            for (int id = 0; id < V; ++id)
                if ((size_t) (id >> 5) < nw && ((mask[id >> 5] >> (id & 31)) & 1u) && lg[(size_t) id] > bv) { bv = lg[(size_t) id]; bi = id; }
            if (bi < 0) return false;
            out_tok = bi; return true;
        };
        std::vector<int32_t> ref_tokens, uni_tokens;
        for (int step = 0; step < 96; ++step) {
            const auto& lg = step_logits[(size_t) step];
            int32_t best = (int32_t) (std::max_element(lg.begin(), lg.end()) - lg.begin());
            if (g_ref.scan(&best, 1, 0) == 0) {
                int32_t tok = -1;
                const auto v = g_ref.redraw(no_bias, [&](const uint32_t* m, size_t nw, int32_t& o) { return greedy_mask_draw(lg, m, nw, o); },
                                            [&](std::vector<float>& o) { o = lg; return true; }, tok);
                if (v == Redraw::dead || v == Redraw::failed) break;
                best = tok;
            }
            if (best == 128) break;
            ref_tokens.push_back(best);
        }
        int pos = 0;
        while (pos < 96) {
            int32_t win[9] = {};
            const auto gr = g_uni.refine_drafts(win + 1, 0, 8, true, false, true, 0);
            const int T = gr.n + 1;
            DecodeRequest dr; dr.tokens = win; dr.n_tokens = T; dr.forced_grammar_mask = gr.forced_mask << 1;
            const uint32_t skip_mask = dr.head_skip_mask();
            if (T <= 32 && ((skip_mask >> (T - 1)) & 1u) != 0u) return fail("Terminal-Gk row T-1 was skipped!");
            for (uint32_t sm = skip_mask; sm != 0u; sm &= sm - 1u) ++total_skips;
            int32_t outv[9] = {};
            for (int t = 0; t < T; ++t) {
                if (t < 32 && ((skip_mask >> t) & 1u)) outv[t] = win[t + 1];
                else { const auto& lg = step_logits[(size_t) std::min(pos + t, 95)]; outv[t] = (int32_t) (std::max_element(lg.begin(), lg.end()) - lg.begin()); }
            }
            int a = 0; while (a < T - 1 && win[a + 1] == outv[a]) ++a;
            const int miss = g_uni.scan(outv, a + 1, 0);
            if (miss >= 0) {
                const auto& lg = step_logits[(size_t) std::min(pos + miss, 95)];
                int32_t tok = -1;
                const auto v = g_uni.redraw(no_bias, [&](const uint32_t* m, size_t nw, int32_t& o) { return greedy_mask_draw(lg, m, nw, o); },
                                            [&](std::vector<float>& o) { o = lg; return true; }, tok);
                if (v == Redraw::dead || v == Redraw::failed) break;
                outv[miss] = tok; a = miss;
            }
            bool ended = false;
            for (int t = 0; t <= a; ++t) { if (outv[t] == 128) { ended = true; break; } uni_tokens.push_back(outv[t]); if (++pos >= 96) { ended = true; break; } }
            if (ended) break;
        }
        std::string json_str; for (int32_t id : uni_tokens) json_str += pv.vocab->bytes(id);
        if (is_valid_json_object(json_str)) ++valid_json_count;
        if (uni_tokens == ref_tokens) ++exact_match_count;
    }
    std::printf("PASS: 50 OpenCode JSON schemas: valid=%d/50, exact=%d/50, live skips=%llu\n", valid_json_count, exact_match_count, (unsigned long long) total_skips);
    if (valid_json_count != 50 || exact_match_count != 50 || total_skips == 0) return fail("50 OpenCode schemas failed");

    // 2. Multi-token BPE overlapping-prefix non-unitary rejection + EOS/think_close exclusion
    const PackVocab bpe = make_multitoken_bpe_vocab();
    Guard g_bpe(bpe); std::string berr;
    const std::string bpe_g = R"({"kind":"gbnf","bnf":"root ::= \"{\" \"\\\"tool\\\"\" \":\" \"\\\"\" (\"fast\" | \"exact\") \"\\\"\" \"}\""})";
    if (!g_bpe.begin(bpe_g, nullptr, 0, berr)) return fail(berr.c_str());
    int32_t bbuf[8] = {};
    const auto bgr = g_bpe.refine_drafts(bbuf, 0, 8, true, false, false, 0);
    // Slot 0 = '{' IS strictly popcount-1 unitary; slot 1 can be '"' OR '"tool"' (overlapping multi-token BPE -> NOT unitary!)
    if ((bgr.forced_mask & 1u) == 0u) return fail("BPE '{' should be strictly unitary");
    if ((bgr.forced_mask & 2u) != 0u) return fail("BPE overlapping '\"' vs '\"tool\"' must NOT be marked forced_mask!");
    const uint64_t m_eos[3] = {0ULL, 0ULL, 1ULL}; const int32_t eos_arr[1] = {128}; int32_t ut = -1;
    if (Guard::is_unitary_mask64(m_eos, 3, eos_arr, 1, ut)) return fail("is_unitary_mask64 accepted EOS!");
    std::printf("PASS: Multi-token BPE overlapping-prefix non-unitary rejection & EOS exclusion verified\n");

    // 3. REAL 20K MC non-greedy Guard::redraw + grammar bitmask + Gumbel-FGS over speculative verify window (D_TV < 0.010)
    const std::string mc_schema = R"({"kind":"gbnf","bnf":"root ::= \"{\\\"m\\\":\\\"\" (\"fast\" | \"exact\" | \"auto\") \"\\\"}\""})";
    std::vector<float> mc_lg(V, -3.0f);
    for (int v = 0; v < V; ++v) mc_lg[(size_t) v] = nd(rng);
    mc_lg[(size_t) 'f'] = 1.2f; mc_lg[(size_t) 'e'] = 0.6f; mc_lg[(size_t) 'a'] = 0.1f; mc_lg[(size_t) 'z'] = 5.0f; // 'z' illegal -> forces Guard::redraw!
    const float T_mc = 0.7f;
    const double ef = std::exp(1.2 / T_mc), ee = std::exp(0.6 / T_mc), ea = std::exp(0.1 / T_mc), ez = ef + ee + ea;
    const double pf = ef / ez, pe = ee / ez, pa = ea / ez;
    constexpr int MC_N = 20000;
    int cf = 0, ce = 0, ca = 0;
    std::vector<float> no_bias;
    std::vector<double> scr(V);
    for (int s = 0; s < MC_N; ++s) {
        Guard g(pv); std::string err;
        g.begin(mc_schema, nullptr, 0, err);
        int32_t win[9] = {};
        const auto gr = g.refine_drafts(win + 1, 0, 8, true, false, false, 0);
        if (gr.n != 6 || gr.forced_mask != 0x3Fu) return fail("MC unitary prefix mismatch");
        DecodeRequest dr; dr.tokens = win; dr.n_tokens = gr.n + 1; dr.forced_grammar_mask = gr.forced_mask << 1;
        const uint32_t sm = dr.head_skip_mask();
        if (((sm >> gr.n) & 1u) != 0u) return fail("MC Terminal-Gk skipped");
        int32_t outv[9] = {};
        for (int t = 0; t < gr.n; ++t) outv[t] = win[t + 1];
        // Terminal row runs unconstrained Gumbel-FGS on mc_lg (usually picks illegal 'z'), then Guard::scan + REAL Guard::redraw!
        std::vector<std::pair<float, int>> ord_all(V);
        for (int v = 0; v < V; ++v) ord_all[(size_t) v] = {mc_lg[(size_t) v], v};
        std::sort(ord_all.begin(), ord_all.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::vector<int> ids_a(V); std::vector<float> lgs_a(V);
        for (int v = 0; v < V; ++v) { ids_a[(size_t) v] = ord_all[(size_t) v].second; lgs_a[(size_t) v] = ord_all[(size_t) v].first; }
        outv[gr.n] = basalt::kernels::gumbel_fgs_from_sorted(ids_a.data(), lgs_a.data(), V, T_mc, 0, 1.0f, 0.0f, 1, 0xFACE1234ULL, (uint64_t) s, scr.data());
        const int miss = g.scan(outv, gr.n + 1, 0);
        if (miss == gr.n) {
            int32_t redrawn = -1;
            const auto rv = g.redraw(
                no_bias,
                [&](const uint32_t* mask, size_t nw, int32_t& out_tok) {
                    std::vector<std::pair<float, int>> allowed;
                    for (int id = 0; id < V; ++id)
                        if ((size_t) (id >> 5) < nw && ((mask[id >> 5] >> (id & 31)) & 1u)) allowed.push_back({mc_lg[(size_t) id], id});
                    if (allowed.empty()) return false;
                    std::sort(allowed.begin(), allowed.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                    std::vector<int> ids_m(allowed.size()); std::vector<float> lgs_m(allowed.size());
                    for (size_t i = 0; i < allowed.size(); ++i) { ids_m[i] = allowed[i].second; lgs_m[i] = allowed[i].first; }
                    out_tok = basalt::kernels::gumbel_fgs_from_sorted(ids_m.data(), lgs_m.data(), (int) ids_m.size(), T_mc, 0, 1.0f, 0.0f, 1, 0xFACE1234ULL, (uint64_t) s, scr.data());
                    return true;
                },
                [&](std::vector<float>& o) { o = mc_lg; return true; },
                redrawn);
            if (rv != Redraw::drawn) return fail("MC Guard::redraw failed");
            outv[gr.n] = redrawn;
        }
        if (outv[gr.n] == 'f') ++cf; else if (outv[gr.n] == 'e') ++ce; else if (outv[gr.n] == 'a') ++ca;
        else return fail("MC Guard::redraw returned illegal token");
    }
    const double dtv = 0.5 * (std::fabs((double) cf / MC_N - pf) + std::fabs((double) ce / MC_N - pe) + std::fabs((double) ca / MC_N - pa));
    std::printf("PASS: 20K MC REAL Guard::redraw + Gumbel-FGS Unitary Grammar D_TV=%.5f (<0.010)\n", dtv);
    if (dtv >= 0.010) return fail("20K MC Unitary Grammar D_TV >= 0.010");
    return true;
}

bool test_agspec_dualform_sam() {
    auto encode = [](std::string_view s) {
        std::vector<int32_t> out; out.reserve(s.size());
        for (unsigned char c : s) out.push_back((int32_t) c);
        return out;
    };
    SuffixDrafter sam(3, 32, 1u << 14, 8);
    const auto prompt_toks = encode("def compute_specla_commit(state, k_norm, v_tilde):\n    return alpha * state + outer\n");
    sam.append(prompt_toks.data(), prompt_toks.size());
    sam.freeze_prompt();
    std::vector<int32_t> think_toks;
    const auto filler = encode("<think> checking def compute_other_fn and reasoning steps... </think>");
    while (think_toks.size() < 4000) think_toks.insert(think_toks.end(), filler.begin(), filler.end());
    sam.append(think_toks.data(), think_toks.size());
    const auto trigger = encode("def compute_specla_");
    sam.append(trigger.data(), trigger.size());
    int32_t prop[16] = {};
    const int k_p = sam.propose(12, prop);
    const auto expect_p = encode("commit(state");
    if (k_p < 8 || std::memcmp(prop, expect_p.data(), 8 * sizeof(int32_t)) != 0) return fail("Unevictable prompt table failed");
    sam.index_workspace_file("int kernel_launch(int grid, int block) {\n    return grid * block;\n}\n", encode);
    const auto diff_plus = encode("+int kernel_launch("); sam.append(diff_plus.data(), diff_plus.size());
    const int k_d = sam.propose(12, prop); const auto expect_d = encode("int grid, in");
    if (k_d < 8 || std::memcmp(prop, expect_d.data(), 8 * sizeof(int32_t)) != 0) return fail("Unified-diff '+' match failed");
    const auto diff_minus = encode("-    return grid * "); sam.append(diff_minus.data(), diff_minus.size());
    const int k_m = sam.propose(8, prop); const auto expect_m = encode("block;\n");
    if (k_m < 6 || std::memcmp(prop, expect_m.data(), 6 * sizeof(int32_t)) != 0) return fail("Unified-diff '-' match failed");
    const auto pin_trig = encode("int kernel_launch("); sam.append(pin_trig.data(), pin_trig.size());
    int match_len = 0;
    const int k_pin = sam.propose_copy_field_pinned(16, prop, &match_len);
    if (k_pin != 8 || match_len < 8) return fail("propose_copy_field_pinned M<=8 cap failed");
    sam.append(prop, 4);
    int32_t prop2[8] = {};
    if (sam.propose_copy_field_pinned(8, prop2, &match_len) != 8 || prop2[0] != prop[4]) return fail("pinned cursor advance failed");
    // Incremental index_prompt extension + cross-user isolation on reset()
    const auto ext_prompt = encode("def compute_specla_commit(state, k_norm, v_tilde):\n    return alpha * state + outer\ndef next_fn_beta(x): return x + 1\n");
    sam.index_prompt(ext_prompt.data(), ext_prompt.size());
    const auto trig_ext = encode("def next_fn_");
    sam.append(trig_ext.data(), trig_ext.size());
    const int k_ext = sam.propose(8, prop);
    const auto exp_ext = encode("beta(x):");
    if (k_ext < 8 || std::memcmp(prop, exp_ext.data(), 8 * sizeof(int32_t)) != 0) return fail("Incremental index_prompt failed");
    sam.clear_workspace();
    sam.reset();
    sam.append(trigger.data(), trigger.size());
    if (sam.propose(8, prop) != 0) return fail("Cross-user leak: reset() did not clear prompt_idx_!");
    std::printf("PASS: AgSpecDualFormSAM unevictable prompt + unified-diff (+/-) + incremental + reset isolation verified\n");
    return true;
}

}  // namespace

int main() {
    if (!test_50_opencode_schemas_and_bpe_and_real_mc()) return 1;
    if (!test_agspec_dualform_sam()) return 1;
    std::printf("ALL unitary_grammar_dualsam_test TESTS PASSED\n");
    return 0;
}
