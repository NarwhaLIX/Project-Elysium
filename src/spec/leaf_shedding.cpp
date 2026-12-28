// src/spec/leaf_shedding.cpp - W6-02b SSD-only leaf shedding (S3-07) and W6-02a verify helpers.
#include "basalt/spec/leaf_shedding.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace basalt::spec {
namespace {

constexpr int kStackExpCap = 512;

void init_common(LeafShedState& st, int nodes, const float* probs, uint32_t forced_grammar_mask) noexcept {
    st.n_nodes = std::clamp(nodes, 1, LeafShedState::kMaxNodes);
    st.active_mask = (st.n_nodes == 32) ? ~0u : ((1u << st.n_nodes) - 1u);
    st.shed_count = 0;
    for (int i = 0; i < LeafShedState::kMaxNodes; ++i) {
        st.desc_mask[i] = (i < st.n_nodes) ? (1u << i) : 0u;
        st.cum_misses[i] = 0.0;
        st.surv_probs[i] = 0.0f;
    }
    for (int v = st.n_nodes - 1; v >= 1; --v) {
        const int p = st.parent[v];
        if (p >= 0 && p < v) st.desc_mask[p] |= st.desc_mask[v];
    }
    // Root 0 + forced-grammar nodes closed upward through all ancestors.
    uint32_t prot = 1u | (forced_grammar_mask & st.active_mask);
    for (int v = st.n_nodes - 1; v >= 1; --v) {
        if ((prot >> v) & 1u) {
            const int p = st.parent[v];
            if (p >= 0 && p < v) prot |= (1u << p);
        }
    }
    st.protected_mask = prot;
    st.surv_probs[0] = 1.0f;
    for (int v = 1; v < st.n_nodes; ++v) {
        const float sp = probs ? probs[v] : 1.0f;
        st.surv_probs[v] = std::isfinite(sp) ? std::clamp(sp, 0.0f, 1.0f) : 0.0f;
    }
}

int sort_unique_i32(int32_t* data, int n) {
    if (n <= 1) return n;
    std::sort(data, data + n);
    return (int) (std::unique(data, data + n) - data);
}

int count_ssd_only_delta(uint32_t sub_mask, uint32_t keep_mask, int n_nodes, const int32_t* tok_experts,
                         const uint8_t* tok_tier, int top_k) {
    const int max_pairs = n_nodes * top_k;
    int32_t sub_stack[kStackExpCap];
    int32_t keep_stack[kStackExpCap];
    std::vector<int32_t> sub_heap, keep_heap;
    int32_t* sub_buf = sub_stack;
    int32_t* keep_buf = keep_stack;
    if (max_pairs > kStackExpCap) {
        sub_heap.resize((size_t) max_pairs);
        keep_heap.resize((size_t) max_pairs);
        sub_buf = sub_heap.data();
        keep_buf = keep_heap.data();
    }
    int n_sub = 0, n_keep = 0;
    for (int t = 0; t < n_nodes; ++t) {
        const uint32_t bit = 1u << t;
        const bool in_sub = (sub_mask & bit) != 0u;
        const bool in_keep = (keep_mask & bit) != 0u;
        if (!in_sub && !in_keep) continue;
        const int base = t * top_k;
        for (int j = 0; j < top_k; ++j) {
            // S3-07 STRICT FENCE: inspect SSD (tier == 2) ONLY; ignore VRAM (0), RAM (1), Peer (3), Dropped (255).
            if (tok_tier[base + j] != kTierSsd) continue;
            const int32_t e = tok_experts[base + j];
            if (e < 0) continue;
            if (in_sub) sub_buf[n_sub++] = e;
            else keep_buf[n_keep++] = e;
        }
    }
    if (n_sub == 0) return 0;
    n_sub = sort_unique_i32(sub_buf, n_sub);
    n_keep = sort_unique_i32(keep_buf, n_keep);
    int delta = 0, i = 0, j = 0;
    while (i < n_sub && j < n_keep) {
        if (sub_buf[i] < keep_buf[j]) {
            ++delta;
            ++i;
        } else if (sub_buf[i] > keep_buf[j]) {
            ++j;
        } else {
            ++i;
            ++j;
        }
    }
    delta += (n_sub - i);
    return delta;
}

}  // namespace

void LeafShedState::init_chain(int nodes, const float* probs, uint32_t forced_grammar_mask) noexcept {
    const int n = std::clamp(nodes, 1, kMaxNodes);
    parent[0] = -1;
    for (int v = 1; v < n; ++v) parent[v] = v - 1;
    for (int v = n; v < kMaxNodes; ++v) parent[v] = -1;
    init_common(*this, n, probs, forced_grammar_mask);
}

void LeafShedState::init_tree(int nodes, const int32_t* parents, const float* probs,
                              uint32_t forced_grammar_mask) noexcept {
    const int n = std::clamp(nodes, 1, kMaxNodes);
    parent[0] = -1;
    for (int v = 1; v < n; ++v) {
        const int32_t p = parents ? parents[v] : (v - 1);
        parent[v] = (p >= 0 && p < v) ? p : 0;
    }
    for (int v = n; v < kMaxNodes; ++v) parent[v] = -1;
    init_common(*this, n, probs, forced_grammar_mask);
}

void init_chain(LeafShedState& st, int n_nodes, const float* surv_probs, uint32_t forced_grammar_mask) noexcept {
    st.init_chain(n_nodes, surv_probs, forced_grammar_mask);
}

void init_tree(LeafShedState& st, int n_nodes, const int32_t* parent, const float* surv_probs,
               uint32_t forced_grammar_mask) noexcept {
    st.init_tree(n_nodes, parent, surv_probs, forced_grammar_mask);
}

bool build_chain_surv_probs(int T, const int32_t* tokens, uint32_t fg_mask, const float* draft_probs, int n_draft_probs,
                            bool allow_fallback, const int32_t* fallback_ids, const float* fallback_conf,
                            int n_fallback, float* out_surv) noexcept {
    if (T <= 1 || !out_surv) return false;
    const int cap = std::min(T, LeafShedState::kMaxNodes);
    const float* src = nullptr;
    int np = 0;
    if (draft_probs != nullptr && n_draft_probs > 0) {
        src = draft_probs;
        np = std::min({n_draft_probs, cap - 1, LeafShedState::kMaxNodes - 1});
    } else if (allow_fallback && tokens && fallback_ids && fallback_conf && n_fallback >= cap - 1) {
        bool match = true;
        for (int i = 0; i < cap - 1 && match; ++i) match = (tokens[i + 1] == fallback_ids[i]);
        if (match) { src = fallback_conf; np = cap - 1; }
    }
    if (!src || np <= 0) return false;
    out_surv[0] = 1.0f;
    for (int v = 1; v < cap; ++v) {
        const bool forced = (v < 32) && (((fg_mask >> v) & 1u) != 0u);
        const float p = (forced || (v - 1) >= np) ? 1.0f
                      : (std::isfinite(src[v - 1]) ? std::clamp(src[v - 1], 0.0f, 1.0f) : 1.0f);
        out_surv[v] = out_surv[v - 1] * p;
    }
    return true;
}

uint32_t shed_ssd_leaves(LeafShedState& st, const LeafShedConfig& cfg, int layer, const int32_t* tok_experts,
                         const uint8_t* tok_tier, int top_k) {
    st.active_mask |= 1u;
    if (st.n_nodes <= 1 || cfg.n_layers <= 0 || !tok_experts || !tok_tier || top_k <= 0) return st.active_mask;
    const int L = cfg.n_layers;
    const int l = std::clamp(layer, 0, L - 1);
    const double rem_layers = (double) std::max(0, L - 1 - l);
    const double rem_frac = std::max(0.0, (double) (L - l) / (double) L);
    const double decay = std::pow(rem_frac, cfg.gamma);

    // Filtration-safe (F_{<=v}) subtree-closed shedding top-down (root 0 & protected ancestors never shed):
    // evaluate each node v strictly on v's own unique SSD misses against active non-descendants (on chains,
    // strictly ancestors 0..v-1) so whether v survives is 100% independent of future tokens in v's subtree.
    for (int v = 1; v < st.n_nodes; ++v) {
        const uint32_t vbit = 1u << v;
        if ((st.active_mask & vbit) == 0u || (st.protected_mask & vbit) != 0u) continue;
        const uint32_t sub_mask = st.active_mask & st.desc_mask[v];
        if (sub_mask == 0u || (sub_mask & st.protected_mask) != 0u) continue;
        const uint32_t keep_mask = st.active_mask & ~sub_mask;

        const int delta_miss = count_ssd_only_delta(vbit, keep_mask, st.n_nodes, tok_experts, tok_tier, top_k);
        // S3-07: a node with zero SSD misses on this layer (e.g. VRAM/RAM/Peer only) is NEVER shed.
        if (delta_miss <= 0) continue;

        const double dm = (double) delta_miss;
        const double cum_new = st.cum_misses[v] + dm;
        const double avg_rate = cum_new / ((double) l + 4.0);
        const double est_future = std::min(avg_rate * rem_layers, 2.0 * dm);
        const double exp_cost = dm + est_future;
        const double thresh = (double) st.surv_probs[v] * decay * cfg.budget_misses;

        if (cfg.budget_misses <= 0.0 || exp_cost > thresh || cum_new > cfg.budget_misses) {
            st.active_mask &= ~sub_mask;
            st.shed_count += std::popcount(sub_mask);
        } else {
            st.cum_misses[v] = cum_new;
        }
    }
    st.active_mask |= 1u;
    return st.active_mask;
}

int parent_preserved_accept(const int32_t* draft_tokens, const int32_t* target_picks, int T, uint32_t active_mask,
                            int32_t* out_accepted_tokens) noexcept {
    if (T <= 0 || !draft_tokens || !target_picks || (active_mask & 1u) == 0u) return 0;
    const int cap = std::min(T, LeafShedState::kMaxNodes);
    for (int u = 0; u < cap; ++u) {
        const int32_t pick = target_picks[u];
        if (out_accepted_tokens) out_accepted_tokens[u] = pick;
        const int child = u + 1;
        if (child >= cap) return cap;
        if (pick != draft_tokens[child]) return child;
        // Parent-preserved D_TV = 0 boundary: child matched, but child was shed -> accept pick as bonus and stop.
        if ((active_mask & (1u << child)) == 0u) return child;
    }
    return cap;
}

int survival_bucket(int min_tok) noexcept {
    if (min_tok <= 1) return 0;
    if (min_tok <= 3) return 1;
    return 2;
}

void sort_ssd_misses(SsdMissKey* items, int n) {
    if (!items || n <= 1) return;
    std::sort(items, items + n, [](const SsdMissKey& a, const SsdMissKey& b) {
        const int ba = survival_bucket(a.min_tok), bb = survival_bucket(b.min_tok);
        if (ba != bb) return ba < bb;
        if (a.file_id != b.file_id) return a.file_id < b.file_id;
        if (a.byte_offset != b.byte_offset) return a.byte_offset < b.byte_offset;
        return a.orig_idx < b.orig_idx;
    });
}

int select_root_lookahead_rows(uint32_t active_mask, const float* surv_probs, int n_nodes, float min_surv,
                               int* out_rows, int max_out) {
    if (!out_rows || max_out <= 0 || n_nodes <= 0 || (active_mask & 1u) == 0u) return 0;
    const int cap = std::min(n_nodes, LeafShedState::kMaxNodes);
    int out_n = 0;
    out_rows[out_n++] = 0;   // Root 0 is always first.
    if (out_n >= max_out) return out_n;

    int cand[LeafShedState::kMaxNodes];
    int n_cand = 0;
    for (int v = 1; v < cap; ++v) {
        if ((active_mask & (1u << v)) == 0u) continue;
        const float sp = surv_probs ? surv_probs[v] : 1.0f;
        if (sp >= min_surv) cand[n_cand++] = v;
    }
    std::sort(cand, cand + n_cand, [&](int a, int b) {
        const float sa = surv_probs ? surv_probs[a] : 1.0f;
        const float sb = surv_probs ? surv_probs[b] : 1.0f;
        if (sa != sb) return sa > sb;
        return a < b;
    });
    for (int i = 0; i < n_cand && out_n < max_out; ++i) out_rows[out_n++] = cand[i];
    return out_n;
}

void SpecQuarantineRing::clear() noexcept {
    for (Entry& e : ring_) e = Entry{};
}

bool SpecQuarantineRing::stage(int32_t layer, int32_t expert, int32_t min_tok_idx, uint32_t tok_mask) noexcept {
    // tok0 goes straight to main cache; quarantine holds strictly tok1+ speculative misses.
    if (min_tok_idx < 1) return false;
    const uint32_t m = tok_mask & ~1u;
    int free_idx = -1;
    for (int i = 0; i < kCapacity; ++i) {
        if (ring_[i].valid) {
            if (ring_[i].layer == layer && ring_[i].expert == expert) {
                ring_[i].min_tok_idx = std::min(ring_[i].min_tok_idx, min_tok_idx);
                ring_[i].tok_mask |= m;
                ring_[i].stamp = next_stamp_++;
                return true;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    int slot = free_idx;
    if (slot < 0) {
        // Evict deepest min_tok_idx; tie-break oldest stamp.
        slot = 0;
        for (int i = 1; i < kCapacity; ++i) {
            if (ring_[i].min_tok_idx > ring_[slot].min_tok_idx ||
                (ring_[i].min_tok_idx == ring_[slot].min_tok_idx && ring_[i].stamp < ring_[slot].stamp)) {
                slot = i;
            }
        }
    }
    ring_[slot] = Entry{layer, expert, min_tok_idx, m, next_stamp_++, true};
    return true;
}

int SpecQuarantineRing::commit(int n_commit, std::vector<Entry>& promoted_out) {
    promoted_out.clear();
    const uint32_t commit_mask =
        (n_commit <= 0) ? 0u : (n_commit >= 32 ? ~0u : ((1u << n_commit) - 1u));
    for (Entry& e : ring_) {
        if (e.valid && n_commit > 0 && e.min_tok_idx < n_commit && (e.tok_mask & commit_mask) != 0u) {
            promoted_out.push_back(e);
        }
        e = Entry{};
    }
    return (int) promoted_out.size();
}

int SpecQuarantineRing::size() const noexcept {
    int n = 0;
    for (const Entry& e : ring_) n += e.valid ? 1 : 0;
    return n;
}

}  // namespace basalt::spec
