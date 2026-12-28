// include/basalt/spec/leaf_shedding.hpp - W6-02b SSD-only leaf shedding (S3-07 strict fence) and
// W6-02a verify helpers: 3-tier survival-ranked NVMe sort, m=1 root lookahead, and 64-entry tok1+ quarantine ring.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::spec {

/// Expert residency tier codes passed to shed_ssd_leaves (S3-07: ONLY kTierSsd == 2 may trigger shedding).
inline constexpr uint8_t kTierVram = 0;
inline constexpr uint8_t kTierRam = 1;
inline constexpr uint8_t kTierSsd = 2;
inline constexpr uint8_t kTierPeer = 3;
inline constexpr uint8_t kTierDropped = 255;

struct LeafShedConfig {
    int n_layers = 0;
    double budget_misses = 0.0;
    double gamma = 0.5;
};

/// Per-window leaf shedding state (up to 32 draft/tree nodes; original slot indices are never renumbered).
struct LeafShedState {
    static constexpr int kMaxNodes = 32;

    uint32_t active_mask = 1u;      ///< bit 0 (root) is always 1
    uint32_t protected_mask = 1u;   ///< root 0 + forced-grammar nodes closed upward through ancestors
    int32_t parent[kMaxNodes] = {};
    uint32_t desc_mask[kMaxNodes] = {};
    float surv_probs[kMaxNodes] = {};
    double cum_misses[kMaxNodes] = {};
    int n_nodes = 0;
    int shed_count = 0;

    void init_chain(int nodes, const float* probs, uint32_t forced_grammar_mask = 0u) noexcept;
    void init_tree(int nodes, const int32_t* parents, const float* probs, uint32_t forced_grammar_mask = 0u) noexcept;
};

/// Convenience free-function wrappers matching LeafShedState::init_chain / init_tree.
void init_chain(LeafShedState& st, int n_nodes, const float* surv_probs, uint32_t forced_grammar_mask = 0u) noexcept;
void init_tree(LeafShedState& st, int n_nodes, const int32_t* parent, const float* surv_probs,
               uint32_t forced_grammar_mask = 0u) noexcept;

/// Build cumulative linear-chain survival probabilities out_surv[0..min(T, kMaxNodes)-1] from explicit host
/// draft_probs (preferred when non-null and n_draft_probs > 0) or strict full-prefix fallback_conf (only when
/// allow_fallback is true and tokens[1..cap-1] == fallback_ids[0..cap-2]). Forced-grammar slots take p = 1.0f.
bool build_chain_surv_probs(int T, const int32_t* tokens, uint32_t fg_mask, const float* draft_probs, int n_draft_probs,
                            bool allow_fallback, const int32_t* fallback_ids, const float* fallback_conf,
                            int n_fallback, float* out_surv) noexcept;

/// W6-02b SSD-only subtree-closed leaf peeling at `layer` (S3-07: inspects ONLY tok_tier == 2 / SSD).
/// Strictly F_{<=u}-measurable: uses only layer routing/tier and pre-verify surv_probs; never renumbers slots
/// and never sheds root 0, protected forced-grammar ancestors, or RAM/VRAM/Peer leaves. Returns updated active_mask.
uint32_t shed_ssd_leaves(LeafShedState& st, const LeafShedConfig& cfg, int layer, const int32_t* tok_experts,
                         const uint8_t* tok_tier, int top_k);

/// Parent-preserved chain acceptance (D_TV = 0): walks surviving chain t = 0..T-1; active parent u always
/// evaluates target_picks[u]; if target_picks[u] == draft_tokens[u + 1] and child u + 1 was shed, accepts
/// target_picks[u] as bonus token and stops cleanly (returns keep = u + 1).
int parent_preserved_accept(const int32_t* draft_tokens, const int32_t* target_picks, int T, uint32_t active_mask,
                            int32_t* out_accepted_tokens) noexcept;

/// W6-02a 3-tier survival-ranked NVMe miss sort key.
struct SsdMissKey {
    int32_t expert = 0;
    int32_t min_tok = 0;
    int32_t file_id = 0;
    uint64_t byte_offset = 0;
    int32_t orig_idx = 0;
};

/// Survival bucket: min_tok <= 1 -> 0, <= 3 -> 1, >= 4 -> 2.
int survival_bucket(int min_tok) noexcept;

/// Sort SSD misses by (survival_bucket(min_tok), file_id, byte_offset) with orig_idx tie-break.
void sort_ssd_misses(SsdMissKey* items, int n);

/// W6-02a verify m=1 root lookahead row selector: always places root 0 first, then active rows with
/// surv_probs[v] >= min_surv ordered by descending survival probability (up to max_out). Returns count written.
int select_root_lookahead_rows(uint32_t active_mask, const float* surv_probs, int n_nodes, float min_surv,
                               int* out_rows, int max_out);

/// W6-02a fixed 64-entry tok1+ speculative quarantine ring (tok0 bypasses quarantine straight to main cache).
class SpecQuarantineRing {
public:
    static constexpr int kCapacity = 64;

    struct Entry {
        int32_t layer = -1;
        int32_t expert = -1;
        int32_t min_tok_idx = 0;
        uint32_t tok_mask = 0u;
        uint64_t stamp = 0;
        bool valid = false;
    };

    void clear() noexcept;

    /// Stages ONLY min_tok_idx >= 1 (returns false for tok0). When full, evicts deepest min_tok_idx (tie-break oldest stamp).
    bool stage(int32_t layer, int32_t expert, int32_t min_tok_idx, uint32_t tok_mask) noexcept;

    /// Promotes ONLY entries with min_tok_idx < n_commit and (tok_mask & ((1u << n_commit) - 1u)) != 0, then clears ring.
    int commit(int n_commit, std::vector<Entry>& promoted_out);

    int size() const noexcept;
    const Entry* entries() const noexcept { return ring_; }

private:
    Entry ring_[kCapacity]{};
    uint64_t next_stamp_ = 1;
};

}  // namespace basalt::spec
