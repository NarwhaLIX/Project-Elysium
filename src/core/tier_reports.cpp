// src/core/tier_reports.cpp - a session's reports over its expert tiers and ExpertTier::report.
#include "basalt/core/tier_reports.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/rls_cache_policy.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/program/expert_spill.hpp"

namespace basalt::core {

model::ModelSession::ExpertCounts tier_counts(Tiers tiers) {
    model::ModelSession::ExpertCounts n;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.peer += t->peer_lookups();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers) {
    std::vector<model::ModelSession::CardExperts> out;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        for (const ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        std::vector<uint8_t> c_home;
        std::vector<uint32_t> c_look;
        t->expert_pairs(c_home, c_look);
        pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
        lookups.insert(lookups.end(), c_look.begin(), c_look.end());
        any = true;
    }
    total = (int64_t) pair_home.size();
    expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
    return any;
}

std::string tier_info_words(Tiers tiers, const std::string& kv) {
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        slots += (int64_t) t->gpu_slots();
        primary += (int64_t) t->slots();
        ram_mib += t->ram_bytes() >> 20;
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    if (!any) return {};
    return "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
           " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill);
}

void ExpertTier::report(const char* tag) const {
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed));
    if (const kernels::cpu::ExpertPool* pl = pool(); pl && pl->multi_bytes > 0) {
        const double ms = pl->ms_multi_gu + pl->ms_multi_down;
        basalt::log::info(s_.area.c_str(), "TIER %s: the CPU pool's batches: %.0f MB in %.1f ms, %.1f GB/s", tag,
                          (double) pl->multi_bytes / 1e6, ms, (double) pl->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
    }
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into %s (%s)", tag, (long long) read_,
                          direct_vram_ssd_ ? "the staging ring" : "the RAM tier",
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

// ---- ExpertTier victim selection & RLS/Belady helpers (moved from rls_cache_policy.cpp so rls_policy is pure-host) ----

bool ExpertTier::rls_active() const { return s_.rls_eviction && looks_.empty() && s_.admit_uses == 0; }

RlsCachePolicy* ExpertTier::ensure_rls() {
    const int nl = n_layers_ > 0 ? n_layers_ : s_.n_layers;
    const int ne = n_expert_ > 0 ? n_expert_ : s_.n_expert;
    if (nl <= 0 || ne <= 0) return nullptr;
    if (!rls_ || rls_->n_layers() != nl || rls_->n_expert() != ne) rls_ = std::make_unique<RlsCachePolicy>(nl, ne);
    return rls_.get();
}

void ExpertTier::set_belady_shield(int layer, const int32_t* experts, int n_experts, int64_t ttl_steps) {
    if (RlsCachePolicy* rp = ensure_rls()) rp->set_belady_shield(layer, experts, n_experts, ttl_steps);
}

void ExpertTier::set_coupled_imc(float alpha, int m_star) {
    coupled_imc_alpha_ = alpha;
    coupled_imc_m_star_ = m_star;
}

bool ExpertTier::rls_allows_slot(int layer, int incoming, bool homes_too, double ratio) const {
    if (!rls_active() || !rls_) return true;
    uint64_t best = 0;
    const int32_t vs = oldest_slot(layer, homes_too, best, blob_bytes_at(layer, incoming));
    if (vs < 0 || best == tick_) return false;
    return rls_->allows_admit(layer, incoming, owner_[(size_t) vs], ratio, /*pre_touch=*/true);
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    double best_score = 0.0;
    bool best_empty = false, best_prot = true;
    const size_t base = (size_t) layer * n_expert_;
    const bool use_looks = !looks_.empty();
    const bool use_rls = !use_looks && rls_active() && rls_ != nullptr;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if ((use_looks || use_rls) && !empty && st == tick_) continue;
            const bool prot = !empty && rls_ != nullptr && rls_->is_protected(layer, o);
            const uint16_t lk = (use_looks && !empty) ? looks_[base + o] : 0;
            const double sc = (use_rls && !empty) ? rls_->score(layer, o) : 0.0;
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (prot != best_prot) take = !prot;
            else if (use_looks && lk != best_looks) take = lk < best_looks;
            else if (use_looks && lk == 0 && cap != best_cap) take = cap < best_cap;
            else if (use_rls && sc == 0.0 && best_score == 0.0 && cap != best_cap) take = cap < best_cap;
            else if (use_rls && sc != best_score) take = sc < best_score;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st; best_looks = lk; best_score = sc;
                best_cap = cap; best_empty = empty; best_prot = prot;
                slot = (int32_t) s;
            }
        }
    };
    if (homes_.main == 0 || (homes_too && (spare_[(size_t) layer] >= 0 || direct_vram_ssd_)))
        scan(base_lo_[(size_t) layer], live_n(layer));
    if (ext_per_layer_) scan(base_slots() + (int64_t) layer * ext_per_layer_, ext_per_layer_);
    if (slot < 0 && (use_looks || use_rls)) best = tick_;
    return slot;
}

}  // namespace basalt::core
