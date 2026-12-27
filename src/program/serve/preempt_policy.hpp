// src/program/serve/preempt_policy.hpp - decides whether a batch admission refused by the KV pool waits for a running
// slot's end or preempts the newest running slots.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::program::serve {

struct RunningSlotCandidate {
    int slot = -1;
    int64_t positions = 0;
    int64_t started_at = 0;   // monotonic start order (larger = newer)
    int fits_after = -1;      // ModelSession::kv_fits_after: 1 fits, 0 short, -1 unknown
};

/// Returns the running slots to preempt (newest first) for an admission needing `positions`, or empty when the request
/// should wait for a running slot's end. When any candidate reports a pool-budget fit (`fits_after >= 0`), the request
/// waits iff at least one running slot's end makes room (`fits_after > 0`). Otherwise (models without a counted pool or
/// non-pool refusals) it falls back to waiting while `positions <= longest`.
inline std::vector<int> preempt_order(int64_t positions, const std::vector<RunningSlotCandidate>& running) {
    if (running.empty()) return {};
    int64_t longest = 0;
    bool any_checked = false, any_fits = false;
    for (const RunningSlotCandidate& c : running) {
        longest = std::max(longest, c.positions);
        if (c.fits_after >= 0) {
            any_checked = true;
            if (c.fits_after > 0) any_fits = true;
        }
    }
    if (any_checked ? any_fits : positions <= longest) return {};
    std::vector<size_t> idx(running.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return running[a].started_at > running[b].started_at; });
    std::vector<int> out;
    out.reserve(idx.size());
    for (const size_t i : idx) out.push_back(running[i].slot);
    return out;
}

struct ServeAdmissionGuard {
    int64_t min_expert_slots = 0;
    double max_itl_ms = 0.0;
};

inline bool admission_guard_refuse(int64_t active_expert_slots, bool has_expert_slots, double predicted_itl_ms,
                                   const ServeAdmissionGuard& g, std::string* why = nullptr) {
    if (g.min_expert_slots > 0 && has_expert_slots && active_expert_slots < g.min_expert_slots) {
        if (why) *why = "active GPU expert slots (" + std::to_string(active_expert_slots) + ") < --min-expert-slots " + std::to_string(g.min_expert_slots);
        return true;
    }
    if (g.max_itl_ms > 0.0 && std::isfinite(predicted_itl_ms) && predicted_itl_ms > g.max_itl_ms) {
        if (why) *why = "predicted ITL (" + std::to_string((int64_t) std::llround(predicted_itl_ms)) + " ms) > --max-itl-ms";
        return true;
    }
    return false;
}

}  // namespace basalt::program::serve
