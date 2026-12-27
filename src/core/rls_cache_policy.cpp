// src/core/rls_cache_policy.cpp - RLS_ExactC_v05 online scorer, Belady Shield, and ExpertTier victim selection.
#include "basalt/core/rls_cache_policy.hpp"

#include "basalt/core/expert_tier.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::core {

namespace {

void reset_theta_p(double* th, double* P) {
    th[0] = 0.30; th[1] = 0.55; th[2] = 0.15;
    std::memset(P, 0, 9 * sizeof(double));
    P[0] = P[4] = P[8] = 1.0 / 3.0;
}

}  // namespace

RlsCachePolicy::RlsCachePolicy(int n_layers, int n_expert, double ewma_gamma) {
    init(n_layers, n_expert, ewma_gamma);
}

void RlsCachePolicy::init(int n_layers, int n_expert, double ewma_gamma) {
    n_layers_ = std::max(0, n_layers);
    n_expert_ = std::max(0, n_expert);
    ewma_gamma_ = (std::isfinite(ewma_gamma) && ewma_gamma >= 0.0 && ewma_gamma < 1.0) ? ewma_gamma : kEwmaGamma;
    const size_t L = (size_t) n_layers_, LE = L * (size_t) n_expert_;
    ff_.assign(LE, 0.0);
    fs_.assign(LE, 0.0);
    fw_.assign(LE, 0.0);
    score_.assign(LE, 0.0);
    protect_until_.assign(LE, 0);
    cf_.assign(L, 0.0);
    cs_.assign(L, 0.0);
    cw_.assign(L, 0.0);
    scale_.assign(L, 0.0);
    step_.assign(L, 0);
    layer_clock_.assign(L, 0);
    theta_.assign(L * 3, 0.0);
    cov_p_.assign(L * 9, 0.0);
    for (int l = 0; l < n_layers_; ++l) reset_theta_p(&theta_[(size_t) l * 3], &cov_p_[(size_t) l * 9]);
}

void RlsCachePolicy::reset() {
    for (int l = 0; l < n_layers_; ++l) reset_layer(l);
}

void RlsCachePolicy::reset_layer(int layer) {
    if (!valid_layer(layer)) return;
    const size_t l = (size_t) layer, E = (size_t) n_expert_, off = l * E;
    std::fill_n(ff_.data() + off, E, 0.0);
    std::fill_n(fs_.data() + off, E, 0.0);
    std::fill_n(fw_.data() + off, E, 0.0);
    std::fill_n(score_.data() + off, E, 0.0);
    std::fill_n(protect_until_.data() + off, E, int64_t(0));
    cf_[l] = cs_[l] = cw_[l] = scale_[l] = 0.0;
    step_[l] = layer_clock_[l] = 0;
    reset_theta_p(&theta_[l * 3], &cov_p_[l * 9]);
}

void RlsCachePolicy::update_layer(int layer, const int32_t* experts, const float* weights, int n) {
    if (!valid_layer(layer) || n_expert_ <= 0) return;
    const int32_t E = n_expert_;
    const size_t l = (size_t) layer, off = l * (size_t) E;
    double* ff = ff_.data() + off;
    double* fs = fs_.data() + off;
    double* fw = fw_.data() + off;
    double* sc_out = score_.data() + off;
    double* th = theta_.data() + l * 3;
    double* P = cov_p_.data() + l * 9;
    double cf = cf_[l], cs = cs_[l], cw = cw_[l], sc = scale_[l];
    const int64_t step = step_[l];

    std::vector<int32_t> uniq_e;
    std::vector<double> uniq_w;
    if (experts && n > 0) {
        const size_t reserve_n = (size_t) std::min(n, E);
        uniq_e.reserve(reserve_n);
        uniq_w.reserve(reserve_n);
        for (int i = 0; i < n; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= E) continue;
            bool seen = false;
            for (size_t j = 0; j < uniq_e.size(); ++j) {
                if (uniq_e[j] == e) {
                    if (weights) uniq_w[j] += (double) weights[i];
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                uniq_e.push_back(e);
                uniq_w.push_back(weights ? (double) weights[i] : 0.0);
            }
        }
    }
    const int n_u = (int) uniq_e.size();

    if (step > 0) {
        const double inv_lam = 1.0 / kForgetLambda;
        for (int idx = 0; idx < 9; ++idx) P[idx] *= inv_lam;
        const double tr0 = P[0] + P[4] + P[8];
        if (!std::isfinite(tr0) || tr0 <= 0.0) {
            reset_theta_p(th, P);
        } else if (tr0 > kTraceCap) {
            const double sf = kTraceCap / tr0;
            for (int idx = 0; idx < 9; ++idx) P[idx] *= sf;
        }

        const double icf = 1.0 / ((cf > 1e-6) ? cf : 1e-6);
        const double ics = 1.0 / ((cs > 1e-6) ? cs : 1e-6);
        const double icw = 1.0 / ((cw > 1e-6) ? cw : 1e-6);
        int32_t upd[40];
        int n_upd = 0;
        for (int i = 0; i < n_u && n_upd < 32; ++i) upd[n_upd++] = uniq_e[(size_t) i];
        const int n_pos = n_upd;
        for (int neg = 0; neg < 4 && n_upd < 40; ++neg) {
            const int32_t cand = (int32_t) ((step * 13LL + (int64_t) neg * 29LL) % (int64_t) E);
            bool is_pos = false;
            for (int i = 0; i < n_u && !is_pos; ++i) is_pos = (uniq_e[(size_t) i] == cand);
            if (!is_pos) upd[n_upd++] = cand;
        }

        for (int ui = 0; ui < n_upd; ++ui) {
            const int32_t e = upd[ui];
            const double y_e = (ui < n_pos) ? 1.0 : 0.0;
            const double x[3] = {ff[e] * icf, fs[e] * ics, fw[e] * icw};
            if (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < 1e-12) continue;

            const double Px[3] = {
                P[0] * x[0] + P[1] * x[1] + P[2] * x[2],
                P[3] * x[0] + P[4] * x[1] + P[5] * x[2],
                P[6] * x[0] + P[7] * x[1] + P[8] * x[2],
            };
            const double xPx = x[0] * Px[0] + x[1] * Px[1] + x[2] * Px[2];
            const double inv_d = 1.0 / (1.0 + ((xPx > 0.0) ? xPx : 0.0));
            const double k[3] = {Px[0] * inv_d, Px[1] * inv_d, Px[2] * inv_d};
            const double err = y_e - (th[0] * x[0] + th[1] * x[1] + th[2] * x[2]);
            double s_th = 0.0;
            for (int a = 0; a < 3; ++a) {
                th[a] = std::clamp(th[a] + k[a] * err, kThetaMin, kThetaMax);
                s_th += th[a];
            }
            if (s_th > 1e-9) {
                const double is = 1.0 / s_th;
                th[0] *= is; th[1] *= is; th[2] *= is;
            }
            double A[9], AP[9], Pn[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) A[a * 3 + b] = ((a == b) ? 1.0 : 0.0) - k[a] * x[b];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    AP[a * 3 + b] = A[a * 3] * P[b] + A[a * 3 + 1] * P[3 + b] + A[a * 3 + 2] * P[6 + b];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    Pn[a * 3 + b] = AP[a * 3] * A[b * 3] + AP[a * 3 + 1] * A[b * 3 + 1] + AP[a * 3 + 2] * A[b * 3 + 2] + k[a] * k[b];
            for (int a = 0; a < 3; ++a) {
                for (int b = a; b < 3; ++b) P[a * 3 + b] = P[b * 3 + a] = 0.5 * (Pn[a * 3 + b] + Pn[b * 3 + a]);
                if (P[a * 3 + a] < kDiagFloor) P[a * 3 + a] = kDiagFloor;
            }
        }

        bool bad = false;
        for (int a = 0; a < 3; ++a) bad = bad || !std::isfinite(th[a]);
        for (int idx = 0; idx < 9; ++idx) bad = bad || !std::isfinite(P[idx]);
        if (bad) {
            reset_theta_p(th, P);
        } else {
            const double tr = P[0] + P[4] + P[8];
            if (tr > kTraceCap) {
                const double sf = kTraceCap / tr;
                for (int idx = 0; idx < 9; ++idx) P[idx] *= sf;
            }
            for (int a = 0; a < 3; ++a)
                if (P[a * 3 + a] < kDiagFloor) P[a * 3 + a] = kDiagFloor;
        }
    }

    for (int32_t e = 0; e < E; ++e) {
        ff[e] *= kGammaFast;
        fs[e] *= kGammaSlow;
        fw[e] *= kGammaWeight;
    }
    const double def_w = (n_u > 0) ? (1.0 / (double) n_u) : 0.0;
    for (int i = 0; i < n_u; ++i) {
        const int32_t e = uniq_e[(size_t) i];
        const double w = weights ? uniq_w[(size_t) i] : def_w;
        ff[e] += (1.0 - kGammaFast);
        fs[e] += (1.0 - kGammaSlow);
        fw[e] += (1.0 - kGammaWeight) * w;
    }
    cf = cf * kGammaFast + (1.0 - kGammaFast);
    cs = cs * kGammaSlow + (1.0 - kGammaSlow);
    cw = cw * kGammaWeight + (1.0 - kGammaWeight);
    sc = sc * ewma_gamma_ + 1.0;
    cf_[l] = cf; cs_[l] = cs; cw_[l] = cw; scale_[l] = sc;
    step_[l] = step + 1;

    const double a0 = sc * th[0] / ((cf > 1e-6) ? cf : 1e-6);
    const double a1 = sc * th[1] / ((cs > 1e-6) ? cs : 1e-6);
    const double a2 = sc * th[2] / ((cw > 1e-6) ? cw : 1e-6);
    for (int32_t e = 0; e < E; ++e) sc_out[e] = a0 * ff[e] + a1 * fs[e] + a2 * fw[e];
}

void RlsCachePolicy::advance_layer_clock(int layer, int64_t ticks) {
    if (valid_layer(layer) && ticks > 0) layer_clock_[(size_t) layer] += ticks;
}

int64_t RlsCachePolicy::layer_clock(int layer) const {
    return valid_layer(layer) ? layer_clock_[(size_t) layer] : 0;
}

void RlsCachePolicy::set_belady_shield(int layer, const int32_t* experts, int n_experts, int64_t ttl_steps) {
    if (!valid_layer(layer) || !experts || n_experts <= 0 || ttl_steps <= 0) return;
    const int64_t deadline = layer_clock_[(size_t) layer] + ttl_steps;
    int64_t* row = protect_until_.data() + (size_t) layer * (size_t) n_expert_;
    for (int i = 0; i < n_experts; ++i) {
        const int32_t e = experts[i];
        if (e >= 0 && e < n_expert_ && deadline > row[e]) row[e] = deadline;
    }
}

bool RlsCachePolicy::is_protected(int layer, int expert) const {
    return valid_pair(layer, expert) &&
           protect_until_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] > layer_clock_[(size_t) layer];
}

int64_t RlsCachePolicy::protect_until(int layer, int expert) const {
    return valid_pair(layer, expert) ? protect_until_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] : 0;
}

bool RlsCachePolicy::allows_admit(int layer, int incoming, int victim, double ratio) const {
    if (victim < 0 || !valid_layer(layer)) return true;
    if (is_protected(layer, victim)) return false;
    if (step_[(size_t) layer] == 0) return true;
    const double r = (std::isfinite(ratio) && ratio > 0.0) ? ratio : kDefaultAdmitRatio;
    return score(layer, incoming) > score(layer, victim) * r;
}

double RlsCachePolicy::score(int layer, int expert) const {
    return valid_pair(layer, expert) ? score_[(size_t) layer * (size_t) n_expert_ + (size_t) expert] : 0.0;
}

int64_t RlsCachePolicy::step(int layer) const { return valid_layer(layer) ? step_[(size_t) layer] : 0; }
const double* RlsCachePolicy::theta(int layer) const { return valid_layer(layer) ? theta_.data() + (size_t) layer * 3 : nullptr; }
const double* RlsCachePolicy::cov_p(int layer) const { return valid_layer(layer) ? cov_p_.data() + (size_t) layer * 9 : nullptr; }

// ---- ExpertTier victim selection & RLS/Belady helpers (extracted from expert_tier_lookup.cpp) ----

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
    return rls_->allows_admit(layer, incoming, owner_[(size_t) vs], ratio);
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
