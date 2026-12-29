// src/core/rls_cache_policy.cpp - Pure-host RLS_ExactC_v05 online scorer and Belady Shield (zero CUDA deps).
#include "basalt/core/rls_cache_policy.hpp"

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
    feat_.assign(LE, Feat{});
    df_.assign(L, 1.0);
    ds_.assign(L, 1.0);
    dw_.assign(L, 1.0);
    a0_.assign(L, 0.0);
    a1_.assign(L, 0.0);
    a2_.assign(L, 0.0);
    b0_.assign(L, 0.0);
    b1_.assign(L, 0.0);
    b2_.assign(L, 0.0);
    prev_b0_.assign(L, 0.0);
    prev_b1_.assign(L, 0.0);
    prev_b2_.assign(L, 0.0);
    prev_ov_.assign(L, {});
    for (auto& ov : prev_ov_) ov.reserve(16);
    uniq_e_.clear();
    uniq_e_.reserve((size_t) n_expert_);
    uniq_w_.clear();
    uniq_w_.reserve((size_t) n_expert_);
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
    std::fill_n(feat_.data() + off, E, Feat{});
    df_[l] = ds_[l] = dw_[l] = 1.0;
    a0_[l] = a1_[l] = a2_[l] = 0.0;
    b0_[l] = b1_[l] = b2_[l] = 0.0;
    prev_b0_[l] = prev_b1_[l] = prev_b2_[l] = 0.0;
    prev_ov_[l].clear();
    std::fill_n(protect_until_.data() + off, E, int64_t(0));
    cf_[l] = cs_[l] = cw_[l] = scale_[l] = 0.0;
    step_[l] = layer_clock_[l] = 0;
    reset_theta_p(&theta_[l * 3], &cov_p_[l * 9]);
}

void RlsCachePolicy::update_layer(int layer, const int32_t* experts, const float* weights, int n) {
    if (!valid_layer(layer) || n_expert_ <= 0) return;
    const int32_t E = n_expert_;
    const size_t l = (size_t) layer, off = l * (size_t) E;
    Feat* feat = feat_.data() + off;
    double* th = theta_.data() + l * 3;
    double* P = cov_p_.data() + l * 9;
    double cf = cf_[l], cs = cs_[l], cw = cw_[l], sc = scale_[l];
    double df = df_[l], ds = ds_[l], dw = dw_[l];
    double b0 = b0_[l], b1 = b1_[l], b2 = b2_[l];
    const int64_t step = step_[l];

    uniq_e_.clear();
    uniq_w_.clear();
    if (experts && n > 0) {
        for (int i = 0; i < n; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= E) continue;
            const double wi = (weights && std::isfinite(weights[i]) && weights[i] > 0.0f) ? (double) weights[i] : 0.0;
            bool seen = false;
            for (size_t j = 0; j < uniq_e_.size(); ++j) {
                if (uniq_e_[j] == e) {
                    if (weights) uniq_w_[j] += wi;
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                uniq_e_.push_back(e);
                uniq_w_.push_back(wi);
            }
        }
    }
    const int n_u = (int) uniq_e_.size();

    if (std::min({df, ds, dw}) < kRenormFloor) {
        for (int32_t e = 0; e < E; ++e) {
            Feat& ft = feat[e];
            ft.f *= df;
            if (!std::isfinite(ft.f) || std::fabs(ft.f) < 1e-250) ft.f = 0.0;
            ft.s *= ds;
            if (!std::isfinite(ft.s) || std::fabs(ft.s) < 1e-250) ft.s = 0.0;
            ft.w *= dw;
            if (!std::isfinite(ft.w) || std::fabs(ft.w) < 1e-250) ft.w = 0.0;
        }
        df = ds = dw = 1.0;
        b0 = a0_[l];
        b1 = a1_[l];
        b2 = a2_[l];
    }

    auto& ov = prev_ov_[l];
    ov.clear();
    if (step == 0) {
        prev_b0_[l] = prev_b1_[l] = prev_b2_[l] = 0.0;
    } else {
        prev_b0_[l] = b0;
        prev_b1_[l] = b1;
        prev_b2_[l] = b2;
        for (int i = 0; i < n_u; ++i) {
            const int32_t e = uniq_e_[(size_t) i];
            const Feat& ft = feat[e];
            ov.emplace_back(e, b0 * ft.f + b1 * ft.s + b2 * ft.w);
        }
    }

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

        const double idf = df / ((cf > 1e-6) ? cf : 1e-6);
        const double ids = ds / ((cs > 1e-6) ? cs : 1e-6);
        const double idw = dw / ((cw > 1e-6) ? cw : 1e-6);
        int32_t upd[40];
        int n_upd = 0;
        if (n_u <= 32) {
            for (int i = 0; i < n_u; ++i) upd[n_upd++] = uniq_e_[(size_t) i];
        } else {
            const size_t rot = (size_t) (step % (int64_t) n_u);
            for (int k = 0; k < 32; ++k) {
                const size_t idx = (((size_t) k * (size_t) n_u) / 32u + rot) % (size_t) n_u;
                upd[n_upd++] = uniq_e_[idx];
            }
        }
        const int n_pos = n_upd;
        for (int neg = 0; neg < 4 && n_upd < 40; ++neg) {
            const int32_t cand = (int32_t) ((step * 13LL + (int64_t) neg * 29LL) % (int64_t) E);
            bool is_pos = false;
            for (int i = 0; i < n_u && !is_pos; ++i) is_pos = (uniq_e_[(size_t) i] == cand);
            if (!is_pos) upd[n_upd++] = cand;
        }

        for (int ui = 0; ui < n_upd; ++ui) {
            const int32_t e = upd[ui];
            const double y_e = (ui < n_pos) ? 1.0 : 0.0;
            const Feat& ft = feat[e];
            const double x[3] = {ft.f * idf, ft.s * ids, ft.w * idw};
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
                for (int b = 0; b < 3; ++b) {
                    A[a * 3 + b] = ((a == b) ? 1.0 : 0.0) - k[a] * x[b];
                    AP[a * 3 + b] = P[a * 3 + b] - k[a] * Px[b];
                }
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    Pn[a * 3 + b] = AP[a * 3] * A[b * 3] + AP[a * 3 + 1] * A[b * 3 + 1] +
                                    AP[a * 3 + 2] * A[b * 3 + 2] + k[a] * k[b];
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

    df *= kGammaFast;
    ds *= kGammaSlow;
    dw *= kGammaWeight;
    const double inc_f = (1.0 - kGammaFast) / df;
    const double inc_s = (1.0 - kGammaSlow) / ds;
    const double inc_w = (1.0 - kGammaWeight) / dw;
    const double def_w = (n_u > 0) ? (1.0 / (double) n_u) : 0.0;
    for (int i = 0; i < n_u; ++i) {
        const int32_t e = uniq_e_[(size_t) i];
        const double w = weights ? uniq_w_[(size_t) i] : def_w;
        Feat& ft = feat[e];
        ft.f += inc_f;
        ft.s += inc_s;
        ft.w += inc_w * w;
    }
    cf = cf * kGammaFast + (1.0 - kGammaFast);
    cs = cs * kGammaSlow + (1.0 - kGammaSlow);
    cw = cw * kGammaWeight + (1.0 - kGammaWeight);
    sc = sc * ewma_gamma_ + 1.0;
    cf_[l] = cf; cs_[l] = cs; cw_[l] = cw; scale_[l] = sc;
    df_[l] = df; ds_[l] = ds; dw_[l] = dw;
    step_[l] = step + 1;

    const double a0 = sc * th[0] / ((cf > 1e-6) ? cf : 1e-6);
    const double a1 = sc * th[1] / ((cs > 1e-6) ? cs : 1e-6);
    const double a2 = sc * th[2] / ((cw > 1e-6) ? cw : 1e-6);
    a0_[l] = a0; a1_[l] = a1; a2_[l] = a2;
    b0_[l] = a0 * df;
    b1_[l] = a1 * ds;
    b2_[l] = a2 * dw;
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

bool RlsCachePolicy::allows_admit(int layer, int incoming, int victim, double ratio, bool pre_touch) const {
    if (victim < 0 || !valid_layer(layer)) return true;
    if (is_protected(layer, victim)) return false;
    const double r = (std::isfinite(ratio) && ratio > 0.0) ? ratio : kDefaultAdmitRatio;
    if (pre_touch) {
        if (step_[(size_t) layer] <= 1) return true;
        const double pv = score_before(layer, victim);
        if (pv <= 0.0) return true;
        return score_before(layer, incoming) > pv * r;
    }
    if (step_[(size_t) layer] == 0) return true;
    return score(layer, incoming) > score(layer, victim) * r;
}

double RlsCachePolicy::score_before(int layer, int expert) const {
    if (!valid_pair(layer, expert)) return 0.0;
    const size_t l = (size_t) layer;
    if (step_[l] <= 1) return 0.0;
    for (const auto& [e, s] : prev_ov_[l]) {
        if (e == expert) return s;
    }
    const Feat& ft = feat_[l * (size_t) n_expert_ + (size_t) expert];
    return prev_b0_[l] * ft.f + prev_b1_[l] * ft.s + prev_b2_[l] * ft.w;
}

int64_t RlsCachePolicy::step(int layer) const { return valid_layer(layer) ? step_[(size_t) layer] : 0; }
const double* RlsCachePolicy::theta(int layer) const { return valid_layer(layer) ? theta_.data() + (size_t) layer * 3 : nullptr; }
const double* RlsCachePolicy::cov_p(int layer) const { return valid_layer(layer) ? cov_p_.data() + (size_t) layer * 9 : nullptr; }

}  // namespace basalt::core
