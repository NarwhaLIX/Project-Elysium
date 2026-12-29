// include/basalt/core/rls_cache_policy.hpp - RLS_ExactC_v05 online multi-decay scorer, default-ON
// multiplicative admission hysteresis, and zero-IO per-layer Belady Shield (header free of CUDA).
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core {

/// Per-layer online multi-decay RLS cache scorer (`RLS_ExactC_v05`), multiplicative admission hysteresis,
/// and per-layer token-clock Belady Shield (`layer_step_clock[l]`, 1 tick/token per layer).
class RlsCachePolicy {
public:
    static constexpr double kGammaFast = 0.80;
    static constexpr double kGammaSlow = 0.995;
    static constexpr double kGammaWeight = 0.94;
    static constexpr double kEwmaGamma = 0.94;
    static constexpr double kForgetLambda = 0.99;
    static constexpr double kThetaMin = 0.02;
    static constexpr double kThetaMax = 4.0;
    static constexpr double kDiagFloor = 1e-5;
    static constexpr double kTraceCap = 30.0;
    static constexpr double kRenormFloor = 1e-50;
    static constexpr double kDefaultAdmitRatio = 1.10;
    static constexpr double kDefaultPromoteRatio = 2.0;

    RlsCachePolicy() = default;
    RlsCachePolicy(int n_layers, int n_expert, double ewma_gamma = kEwmaGamma);

    void init(int n_layers, int n_expert, double ewma_gamma = kEwmaGamma);
    void reset();
    void reset_layer(int layer);

    /// Exact `RLS_ExactC_v05` O(K) lazy-decay per-layer update: snapshots pre-touch scores, applies forgetting ONCE
    /// per layer-step, stride-rotates up to 32 active unique experts (y=1.0) across `[0, n_u)` + 4 deterministic
    /// negatives `(step * 13 + neg * 29) % E` (y=0.0), symmetric PSD Joseph-form covariance update, then lazy-decayed
    /// bias-corrected EWMA.
    void update_layer(int layer, const int32_t* experts, const float* weights, int n);

    /// Advances layer `layer`'s independent token clock (never a global step clock).
    void advance_layer_clock(int layer, int64_t ticks = 1);
    int64_t layer_clock(int layer) const;

    /// Shields `experts[0..n_experts)` in `layer` against eviction for `ttl_steps` ticks of `layer_clock(layer)`.
    void set_belady_shield(int layer, const int32_t* experts, int n_experts, int64_t ttl_steps);
    bool is_protected(int layer, int expert) const;
    int64_t protect_until(int layer, int expert) const;

    /// Multiplicative admission hysteresis: empty slots (`victim < 0`) and cold layers admit; Belady-shielded victims
    /// never evict. With `pre_touch = false` (default), compares post-update `score()`. With `pre_touch = true`,
    /// compares pre-update `score_before()` (admitting immediately on cold untouched victims `score_before <= 0.0` or
    /// `step <= 1`, while blocking unseen 1st-touch misses from evicting warm residents).
    bool allows_admit(int layer, int incoming, int victim, double ratio = kDefaultAdmitRatio,
                      bool pre_touch = false) const;

    double score(int layer, int expert) const {
        if (!valid_pair(layer, expert)) return 0.0;
        const size_t l = (size_t) layer;
        const Feat& ft = feat_[l * (size_t) n_expert_ + (size_t) expert];
        return b0_[l] * ft.f + b1_[l] * ft.s + b2_[l] * ft.w;
    }
    double score_before(int layer, int expert) const;
    int64_t step(int layer) const;
    const double* theta(int layer) const;
    const double* cov_p(int layer) const;
    int n_layers() const { return n_layers_; }
    int n_expert() const { return n_expert_; }
    bool empty() const { return n_layers_ <= 0 || n_expert_ <= 0; }

private:
    struct Feat { double f = 0.0, s = 0.0, w = 0.0; };
    bool valid_layer(int l) const { return l >= 0 && l < n_layers_; }
    bool valid_pair(int l, int e) const { return valid_layer(l) && e >= 0 && e < n_expert_; }

    int n_layers_ = 0;
    int n_expert_ = 0;
    double ewma_gamma_ = kEwmaGamma;
    std::vector<Feat> feat_;
    std::vector<double> df_;
    std::vector<double> ds_;
    std::vector<double> dw_;
    std::vector<double> a0_;
    std::vector<double> a1_;
    std::vector<double> a2_;
    std::vector<double> b0_;
    std::vector<double> b1_;
    std::vector<double> b2_;
    std::vector<double> prev_b0_;
    std::vector<double> prev_b1_;
    std::vector<double> prev_b2_;
    std::vector<std::vector<std::pair<int32_t, double>>> prev_ov_;
    std::vector<int32_t> uniq_e_;
    std::vector<double> uniq_w_;
    std::vector<int64_t> protect_until_;
    std::vector<double> cf_;
    std::vector<double> cs_;
    std::vector<double> cw_;
    std::vector<double> scale_;
    std::vector<int64_t> step_;
    std::vector<int64_t> layer_clock_;
    std::vector<double> theta_;
    std::vector<double> cov_p_;
};

}  // namespace basalt::core
