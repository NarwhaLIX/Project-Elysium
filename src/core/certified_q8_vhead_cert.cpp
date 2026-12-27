// src/core/certified_q8_vhead_cert.cpp - GPU-certified CertifiedQ8LmHead orchestrator (target: tiers).
// P0-05 (Z_lo/Z_hi over top_k), P0-06 (FP16-ceil err_l2 + FP32 fallback >65504), double outward-padded rn_bf16
// (logits_scaling > 1.0, e.g. 6.0), exact nucleus/CDF certification, P1-10 <=2048 chunking, mask64 <=512 bypass.
#include "basalt/kernels/certified_q8_vhead.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "../kernels/cuda/gumbel_fgs.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace basalt::core {
namespace {
constexpr int kRescoreChunk = 2048, kMaskSkipThreshold = 512, kPreallocM = 8;
constexpr float kInf = std::numeric_limits<float>::infinity();

float rn_bf16(float x) {
    if (!std::isfinite(x)) return x;
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float out = 0.0f; std::memcpy(&out, &u, 4); return out;
}

/// Double outward-padded bounds across FP32-div & BF16-div (handles arbitrary logits_scaling > 1.0, e.g. 6.0).
void effective_logit_bounds(float lo_raw, float hi_raw, float sc, bool match_bf16, float& lb, float& ub) {
    auto bound_one = [&](float x, bool upper) -> float {
        if (!std::isfinite(x)) return x;
        const float dir = upper ? +kInf : -kInf;
        if (!match_bf16) return (sc != 1.0f && sc > 0.0f) ? std::nextafterf(x / sc, dir) : x;
        const float y1 = rn_bf16(std::nextafterf(x, dir));
        if (sc == 1.0f || !(sc > 0.0f)) return y1;
        const float yf = std::nextafterf(y1 / sc, dir);
        return upper ? std::max(yf, rn_bf16(yf)) : std::min(yf, rn_bf16(yf));
    };
    lb = bound_one(lo_raw, false);
    ub = bound_one(hi_raw, true);
}

float exact_effective_logit(float raw, float sc, bool match_bf16) {
    if (!std::isfinite(raw)) return raw;
    const float y = match_bf16 ? rn_bf16(raw) : raw;
    return (sc != 1.0f && sc > 0.0f) ? (y / sc) : y;
}

bool sampler_supported(const kernels::SamplerParams& sp) {
    return !sp.row_offsets && !sp.row_seeds && !sp.row_counters && !sp.logit_bias && !sp.allow_mask &&
           sp.n_drawn == 0 && !sp.top_ids && !sp.dice_margin_out && sp.top_a <= 0.0f && sp.tfs_z <= 0.0f &&
           !(sp.typical_p > 0.0f && sp.typical_p < 1.0f) && sp.xtc_prob <= 0.0f &&
           sp.dyna_low == sp.dyna_high && sp.smooth_factor <= 0.0f;
}

inline double exp_term(float x, float scale_f, double scale_d, double m_star, float smx_f, bool use_f32) {
    if (!std::isfinite(x)) return x > 0.0f ? 1e300 : 0.0;
    const float sx = use_f32 ? (x * scale_f) : 0.0f;
    const double d = (use_f32 && std::isfinite(sx))
                         ? ((double) sx - (double) smx_f)
                         : (((double) x - m_star) * scale_d);
    return d >= 690.7755 ? 1e300 : std::exp(d);
}

int sample_from_exact_sorted(const std::vector<int>& ids, const std::vector<float>& lgs,
                             const kernels::SamplerParams& sp, uint64_t seq_pos, bool apply_top_p = true) {
    if (ids.empty()) return 0;
    if (sp.greedy || !(sp.temperature > 0.0f) || !std::isfinite(1.0f / sp.temperature)) return ids[0];
    int keep = (sp.top_k > 0 && sp.top_k < (int) ids.size()) ? sp.top_k : (int) ids.size();
    std::vector<double> probs((size_t) keep, 0.0);
    if (sp.use_gumbel_fgs)
        return kernels::gumbel_fgs_from_sorted(ids.data(), lgs.data(), keep, sp.temperature, keep,
                                               apply_top_p ? sp.top_p : 1.0f, sp.min_p, sp.min_keep,
                                               sp.seed, seq_pos, probs.data());
    if (apply_top_p && sp.top_p < 1.0f && keep > 1) {
        const double mx = (double) lgs[0];
        double sum = 0.0, cum = 0.0;
        for (int i = 0; i < keep; ++i) { probs[(size_t) i] = std::exp((double) lgs[(size_t) i] - mx); sum += probs[(size_t) i]; }
        int cut = keep;
        for (int i = 0; i < keep; ++i) { cum += probs[(size_t) i] / sum; if (cum >= (double) sp.top_p) { cut = i + 1; break; } }
        keep = std::max(cut, std::min(sp.min_keep, keep));
    }
    if (sp.min_p > 0.0f && keep > 1) {
        const float thr = lgs[0] + std::log(sp.min_p);
        for (int i = 0; i < keep; ++i) if (lgs[(size_t) i] < thr) { keep = i; break; }
    }
    if (keep <= 0) return ids[0];
    const float inv_tf = 1.0f / sp.temperature;
    const double inv_t = 1.0 / (double) sp.temperature;
    const double m_star = (double) lgs[0];
    const float smx_f = (float) m_star * inv_tf;
    const bool use_f32 = std::isfinite(inv_tf) && std::isfinite(smx_f);
    double sum = 0.0, cum = 0.0;
    for (int i = 0; i < keep; ++i) {
        probs[(size_t) i] = exp_term(lgs[(size_t) i], inv_tf, inv_t, m_star, smx_f, use_f32);
        sum += probs[(size_t) i];
    }
    const double u = (double) kernels::philox_uniform_hd(sp.seed, seq_pos);
    for (int i = 0; i < keep; ++i) { cum += probs[(size_t) i] / sum; if (u < cum) return ids[(size_t) i]; }
    return ids[(size_t) (keep - 1)];
}

int sample_pairs(std::vector<std::pair<float, int>>& cand, int cap, const kernels::SamplerParams& sp,
                 uint64_t seq_pos, bool apply_top_p = true) {
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    if (cap > 0 && (int) cand.size() > cap) cand.resize((size_t) cap);
    std::vector<int> ids(cand.size()); std::vector<float> lgs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) { ids[i] = cand[i].second; lgs[i] = cand[i].first; }
    return sample_from_exact_sorted(ids, lgs, sp, seq_pos, apply_top_p);
}
}  // namespace

struct CertifiedQ8LmHead::Impl {
    kernels::CertifiedQ8HeadConfig cfg{};
    int dev = -1, eps_cap_m = 0;
    const uint16_t* w_bf16_dev = nullptr;
    int8_t* w_q8_dev = nullptr;
    uint16_t *w_scale_dev = nullptr, *err_l2_fp16_dev = nullptr;
    float *err_l2_f32_dev = nullptr, *d_eps = nullptr, *d_rescore = nullptr;
    int32_t* d_row_ids = nullptr;
    bool host_mode = false;
    kernels::cpu::ExpertPool* pool = nullptr;
    const uint16_t* w_bf16_host = nullptr;
    std::vector<int8_t> w_q8_h;
    std::vector<uint16_t> w_scale_h, err_l2_f16_h;
    std::vector<float> err_l2_f32_h;
    mutable std::mutex mu;

    void clear() {
        if (dev >= 0) {
            const core::OnDevice on(dev);
            auto cf = [](auto*& p) {
                if (p) {
                    cudaFree(p);
                    p = nullptr;
                }
            };
            cf(w_q8_dev);
            cf(w_scale_dev);
            cf(err_l2_fp16_dev);
            cf(err_l2_f32_dev);
            cf(d_eps);
            cf(d_row_ids);
            cf(d_rescore);
        }
        w_bf16_dev = nullptr;
        w_bf16_host = nullptr;
        pool = nullptr;
        host_mode = false;
        eps_cap_m = 0;
        dev = -1;
        cfg = {};
        w_q8_h.clear();
        w_scale_h.clear();
        err_l2_f16_h.clear();
        err_l2_f32_h.clear();
    }
    ~Impl() { clear(); }

    bool ensure_scratch(int M, int VT, cudaStream_t s) {
        if (!d_row_ids && cudaMalloc(&d_row_ids, (size_t) kRescoreChunk * 4) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (!d_rescore && cudaMalloc(&d_rescore, (size_t) kRescoreChunk * 4) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (VT > 0 && M > eps_cap_m) {
            if (d_eps) { cudaStreamSynchronize(s); cudaFree(d_eps); d_eps = nullptr; }
            if (cudaMalloc(&d_eps, (size_t) M * (size_t) VT * 4) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            eps_cap_m = M;
        }
        return true;
    }
    bool rescore_ids_row(const float* x_m_dev, const std::vector<int32_t>& ids, std::vector<float>& out,
                         int& n_chunks, cudaStream_t s) const {
        out.resize(ids.size());
        if (host_mode) {
            kernels::cpu::certified_q8_rescore_rows_bf16_cpu(
                pool, x_m_dev, w_bf16_host, ids.data(), 1, (int) ids.size(), cfg.H, out.data(), cfg.match_bf16_output);
            ++n_chunks;
            return true;
        }
        for (size_t off = 0; off < ids.size(); off += kRescoreChunk) {
            const int n = (int) std::min<size_t>(kRescoreChunk, ids.size() - off);
            if (cudaMemcpyAsync(d_row_ids, ids.data() + off, (size_t) n * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
            kernels::certified_q8_rescore_rows_bf16_f32(x_m_dev, w_bf16_dev, d_row_ids, 1, n, cfg.H, d_rescore, cfg.match_bf16_output, s);
            if (cudaMemcpyAsync(out.data() + off, d_rescore, (size_t) n * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
            ++n_chunks;
        }
        return cudaStreamSynchronize(s) == cudaSuccess;
    }
};
CertifiedQ8LmHead::CertifiedQ8LmHead() : impl_(std::make_unique<Impl>()) {}
CertifiedQ8LmHead::~CertifiedQ8LmHead() = default;
CertifiedQ8LmHead::CertifiedQ8LmHead(CertifiedQ8LmHead&&) noexcept = default;
CertifiedQ8LmHead& CertifiedQ8LmHead::operator=(CertifiedQ8LmHead&&) noexcept = default;
const kernels::CertifiedQ8HeadConfig& CertifiedQ8LmHead::config() const { return impl_->cfg; }
bool CertifiedQ8LmHead::ready() const { return impl_ && (impl_->host_mode ? impl_->w_bf16_host != nullptr : impl_->w_bf16_dev != nullptr) && impl_->cfg.V > 0; }
bool CertifiedQ8LmHead::build(const uint16_t* w_bf16_dev, int V, int H, int v_hot, float logits_scaling, bool match_bf16_output, std::string& err, void* stream) {
    impl_->clear();
    if (!w_bf16_dev || V <= 0 || H <= 0) { err = "CertifiedQ8LmHead: invalid weight pointer or dimensions"; return false; }
    int cur_dev = 0; if (cudaGetDevice(&cur_dev) != cudaSuccess) cur_dev = 0;
    impl_->dev = cur_dev;
    const int vh = std::clamp(v_hot, 0, V), vt = V - vh, nb = (H + 63) / 64;
    impl_->w_bf16_dev = w_bf16_dev;
    impl_->cfg = {V, H, vh, nb, logits_scaling > 0.0f ? logits_scaling : 1.0f, match_bf16_output, false};
    const cudaStream_t s = (cudaStream_t) stream;
    if (!impl_->ensure_scratch(kPreallocM, vt, s)) { impl_->clear(); err = "CertifiedQ8LmHead: scratch allocation failed"; return false; }
    if (vt == 0) return true;
    int* d_overflow = nullptr;
    auto fail = [&](const char* msg) { if (d_overflow) cudaFree(d_overflow); impl_->clear(); err = std::string("CertifiedQ8LmHead: ") + msg; (void) cudaGetLastError(); return false; };
    if (cudaMalloc(&impl_->w_q8_dev, (size_t) vt * (size_t) H) != cudaSuccess ||
        cudaMalloc(&impl_->w_scale_dev, (size_t) vt * (size_t) nb * 2) != cudaSuccess ||
        cudaMalloc(&impl_->err_l2_fp16_dev, (size_t) vt * (size_t) nb * 2) != cudaSuccess ||
        cudaMalloc(&impl_->err_l2_f32_dev, (size_t) vt * (size_t) nb * 4) != cudaSuccess ||
        cudaMalloc(&d_overflow, 4) != cudaSuccess || cudaMemsetAsync(d_overflow, 0, 4, s) != cudaSuccess) return fail("device allocation failed");
    kernels::certified_q8_quantize_tail(w_bf16_dev + (size_t) vh * H, vt, H, impl_->w_q8_dev, impl_->w_scale_dev, impl_->err_l2_f32_dev, impl_->err_l2_fp16_dev, d_overflow, s);
    int h_overflow = 0;
    if (cudaMemcpyAsync(&h_overflow, d_overflow, 4, cudaMemcpyDeviceToHost, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) return fail("quantize sync failed");
    cudaFree(d_overflow);
    impl_->cfg.err_l2_fp32 = (h_overflow != 0);   // P0-06: FP32 err_l2 iff any block overflowed FP16 (>65504 or non-finite)
    if (!impl_->cfg.err_l2_fp32) { cudaFree(impl_->err_l2_f32_dev); impl_->err_l2_f32_dev = nullptr; }
    else { cudaFree(impl_->err_l2_fp16_dev); impl_->err_l2_fp16_dev = nullptr; }
    return true;
}
bool CertifiedQ8LmHead::score_draft_logits_1d(const float* x_f32_dev, const int32_t* tok_ids_dev, int n_tok, float* out_dev, void* stream) const {
    if (!ready() || impl_->host_mode || !x_f32_dev || !tok_ids_dev || !out_dev || n_tok <= 0) return false;
    kernels::certified_q8_score_draft_logits_1d(x_f32_dev, impl_->w_bf16_dev, tok_ids_dev, n_tok, impl_->cfg.H, out_dev, impl_->cfg.match_bf16_output, impl_->cfg.logits_scaling, stream);
    return true;
}
bool CertifiedQ8LmHead::build_host(const uint16_t* w_bf16_host, int V, int H, int v_hot, float logits_scaling,
                                   bool match_bf16_output, kernels::cpu::ExpertPool* pool, std::string& err) {
    impl_->clear();
    if (!kernels::cpu::cpu_avx2_ok()) {
        err = "CertifiedQ8LmHead: host CPU lacks required AVX2/FMA/F16C support";
        return false;
    }
    if (!w_bf16_host || V <= 0 || H <= 0) {
        err = "CertifiedQ8LmHead: invalid host weight pointer or dimensions";
        return false;
    }
    const int vh = std::clamp(v_hot, 0, V);
    const int vt = V - vh;
    const int nb = (H + 63) / 64;
    impl_->host_mode = true;
    impl_->pool = pool;
    impl_->w_bf16_host = w_bf16_host;
    impl_->cfg = {V, H, vh, nb, logits_scaling > 0.0f ? logits_scaling : 1.0f, match_bf16_output, false};
    if (vt == 0) return true;
    impl_->w_q8_h.resize((size_t) vt * (size_t) H);
    impl_->w_scale_h.resize((size_t) vt * (size_t) nb);
    impl_->err_l2_f32_h.resize((size_t) vt * (size_t) nb);
    impl_->err_l2_f16_h.resize((size_t) vt * (size_t) nb);
    kernels::cpu::certified_q8_quantize_tail_cpu(
        pool, w_bf16_host + (size_t) vh * (size_t) H, vt, H, impl_->w_q8_h.data(), impl_->w_scale_h.data(),
        impl_->err_l2_f32_h.data(), impl_->err_l2_f16_h.data(), impl_->cfg.err_l2_fp32);
    if (!impl_->cfg.err_l2_fp32) impl_->err_l2_f32_h.clear();
    else impl_->err_l2_f16_h.clear();
    return true;
}

bool CertifiedQ8LmHead::score_draft_logits_1d_host(const float* x_f32_host, const int32_t* tok_ids_host, int n_tok,
                                                   float* out_host) const {
    if (!ready() || !impl_->host_mode || !x_f32_host || !tok_ids_host || !out_host || n_tok <= 0) return false;
    kernels::cpu::certified_q8_score_draft_logits_1d_cpu(
        impl_->pool, x_f32_host, impl_->w_bf16_host, tok_ids_host, n_tok, impl_->cfg.H, out_host,
        impl_->cfg.match_bf16_output, impl_->cfg.logits_scaling);
    return true;
}

bool CertifiedQ8LmHead::certify_and_sample_host(const float* x_f32_host, int M, const kernels::SamplerParams& sp,
                                                int32_t* picks_host, float* logits_host, const uint64_t* mask64_host,
                                                int mask64_popcount, CertifiedQ8Stats* stats) const {
    if (!impl_ || !impl_->host_mode) return false;
    return certify_and_sample(x_f32_host, M, sp, picks_host, logits_host, mask64_host, mask64_popcount, nullptr, stats);
}

bool CertifiedQ8LmHead::certify_and_sample(const float* x_f32_dev, int M, const kernels::SamplerParams& sp,
                                           int32_t* picks_dev, float* logits_dev, const uint64_t* mask64_dev,
                                           int mask64_popcount, void* stream, CertifiedQ8Stats* stats) const {
    if (!ready() || !x_f32_dev || !picks_dev || (!impl_->host_mode && !logits_dev) || M <= 0 || !sampler_supported(sp)) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto& c = impl_->cfg;
    const int V = c.V, VH = c.V_hot, VT = V - VH;
    const bool host = impl_->host_mode;
    const cudaStream_t s = (cudaStream_t) stream;
    if (!host && !impl_->ensure_scratch(M, VT, s)) return false;

    CertifiedQ8Stats local_st{};
    local_st.used_fp32_err = c.err_l2_fp32;
    std::vector<int32_t> picks_host((size_t) M, 0);

    // Ephemeral mask64 popcount <= 512 shortcut: skip Q8 GEMM and exact-rescore <= 512 allowed rows.
    if (mask64_dev && mask64_popcount > 0 && mask64_popcount <= kMaskSkipThreshold) {
        local_st.skipped_q8_gemm = true;
        const size_t nw = (size_t) ((V + 63) / 64);
        std::vector<uint64_t> h_mask(nw, 0ULL);
        if (host) std::memcpy(h_mask.data(), mask64_dev, nw * 8);
        else if (cudaMemcpyAsync(h_mask.data(), mask64_dev, nw * 8, cudaMemcpyDeviceToHost, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) return false;
        std::vector<int32_t> allowed_ids; allowed_ids.reserve((size_t) mask64_popcount);
        for (size_t w = 0; w < nw; ++w)
            for (uint64_t bits = h_mask[w]; bits; bits &= bits - 1ULL) {
                int bit = 0; while (((bits >> bit) & 1ULL) == 0ULL) ++bit;
                if (const int vid = (int) (w * 64 + (size_t) bit); vid < V) allowed_ids.push_back(vid);
            }
        std::vector<float> exact_raw, row_full((size_t) V, -kInf);
        for (int m = 0; m < M; ++m) {
            if (allowed_ids.empty()) continue;
            if (!impl_->rescore_ids_row(x_f32_dev + (size_t) m * c.H, allowed_ids, exact_raw, local_st.rescore_chunks, s)) return false;
            local_st.rescored_rows += (int) allowed_ids.size();
            std::vector<std::pair<float, int>> cand; cand.reserve(allowed_ids.size());
            std::fill(row_full.begin(), row_full.end(), -kInf);
            for (size_t i = 0; i < allowed_ids.size(); ++i) {
                const float val = exact_effective_logit(exact_raw[i], c.logits_scaling, c.match_bf16_output);
                row_full[(size_t) allowed_ids[i]] = val;
                if (std::isfinite(val)) cand.push_back({val, allowed_ids[i]});
            }
            if (host) { if (logits_dev) std::memcpy(logits_dev + (size_t) m * V, row_full.data(), (size_t) V * 4); }
            else if (cudaMemcpyAsync(logits_dev + (size_t) m * V, row_full.data(), (size_t) V * 4, cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
            picks_host[(size_t) m] = sample_pairs(cand, 0, sp, sp.counter + (uint64_t) m);
        }
        if (host) std::memcpy(picks_dev, picks_host.data(), (size_t) M * 4);
        else if (cudaMemcpyAsync(picks_dev, picks_host.data(), (size_t) M * 4, cudaMemcpyHostToDevice, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) return false;
        if (stats) *stats = local_st;
        return true;
    }

    // 1. Run GPU or Host-CPU FP32 V_hot + Block-64 INT8 V_tail + Cauchy-Schwarz eps certificate.
    std::vector<float> h_logits((size_t) M * (size_t) V), h_eps((size_t) M * (size_t) std::max(VT, 1), 0.0f);
    if (host) {
        if (VH > 0) {
            kernels::cpu::certified_q8_hot_bf16_gemm_cpu(
                impl_->pool, x_f32_dev, impl_->w_bf16_host, M, VH, c.H, h_logits.data(), V,
                c.match_bf16_output, mask64_dev);
        }
        if (VT > 0) {
            const void* ep = c.err_l2_fp32 ? static_cast<const void*>(impl_->err_l2_f32_h.data())
                                           : static_cast<const void*>(impl_->err_l2_f16_h.data());
            kernels::cpu::certified_q8_tail_q8_gemm_cpu(
                impl_->pool, x_f32_dev, impl_->w_q8_h.data(), impl_->w_scale_h.data(), ep, c.err_l2_fp32,
                M, VH, VT, c.H, h_logits.data(), h_eps.data(), c.match_bf16_output, mask64_dev);
        }
    } else {
        if (VH > 0) {
            kernels::certified_q8_hot_bf16_gemm_f32(
                x_f32_dev, impl_->w_bf16_dev, M, VH, c.H, logits_dev, V, c.match_bf16_output, mask64_dev, s);
        }
        if (VT > 0) {
            const void* ep = c.err_l2_fp32 ? static_cast<const void*>(impl_->err_l2_f32_dev)
                                           : static_cast<const void*>(impl_->err_l2_fp16_dev);
            kernels::certified_q8_tail_q8_gemm_f32(
                x_f32_dev, impl_->w_q8_dev, impl_->w_scale_dev, ep, c.err_l2_fp32, M, VH, VT, c.H,
                logits_dev, impl_->d_eps, c.match_bf16_output, mask64_dev, s);
        }
        if (cudaMemcpyAsync(h_logits.data(), logits_dev, (size_t) M * (size_t) V * 4, cudaMemcpyDeviceToHost, s) !=
                cudaSuccess ||
            (VT > 0 && cudaMemcpyAsync(h_eps.data(), impl_->d_eps, (size_t) M * (size_t) VT * 4,
                                       cudaMemcpyDeviceToHost, s) != cudaSuccess) ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            return false;
        }
    }

    std::vector<float> lb((size_t) V), ub((size_t) V);
    std::vector<uint8_t> exact_flag((size_t) V, 0);
    double max_z_ratio = 1.0;

    for (int m = 0; m < M; ++m) {
        float* row_l = h_logits.data() + (size_t) m * V;
        const float* row_e = VT > 0 ? (h_eps.data() + (size_t) m * VT) : nullptr;
        std::fill(exact_flag.begin(), exact_flag.end(), 0);
        for (int v = 0; v < V; ++v) {
            const float val = row_l[v];
            if (v < VH) {
                const float ex = exact_effective_logit(val, c.logits_scaling, c.match_bf16_output);
                row_l[v] = lb[(size_t) v] = ub[(size_t) v] = std::isnan(ex) ? -kInf : ex;
                exact_flag[(size_t) v] = 1;
                continue;
            }
            const float eps = row_e[v - VH];
            if (val == -kInf && eps == 0.0f) { lb[(size_t) v] = ub[(size_t) v] = -kInf; exact_flag[(size_t) v] = 1; continue; }
            if (!std::isfinite(val) || !std::isfinite(eps) || eps < 0.0f) { lb[(size_t) v] = -kInf; ub[(size_t) v] = +kInf; continue; }
            effective_logit_bounds(val - eps, val + eps, c.logits_scaling, c.match_bf16_output, lb[(size_t) v], ub[(size_t) v]);
        }

        auto rescore_batch = [&](const std::vector<int32_t>& ids) -> bool {
            if (ids.empty()) return true;
            std::vector<float> raw;
            if (!impl_->rescore_ids_row(x_f32_dev + (size_t) m * c.H, ids, raw, local_st.rescore_chunks, s)) return false;
            local_st.rescored_rows += (int) ids.size();
            for (size_t i = 0; i < ids.size(); ++i) {
                const int v = ids[i];
                const float ex = exact_effective_logit(raw[i], c.logits_scaling, c.match_bf16_output);
                row_l[v] = lb[(size_t) v] = ub[(size_t) v] = std::isnan(ex) ? -kInf : ex;
                exact_flag[(size_t) v] = 1;
            }
            return true;
        };
        auto certify_max = [&](bool finite_only) -> bool {
            auto ok_val = [&](float x) { return finite_only ? std::isfinite(x) : (x > -kInf); };
            float best_ex = -kInf;
            for (int v = 0; v < VH; ++v) {
                if (ok_val(row_l[v])) best_ex = std::max(best_ex, row_l[v]);
            }
            for (;;) {
                float best_lb = best_ex;
                for (int v = VH; v < V; ++v) {
                    if (!exact_flag[(size_t) v] && ok_val(lb[(size_t) v])) best_lb = std::max(best_lb, lb[(size_t) v]);
                }
                std::vector<int32_t> surv;
                for (int v = VH; v < V; ++v) {
                    if (!exact_flag[(size_t) v] && ub[(size_t) v] >= best_lb) surv.push_back(v);
                }
                if (surv.empty()) return true;
                if (!rescore_batch(surv)) return false;
                for (int32_t v : surv) {
                    if (ok_val(row_l[v])) best_ex = std::max(best_ex, row_l[v]);
                }
                if (best_ex >= best_lb) return true;
            }
        };

        if (sp.greedy || !(sp.temperature > 0.0f) || !std::isfinite(1.0f / sp.temperature)) {
            if (!certify_max(false)) return false;
            int best_id = 0; float best_val = -kInf;
            for (int v = 0; v < V; ++v) {
                const float val = exact_flag[(size_t) v] ? row_l[v] : ub[(size_t) v];
                if (val > best_val) { best_val = val; best_id = v; }
            }
            picks_host[(size_t) m] = best_id;
            continue;
        }

        const uint64_t seq_pos = sp.counter + (uint64_t) m;
        const double inv_t = 1.0 / (double) sp.temperature;
        const int K = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;

        // P0-05: certify exact top_k set when K < V (records Z_hi/Z_lo strictly over top_k candidate domain).
        if (K < V) {
            std::vector<float> lb_copy = lb;
            std::nth_element(lb_copy.begin(), lb_copy.begin() + (K - 1), lb_copy.end(), std::greater<float>());
            const float kth_lb = lb_copy[(size_t) (K - 1)];
            std::vector<int32_t> cand_k, border;
            double max_r = -1e300, zl = 0.0, zh = 0.0;
            for (int v = 0; v < V; ++v) if (ub[(size_t) v] >= kth_lb) {
                cand_k.push_back(v);
                if (!exact_flag[(size_t) v]) border.push_back(v);
                if (std::isfinite(lb[(size_t) v])) max_r = std::max(max_r, (double) lb[(size_t) v]);
            }
            if (max_r > -1e299) {
                for (int32_t v : cand_k) if (std::isfinite(ub[(size_t) v]) && std::isfinite(lb[(size_t) v])) {
                    zl += std::exp(((double) lb[(size_t) v] - max_r) * inv_t);
                    zh += std::exp(((double) ub[(size_t) v] - max_r) * inv_t);
                }
                if (zl > 0.0) max_z_ratio = std::max(max_z_ratio, zh / zl);
            }
            if (!rescore_batch(border)) return false;
            std::vector<std::pair<float, int>> exact_k;
            for (int32_t v : cand_k) if (std::isfinite(row_l[v])) exact_k.push_back({row_l[v], v});
            picks_host[(size_t) m] = sample_pairs(exact_k, K, sp, seq_pos);
            continue;
        }

        const float inv_tf = 1.0f / sp.temperature;
        // Full-vocab (top_k == 0): certify exact m* = max_v l_v first.
        if (!certify_max(true)) return false;
        std::vector<int32_t> domain; domain.reserve((size_t) V);
        double m_star = -1e300;
        for (int v = 0; v < V; ++v) {
            if (exact_flag[(size_t) v] && std::isfinite(row_l[v])) { domain.push_back(v); m_star = std::max(m_star, (double) row_l[v]); }
            else if (!exact_flag[(size_t) v] && ub[(size_t) v] > -kInf) domain.push_back(v);
        }
        if (domain.empty() || m_star <= -1e299) continue;

        auto z_bounds = [&](float scale_f, double scale_d, double& zl, double& zh, bool& any_approx) {
            const float smx_f = (float) m_star * scale_f;
            const bool use_f32 = std::isfinite(scale_f) && std::isfinite(smx_f);
            zl = zh = 0.0;
            any_approx = false;
            for (int32_t v : domain) {
                if (exact_flag[(size_t) v]) {
                    const double w = exp_term(row_l[v], scale_f, scale_d, m_star, smx_f, use_f32);
                    zl += w;
                    zh += w;
                    continue;
                }
                any_approx = true;
                zl += exp_term(lb[(size_t) v], scale_f, scale_d, m_star, smx_f, use_f32);
                zh += exp_term(ub[(size_t) v], scale_f, scale_d, m_star, smx_f, use_f32);
            }
            if (any_approx) {
                zl *= (1.0 - 1e-9);
                zh *= (1.0 + 1e-9);
            }
        };
        if (stats) {
            double z_lo = 0.0, z_hi = 0.0;
            bool z_approx = false;
            z_bounds(inv_tf, inv_t, z_lo, z_hi, z_approx);
            if (z_lo > 0.0 && std::isfinite(z_hi)) max_z_ratio = std::max(max_z_ratio, z_hi / z_lo);
        }

        auto certify_prefix = [&](float scale_f, double scale_d, double target, bool inclusive_ge, int floor_k,
                                  int& out_k) -> bool {
            const float smx_f = (float) m_star * scale_f;
            const bool use_f32 = std::isfinite(scale_f) && std::isfinite(smx_f);
            size_t tighten_take = (size_t) kRescoreChunk;
            bool trimmed_prefix = false;
            auto tighten_slack = [&]() -> bool {
                std::vector<std::pair<double, int32_t>> sl;
                for (int32_t v : domain) {
                    if (!exact_flag[(size_t) v]) {
                        const double lo = exp_term(lb[(size_t) v], scale_f, scale_d, m_star, smx_f, use_f32);
                        const double hi = exp_term(ub[(size_t) v], scale_f, scale_d, m_star, smx_f, use_f32);
                        sl.push_back({hi - lo, v});
                    }
                }
                if (sl.empty()) return false;
                const size_t take = std::min<size_t>(sl.size(), tighten_take);
                if (take < sl.size()) {
                    std::partial_sort(sl.begin(), sl.begin() + (ptrdiff_t) take, sl.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                std::vector<int32_t> batch;
                batch.reserve(take);
                for (size_t i = 0; i < take; ++i) batch.push_back(sl[i].second);
                if (!rescore_batch(batch)) return false;
                tighten_take = (tighten_take >= domain.size() / 2) ? domain.size() : tighten_take * 2;
                return true;
            };
            for (;;) {
                double zl = 0.0, zh = 0.0;
                bool any_approx = std::any_of(domain.rbegin(), domain.rend(),
                                              [&](int32_t v) { return !exact_flag[(size_t) v]; });
                if (any_approx) {
                    z_bounds(scale_f, scale_d, zl, zh, any_approx);
                    if (target * zh >= zl) {
                        if (!tighten_slack()) return false;
                        continue;
                    }
                }
                std::sort(domain.begin(), domain.end(), [&](int32_t a, int32_t b) {
                    return ub[(size_t) a] > ub[(size_t) b] || (ub[(size_t) a] == ub[(size_t) b] && a < b);
                });
                if (!any_approx) z_bounds(scale_f, scale_d, zl, zh, any_approx);
                double cum_lo = 0.0;
                float run_min_lb = +kInf;
                size_t stop_i = domain.size() - 1, i_zl = domain.size() - 1;
                bool found_zl = false;
                for (size_t i = 0; i < domain.size(); ++i) {
                    const int32_t v = domain[i];
                    run_min_lb = std::min(run_min_lb, lb[(size_t) v]);
                    cum_lo += exp_term(lb[(size_t) v], scale_f, scale_d, m_star, smx_f, use_f32);
                    if (!found_zl && (inclusive_ge ? (cum_lo >= target * zl && (int) (i + 1) >= floor_k)
                                                   : (target * zl < cum_lo))) {
                        i_zl = i;
                        found_zl = true;
                    }
                    if (inclusive_ge ? (cum_lo >= target * zh && (int) (i + 1) >= floor_k)
                                     : (target * zh < cum_lo)) {
                        stop_i = i;
                        break;
                    }
                }
                std::vector<int32_t> need;
                for (size_t i = 0; i <= stop_i; ++i) {
                    if (!exact_flag[(size_t) domain[i]]) need.push_back(domain[i]);
                }
                const size_t need_prefix = need.size();
                for (size_t j = stop_i + 1; j < domain.size(); ++j) {
                    if (!exact_flag[(size_t) domain[j]] && ub[(size_t) domain[j]] >= run_min_lb) {
                        need.push_back(domain[j]);
                    }
                }
                if (!need.empty()) {
                    if (any_approx && need.size() > (size_t) kRescoreChunk && stop_i > i_zl &&
                        (stop_i - i_zl) > (size_t) kRescoreChunk) {
                        if (!tighten_slack()) return false;
                        continue;
                    }
                    if (!trimmed_prefix && need_prefix > 0 && need.size() > need_prefix &&
                        need.size() > (size_t) kRescoreChunk) {
                        need.resize(need_prefix);
                        trimmed_prefix = true;
                    }
                    if (!rescore_batch(need)) return false;
                    continue;
                }
                double s_ex = 0.0;
                int k_lo = inclusive_ge ? (int) domain.size() : (int) stop_i, k_hi = k_lo;
                bool f_lo = false, f_hi = false;
                for (size_t i = 0; i <= stop_i; ++i) {
                    s_ex += exp_term(row_l[domain[i]], scale_f, scale_d, m_star, smx_f, use_f32);
                    if (!f_lo && (inclusive_ge ? (s_ex >= target * zl) : (target * zl < s_ex))) {
                        k_lo = inclusive_ge ? (int) (i + 1) : (int) i;
                        f_lo = true;
                    }
                    if (!f_hi && (inclusive_ge ? (s_ex >= target * zh) : (target * zh < s_ex))) {
                        k_hi = inclusive_ge ? (int) (i + 1) : (int) i;
                        f_hi = true;
                        break;
                    }
                }
                if (inclusive_ge) {
                    k_lo = std::max(k_lo, floor_k);
                    k_hi = std::max(k_hi, floor_k);
                }
                if (k_lo == k_hi || !any_approx) {
                    out_k = k_hi;
                    return true;
                }
                if (!tighten_slack()) return false;
            }
        };

        // Case 1: top_p < 1.0 (runs BEFORE min_p) -> certify exact nucleus P_nuc (100% exact BF16 logits!).
        if (sp.top_p < 1.0f && domain.size() > 1) {
            int exact_cut = (int) domain.size();
            if (!certify_prefix(1.0f, 1.0, (double) sp.top_p, true, std::min(sp.min_keep, (int) domain.size()), exact_cut)) return false;
            std::vector<std::pair<float, int>> nuc; nuc.reserve((size_t) exact_cut);
            for (int i = 0; i < exact_cut; ++i) nuc.push_back({row_l[domain[(size_t) i]], domain[(size_t) i]});
            picks_host[(size_t) m] = sample_pairs(nuc, 0, sp, seq_pos, /*apply_top_p=*/false);
            continue;
        }

        // Case 2: top_k == 0 && top_p >= 1.0 -> exact min_p filter, then log-Z-invariant Gumbel-FGS or exact Philox CDF.
        if (sp.min_p > 0.0f) {
            const float thr = (float) m_star + std::log(sp.min_p);
            std::vector<int32_t> strad, kept;
            for (int32_t v : domain) {
                if (ub[(size_t) v] < thr) continue;
                if (!exact_flag[(size_t) v] && lb[(size_t) v] < thr) strad.push_back(v);
                kept.push_back(v);
            }
            if (!rescore_batch(strad)) return false;
            domain.clear();
            for (int32_t v : kept) if (!exact_flag[(size_t) v] || (std::isfinite(row_l[v]) && row_l[v] >= thr)) domain.push_back(v);
            if (domain.empty()) continue;
        }
        if (sp.use_gumbel_fgs) {
            auto gscore = [&](int32_t v, float lg) {
                return ((double) lg - m_star) * inv_t + kernels::gumbel_noise_from_om_u(kernels::gumbel_om_u(sp.seed, seq_pos, (uint32_t) v));
            };
            double best_s = -1e300;
            for (int32_t v : domain) if (exact_flag[(size_t) v] && std::isfinite(row_l[v])) best_s = std::max(best_s, gscore(v, row_l[v]));
            std::vector<int32_t> need;
            for (int32_t v : domain) if (!exact_flag[(size_t) v]) {
                const double lp_hi = std::isfinite(ub[(size_t) v]) ? ((double) ub[(size_t) v] - m_star) * inv_t : 1e300;
                if (kernels::gumbel_fgs_screen(kernels::gumbel_om_u(sp.seed, seq_pos, (uint32_t) v), lp_hi, best_s)) need.push_back(v);
            }
            if (!rescore_batch(need)) return false;
            int best_id = domain[0]; double best_val = -1e300;
            for (int32_t v : domain) if (exact_flag[(size_t) v] && std::isfinite(row_l[v])) {
                const double s_v = gscore(v, row_l[v]);
                if (s_v > best_val || (s_v == best_val && v < best_id)) { best_val = s_v; best_id = v; }
            }
            picks_host[(size_t) m] = best_id;
        } else {
            int k_pick = 0;
            if (!certify_prefix(inv_tf, inv_t, (double) kernels::philox_uniform_hd(sp.seed, seq_pos), false, 0, k_pick)) return false;
            picks_host[(size_t) m] = domain[(size_t) k_pick];
        }
    }

    if (host) {
        std::memcpy(picks_dev, picks_host.data(), (size_t) M * 4);
        if (logits_dev) std::memcpy(logits_dev, h_logits.data(), h_logits.size() * 4);
    } else if (cudaMemcpyAsync(picks_dev, picks_host.data(), (size_t) M * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
               cudaStreamSynchronize(s) != cudaSuccess) {
        return false;
    }
    local_st.z_ratio = max_z_ratio;
    if (stats) *stats = local_st;
    return true;
}

}  // namespace basalt::core
