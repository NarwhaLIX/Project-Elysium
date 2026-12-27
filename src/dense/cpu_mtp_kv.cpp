// src/dense/cpu_mtp_kv.cpp - Host-DDR5 MTP-1L KV cache, K/V-only 3-way refresh (S3-02), and gated GQA attention.
#include "basalt/dense/cpu_mtp_drafter.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::dense {
namespace {

inline float load_elem_f32(const void* base, int dt, size_t idx) noexcept {
    const auto* p = static_cast<const uint8_t*>(base);
    if (dt == 2) { float v = 0.0f; std::memcpy(&v, p + idx * 4u, 4); return v; }
    uint16_t b = 0; std::memcpy(&b, p + idx * 2u, 2);
    if (dt == 0) { const uint32_t u = (uint32_t) b << 16; float v = 0.0f; std::memcpy(&v, &u, 4); return v; }
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) { float z = 0.0f; std::memcpy(&z, &s, 4); return z; }
        const float v = (float) m * (1.0f / 16777216.0f); return s ? -v : v;
    }
    const uint32_t u = s | (e == 31u ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
    float v = 0.0f; std::memcpy(&v, &u, 4); return v;
}

void rms_norm_f32(const float* x, const float* w, float* out, int n, float eps) noexcept {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void apply_rope_head(float* vec, int head_dim, const kernels::RopeSpec& rope, const int32_t* pos3) noexcept {
    const int rot = std::min(rope.rot, head_dim);
    const int half = rot / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = rope.inv_freq[i] != 0.0f
                               ? rope.inv_freq[i]
                               : (float) std::pow((double) rope.theta, -2.0 * (double) i / (double) rot);
        const int ax = (rope.axis[i] >= 0 && rope.axis[i] < 3) ? rope.axis[i] : 0;
        const float ang = (float) pos3[ax] * freq;
        float sn = std::sin(ang), cs = std::cos(ang);
        if (rope.mscale != 1.0f) { sn *= rope.mscale; cs *= rope.mscale; }
        const float x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * cs - x1 * sn;
        vec[i + half] = x1 * cs + x0 * sn;
    }
}

void embed_row_f32(const MtpTensorView& emb, int32_t tok, float* out) noexcept {
    const int H = (int) emb.cols;
    if (!emb.data || tok < 0 || tok >= emb.rows) { std::memset(out, 0, (size_t) H * sizeof(float)); return; }
    const size_t base = (size_t) tok * (size_t) H;
    for (int i = 0; i < H; ++i) out[i] = load_elem_f32(emb.data, emb.dtype_code, base + (size_t) i);
}

void clear_pos_from(std::vector<int64_t>& v, int64_t from) noexcept {
    for (int64_t& p : v) if (p >= from) p = -1;
}

}  // namespace

void CpuMtpKv::init(const CpuMtpWeights& w, int window_cap) {
    window_cap_ = std::max(1, window_cap);
    H_ = w.H; n_kv_ = w.n_kv; head_dim_ = w.head_dim;
    const size_t kv_row = (size_t) n_kv_ * (size_t) head_dim_;
    k_cache_.assign((size_t) window_cap_ * kv_row, 0.0f);
    v_cache_.assign((size_t) window_cap_ * kv_row, 0.0f);
    hist_hid_.assign((size_t) window_cap_ * (size_t) H_, 0.0f);
    hist_tok_.assign((size_t) window_cap_, 0);
    hist_pos_.assign((size_t) window_cap_, -1);
    kv_pos_.assign((size_t) window_cap_, -1);
    kv_len_ = hist_len_ = refreshed_cells_ = wipe_count_ = 0;
    kv_tail_tok_ = -1;
}

void CpuMtpKv::reset() noexcept {
    if (kv_len_ > 0) ++wipe_count_;
    kv_len_ = hist_len_ = 0; kv_tail_tok_ = -1;
    std::fill(hist_pos_.begin(), hist_pos_.end(), -1);
    std::fill(kv_pos_.begin(), kv_pos_.end(), -1);
}

void CpuMtpKv::record_token_hidden(int64_t pos, int32_t tok, const float* hid_f32) {
    if (pos < 0 || window_cap_ <= 0 || H_ <= 0 || !hid_f32) return;
    const int64_t prev_kv = kv_len_;
    if (pos < kv_len_) { kv_len_ = std::min(kv_len_, std::max<int64_t>(0, pos - 1)); kv_tail_tok_ = -1; }
    else if (pos == kv_len_ && kv_len_ > 0 && kv_tail_tok_ >= 0) { if (tok != kv_tail_tok_) kv_len_ = pos - 1; kv_tail_tok_ = -1; }
    if (kv_len_ < prev_kv) clear_pos_from(kv_pos_, kv_len_);
    const size_t slot = (size_t) (pos % (int64_t) window_cap_);
    hist_tok_[slot] = tok; hist_pos_[slot] = pos;
    std::memcpy(hist_hid_.data() + slot * (size_t) H_, hid_f32, (size_t) H_ * sizeof(float));
    if (pos + 1 > hist_len_) hist_len_ = pos + 1;
}

void CpuMtpKv::record_bf16_unnorm(const CpuMtpWeights& w, int64_t pos, int32_t tok, const uint16_t* bf16_hid) {
    if (pos < 0 || window_cap_ <= 0 || H_ <= 0 || !bf16_hid || (int) w.out_norm.size() < H_) return;
    std::vector<float> tmp((size_t) H_), norm((size_t) H_);
    for (int i = 0; i < H_; ++i) tmp[(size_t) i] = load_elem_f32(bf16_hid, 0, (size_t) i);
    rms_norm_f32(tmp.data(), w.out_norm.data(), norm.data(), H_, w.eps);
    record_token_hidden(pos, tok, norm.data());
}

void CpuMtpKv::crop_to(int64_t new_len) noexcept {
    const int64_t clamped = std::max<int64_t>(0, new_len);
    if (clamped < hist_len_) {
        hist_len_ = clamped;
        clear_pos_from(hist_pos_, hist_len_);
        kv_len_ = std::min(kv_len_, std::max<int64_t>(0, clamped - 1));
        kv_tail_tok_ = -1;
    } else if (clamped < kv_len_) {
        kv_len_ = clamped;
        kv_tail_tok_ = -1;
    }
    clear_pos_from(kv_pos_, kv_len_);
}

void CpuMtpKv::trim_kv_to(int64_t n) noexcept {
    const int64_t clamped = n > 0 ? n : 0;
    if (clamped < kv_len_) { kv_len_ = clamped; kv_tail_tok_ = -1; }
    clear_pos_from(kv_pos_, clamped);
}

const float* CpuMtpKv::k_cell(int64_t cell) const noexcept {
    if (cell < 0 || window_cap_ <= 0) return nullptr;
    const size_t kv_row = (size_t) n_kv_ * (size_t) head_dim_;
    return k_cache_.data() + (size_t) (cell % (int64_t) window_cap_) * kv_row;
}

const float* CpuMtpKv::v_cell(int64_t cell) const noexcept {
    if (cell < 0 || window_cap_ <= 0) return nullptr;
    const size_t kv_row = (size_t) n_kv_ * (size_t) head_dim_;
    return v_cache_.data() + (size_t) (cell % (int64_t) window_cap_) * kv_row;
}

bool CpuMtpKv::has_hidden(int64_t pos) const noexcept {
    if (pos < 0 || pos >= hist_len_ || window_cap_ <= 0) return false;
    return hist_pos_[(size_t) (pos % (int64_t) window_cap_)] == pos;
}

bool CpuMtpKv::has_kv(int64_t cell) const noexcept {
    if (cell < 0 || window_cap_ <= 0) return false;
    return kv_pos_[(size_t) (cell % (int64_t) window_cap_)] == cell;
}

const float* CpuMtpKv::hidden_at(int64_t pos) const noexcept {
    if (!has_hidden(pos)) return nullptr;
    return hist_hid_.data() + (size_t) (pos % (int64_t) window_cap_) * (size_t) H_;
}

void CpuMtpKv::project_fc_input(const CpuMtpWeights& w, kernels::cpu::ExpertPool* pool, int32_t tok,
                                const float* hid_f32, float* x_out) {
    const int H = w.H;
    std::vector<float> emb((size_t) H, 0.0f);
    std::vector<float> cat((size_t) (2 * H), 0.0f);
    embed_row_f32(w.token_embd, tok, emb.data());
    rms_norm_f32(emb.data(), w.norm_e.data(), cat.data(), H, w.eps);
    rms_norm_f32(hid_f32, w.norm_h.data(), cat.data() + H, H, w.eps);
    kernels::cpu::mtp_matvec_f32_avx2(pool, w.fc.data, w.fc.dtype_code, cat.data(), x_out, H, 2 * H);
}

void CpuMtpKv::kv_refresh_only(const CpuMtpWeights& w, kernels::cpu::ExpertPool* pool, int64_t target_kv_len) {
    const int64_t goal = std::min(target_kv_len, hist_len_ > 0 ? hist_len_ - 1 : 0);
    if (goal <= kv_len_) return;

    // Preserve all existing [0, kv_len_) cells intact (NEVER wipe mtp_kv on prefill or SAM multi-token grafts).
    const int64_t start = std::max(kv_len_, goal - (int64_t) window_cap_);
    const int H = w.H, kv_dim = w.n_kv * w.head_dim;
    std::vector<float> x((size_t) H), xn((size_t) H), k_vec((size_t) kv_dim), v_vec((size_t) kv_dim);

    for (int64_t c = start; c < goal; ++c) {
        const size_t s_hid = (size_t) (c % (int64_t) window_cap_);
        const size_t s_tok = (size_t) ((c + 1) % (int64_t) window_cap_);
        if (hist_pos_[s_hid] != c || hist_pos_[s_tok] != c + 1) continue;
        const float* hid_c = hist_hid_.data() + s_hid * (size_t) H;
        const int32_t next_tok = hist_tok_[s_tok];

        // K/V-only projection: fc -> attn_norm -> k_proj, v_proj -> k_norm + RoPE -> write K,V (skip Q, attn, MoE, head).
        project_fc_input(w, pool, next_tok, hid_c, x.data());
        rms_norm_f32(x.data(), w.attn_norm.data(), xn.data(), H, w.eps);
        kernels::cpu::mtp_matvec_f32_avx2(pool, w.k_proj.data, w.k_proj.dtype_code, xn.data(), k_vec.data(), kv_dim, H);
        kernels::cpu::mtp_matvec_f32_avx2(pool, w.v_proj.data, w.v_proj.dtype_code, xn.data(), v_vec.data(), kv_dim, H);

        const int32_t pos3[3] = {(int32_t) c, (int32_t) c, (int32_t) c};
        for (int kh = 0; kh < w.n_kv; ++kh) {
            float* kh_ptr = k_vec.data() + (size_t) kh * (size_t) w.head_dim;
            rms_norm_f32(kh_ptr, w.k_norm.data(), kh_ptr, w.head_dim, w.eps);
            apply_rope_head(kh_ptr, w.head_dim, w.rope, pos3);
        }
        const size_t slot = (size_t) (c % (int64_t) window_cap_);
        std::memcpy(k_cache_.data() + slot * (size_t) kv_dim, k_vec.data(), (size_t) kv_dim * sizeof(float));
        std::memcpy(v_cache_.data() + slot * (size_t) kv_dim, v_vec.data(), (size_t) kv_dim * sizeof(float));
        kv_pos_[slot] = c;
        ++refreshed_cells_;
    }
    kv_len_ = goal;
    kv_tail_tok_ = -1;
}

void CpuMtpKv::attend_and_project(const CpuMtpWeights& w, kernels::cpu::ExpertPool* pool, const float* x_in,
                                  int64_t cell, const int32_t* pos3, float* x_out) {
    const int H = w.H, NH = w.n_head, NKV = w.n_kv, HD = w.head_dim;
    const int AQ = NH * HD, KV = NKV * HD;
    const int q_stride = w.q_gated ? (2 * HD) : HD;
    const int32_t def_pos3[3] = {(int32_t) cell, (int32_t) cell, (int32_t) cell};
    const int32_t* p3 = pos3 ? pos3 : def_pos3;

    std::vector<float> xn((size_t) H), qfull((size_t) (NH * q_stride)), k_vec((size_t) KV), v_vec((size_t) KV);
    rms_norm_f32(x_in, w.attn_norm.data(), xn.data(), H, w.eps);
    kernels::cpu::mtp_matvec_f32_avx2(pool, w.q_proj.data, w.q_proj.dtype_code, xn.data(), qfull.data(), NH * q_stride, H);
    kernels::cpu::mtp_matvec_f32_avx2(pool, w.k_proj.data, w.k_proj.dtype_code, xn.data(), k_vec.data(), KV, H);
    kernels::cpu::mtp_matvec_f32_avx2(pool, w.v_proj.data, w.v_proj.dtype_code, xn.data(), v_vec.data(), KV, H);

    for (int kh = 0; kh < NKV; ++kh) {
        float* kp = k_vec.data() + (size_t) kh * (size_t) HD;
        rms_norm_f32(kp, w.k_norm.data(), kp, HD, w.eps);
        apply_rope_head(kp, HD, w.rope, p3);
    }
    const size_t cslot = (size_t) (cell % (int64_t) window_cap_);
    std::memcpy(k_cache_.data() + cslot * (size_t) KV, k_vec.data(), (size_t) KV * sizeof(float));
    std::memcpy(v_cache_.data() + cslot * (size_t) KV, v_vec.data(), (size_t) KV * sizeof(float));
    kv_pos_[cslot] = cell;

    std::vector<float> qo((size_t) AQ), ag((size_t) AQ, 0.0f);
    for (int h = 0; h < NH; ++h) {
        float* qp = qo.data() + (size_t) h * (size_t) HD;
        rms_norm_f32(qfull.data() + (size_t) h * (size_t) q_stride, w.q_norm.data(), qp, HD, w.eps);
        apply_rope_head(qp, HD, w.rope, p3);
    }

    const int64_t c_begin = std::max<int64_t>(0, cell + 1 - (int64_t) window_cap_);
    std::vector<int64_t> valid_cells;
    valid_cells.reserve((size_t) (cell - c_begin + 1));
    for (int64_t c = c_begin; c <= cell; ++c)
        if (kv_pos_[(size_t) (c % (int64_t) window_cap_)] == c) valid_cells.push_back(c);
    const int group = std::max(1, NH / std::max(1, NKV));
    const float inv_sqrt_d = 1.0f / std::sqrt((float) HD);

    for (int h = 0; h < NH; ++h) {
        const int kh = h / group;
        const float* qh = qo.data() + (size_t) h * (size_t) HD;
        float* ah = ag.data() + (size_t) h * (size_t) HD;
        double max_s = -1e300;
        std::vector<double> scores(valid_cells.size());
        for (size_t vi = 0; vi < valid_cells.size(); ++vi) {
            const int64_t c = valid_cells[vi];
            const float* kc = k_cache_.data() + (size_t) (c % (int64_t) window_cap_) * (size_t) KV + (size_t) kh * (size_t) HD;
            double dot = 0.0;
            for (int d = 0; d < HD; ++d) dot += (double) qh[d] * (double) kc[d];
            const double sc = dot * (double) inv_sqrt_d;
            scores[vi] = sc;
            if (sc > max_s) max_s = sc;
        }
        double sum_w = 0.0;
        std::vector<double> acc((size_t) HD, 0.0);
        for (size_t vi = 0; vi < valid_cells.size(); ++vi) {
            const int64_t c = valid_cells[vi];
            const double wt = std::exp(scores[vi] - max_s);
            sum_w += wt;
            const float* vc = v_cache_.data() + (size_t) (c % (int64_t) window_cap_) * (size_t) KV + (size_t) kh * (size_t) HD;
            for (int d = 0; d < HD; ++d) acc[(size_t) d] += wt * (double) vc[d];
        }
        const double inv_z = sum_w > 0.0 ? (1.0 / sum_w) : 0.0;
        if (w.q_gated) {
            const float* gh = qfull.data() + (size_t) h * (size_t) q_stride + (size_t) HD;
            for (int d = 0; d < HD; ++d) ah[d] = (float) (acc[(size_t) d] * inv_z) / (1.0f + std::exp(-gh[d]));
        } else {
            for (int d = 0; d < HD; ++d) ah[d] = (float) (acc[(size_t) d] * inv_z);
        }
    }

    std::vector<float> o_out((size_t) H);
    kernels::cpu::mtp_matvec_f32_avx2(pool, w.o_proj.data, w.o_proj.dtype_code, ag.data(), o_out.data(), H, AQ);
    for (int i = 0; i < H; ++i) x_out[i] = x_in[i] + o_out[(size_t) i];
}

}  // namespace basalt::dense
