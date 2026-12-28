// src/dense/cpu_mtp_drafter.cpp - Zero-VRAM host-DDR5 MTP-1L drafter (native BF16/F16/F32 2D & 3D experts + CertifiedQ8 CPU head).
#include "basalt/dense/cpu_mtp_drafter.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

namespace basalt::dense {
namespace {

int st_dtype_to_code(core::StDtype dt) noexcept {
    return dt == core::StDtype::BF16 ? 0 : (dt == core::StDtype::F16 ? 1 : (dt == core::StDtype::F32 ? 2 : -1));
}

float load_raw_f32(const uint8_t* p, int dt, size_t idx) noexcept {
    if (dt == 2) { float v = 0.0f; std::memcpy(&v, p + idx * 4u, 4); return v; }
    uint16_t b = 0; std::memcpy(&b, p + idx * 2u, 2);
    if (dt == 0) { const uint32_t u = (uint32_t) b << 16; float v = 0.0f; std::memcpy(&v, &u, 4); return v; }
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
    if (e == 0u) { const float v = (float) m * (1.0f / 16777216.0f); return s ? -v : v; }
    const uint32_t u = s | (e == 31u ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
    float v = 0.0f; std::memcpy(&v, &u, 4); return v;
}

void rms_norm_f32(const float* x, const float* w, float* out, int n, float eps) noexcept {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

void router_topk(const float* logits, int n_exp, int top_k, int32_t* idx_out, float* wgt_out) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < n_exp; ++e) mx = std::max(mx, logits[e]);
    std::vector<double> probs((size_t) n_exp);
    double z = 0.0;
    for (int e = 0; e < n_exp; ++e) { probs[(size_t) e] = std::exp((double) logits[e] - (double) mx); z += probs[(size_t) e]; }
    const double inv_z = z > 0.0 ? (1.0 / z) : 0.0;
    for (double& p : probs) p *= inv_z;
    double sum_top = 0.0;
    for (int k = 0; k < top_k; ++k) {
        int bi = 0; double best = -1.0;
        for (int e = 0; e < n_exp; ++e) if (probs[(size_t) e] > best) { best = probs[(size_t) e]; bi = e; }
        idx_out[k] = bi; wgt_out[k] = (float) best; sum_top += best; probs[(size_t) bi] = -2.0;
    }
    const float inv_top = 1.0f / std::max((float) sum_top, 6.103515625e-5f);
    for (int k = 0; k < top_k; ++k) wgt_out[k] *= inv_top;
}

float top1_conf(const std::vector<float>& lgs, int pick) noexcept {
    if (pick < 0 || (size_t) pick >= lgs.size() || !std::isfinite(lgs[(size_t) pick])) return 0.0f;
    const double mx = (double) lgs[(size_t) pick];
    double z = 0.0;
    for (float lv : lgs) {
        if (std::isnan(lv) || (std::isinf(lv) && lv > 0.0f)) return 0.0f;
        if (std::isinf(lv)) continue;
        z += std::exp((double) lv - mx);
    }
    return (z > 0.0 && std::isfinite(z)) ? std::clamp((float) (1.0 / z), 0.0f, 1.0f) : 0.0f;
}

void run_dense_swiglu(kernels::cpu::ExpertPool* pool, const MtpTensorView& gate, const MtpTensorView& up,
                      const MtpTensorView& down, const float* xn, int H, int I, float* out) {
    std::vector<float> sg((size_t) I), su((size_t) I), sh((size_t) I);
    kernels::cpu::mtp_matvec_f32_avx2(pool, gate.data, gate.dtype_code, xn, sg.data(), I, H);
    kernels::cpu::mtp_matvec_f32_avx2(pool, up.data, up.dtype_code, xn, su.data(), I, H);
    for (int i = 0; i < I; ++i) sh[(size_t) i] = (sg[(size_t) i] / (1.0f + std::exp(-sg[(size_t) i]))) * su[(size_t) i];
    kernels::cpu::mtp_matvec_f32_avx2(pool, down.data, down.dtype_code, sh.data(), out, H, I);
}

kernels::RopeSpec build_rope_from_dir(const core::SafetensorsDir& dir, int head_dim) {
    const core::Json& tc = dir.text_config();
    auto jf = [](const core::Json& o, const char* k, float d) { const core::Json* v = o.get(k); return v && v->is_number() ? (float) v->num() : d; };
    float theta = jf(tc, "rope_theta", 1e7f), partial = jf(tc, "partial_rotary_factor", 0.25f);
    int secs[3] = {0, 0, 0};
    if (const core::Json* rp = tc.get("rope_parameters"); rp && rp->is_object()) {
        theta = jf(*rp, "rope_theta", theta); partial = jf(*rp, "partial_rotary_factor", partial);
        if (const core::Json* ms = rp->get("mrope_section"); ms && ms->is_array() && ms->items.size() >= 3)
            for (int i = 0; i < 3; ++i) secs[i] = (int) ms->items[(size_t) i].i64();
    }
    kernels::RopeSpec r{};
    r.rot = std::min(head_dim, std::max(2, (int) std::lround((double) head_dim * (double) partial))) & ~1;
    r.theta = theta; r.mscale = 1.0f;
    const int half = r.rot / 2;
    for (int i = 0; i < half; ++i) r.inv_freq[i] = (float) std::pow((double) r.theta, -2.0 * (double) i / (double) r.rot);
    if (secs[0] + secs[1] + secs[2] == half && (secs[1] > 0 || secs[2] > 0)) {
        int a1 = secs[1], a2 = secs[2];
        for (int i = 0; i < half; ++i) {
            if (i % 3 == 1 && a1 > 0) { r.axis[i] = 1; --a1; }
            else if (i % 3 == 2 && a2 > 0) { r.axis[i] = 2; --a2; }
        }
    }
    return r;
}

}  // namespace

std::shared_ptr<CpuMtpWeights> CpuMtpWeights::open_safetensors(const core::SafetensorsDir& dir,
                                                               const core::SafetensorsExpertSource* exp_src,
                                                               std::string& err, int head_vocab_cap_in,
                                                               const kernels::RopeSpec* rope_override) {
    if (!kernels::cpu::cpu_avx2_ok()) { err = "cpu_mtp: host CPU lacks required AVX2/FMA/F16C support"; return nullptr; }
    if (dir.metadata_only() || !dir.has_mtp()) { err = "cpu_mtp: checkpoint has no readable MTP weights"; return nullptr; }
    auto w = std::make_shared<CpuMtpWeights>();
    const core::Json& tc = dir.text_config();
    auto ji = [&](const char* k, int d) { const core::Json* v = tc.get(k); return v && v->is_number() ? (int) v->i64() : d; };
    auto jf = [&](const char* k, float d) { const core::Json* v = tc.get(k); return v && v->is_number() ? (float) v->num() : d; };
    w->H = dir.n_embd(); w->n_vocab = dir.n_vocab();
    w->n_head = ji("num_attention_heads", 0); w->n_kv = ji("num_key_value_heads", 0);
    w->head_dim = ji("head_dim", w->n_head > 0 ? w->H / w->n_head : 0);
    w->n_experts = dir.n_experts(); w->top_k = dir.n_experts_used(); w->moe_ff = dir.moe_ff();
    w->shared_ff = ji("shared_expert_intermediate_size", w->moe_ff > 0 ? w->moe_ff : ji("intermediate_size", 0));
    w->eps = jf("rms_norm_eps", 1e-6f);
    w->rope = rope_override ? *rope_override : build_rope_from_dir(dir, w->head_dim);
    w->head_vocab_cap = head_vocab_cap_in;

    std::map<int, size_t> shard_to_map;
    auto ensure_shard = [&](int shard_idx) -> const uint8_t* {
        if (shard_idx < 0 || (size_t) shard_idx >= dir.shard_paths().size()) return nullptr;
        if (auto it = shard_to_map.find(shard_idx); it != shard_to_map.end()) return w->shard_maps[it->second].data();
        auto mf = platform::MappedFile::open_ro(dir.shard_paths()[(size_t) shard_idx], &err);
        if (!mf) return nullptr;
        shard_to_map[shard_idx] = w->shard_maps.size();
        w->shard_maps.push_back(std::move(*mf));
        return w->shard_maps.back().data();
    };
    auto view_tensor = [&](const std::string& name, MtpTensorView& out, bool required = true) -> bool {
        const core::ShardTensor* st = dir.find_raw(name);
        if (!st) { if (required) err = "cpu_mtp: missing tensor " + name; return false; }
        const int dt = st_dtype_to_code(st->dtype);
        if (dt < 0) { err = "cpu_mtp: unsupported dtype for " + name; return false; }
        const uint8_t* base = ensure_shard(st->shard_idx);
        if (!base) return false;
        out = {base + st->data_offset, dt, st->shape.size() >= 1 ? (int64_t) st->shape[0] : 1,
               st->shape.size() >= 2 ? (int64_t) st->shape[1] : 1};
        return true;
    };
    auto load_norm = [&](const std::string& name, std::vector<float>& out, int expect_n, bool one_plus = true) -> bool {
        MtpTensorView tv;
        if (!view_tensor(name, tv, true)) return false;
        const int n = (int) (tv.rows * tv.cols);
        if (n != expect_n) { err = "cpu_mtp: norm size mismatch for " + name; return false; }
        out.resize((size_t) n);
        const auto* p = static_cast<const uint8_t*>(tv.data);
        for (int i = 0; i < n; ++i) out[(size_t) i] = load_raw_f32(p, tv.dtype_code, (size_t) i) + (one_plus ? 1.0f : 0.0f);
        return true;
    };

    const std::string& lp = dir.layer_prefix();
    if (!view_tensor(lp + "embed_tokens.weight", w->token_embd)) return nullptr;
    if (dir.find_raw("lm_head.weight") != nullptr) {
        if (!view_tensor("lm_head.weight", w->lm_head, true)) return nullptr;
    } else {
        w->lm_head = w->token_embd;
    }
    if (dir.find_raw(lp + "norm.weight") != nullptr && !load_norm(lp + "norm.weight", w->out_norm, w->H, true))
        return nullptr;

    if (!load_norm("mtp.pre_fc_norm_embedding.weight", w->norm_e, w->H) ||
        !load_norm("mtp.pre_fc_norm_hidden.weight", w->norm_h, w->H) ||
        !load_norm("mtp.norm.weight", w->norm, w->H) ||
        !load_norm("mtp.layers.0.input_layernorm.weight", w->attn_norm, w->H) ||
        !load_norm("mtp.layers.0.post_attention_layernorm.weight", w->post_attn_norm, w->H) ||
        !load_norm("mtp.layers.0.self_attn.q_norm.weight", w->q_norm, w->head_dim) ||
        !load_norm("mtp.layers.0.self_attn.k_norm.weight", w->k_norm, w->head_dim) ||
        !view_tensor("mtp.fc.weight", w->fc) || !view_tensor("mtp.layers.0.self_attn.q_proj.weight", w->q_proj) ||
        !view_tensor("mtp.layers.0.self_attn.k_proj.weight", w->k_proj) ||
        !view_tensor("mtp.layers.0.self_attn.v_proj.weight", w->v_proj) ||
        !view_tensor("mtp.layers.0.self_attn.o_proj.weight", w->o_proj))
        return nullptr;
    w->q_gated = (w->q_proj.rows == 2 * (int64_t) w->n_head * w->head_dim);

    if (w->n_experts > 0) {
        if (!view_tensor("mtp.layers.0.mlp.gate.weight", w->router)) return nullptr;
        static constexpr const char* kSharedNames[4] = {
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
            "mtp.layers.0.mlp.shared_expert.up_proj.weight",
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            "mtp.layers.0.mlp.shared_expert_gate.weight",
        };
        const bool any_shared = std::any_of(std::begin(kSharedNames), std::end(kSharedNames),
                                            [&](const char* nm) { return dir.find_raw(nm) != nullptr; });
        if (any_shared) {
            if (!view_tensor(kSharedNames[0], w->shared_gate, true) ||
                !view_tensor(kSharedNames[1], w->shared_up, true) ||
                !view_tensor(kSharedNames[2], w->shared_down, true) ||
                !view_tensor(kSharedNames[3], w->shared_gate_inp, true))
                return nullptr;
            w->has_shared_expert = true;
        }

        const core::LayerExpertsMeta* mmeta = exp_src ? exp_src->layer_meta(dir.n_layers()) : nullptr;
        const core::ShardTensor* fgu = dir.find_raw("mtp.layers.0.mlp.experts.gate_up_proj");
        const core::ShardTensor* fdn = dir.find_raw("mtp.layers.0.mlp.experts.down_proj");
        if (fgu && fdn) {
            const int dt = st_dtype_to_code(fgu->dtype);
            if (dt < 0 || st_dtype_to_code(fdn->dtype) != dt) { err = "cpu_mtp: unsupported 3D expert dtype"; return nullptr; }
            const int E = (!fgu->shape.empty() && fgu->shape[0] > 0) ? (int) fgu->shape[0] : w->n_experts;
            w->n_experts = E; w->expert_dtype = dt;
            const bool fgu_t = fgu->shape.size() == 3 && fgu->shape[1] == (uint64_t) w->H && fgu->shape[2] == 2ull * (uint64_t) w->moe_ff;
            const bool fdn_t = fdn->shape.size() == 3 && fdn->shape[1] == (uint64_t) w->moe_ff && fdn->shape[2] == (uint64_t) w->H;
            w->expert_layout = mmeta ? (mmeta->transposed_3d ? 1 : 0) : (((w->H != 2 * w->moe_ff) ? fgu_t : fdn_t) ? 1 : 0);
            const uint8_t *gu_base = ensure_shard(fgu->shard_idx), *dn_base = ensure_shard(fdn->shard_idx);
            if (!gu_base || !dn_base) return nullptr;
            const size_t eb = (w->expert_dtype == 2) ? 4u : 2u;
            const size_t gu_eb = (size_t) (fgu->nbytes / (uint64_t) E), dn_eb = (size_t) (fdn->nbytes / (uint64_t) E);
            const size_t up_off = (w->expert_layout == 1) ? ((size_t) w->moe_ff * eb) : (gu_eb / 2u);
            w->exp_gate.resize((size_t) E); w->exp_up.resize((size_t) E); w->exp_down.resize((size_t) E);
            for (int e = 0; e < E; ++e) {
                const uint8_t* eg = gu_base + fgu->data_offset + (size_t) e * gu_eb;
                w->exp_gate[(size_t) e] = eg; w->exp_up[(size_t) e] = eg + up_off;
                w->exp_down[(size_t) e] = dn_base + fdn->data_offset + (size_t) e * dn_eb;
            }
        } else {
            w->expert_layout = 0;
            w->exp_gate.resize((size_t) w->n_experts); w->exp_up.resize((size_t) w->n_experts); w->exp_down.resize((size_t) w->n_experts);
            for (int e = 0; e < w->n_experts; ++e) {
                const std::string ep = "mtp.layers.0.mlp.experts." + std::to_string(e) + ".";
                MtpTensorView gv, uv, dv;
                if (!view_tensor(ep + "gate_proj.weight", gv) || !view_tensor(ep + "up_proj.weight", uv) ||
                    !view_tensor(ep + "down_proj.weight", dv)) return nullptr;
                if (e == 0) w->expert_dtype = gv.dtype_code;
                w->exp_gate[(size_t) e] = gv.data; w->exp_up[(size_t) e] = uv.data; w->exp_down[(size_t) e] = dv.data;
            }
        }
    } else if (!view_tensor("mtp.layers.0.mlp.gate_proj.weight", w->shared_gate) ||
               !view_tensor("mtp.layers.0.mlp.up_proj.weight", w->shared_up) ||
               !view_tensor("mtp.layers.0.mlp.down_proj.weight", w->shared_down)) {
        return nullptr;
    }
    return w;
}

bool CpuMtpWeights::build_host_head(int v_hot, int vocab_cap, kernels::cpu::ExpertPool* pool, std::string& err) {
    if (!kernels::cpu::cpu_avx2_ok()) { err = "cpu_mtp: host CPU lacks required AVX2/FMA/F16C support"; return false; }
    if (!lm_head.data || lm_head.dtype_code != 0) { err = "cpu_mtp: build_host_head requires BF16 lm_head"; return false; }
    const int V = (vocab_cap > 0 && vocab_cap < n_vocab) ? vocab_cap : n_vocab;
    auto h = std::make_unique<core::CertifiedQ8LmHead>();
    if (!h->build_host(static_cast<const uint16_t*>(lm_head.data), V, H, std::min(v_hot, V), 1.0f, true, pool, err)) return false;
    q8_head = std::move(h); head_vocab_cap = V;
    return true;
}

void CpuMtpWeights::ensure_host_head(int v_hot, kernels::cpu::ExpertPool* pool) const {
    std::call_once(q8_head_once_, [&]() {
        if (q8_head || !kernels::cpu::cpu_avx2_ok() || !lm_head.data || lm_head.dtype_code != 0) return;
        const int V = (head_vocab_cap > 0 && head_vocab_cap < n_vocab) ? head_vocab_cap : n_vocab;
        auto h = std::make_unique<core::CertifiedQ8LmHead>();
        std::string herr;
        if (h->build_host(static_cast<const uint16_t*>(lm_head.data), V, H, std::min(v_hot, V), 1.0f, true, pool, herr))
            q8_head = std::move(h);
    });
}

CpuMtpDrafter::CpuMtpDrafter(std::shared_ptr<const CpuMtpWeights> weights, kernels::cpu::ExpertPool* pool, int kv_window)
    : weights_(std::move(weights)), pool_(pool) {
    if (weights_) kv_.init(*weights_, kv_window);
}

bool CpuMtpDrafter::score_draft_logits_1d(const float* hid_f32, const int32_t* tok_ids, int n_tok, float* out_logits) const {
    if (!weights_ || !hid_f32 || !tok_ids || !out_logits || n_tok <= 0 || !kernels::cpu::cpu_avx2_ok()) return false;
    if (weights_->q8_head && weights_->q8_head->ready())
        return weights_->q8_head->score_draft_logits_1d_host(hid_f32, tok_ids, n_tok, out_logits);
    if (!weights_->lm_head.data || weights_->lm_head.dtype_code != 0) return false;
    kernels::cpu::certified_q8_score_draft_logits_1d_cpu(pool_, hid_f32, static_cast<const uint16_t*>(weights_->lm_head.data),
                                                         tok_ids, n_tok, weights_->H, out_logits, true, 1.0f);
    return true;
}

bool CpuMtpDrafter::draft_step(int64_t cell, int32_t next_tok, const float* hid_f32, const int32_t* pos3,
                               int32_t& out_tok, float& out_conf, float* out_hid_f32, float* out_logits) {
    if (!weights_ || !hid_f32 || cell < 0 || !kernels::cpu::cpu_avx2_ok()) return false;
    const CpuMtpWeights& w = *weights_;
    const int H = w.H;
    std::vector<float> x((size_t) H), x_attn((size_t) H), xn((size_t) H), ffn_y((size_t) H, 0.0f);
    CpuMtpKv::project_fc_input(w, pool_, next_tok, hid_f32, x.data());
    kv_.attend_and_project(w, pool_, x.data(), cell, pos3, x_attn.data());
    rms_norm_f32(x_attn.data(), w.post_attn_norm.data(), xn.data(), H, w.eps);

    if (w.n_experts > 0) {
        std::vector<float> r_logits((size_t) w.n_experts);
        kernels::cpu::mtp_matvec_f32_avx2(pool_, w.router.data, w.router.dtype_code, xn.data(), r_logits.data(), w.n_experts, H);
        const int K = std::min(w.top_k, w.n_experts);
        std::vector<int32_t> e_idx((size_t) K); std::vector<float> e_wgt((size_t) K);
        router_topk(r_logits.data(), w.n_experts, K, e_idx.data(), e_wgt.data());

        std::vector<const void*> gp((size_t) K), up((size_t) K), dp((size_t) K);
        for (int k = 0; k < K; ++k) {
            const int e = e_idx[(size_t) k];
            gp[(size_t) k] = w.exp_gate[(size_t) e]; up[(size_t) k] = w.exp_up[(size_t) e]; dp[(size_t) k] = w.exp_down[(size_t) e];
        }
        kernels::cpu::mtp_swiglu_experts_f32_avx2(pool_, gp.data(), up.data(), dp.data(), e_wgt.data(), xn.data(),
                                                  ffn_y.data(), K, H, w.moe_ff, w.expert_dtype, w.expert_layout);
        if (w.has_shared_expert) {
            std::vector<float> sy((size_t) H);
            run_dense_swiglu(pool_, w.shared_gate, w.shared_up, w.shared_down, xn.data(), H, w.shared_ff, sy.data());
            float g_dot = 0.0f;
            kernels::cpu::mtp_matvec_f32_avx2(nullptr, w.shared_gate_inp.data, w.shared_gate_inp.dtype_code, xn.data(), &g_dot, 1, H);
            const float sgate = 1.0f / (1.0f + std::exp(-g_dot));
            for (int i = 0; i < H; ++i) ffn_y[(size_t) i] = std::fmaf(sgate, sy[(size_t) i], ffn_y[(size_t) i]);
        }
    } else {
        run_dense_swiglu(pool_, w.shared_gate, w.shared_up, w.shared_down, xn.data(), H, w.shared_ff, ffn_y.data());
    }

    for (int i = 0; i < H; ++i) x_attn[(size_t) i] += ffn_y[(size_t) i];
    std::vector<float> h_out((size_t) H);
    rms_norm_f32(x_attn.data(), w.norm.data(), h_out.data(), H, w.eps);
    if (out_hid_f32) std::memcpy(out_hid_f32, h_out.data(), (size_t) H * sizeof(float));

    const int V = (w.head_vocab_cap > 0 && w.head_vocab_cap < w.n_vocab) ? w.head_vocab_cap : w.n_vocab;
    if (w.q8_head && w.q8_head->ready() && !out_logits) {
        kernels::SamplerParams sp; sp.greedy = true; int32_t pick = 0;
        std::vector<float> lgs((size_t) w.q8_head->config().V);
        if (!w.q8_head->certify_and_sample_host(h_out.data(), 1, sp, &pick, lgs.data(), nullptr, 0)) return false;
        out_tok = pick;
        out_conf = top1_conf(lgs, pick);
        return true;
    }

    std::vector<float> lgs((size_t) V);
    kernels::cpu::mtp_matvec_f32_avx2(pool_, w.lm_head.data, w.lm_head.dtype_code, h_out.data(), lgs.data(), V, H);
    if (out_logits) std::memcpy(out_logits, lgs.data(), (size_t) V * sizeof(float));
    int best_id = 0; float best_val = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) if (lgs[(size_t) v] > best_val) { best_val = lgs[(size_t) v]; best_id = v; }
    out_tok = best_id; out_conf = top1_conf(lgs, best_id);
    return true;
}

int CpuMtpDrafter::draft_chain(int32_t anchor, int64_t pos, int n_draft, int32_t* out_ids, float* out_conf) {
    if (!weights_ || n_draft <= 0 || pos < 1 || !out_ids || !out_conf || !kv_.has_hidden(pos - 1)) return 0;
    kv_.trim_kv_to(pos - 1);
    kv_.kv_refresh_only(*weights_, pool_, pos - 1);

    const int H = weights_->H;
    std::vector<float> cur_hid((size_t) H), next_hid((size_t) H);
    std::memcpy(cur_hid.data(), kv_.hidden_at(pos - 1), (size_t) H * sizeof(float));
    int32_t cur_tok = anchor;
    int produced = 0;
    for (int k = 0; k < n_draft; ++k) {
        int32_t tok_k = 0; float conf_k = 0.0f;
        if (!draft_step(pos - 1 + k, cur_tok, cur_hid.data(), nullptr, tok_k, conf_k, next_hid.data())) break;
        if (k == 0) kv_.advance_kv_len(pos, anchor);
        out_ids[k] = tok_k; out_conf[k] = conf_k;
        cur_tok = tok_k; cur_hid.swap(next_hid); ++produced;
    }
    return produced;
}

}  // namespace basalt::dense
