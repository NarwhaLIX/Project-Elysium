// include/basalt/dense/cpu_mtp_drafter.hpp - Zero-VRAM host-DDR5 MTP-1L drafter with 3-way K/V-only refresh (S3-02).
#pragma once

#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/kernels/certified_q8_vhead.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::kernels::cpu { class ExpertPool; }

namespace basalt::dense {

struct MtpTensorView {
    const void* data = nullptr;
    int dtype_code = 0;   // 0=BF16, 1=F16, 2=F32
    int64_t rows = 0, cols = 0;
};

struct CpuMtpWeights {
    int H = 0, n_vocab = 0, n_head = 0, n_kv = 0, head_dim = 0;
    int n_experts = 0, top_k = 0, moe_ff = 0, shared_ff = 0;
    float eps = 1e-6f;
    kernels::RopeSpec rope{};
    bool q_gated = true, has_shared_expert = false;
    int expert_dtype = 0;    // 0=BF16, 1=F16, 2=F32
    int expert_layout = 0;   // 0=row-major [I,H]+[H,I], 1=transposed 3D [H,2I]+[I,H]
    int head_vocab_cap = 0;

    std::vector<platform::MappedFile> shard_maps;
    std::vector<float> norm_e, norm_h, norm, attn_norm, post_attn_norm, q_norm, k_norm, out_norm;
    MtpTensorView fc, q_proj, k_proj, v_proj, o_proj, router;
    MtpTensorView shared_gate, shared_up, shared_down, shared_gate_inp;
    MtpTensorView token_embd, lm_head;
    std::vector<const void*> exp_gate, exp_up, exp_down;
    mutable std::unique_ptr<core::CertifiedQ8LmHead> q8_head;
    mutable std::once_flag q8_head_once_;

    static std::shared_ptr<CpuMtpWeights> open_safetensors(const core::SafetensorsDir& dir,
                                                           const core::SafetensorsExpertSource* exp_src,
                                                           std::string& err, int head_vocab_cap = 0,
                                                           const kernels::RopeSpec* rope_override = nullptr);
    bool build_host_head(int v_hot, int vocab_cap, kernels::cpu::ExpertPool* pool, std::string& err);
    void ensure_host_head(int v_hot, kernels::cpu::ExpertPool* pool) const;
};

class CpuMtpKv {
public:
    static constexpr int kDefaultWindow = 4096;

    void init(const CpuMtpWeights& w, int window_cap = kDefaultWindow);
    void reset() noexcept;
    void record_token_hidden(int64_t pos, int32_t tok, const float* hid_f32);
    void record_bf16_unnorm(const CpuMtpWeights& w, int64_t pos, int32_t tok, const uint16_t* bf16_hid);
    void crop_to(int64_t new_len) noexcept;
    void kv_refresh_only(const CpuMtpWeights& w, kernels::cpu::ExpertPool* pool, int64_t target_kv_len);
    void attend_and_project(const CpuMtpWeights& w, kernels::cpu::ExpertPool* pool, const float* x_in, int64_t cell,
                            const int32_t* pos3, float* x_out);
    static void project_fc_input(const CpuMtpWeights& w, kernels::cpu::ExpertPool* pool, int32_t tok,
                                 const float* hid_f32, float* x_out);

    void trim_kv_to(int64_t n) noexcept;
    void advance_kv_len(int64_t n, int32_t tail_tok = -1) noexcept { if (n > kv_len_) { kv_len_ = n; kv_tail_tok_ = tail_tok; } }
    int64_t kv_len() const noexcept { return kv_len_; }
    int64_t hist_len() const noexcept { return hist_len_; }
    int64_t refreshed_cells() const noexcept { return refreshed_cells_; }
    int64_t wipe_count() const noexcept { return wipe_count_; }
    int window_cap() const noexcept { return window_cap_; }
    const float* k_cell(int64_t cell) const noexcept;
    const float* v_cell(int64_t cell) const noexcept;
    const float* hidden_at(int64_t pos) const noexcept;
    bool has_hidden(int64_t pos) const noexcept;
    bool has_kv(int64_t cell) const noexcept;

private:
    int window_cap_ = kDefaultWindow, H_ = 0, n_kv_ = 0, head_dim_ = 0;
    int32_t kv_tail_tok_ = -1;
    int64_t kv_len_ = 0, hist_len_ = 0, refreshed_cells_ = 0, wipe_count_ = 0;
    std::vector<float> k_cache_, v_cache_, hist_hid_;
    std::vector<int32_t> hist_tok_;
    std::vector<int64_t> hist_pos_, kv_pos_;
};

class CpuMtpDrafter {
public:
    explicit CpuMtpDrafter(std::shared_ptr<const CpuMtpWeights> weights, kernels::cpu::ExpertPool* pool = nullptr,
                           int kv_window = CpuMtpKv::kDefaultWindow);

    void reset() noexcept { kv_.reset(); }
    void record_committed(int64_t pos, int32_t tok, const float* hid_f32) { kv_.record_token_hidden(pos, tok, hid_f32); }
    void record_bf16_hidden(int64_t pos, int32_t tok, const uint16_t* bf16_hid) {
        if (weights_) kv_.record_bf16_unnorm(*weights_, pos, tok, bf16_hid);
    }
    void crop_to(int64_t new_len) noexcept { kv_.crop_to(new_len); }
    void sync_kv(int64_t target_kv_len) { kv_.kv_refresh_only(*weights_, pool_, target_kv_len); }
    bool draft_step(int64_t cell, int32_t next_tok, const float* hid_f32, const int32_t* pos3, int32_t& out_tok,
                    float& out_conf, float* out_hid_f32, float* out_logits = nullptr);
    int draft_chain(int32_t anchor, int64_t pos, int n_draft, int32_t* out_ids, float* out_conf);
    bool score_draft_logits_1d(const float* hid_f32, const int32_t* tok_ids, int n_tok, float* out_logits) const;

    const CpuMtpKv& kv() const noexcept { return kv_; }
    const CpuMtpWeights& weights() const noexcept { return *weights_; }

private:
    std::shared_ptr<const CpuMtpWeights> weights_;
    kernels::cpu::ExpertPool* pool_ = nullptr;
    CpuMtpKv kv_;
};

}  // namespace basalt::dense
