// include/basalt/kernels/certified_q8_vhead.hpp - GPU CertifiedQ8LmHead: exact FP32 V_hot + Block-64 INT8 V_tail +
// Cauchy-Schwarz/Higham certification + mask64 tile early-out + chunked exact BF16 rescore (D_TV = 0, BF16-exact).
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::kernels {

struct CertifiedQ8HeadConfig {
    int V = 0, H = 0, V_hot = 0, n_blocks = 0;
    float logits_scaling = 1.0f;
    bool match_bf16_output = true;
    bool err_l2_fp32 = false;   // P0-06: true when !isfinite(err_l2) || max(err_l2) > 65504.0
};

/// Quantize tail rows [V_hot, V) of BF16 W [V, H] into Block-64 symmetric INT8 + FP16 scales + FP16-ceil/FP32 err_l2.
void certified_q8_quantize_tail(const uint16_t* w_bf16_tail, int V_tail, int H, int8_t* w_q8, uint16_t* w_scale_fp16,
                                float* err_l2_f32, uint16_t* err_l2_fp16, int* overflow_flag_dev, void* stream);
/// H2C-2 exact FP32 V_hot GEMM (H_tile=1024, <=32 KiB SMEM, mask64 early-out).
void certified_q8_hot_bf16_gemm_f32(const float* x_f32, const uint16_t* w_hot_bf16, int M, int V_hot, int H,
                                    float* out_f32, int out_stride, bool round_x_bf16, const uint64_t* mask64, void* stream);
/// V_tail Block-64 symmetric INT8 GEMM + per-row Cauchy-Schwarz/Higham error certificate (mask64 early-out).
void certified_q8_tail_q8_gemm_f32(const float* x_f32, const int8_t* w_q8, const uint16_t* w_scale_fp16,
                                   const void* err_l2, bool err_l2_fp32, int M, int V_hot, int V_tail, int H,
                                   float* out_f32, float* eps_out_f32, bool round_x_bf16, const uint64_t* mask64, void* stream);
/// Exact BF16 sparse row rescore for up to 2048 chunked survivors per call (P1-10).
void certified_q8_rescore_rows_bf16_f32(const float* x_f32, const uint16_t* w_bf16, const int32_t* row_ids, int M,
                                        int n_rows, int H, float* out_f32, bool round_x_bf16, void* stream);
/// Fast GPU 1D draft-token logit scoring (< 1 ms GPU).
void certified_q8_score_draft_logits_1d(const float* x_f32, const uint16_t* w_bf16, const int32_t* tok_ids, int n_tok,
                                        int H, float* out_f32, bool round_x_bf16, float logits_scaling, void* stream);

namespace cpu {
class ExpertPool;
void certified_q8_quantize_tail_cpu(ExpertPool* pool, const uint16_t* w_bf16_tail, int V_tail, int H,
                                    int8_t* w_q8, uint16_t* w_scale_fp16, float* err_l2_f32,
                                    uint16_t* err_l2_fp16, bool& err_l2_use_fp32);
void certified_q8_hot_bf16_gemm_cpu(ExpertPool* pool, const float* x_f32, const uint16_t* w_hot_bf16,
                                    int M, int V_hot, int H, float* out_f32, int out_stride,
                                    bool round_x_bf16, const uint64_t* mask64);
void certified_q8_tail_q8_gemm_cpu(ExpertPool* pool, const float* x_f32, const int8_t* w_q8,
                                   const uint16_t* w_scale_fp16, const void* err_l2, bool err_l2_fp32,
                                   int M, int V_hot, int V_tail, int H, float* out_f32, float* eps_out_f32,
                                   bool round_x_bf16, const uint64_t* mask64);
void certified_q8_rescore_rows_bf16_cpu(ExpertPool* pool, const float* x_f32, const uint16_t* w_bf16,
                                        const int32_t* row_ids, int M, int n_rows, int H, float* out_f32,
                                        bool round_x_bf16);
void certified_q8_score_draft_logits_1d_cpu(ExpertPool* pool, const float* x_f32, const uint16_t* w_bf16,
                                            const int32_t* tok_ids, int n_tok, int H, float* out_f32,
                                            bool round_x_bf16, float logits_scaling);
}  // namespace cpu

}  // namespace basalt::kernels

namespace basalt::core {

struct CertifiedQ8Stats {
    double z_ratio = 1.0;        // Z_hi / Z_lo over top_k domain (<= 1.08 with FP32 V_hot)
    int rescored_rows = 0;       // exact BF16 rows rescored across the call
    int rescore_chunks = 0;      // P1-10: number of <=2048-row rescore chunks issued
    bool skipped_q8_gemm = false;// true when mask64 popcount <= 512 bypassed Q8 GEMM
    bool used_fp32_err = false;  // P0-06: true when err_l2 fell back to FP32
};

/// GPU-certified exact LM head (target `tiers`; CPU AVX2 tail scorer hooks in cleanly in Stage 2 E2b).
class CertifiedQ8LmHead {
public:
    CertifiedQ8LmHead();
    ~CertifiedQ8LmHead();
    CertifiedQ8LmHead(CertifiedQ8LmHead&&) noexcept;
    CertifiedQ8LmHead& operator=(CertifiedQ8LmHead&&) noexcept;

    bool build(const uint16_t* w_bf16_dev, int V, int H, int v_hot, float logits_scaling, bool match_bf16_output,
               std::string& err, void* stream = nullptr);
    bool certify_and_sample(const float* x_f32_dev, int M, const kernels::SamplerParams& sp, int32_t* picks_dev,
                            float* logits_dev, const uint64_t* mask64_dev, int mask64_popcount, void* stream,
                            CertifiedQ8Stats* stats = nullptr) const;
    bool score_draft_logits_1d(const float* x_f32_dev, const int32_t* tok_ids_dev, int n_tok, float* out_dev,
                               void* stream) const;
    bool build_host(const uint16_t* w_bf16_host, int V, int H, int v_hot, float logits_scaling,
                    bool match_bf16_output, kernels::cpu::ExpertPool* pool, std::string& err);
    bool certify_and_sample_host(const float* x_f32_host, int M, const kernels::SamplerParams& sp,
                                 int32_t* picks_host, float* logits_host, const uint64_t* mask64_host,
                                 int mask64_popcount, CertifiedQ8Stats* stats = nullptr) const;
    bool score_draft_logits_1d_host(const float* x_f32_host, const int32_t* tok_ids_host, int n_tok,
                                    float* out_host) const;
    const kernels::CertifiedQ8HeadConfig& config() const;
    bool ready() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::core
