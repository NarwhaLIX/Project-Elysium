// src/models/qwen4exp/safetensors_quant.hpp - pure-host CPU quantizers, shard-FD-cached mixed-precision row reader,
// GDN reorder helper, and PLE decoders/callbacks for qwen4exp (zero CUDA).
#pragma once

#include "basalt/core/safetensors_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

enum class GdnOrder : uint8_t { None = 0, VRows = 1, ZRows = 2, VCols = 3 };

/// RAII cache of open shard file descriptors for repeated chunked row reads.
class StShardCache {
public:
    explicit StShardCache(const core::SafetensorsDir& dir);
    ~StShardCache();
    StShardCache(const StShardCache&) = delete;
    StShardCache& operator=(const StShardCache&) = delete;

    bool pread(int shard_idx, void* dst, uint64_t bytes, uint64_t offset, std::string& err);

private:
    const core::SafetensorsDir& dir_;
    std::vector<int> fds_;
};

/// Reads rows `[row_begin, row_begin + row_count)` of a 2D HF matrix (`BF16`, `F32`, scalar/channel/block `F8_E4M3`,
/// `MXFP8`, or `NVFP4`) as contiguous FP32, applying optional GDN value-head row or column reordering.
bool read_st_matrix_rows_f32(const core::SafetensorsDir& dir, StShardCache& cache, const std::string& hf_name,
                             int64_t cols, int64_t row_begin, int64_t row_count, float* out, std::string& err,
                             GdnOrder gdn = GdnOrder::None, int gdn_k_heads = 0, int gdn_v_heads = 0,
                             int gdn_head_dim = 0);

/// Symmetric per-row int8 quantization (FP32 amax/127, RNE clamped to +-127; matches checkpoint_tensors.i8_quantize).
void quantize_i8_rows(const float* x, int rows, int cols, int8_t* codes, float* scales);
/// ggml Q8_0 quantization (blocks of 32, FP16 amax/127, round-half-away; matches quant_codecs.q8_0).
void quantize_q8_0_rows(const float* x, int rows, int cols, uint8_t* out);
/// Row-scaled FP8 quantization (BF16 RNE(amax/448), E4M3FN keeping -0; matches checkpoint_tensors.fp8_row_quantize).
void quantize_hc_fp8_rows(const float* x, int rows, int cols, uint8_t* codes, uint16_t* scales_bf16);
/// Hyper-connection 8-bit matrix quantization (int8 codes + padded FP16 scales per 32 values; matches hc8.quantize).
void quantize_hc8_matrix(const uint16_t* bf16, int rows, int cols, int8_t* codes, uint16_t* scales_f16, uint32_t srow);

/// Validates UE4M3 scale bytes: no sign bit (`(b & 0x80) == 0`) and no NaN (`b != 0x7F`).
bool validate_ue4m3_scales(const uint8_t* scales, size_t n, std::string& err);

/// Exact PLE row decoders and split-plane PleReader assemble callbacks.
void decode_st_ple_nvfp4(const uint8_t* codes, const uint8_t* scales, int hd, float ws2, float* out);
void decode_st_ple_fp8(const uint8_t* codes, int hd, float scale, float* out);
void narrow_f32_to_bf16(const uint8_t* src_f32, int n, uint8_t* dst_bf16);
bool ple_assemble_nvfp4_cb(const void* ctx, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err);
bool ple_assemble_fp8_cb(const void* ctx, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err);
bool ple_assemble_copy_cb(const void* ctx, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err);
bool ple_assemble_f32_to_bf16_cb(const void* ctx, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err);

}  // namespace basalt::models::qwen4exp
