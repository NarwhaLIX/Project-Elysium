// src/models/qwen4exp/safetensors_quant.cpp - pure-host CPU quantizers, shard-FD-cached mixed-precision row reader,
// GDN reorder helper, and PLE decoders/callbacks for qwen4exp (zero CUDA).
#include "models/qwen4exp/safetensors_quant.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::qwen4exp {
namespace {
using namespace core;

constexpr float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

int32_t rne_i32_clamp127(float v) {
    if (!(v >= -127.0f)) return -127;
    if (!(v <= 127.0f)) return 127;
    const float f = std::floor(v), d = v - f; const int32_t q = (int32_t) f;
    return std::clamp(q + ((d > 0.5f || (d == 0.5f && (q & 1) != 0)) ? 1 : 0), -127, 127);
}
uint8_t f32_to_e4m3_keep_neg0(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    const uint32_t m = u & 0x7FFFFFFFu; const uint8_t sign = (uint8_t) ((u >> 24) & 0x80u);
    if (m > 0x7F800000u) return (uint8_t) (0x7Du | sign);
    if (m < 0x3C800000u) {
        const float mf = std::fabs(x) * 512.0f, fl = std::floor(mf), d = mf - fl;
        const uint32_t sc = (uint32_t) fl + ((d > 0.5f || (d == 0.5f && (((uint32_t) fl) & 1u) != 0)) ? 1u : 0u);
        return (uint8_t) ((sc & 0xFFu) | sign);
    }
    const uint32_t t = std::min(m, 0x43E00000u);
    return (uint8_t) ((((t - 0x3BF80001u + ((t >> 20) & 1u)) >> 20) & 0x7Fu) | sign);
}
bool read_float_slice(StShardCache& cache, const ShardTensor& st, uint64_t off, uint64_t cnt, float* out, std::string& err) {
    const uint64_t eb = (st.dtype == StDtype::F32) ? 4ull : (st.dtype == StDtype::BF16 ? 2ull : 0ull);
    if (eb == 0 || off > st.nbytes / eb || cnt > st.nbytes / eb - off) { err = "qwen4exp: invalid float slice"; return false; }
    if (st.dtype == StDtype::F32) {
        if (!cache.pread(st.shard_idx, out, cnt * 4ull, st.data_offset + off * 4ull, err)) return false;
    } else {
        std::vector<uint16_t> raw((size_t) cnt);
        if (!cache.pread(st.shard_idx, raw.data(), cnt * 2ull, st.data_offset + off * 2ull, err)) return false;
        for (uint64_t i = 0; i < cnt; ++i) out[i] = bf16_bits_to_f32(raw[(size_t) i]);
    }
    for (uint64_t i = 0; i < cnt; ++i) if (!std::isfinite(out[i])) { err = "qwen4exp: non-finite float value"; return false; }
    return true;
}
bool read_fp8_rows(const SafetensorsDir& dir, StShardCache& cache, const std::string& name, const std::string& base,
                   const ShardTensor& wt, int64_t tr, int64_t cols, int64_t r0, int64_t rn, float* out, std::string& err) {
    const size_t n = (size_t) rn * (size_t) cols;
    if (wt.nbytes != (uint64_t) tr * (uint64_t) cols) { err = "qwen4exp: FP8 size mismatch on " + name; return false; }
    std::vector<uint8_t> codes(n);
    if (!cache.pread(wt.shard_idx, codes.data(), n, wt.data_offset + (uint64_t) r0 * (uint64_t) cols, err)) return false;
    for (uint8_t c : codes) if ((c & 0x7Fu) == 0x7Fu) { err = "qwen4exp: FP8 NaN code in " + name; return false; }
    if (const ShardTensor* ws = dir.find_raw(base + ".weight_scale")) {
        const bool is_f = (ws->dtype == StDtype::F32 || ws->dtype == StDtype::BF16);
        if ((ws->dtype == StDtype::U8 || ws->dtype == StDtype::F8_E8M0) && cols % 32 == 0 && ws->shape.size() == 2 &&
            (int64_t) ws->shape[0] == tr && (int64_t) ws->shape[1] == cols / 32 && ws->nbytes == (uint64_t) tr * (uint64_t) (cols / 32)) {
            const int ng = (int) (cols / 32); std::vector<uint8_t> sc((size_t) rn * (size_t) ng);
            if (!cache.pread(ws->shard_idx, sc.data(), sc.size(), ws->data_offset + (uint64_t) r0 * (uint64_t) ng, err)) return false;
            for (int64_t r = 0; r < rn; ++r) for (int g = 0; g < ng; ++g) {
                const uint8_t e = sc[(size_t) r * (size_t) ng + (size_t) g];
                if (e == 0xFFu) { err = "qwen4exp: MXFP8 E8M0 NaN in " + name; return false; }
                const float s = std::ldexp(1.0f, (int) e - 127); const size_t bk = (size_t) r * (size_t) cols + (size_t) g * 32u;
                for (int j = 0; j < 32; ++j) out[bk + (size_t) j] = f8_e4m3_to_f32(codes[bk + (size_t) j]) * s;
            }
            return true;
        }
        if (is_f && (ws->shape.empty() || (ws->shape.size() == 1 && ws->shape[0] == 1) || (ws->shape.size() == 2 && ws->shape[0] == 1 && ws->shape[1] == 1))) {
            float s = 0.0f; if (!dir.read_raw_scalar_f32(base + ".weight_scale", s, err) || !std::isfinite(s)) return false;
            for (size_t i = 0; i < n; ++i) out[i] = f8_e4m3_to_f32(codes[i]) * s;
            return true;
        }
        if (is_f && ((ws->shape.size() == 1 && (int64_t) ws->shape[0] == tr) || (ws->shape.size() == 2 && (int64_t) ws->shape[0] == tr && ws->shape[1] == 1))) {
            std::vector<float> sc((size_t) rn); if (!read_float_slice(cache, *ws, (uint64_t) r0, (uint64_t) rn, sc.data(), err)) return false;
            for (int64_t r = 0; r < rn; ++r) for (int64_t c = 0; c < cols; ++c) out[(size_t) r * (size_t) cols + (size_t) c] = f8_e4m3_to_f32(codes[(size_t) r * (size_t) cols + (size_t) c]) * sc[(size_t) r];
            return true;
        }
    } else if (const ShardTensor* wi = dir.find_raw(base + ".weight_scale_inv")) {
        const int64_t nrb = (tr + 127) / 128, ncb = (cols + 127) / 128, br0 = r0 / 128, br1 = (r0 + rn - 1) / 128;
        if ((wi->dtype == StDtype::F32 || wi->dtype == StDtype::BF16) && wi->shape.size() == 2 && (int64_t) wi->shape[0] == nrb && (int64_t) wi->shape[1] == ncb) {
            std::vector<float> sc((size_t) (br1 - br0 + 1) * (size_t) ncb);
            if (!read_float_slice(cache, *wi, (uint64_t) br0 * (uint64_t) ncb, (uint64_t) sc.size(), sc.data(), err)) return false;
            for (int64_t r = 0; r < rn; ++r) {
                const float* sr = sc.data() + (size_t) ((r0 + r) / 128 - br0) * (size_t) ncb;
                for (int64_t c = 0; c < cols; ++c) out[(size_t) r * (size_t) cols + (size_t) c] = f8_e4m3_to_f32(codes[(size_t) r * (size_t) cols + (size_t) c]) * sr[(size_t) (c / 128)];
            }
            return true;
        }
    }
    err = "qwen4exp: missing or unsupported FP8 scale on " + name; return false;
}
bool read_contiguous_rows(const SafetensorsDir& dir, StShardCache& cache, const std::string& hf_name,
                          const ShardTensor& wt, int64_t tr, int64_t cols, int64_t r0, int64_t rn, float* out, std::string& err) {
    const size_t n = (size_t) rn * (size_t) cols;
    if (wt.dtype == StDtype::BF16 || wt.dtype == StDtype::F32) {
        if (wt.nbytes != (uint64_t) tr * (uint64_t) cols * (wt.dtype == StDtype::F32 ? 4ull : 2ull)) { err = "qwen4exp: size mismatch on " + hf_name; return false; }
        return read_float_slice(cache, wt, (uint64_t) r0 * (uint64_t) cols, (uint64_t) n, out, err);
    }
    const std::string base = (hf_name.size() > 7 && hf_name.ends_with(".weight")) ? hf_name.substr(0, hf_name.size() - 7) : hf_name;
    if (wt.dtype == StDtype::F8_E4M3) { if (!read_fp8_rows(dir, cache, hf_name, base, wt, tr, cols, r0, rn, out, err)) return false; }
    else if (wt.dtype == StDtype::U8) {
        const ShardTensor* ws = dir.find_raw(base + ".weight_scale"); float ws2 = 0.0f; const int ng = (int) (cols / 16);
        if (cols % 16 != 0 || wt.nbytes != (uint64_t) tr * (uint64_t) (cols / 2) || !ws || ws->dtype != StDtype::F8_E4M3 ||
            ws->shape.size() != 2 || (int64_t) ws->shape[0] != tr || (int64_t) ws->shape[1] != ng || ws->nbytes != (uint64_t) tr * (uint64_t) ng ||
            !dir.read_raw_scalar_f32(base + ".weight_scale_2", ws2, err) || !std::isfinite(ws2) || ws2 <= 0.0f) {
            err = "qwen4exp: invalid NVFP4 matrix/scales on " + hf_name; return false;
        }
        std::vector<uint8_t> codes((size_t) rn * (size_t) (cols / 2)), scales((size_t) rn * (size_t) ng);
        if (!cache.pread(wt.shard_idx, codes.data(), codes.size(), wt.data_offset + (uint64_t) r0 * (uint64_t) (cols / 2), err) ||
            !cache.pread(ws->shard_idx, scales.data(), scales.size(), ws->data_offset + (uint64_t) r0 * (uint64_t) ng, err) ||
            !validate_ue4m3_scales(scales.data(), scales.size(), err)) return false;
        for (int64_t r = 0; r < rn; ++r) {
            const uint8_t *cr = codes.data() + (size_t) r * (size_t) (cols / 2), *sr = scales.data() + (size_t) r * (size_t) ng;
            float* dr = out + (size_t) r * (size_t) cols;
            for (int g = 0; g < ng; ++g) {
                const float sc = f8_e4m3_to_f32(sr[g]) * ws2;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = cr[(size_t) g * 8u + (size_t) j];
                    dr[(size_t) g * 16u + (size_t) (2 * j)] = kE2M1[b & 15u] * sc;
                    dr[(size_t) g * 16u + (size_t) (2 * j + 1)] = kE2M1[b >> 4] * sc;
                }
            }
        }
    } else { err = "qwen4exp: unsupported dtype on " + hf_name; return false; }
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(out[i])) { err = "qwen4exp: non-finite weight in " + hf_name; return false; }
    return true;
}
}  // namespace

StShardCache::StShardCache(const SafetensorsDir& dir) : dir_(dir), fds_(dir.shard_paths().size(), -1) {}
StShardCache::~StShardCache() { for (int fd : fds_) if (fd >= 0) platform::close_fd(fd); }
bool StShardCache::pread(int shard_idx, void* dst, uint64_t bytes, uint64_t offset, std::string& err) {
    if (shard_idx < 0 || (size_t) shard_idx >= fds_.size()) { err = "qwen4exp: shard index out of range"; return false; }
    if (bytes == 0) return true;
    int& fd = fds_[(size_t) shard_idx];
    if (fd < 0 && (fd = platform::open_fd_utf8(dir_.shard_paths()[(size_t) shard_idx])) < 0) { err = "qwen4exp: cannot open shard"; return false; }
    if (!platform::pread_all(fd, dst, bytes, offset)) { err = "qwen4exp: short read on shard"; return false; }
    return true;
}

bool read_st_matrix_rows_f32(const SafetensorsDir& dir, StShardCache& cache, const std::string& hf_name,
                             int64_t cols, int64_t row_begin, int64_t row_count, float* out, std::string& err,
                             GdnOrder gdn, int gdn_k_heads, int gdn_v_heads, int gdn_head_dim) {
    const ShardTensor* wt = dir.find_raw(hf_name);
    if (!wt || wt->shape.size() != 2) { err = "qwen4exp: missing 2D tensor " + hf_name; return false; }
    const int64_t tr = (int64_t) wt->shape[0], ac = (wt->dtype == StDtype::U8) ? (int64_t) wt->shape[1] * 2 : (int64_t) wt->shape[1];
    if (ac != cols || row_begin < 0 || row_count < 0 || row_begin > tr || row_count > tr - row_begin) { err = "qwen4exp: slice OOB on " + hf_name; return false; }
    if (row_count == 0) return true;
    if (gdn == GdnOrder::None) return read_contiguous_rows(dir, cache, hf_name, *wt, tr, cols, row_begin, row_count, out, err);
    if (gdn_k_heads <= 0 || gdn_v_heads <= 0 || gdn_v_heads % gdn_k_heads != 0 || gdn_head_dim <= 0) { err = "qwen4exp: invalid GDN params"; return false; }
    if (gdn == GdnOrder::VCols) {
        if (cols != (int64_t) gdn_v_heads * gdn_head_dim) { err = "qwen4exp: GDN vcols mismatch"; return false; }
        std::vector<float> tmp((size_t) row_count * (size_t) cols);
        if (!read_contiguous_rows(dir, cache, hf_name, *wt, tr, cols, row_begin, row_count, tmp.data(), err)) return false;
        permute_gdn_cols(reinterpret_cast<const uint8_t*>(tmp.data()), reinterpret_cast<uint8_t*>(out),
                         row_count, (size_t) cols * 4u, (size_t) gdn_head_dim * 4u, gdn_v_heads, gdn_k_heads);
        return true;
    }
    const int64_t first = (gdn == GdnOrder::VRows) ? (2ll * gdn_k_heads * gdn_head_dim) : 0ll;
    if (tr != first + (int64_t) gdn_v_heads * gdn_head_dim) { err = "qwen4exp: GDN row height mismatch"; return false; }
    if (row_begin == 0 && row_count == tr) {
        std::vector<float> tmp((size_t) tr * (size_t) cols);
        if (!read_contiguous_rows(dir, cache, hf_name, *wt, tr, cols, 0, tr, tmp.data(), err)) return false;
        permute_gdn_rows(reinterpret_cast<const uint8_t*>(tmp.data()), reinterpret_cast<uint8_t*>(out),
                         tr, (size_t) cols * 4u, first, gdn_v_heads, gdn_k_heads, gdn_head_dim);
        return true;
    }
    const auto smap = gdn_vhead_source_map(gdn_v_heads, gdn_k_heads);
    for (int64_t r = row_begin, end = row_begin + row_count; r < end;) {
        const bool in_v = r >= first;
        const int64_t blk = in_v ? (r - first) / gdn_head_dim : 0, off = in_v ? (r - first) % gdn_head_dim : 0;
        const int64_t src_r = in_v ? (first + (int64_t) smap[(size_t) blk] * gdn_head_dim + off) : r;
        const int64_t span = in_v ? std::min(end - r, (int64_t) gdn_head_dim - off) : (std::min(end, first) - r);
        if (!read_contiguous_rows(dir, cache, hf_name, *wt, tr, cols, src_r, span, out + (size_t) (r - row_begin) * (size_t) cols, err)) return false;
        r += span;
    }
    return true;
}

void quantize_i8_rows(const float* x, int rows, int cols, int8_t* codes, float* scales) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * (size_t) cols; int8_t* qr = codes + (size_t) r * (size_t) cols; float amax = 0.0f;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(xr[c]));
        const float s = amax / 127.0f; scales[r] = s;
        if (s > 0.0f) for (int c = 0; c < cols; ++c) qr[c] = (int8_t) rne_i32_clamp127(xr[c] / s); else std::memset(qr, 0, (size_t) cols);
    }
}
void quantize_q8_0_rows(const float* x, int rows, int cols, uint8_t* out) {
    for (int r = 0, nb = cols / 32; r < rows; ++r) for (int b = 0; b < nb; ++b) {
        const float* xb = x + (size_t) r * (size_t) cols + (size_t) b * 32u; float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t* dst = out + ((size_t) r * (size_t) nb + (size_t) b) * 34u;
        const uint16_t d16 = kernels::f16_from_f32(d); std::memcpy(dst, &d16, 2);
        auto* q = reinterpret_cast<int8_t*>(dst + 2u);
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j] * inv;
            q[j] = (int8_t) (std::isfinite(v) ? std::clamp((int) std::trunc(v + std::copysign(0.5f, v)), -127, 127) : (v > 0.0f ? 127 : (v < 0.0f ? -127 : 0)));
        }
    }
}
void quantize_hc_fp8_rows(const float* x, int rows, int cols, uint8_t* codes, uint16_t* scales_bf16) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * (size_t) cols; uint8_t* cr = codes + (size_t) r * (size_t) cols; float amax = 0.0f;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(xr[c]));
        if (amax == 0.0f) { std::memset(cr, 0, (size_t) cols); scales_bf16[r] = 0; continue; }
        uint16_t w = f32_to_bf16_rn((float) ((double) amax / 448.0)); if (w == 0) w = 1;
        scales_bf16[r] = w; const float recip = (float) (1.0 / (double) bf16_bits_to_f32(w));
        for (int c = 0; c < cols; ++c) cr[c] = f32_to_e4m3_keep_neg0(xr[c] * recip);
    }
}
void quantize_hc8_matrix(const uint16_t* bf16, int rows, int cols, int8_t* codes, uint16_t* scales_f16, uint32_t srow) {
    std::memset(scales_f16, 0, (size_t) rows * (size_t) srow * 2u);
    for (int r = 0, ng = cols / 32; r < rows; ++r) for (int g = 0; g < ng; ++g) {
        float vals[32], amax = 0.0f;
        for (int j = 0; j < 32; ++j) { vals[j] = bf16_bits_to_f32(bf16[(size_t) r * (size_t) cols + (size_t) g * 32u + (size_t) j]); amax = std::max(amax, std::fabs(vals[j])); }
        const uint16_t h = kernels::f16_from_f32(amax / 127.0f); scales_f16[(size_t) r * (size_t) srow + (size_t) g] = h;
        const float s = kernels::f32_from_f16(h); int8_t* qr = codes + (size_t) r * (size_t) cols + (size_t) g * 32u;
        if (s > 0.0f) for (int j = 0; j < 32; ++j) qr[j] = (int8_t) rne_i32_clamp127(vals[j] / s); else std::memset(qr, 0, 32);
    }
}
bool validate_ue4m3_scales(const uint8_t* s, size_t n, std::string& err) {
    for (size_t i = 0; i < n; ++i) if ((s[i] & 0x80u) != 0 || s[i] == 0x7Fu) { err = "qwen4exp: invalid UE4M3 scale byte"; return false; }
    return true;
}
void decode_st_ple_nvfp4(const uint8_t* c, const uint8_t* s, int hd, float ws2, float* out) {
    for (int g = 0; g < hd / 16; ++g) {
        const float bs = f8_e4m3_to_f32(s[g]);
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = c[(size_t) g * 8u + (size_t) j];
            out[(size_t) g * 16u + (size_t) (2 * j)] = (kE2M1[b & 15u] * bs) * ws2;
            out[(size_t) g * 16u + (size_t) (2 * j + 1)] = (kE2M1[b >> 4] * bs) * ws2;
        }
    }
}
void decode_st_ple_fp8(const uint8_t* c, int hd, float sc, float* out) { for (int j = 0; j < hd; ++j) out[j] = f8_e4m3_to_f32(c[j]) * sc; }
void narrow_f32_to_bf16(const uint8_t* src, int n, uint8_t* dst) {
    for (int j = 0; j < n; ++j) { float v = 0.0f; std::memcpy(&v, src + (size_t) j * 4u, 4); const uint16_t b = f32_to_bf16_rn(v); std::memcpy(dst + (size_t) j * 2u, &b, 2); }
}
bool ple_assemble_nvfp4_cb(const void* ctx, const uint8_t* c, const uint8_t* s, uint8_t* out, std::string& err) {
    const int hd = *static_cast<const int*>(ctx); const size_t sb = (size_t) hd / 16u;
    if (!validate_ue4m3_scales(s, sb, err)) return false;
    std::memcpy(out, c, (size_t) hd / 2u); std::memcpy(out + (size_t) hd / 2u, s, sb); return true;
}
bool ple_assemble_fp8_cb(const void* ctx, const uint8_t* c, const uint8_t*, uint8_t* out, std::string& err) {
    const uint32_t nb = *static_cast<const uint32_t*>(ctx);
    for (uint32_t i = 0; i < nb; ++i) if ((c[i] & 0x7Fu) == 0x7Fu) { err = "qwen4exp: FP8 PLE row NaN"; return false; }
    std::memcpy(out, c, (size_t) nb); return true;
}
bool ple_assemble_copy_cb(const void* ctx, const uint8_t* c, const uint8_t*, uint8_t* out, std::string&) { std::memcpy(out, c, (size_t) *static_cast<const uint32_t*>(ctx)); return true; }
bool ple_assemble_f32_to_bf16_cb(const void* ctx, const uint8_t* c, const uint8_t*, uint8_t* out, std::string& err) {
    const int n = *static_cast<const int*>(ctx);
    for (int j = 0; j < n; ++j) { float v = 0.0f; std::memcpy(&v, c + (size_t) j * 4u, 4); if (!std::isfinite(v)) { err = "qwen4exp: F32 PLE non-finite"; return false; } }
    narrow_f32_to_bf16(c, n, out); return true;
}
}  // namespace basalt::models::qwen4exp
