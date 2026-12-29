// src/core/safetensors_repack.cpp - pure-host portable C++20 expert blob repack engine (Type-39/40/46).
#include "basalt/core/safetensors_repack.hpp"

#include "basalt/core/safetensors_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::core {
namespace {

constexpr uint64_t kF64AbsMask = 0x7FFFFFFFFFFFFFFFull;
constexpr uint64_t kF64MaxE4M3 = 0x407C000000000000ull;  // 448.0
constexpr uint64_t kF64MinNorm = 0x3F90000000000000ull;  // 2^-6
constexpr uint64_t kF64HalfSub = 0x3F50000000000000ull;  // 2^-10
constexpr uint64_t kF64MantMask = 0x000FFFFFFFFFFFFFull;

inline uint64_t pad128_u64(uint64_t n) { return (n + 127ull) / 128ull * 128ull; }

struct RawSplit {
    const uint8_t *gc = nullptr, *gs = nullptr, *uc = nullptr, *us = nullptr, *dc = nullptr, *ds = nullptr;
    int step = 1;
};

RawSplit split_raw(const uint8_t* raw, size_t c_row, size_t s_row, size_t c_gu, size_t s_gu, size_t c_dn,
                   bool even_odd, bool fused_gu) {
    RawSplit r;
    if (even_odd) {
        r = {raw, raw + 2 * c_gu, raw + c_row, raw + 2 * c_gu + s_row,
             raw + 2 * c_gu + 2 * s_gu, raw + 2 * c_gu + 2 * s_gu + c_dn, 2};
    } else if (fused_gu) {
        r = {raw, raw + 2 * c_gu, raw + c_gu, raw + 2 * c_gu + s_gu,
             raw + 2 * c_gu + 2 * s_gu, raw + 2 * c_gu + 2 * s_gu + c_dn, 1};
    } else {
        r = {raw, raw + c_gu, raw + c_gu + s_gu, raw + 2 * c_gu + s_gu,
             raw + 2 * (c_gu + s_gu), raw + 2 * (c_gu + s_gu) + c_dn, 1};
    }
    return r;
}

bool pack_mxfp4_matrix(const uint8_t* codes, const uint8_t* scales, int rows, int cols,
                       uint8_t* out, std::string& err) {
    if (rows <= 0 || cols <= 0 || cols % 32 != 0) { err = "repack: invalid MXFP4 matrix shape"; return false; }
    const int nb = cols / 32;
    const size_t c_stride = (size_t) cols / 2, s_stride = (size_t) nb;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* cr = codes + (size_t) r * c_stride;
        const uint8_t* sr = scales + (size_t) r * s_stride;
        for (int b = 0; b < nb; ++b) {
            const uint8_t sc = sr[(size_t) b];
            if (sc == 0xFFu) { err = "repack: MXFP4 E8M0 scale is NaN (0xFF)"; return false; }
            out[0] = sc;
            const uint8_t* in = cr + (size_t) b * 16;
            uint8_t* qs = out + 1;
            for (int k = 0; k < 8; ++k) {
                const uint8_t a = in[k], c = in[8 + k];
                qs[2 * k] = (uint8_t) ((a & 0x0Fu) | ((c & 0x0Fu) << 4));
                qs[2 * k + 1] = (uint8_t) ((a >> 4) | (c & 0xF0u));
            }
            out += 17;
        }
    }
    return true;
}

bool pack_nvfp4_rows(const uint8_t* codes, size_t c_row_stride, const uint8_t* scales, size_t s_row_stride,
                     int rows, int cols, int row_step, uint8_t* out, std::string& err) {
    if (rows <= 0 || cols <= 0 || cols % 64 != 0) { err = "repack: invalid NVFP4 matrix shape"; return false; }
    const int nb = cols / 64;
    for (int r = 0; r < rows; ++r) {
        const size_t src_r = (size_t) r * (size_t) row_step;
        const uint8_t* cr = codes + src_r * c_row_stride;
        const uint8_t* sr = scales + src_r * s_row_stride;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* sb = sr + (size_t) b * 4;
            for (int s = 0; s < 4; ++s) {
                if ((sb[s] & 0x80u) != 0 || sb[s] == 0x7Fu) {
                    err = "repack: NVFP4 UE4M3 scale has sign bit set or NaN";
                    return false;
                }
                out[s] = sb[s];
            }
            const uint8_t* in = cr + (size_t) b * 32;
            uint8_t* qs = out + 4;
            for (int s = 0; s < 4; ++s) {
                const uint8_t* ins = in + (size_t) s * 8;
                uint8_t* qss = qs + (size_t) s * 8;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t a = ins[k], c = ins[4 + k];
                    qss[2 * k] = (uint8_t) ((a & 0x0Fu) | ((c & 0x0Fu) << 4));
                    qss[2 * k + 1] = (uint8_t) ((a >> 4) | (c & 0xF0u));
                }
            }
            out += 36;
        }
    }
    return true;
}

bool pack_mxfp8_rows_exact(const uint8_t* codes, size_t c_row_stride, const uint8_t* scales, size_t s_row_stride,
                           int rows, int cols, int cols_pad, int row_step, int exp_shift,
                           uint8_t* out, bool& overflow_fallback, std::string& err) {
    overflow_fallback = false;
    if (rows <= 0 || cols <= 0 || cols % 32 != 0 || cols_pad < cols || cols_pad % 128 != 0) {
        err = "repack: invalid MXFP8 matrix shape";
        return false;
    }
    const int nb_pad = cols_pad / 128, groups = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const size_t src_r = (size_t) r * (size_t) row_step;
        const uint8_t* cr = codes + src_r * c_row_stride;
        const uint8_t* sr = scales + src_r * s_row_stride;
        for (int b = 0; b < nb_pad; ++b) {
            uint8_t *dst_s = out, *dst_c = out + 4;
            for (int g = 0; g < 4; ++g) {
                const int gi = b * 4 + g;
                if (gi >= groups) { dst_s[g] = 0u; std::memset(dst_c + (size_t) g * 32, 0, 32); continue; }
                const uint8_t sc = sr[(size_t) gi];
                if (sc == 0xFFu) { err = "repack: MXFP8 UE8M0 scale is NaN (0xFF)"; return false; }
                const uint8_t* src_g = cr + (size_t) gi * 32;
                bool any_nz = false;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t m = src_g[j] & 0x7Fu;
                    if (m == 0x7Fu) { err = "repack: MXFP8 E4M3 code is NaN"; return false; }
                    if (m != 0) any_nz = true;
                }
                if (exp_shift == 0) {
                    dst_s[g] = sc;
                } else if (!any_nz) {
                    dst_s[g] = 0u;
                } else {
                    const int shifted = (int) sc + exp_shift;
                    if (shifted < 0 || shifted > 254) { overflow_fallback = true; return true; }
                    dst_s[g] = (uint8_t) shifted;
                }
                std::memcpy(dst_c + (size_t) g * 32, src_g, 32);
            }
            out += 132;
        }
    }
    return true;
}

bool pack_mxfp8_down_rescaled(const uint8_t* codes, const uint8_t* scales, int rows, int cols, int cols_pad,
                              double mul, uint8_t* out, std::string& err) {
    if (rows <= 0 || cols <= 0 || cols % 32 != 0 || cols_pad < cols || cols_pad % 128 != 0) {
        err = "repack: invalid MXFP8 down shape";
        return false;
    }
    const int nb_pad = cols_pad / 128, groups = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* cr = codes + (size_t) r * (size_t) cols;
        const uint8_t* sr = scales + (size_t) r * (size_t) groups;
        for (int b = 0; b < nb_pad; ++b) {
            uint8_t *dst_s = out, *dst_c = out + 4;
            for (int g = 0; g < 4; ++g) {
                const int gi = b * 4 + g;
                if (gi >= groups) { dst_s[g] = 0u; std::memset(dst_c + (size_t) g * 32, 0, 32); continue; }
                const uint8_t sc = sr[(size_t) gi];
                if (sc == 0xFFu) { err = "repack: MXFP8 UE8M0 scale is NaN (0xFF)"; return false; }
                const double gscale = std::ldexp(1.0, (int) sc - 127) * mul;
                const uint8_t* src_g = cr + (size_t) gi * 32;
                double vals[32], amax = 0.0;
                for (int j = 0; j < 32; ++j) {
                    if ((src_g[j] & 0x7Fu) == 0x7Fu) { err = "repack: MXFP8 E4M3 code is NaN"; return false; }
                    const double v = (double) f8_e4m3_to_f32(src_g[j]) * gscale;
                    if (!std::isfinite(v)) { err = "repack: non-finite scaled MXFP8 value"; return false; }
                    vals[j] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                uint64_t au = 0;
                std::memcpy(&au, &amax, 8);
                const int64_t exp = (int64_t) (au >> 52);
                const uint64_t mant = au & kF64MantMask;
                int e = (exp > 0) ? (int) (exp - 1031 + (mant > 0xC000000000000ull ? 1 : 0)) : -127;
                e = std::clamp(e, -127, 127);
                dst_s[g] = (uint8_t) (e + 127);
                const double inv = std::ldexp(1.0, -e);
                uint8_t* out_g = dst_c + (size_t) g * 32;
                for (int j = 0; j < 32; ++j) out_g[j] = f64_to_f8_e4m3_rn(vals[j] * inv);
            }
            out += 132;
        }
    }
    return true;
}

bool is_exact_pow2_f32(float v, int& exp_out) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t e = (u >> 23) & 0xFFu;
    if ((u & 0x807FFFFFu) != 0 || e == 0 || e == 255) return false;
    exp_out = (int) e - 127;
    return true;
}

uint64_t csf_fixed_bytes(uint64_t rows, uint64_t cols) {
    return (rows / 16ull) * (16ull + cols / 2ull);
}

uint8_t effective_csf_mask(const RepackSpec& spec) {
    return spec.csf_mask != 0 ? (uint8_t) (spec.csf_mask & 0x07u) : 0x07u;
}

}  // namespace

bool csf_decode_scales(const uint8_t* fixed, size_t fixed_bytes, const uint8_t* exc, size_t exc_bytes,
                       int rows, int cols, uint8_t* out, std::string& err) {
    if (!fixed || !out || rows <= 0 || cols <= 0 || rows % 16 != 0 || cols % 32 != 0) {
        err = "repack: invalid CSF dimensions";
        return false;
    }
    const size_t s_cols = (size_t) cols / 16u;
    const size_t slabs = (size_t) rows / 16u;
    const size_t half_sc = s_cols / 2u;
    const size_t slab_stride = 16u + 16u * half_sc;
    if (fixed_bytes != slabs * slab_stride || (exc_bytes & 3u) != 0) {
        err = "repack: truncated or misaligned CSF stream";
        return false;
    }
    for (size_t s = 0; s < slabs; ++s) {
        const uint8_t* slab = fixed + s * slab_stride;
        const uint8_t* packed = slab + 16u;
        for (size_t r = 0; r < 16u; ++r) {
            const uint8_t base = slab[r];
            if (base > 240u) { err = "repack: CSF base byte exceeds 240"; return false; }
            const uint8_t* pr = packed + r * half_sc;
            uint8_t* dst = out + (s * 16u + r) * s_cols;
            for (size_t j = 0; j < half_sc; ++j) {
                const uint8_t b = pr[j];
                dst[2u * j] = (uint8_t) (base + (b & 0x0Fu));
                dst[2u * j + 1u] = (uint8_t) (base + (b >> 4));
            }
        }
    }
    const size_t total = (size_t) rows * s_cols;
    const size_t n_exc = exc_bytes / 4u;
    if (n_exc > 0 && !exc) { err = "repack: missing CSF exception buffer"; return false; }
    for (size_t i = 0; i < n_exc; ++i) {
        uint32_t ex = 0;
        std::memcpy(&ex, exc + i * 4u, 4);
        const uint32_t pos = ex & 0xFFFFFFu;
        if ((size_t) pos >= total) { err = "repack: CSF exception position out of bounds"; return false; }
        out[pos] = (uint8_t) (ex >> 24);
    }
    return true;
}

uint8_t f64_to_f8_e4m3_rn(double x) {
    uint64_t u = 0;
    std::memcpy(&u, &x, 8);
    const uint8_t sign = (uint8_t) ((u >> 56) & 0x80u);
    const uint64_t mag = u & kF64AbsMask;
    if (mag > 0x7FF0000000000000ull) return 0x7Du;
    uint8_t code = 0;
    if (mag < kF64MinNorm) {
        if (mag <= kF64HalfSub) return 0u;
        const int sh = 1066 - (int) (mag >> 52);
        const uint64_t sig = (1ull << 52) | (mag & kF64MantMask);
        uint64_t q = sig >> sh;
        const uint64_t rem = sig & ((1ull << sh) - 1ull), half = 1ull << (sh - 1);
        if (rem > half || (rem == half && (q & 1ull) != 0)) ++q;
        code = (uint8_t) q;
    } else {
        uint64_t t = std::min(mag, kF64MaxE4M3);
        t += 0x0000FFFFFFFFFFFFull + ((t >> 49) & 1ull);
        code = (uint8_t) ((t >> 49) - 8128ull);
    }
    return code == 0 ? 0u : (uint8_t) (code | sign);
}

uint64_t repack_raw_bytes(const RepackSpec& spec) {
    if (spec.hidden <= 0 || spec.ff <= 0) return 0;
    const uint64_t h = (uint64_t) spec.hidden, ff = (uint64_t) spec.ff;
    switch (spec.mode) {
        case RepackMode::RawType47:
        case RepackMode::Nvfp4Type40:
        case RepackMode::Nvfp4Type40FusedEvenOdd:
            return (h % 64 == 0 && ff % 64 == 0) ? (3ull * (h * ff / 2ull) + 3ull * (h * ff / 16ull)) : 0;
        case RepackMode::Nvfp4Type40Csf: {
            if (h % 64 != 0 || ff % 64 != 0 || spec.fused_gu || (spec.csf_mask & ~0x07u) != 0) return 0;
            const uint8_t mask = effective_csf_mask(spec);
            const uint64_t dims[3][2] = {{ff, h}, {ff, h}, {h, ff}};
            uint64_t total = 0;
            for (int r = 0; r < 3; ++r) {
                const uint64_t rows = dims[r][0], cols = dims[r][1];
                const uint64_t c_sz = rows * (cols / 2ull);
                if (!(mask & (1u << r)) && spec.csf_exc_counts[r] != 0) return 0;
                const uint64_t s_sz = (mask & (1u << r))
                                          ? (csf_fixed_bytes(rows, cols) + (uint64_t) spec.csf_exc_counts[r] * 4ull)
                                          : (rows * (cols / 16ull));
                total += c_sz + s_sz;
            }
            return total;
        }
        case RepackMode::Mxfp4Type39:
            return (h % 32 == 0 && ff % 32 == 0) ? (3ull * (h * ff / 2ull) + 3ull * (h * ff / 32ull)) : 0;
        case RepackMode::Mxfp8Type46:
            return (h % 128 == 0 && ff % 32 == 0) ? (3ull * (h * ff) + 3ull * (h * ff / 32ull)) : 0;
        case RepackMode::Mxfp8Type46FusedEvenOdd:
            return (h % 128 == 0 && ff % 128 == 0) ? (3ull * (h * ff) + 3ull * (h * ff / 32ull)) : 0;
    }
    return 0;
}

uint64_t repack_blob_bytes(const RepackSpec& spec) {
    if (spec.hidden <= 0 || spec.ff <= 0) return 0;
    const uint64_t h = (uint64_t) spec.hidden, ff = (uint64_t) spec.ff;
    switch (spec.mode) {
        case RepackMode::RawType47: {
            if (h % 64 != 0 || ff % 64 != 0) return 0;
            const uint64_t body = 3ull * (h * ff / 2ull) + 3ull * (h * ff / 16ull);
            return ((body + 15ull) & ~15ull) + 16ull;
        }
        case RepackMode::Mxfp4Type39:
            return (h % 32 == 0 && ff % 32 == 0) ? (2ull * ff * (h / 32ull) + h * (ff / 32ull)) * 17ull : 0;
        case RepackMode::Nvfp4Type40:
        case RepackMode::Nvfp4Type40FusedEvenOdd:
        case RepackMode::Nvfp4Type40Csf:
            if (spec.mode == RepackMode::Nvfp4Type40Csf && (spec.fused_gu || (spec.csf_mask & ~0x07u) != 0)) return 0;
            return (h % 64 == 0 && ff % 64 == 0) ? (2ull * ff * (h / 64ull) + h * (ff / 64ull)) * 36ull + 16ull : 0;
        case RepackMode::Mxfp8Type46:
            return (h % 128 == 0 && ff % 32 == 0)
                       ? (2ull * ff * (h / 128ull) + h * (pad128_u64(ff) / 128ull)) * 132ull
                       : 0;
        case RepackMode::Mxfp8Type46FusedEvenOdd:
            return (h % 128 == 0 && ff % 128 == 0) ? (2ull * ff * (h / 128ull) + h * (ff / 128ull)) * 132ull : 0;
    }
    return 0;
}

bool repack_expert_blob(const RepackSpec& spec, const uint8_t* raw, size_t raw_bytes,
                        uint8_t* dst, std::string& err) {
    const uint64_t want_raw = repack_raw_bytes(spec), want_out = repack_blob_bytes(spec);
    if (want_raw == 0 || want_out == 0 || !raw || !dst || raw_bytes != (size_t) want_raw) {
        err = "repack: invalid buffer or byte count";
        return false;
    }
    const int h = spec.hidden, ff = spec.ff;
    const size_t h_u = (size_t) h, ff_u = (size_t) ff;
    if (spec.mode == RepackMode::Mxfp4Type39) {
        const size_t c_sz = ff_u * (h_u / 2), s_sz = ff_u * (h_u / 32), dc_sz = h_u * (ff_u / 2);
        const size_t gu_out = ff_u * (h_u / 32) * 17;
        return pack_mxfp4_matrix(raw, raw + c_sz, ff, h, dst, err) &&
               pack_mxfp4_matrix(raw + c_sz + s_sz, raw + 2 * c_sz + s_sz, ff, h, dst + gu_out, err) &&
               pack_mxfp4_matrix(raw + 2 * (c_sz + s_sz), raw + 2 * (c_sz + s_sz) + dc_sz, h, ff, dst + 2 * gu_out, err);
    }
    if (spec.mode == RepackMode::Nvfp4Type40 || spec.mode == RepackMode::Nvfp4Type40FusedEvenOdd) {
        for (int i = 0; i < 3; ++i)
            if (!std::isfinite(spec.ws2[i]) || spec.ws2[i] <= 0.0f) {
                err = "repack: NVFP4 tail scale must be finite and positive";
                return false;
            }
        const size_t gu_out = ff_u * (h_u / 64) * 36, dn_out = h_u * (ff_u / 64) * 36;
        const RawSplit sp = split_raw(raw, h_u / 2, h_u / 16, ff_u * (h_u / 2), ff_u * (h_u / 16), h_u * (ff_u / 2),
                                      spec.mode == RepackMode::Nvfp4Type40FusedEvenOdd, spec.fused_gu);
        if (!pack_nvfp4_rows(sp.gc, h_u / 2, sp.gs, h_u / 16, ff, h, sp.step, dst, err) ||
            !pack_nvfp4_rows(sp.uc, h_u / 2, sp.us, h_u / 16, ff, h, sp.step, dst + gu_out, err) ||
            !pack_nvfp4_rows(sp.dc, ff_u / 2, sp.ds, ff_u / 16, h, ff, 1, dst + 2 * gu_out, err))
            return false;
        const float tail[4] = {spec.ws2[0], spec.ws2[1], spec.ws2[2], 0.0f};
        std::memcpy(dst + 2 * gu_out + dn_out, tail, 16);
        return true;
    }
    if (spec.mode == RepackMode::Nvfp4Type40Csf) {
        for (int i = 0; i < 3; ++i)
            if (!std::isfinite(spec.ws2[i]) || spec.ws2[i] <= 0.0f) {
                err = "repack: NVFP4 tail scale must be finite and positive";
                return false;
            }
        const uint8_t mask = effective_csf_mask(spec);
        const int dims[3][2] = {{ff, h}, {ff, h}, {h, ff}};
        const size_t gu_out = ff_u * (h_u / 64) * 36, dn_out = h_u * (ff_u / 64) * 36;
        uint8_t* outs[3] = {dst, dst + gu_out, dst + 2 * gu_out};
        std::vector<uint8_t> sc_buf;
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            const int rows = dims[r][0], cols = dims[r][1];
            const size_t c_sz = (size_t) rows * ((size_t) cols / 2u);
            const uint8_t* codes = raw + off;
            off += c_sz;
            const uint8_t* scales = nullptr;
            if (mask & (1u << r)) {
                const size_t f_sz = (size_t) csf_fixed_bytes((uint64_t) rows, (uint64_t) cols);
                const size_t e_sz = (size_t) spec.csf_exc_counts[r] * 4u;
                sc_buf.resize((size_t) rows * ((size_t) cols / 16u));
                if (!csf_decode_scales(raw + off, f_sz, e_sz ? (raw + off + f_sz) : nullptr, e_sz,
                                       rows, cols, sc_buf.data(), err))
                    return false;
                off += f_sz + e_sz;
                scales = sc_buf.data();
            } else {
                const size_t s_sz = (size_t) rows * ((size_t) cols / 16u);
                scales = raw + off;
                off += s_sz;
            }
            if (!pack_nvfp4_rows(codes, (size_t) cols / 2u, scales, (size_t) cols / 16u, rows, cols, 1, outs[r], err))
                return false;
        }
        const float tail[4] = {spec.ws2[0], spec.ws2[1], spec.ws2[2], 0.0f};
        std::memcpy(dst + 2 * gu_out + dn_out, tail, 16);
        return true;
    }
    if (spec.mode == RepackMode::Mxfp8Type46 || spec.mode == RepackMode::Mxfp8Type46FusedEvenOdd) {
        if (!std::isfinite(spec.per_expert_scale) || spec.per_expert_scale <= 0.0f) {
            err = "repack: MXFP8 per_expert_scale must be finite and positive";
            return false;
        }
        const int ff_pad = (int) pad128_u64((uint64_t) ff);
        const size_t gu_out = ff_u * (h_u / 128) * 132;
        const RawSplit sp = split_raw(raw, h_u, h_u / 32, ff_u * h_u, ff_u * (h_u / 32), h_u * ff_u,
                                      spec.mode == RepackMode::Mxfp8Type46FusedEvenOdd, spec.fused_gu);
        bool ovf = false;
        if (!pack_mxfp8_rows_exact(sp.gc, h_u, sp.gs, h_u / 32, ff, h, h, sp.step, 0, dst, ovf, err) ||
            !pack_mxfp8_rows_exact(sp.uc, h_u, sp.us, h_u / 32, ff, h, h, sp.step, 0, dst + gu_out, ovf, err))
            return false;
        int exp_shift = 0;
        if (is_exact_pow2_f32(spec.per_expert_scale, exp_shift)) {
            if (!pack_mxfp8_rows_exact(sp.dc, ff_u, sp.ds, ff_u / 32, h, ff, ff_pad, 1, exp_shift,
                                       dst + 2 * gu_out, ovf, err))
                return false;
            if (!ovf) return true;
        }
        return pack_mxfp8_down_rescaled(sp.dc, sp.ds, h, ff, ff_pad, (double) spec.per_expert_scale,
                                        dst + 2 * gu_out, err);
    }
    err = "repack: unsupported RepackMode";
    return false;
}

bool repack_expert_blob_cb(const void* ctx, const uint8_t* raw, size_t raw_bytes,
                           uint8_t* dst, std::string& err) {
    if (!ctx) { err = "repack: null repack context"; return false; }
    return repack_expert_blob(*static_cast<const RepackSpec*>(ctx), raw, raw_bytes, dst, err);
}

}  // namespace basalt::core
