// src/core/safetensors_reader.cpp - multi-shard HF .safetensors reader, layout provider registry, and host transforms.
#include "basalt/core/safetensors_reader.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <string_view>

namespace basalt::core {
namespace fs = std::filesystem;

namespace {
constexpr uint32_t kGgmlF32 = 0, kGgmlBf16 = 30, kGgmlF8 = 44, kGgmlNvfp4Planes = 45, kGgmlNvfp4Split = 47;
fs::path utf8_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string path_utf8(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }
std::string to_upper(std::string s) { for (char& c : s) c = (char) std::toupper((unsigned char) c); return s; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }

StDtype parse_dtype(std::string_view s) {
    if (s == "F32") return StDtype::F32;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "F8_E4M3") return StDtype::F8_E4M3;
    if (s == "F8_E8M0") return StDtype::F8_E8M0;
    if (s == "U8") return StDtype::U8;
    if (s == "I8") return StDtype::I8;
    if (s == "I32") return StDtype::I32;
    if (s == "U32") return StDtype::U32;
    return s == "I64" ? StDtype::I64 : StDtype::Unknown;
}
template <class Seq>
uint64_t shape_numel(const Seq& s) {
    uint64_t n = 1;
    for (uint64_t d : s) { if (d == 0 || d > std::numeric_limits<uint64_t>::max() / n) return 0; n *= d; }
    return n;
}
size_t float_dtype_bytes(StDtype dt) { return dt == StDtype::F32 ? 4u : (dt == StDtype::BF16 || dt == StDtype::F16 ? 2u : 0u); }
uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return (a == 0 || b == 0) ? 0 : (a - 1) / b + 1; }

bool read_json_file(const fs::path& p, Json& out, std::string& err) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "cannot open " + path_utf8(p); return false; }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse_json(text.data(), text.size(), out, err, /*keep_all_arrays=*/true);
}
void convert_raw_to_f32(const uint8_t* raw, StDtype dt, uint64_t n, float* out) {
    if (dt == StDtype::F32) { std::memcpy(out, raw, (size_t) n * 4); return; }
    for (uint64_t i = 0; i < n; ++i) {
        uint16_t b = 0; std::memcpy(&b, raw + i * 2, 2);
        if (dt == StDtype::BF16) { out[i] = bf16_bits_to_f32(b); continue; }
        const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
        if (e == 0 && m != 0) { const float v = std::ldexp((float) m, -24); out[i] = s ? -v : v; continue; }
        const uint32_t u = s | (e == 0 ? 0u : e == 31 ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
        std::memcpy(&out[i], &u, 4);
    }
}
bool checked_convert_raw_to_f32(const std::vector<uint8_t>& raw, StDtype dt, uint64_t n, float* out,
                                const std::string& name, std::string& err) {
    const size_t db = float_dtype_bytes(dt);
    if (db == 0) { err = "safetensors: unsupported float dtype for '" + name + "'"; return false; }
    if (n > std::numeric_limits<uint64_t>::max() / (uint64_t) db ||
        n * (uint64_t) db > (uint64_t) std::numeric_limits<size_t>::max() || raw.size() != (size_t) (n * (uint64_t) db)) {
        err = "safetensors: byte size mismatch for '" + name + "'"; return false;
    }
    if (n > 0) convert_raw_to_f32(raw.data(), dt, n, out);
    return true;
}
bool read_weight_block_size(const Json& root, const Json& tc, int& wb_r, int& wb_c, bool& declared, std::string& err) {
    declared = false; wb_r = wb_c = 0;
    const Json* wbs = nullptr;
    if (const Json* tqc = tc.get("quantization_config"); tqc && tqc->is_object()) wbs = tqc->get("weight_block_size");
    if (!wbs) { if (const Json* rqc = root.get("quantization_config"); rqc && rqc->is_object()) wbs = rqc->get("weight_block_size"); }
    if (!wbs) return true;
    declared = true;
    if (!wbs->is_array() || wbs->items.size() != 2 || wbs->count != 2) { err = "safetensors: invalid quantization_config.weight_block_size"; return false; }
    const Json &rj = wbs->items[0], &cj = wbs->items[1];
    if (rj.type != Json::Type::Int || rj.neg || rj.u == 0 || rj.u > (uint64_t) std::numeric_limits<int32_t>::max() ||
        cj.type != Json::Type::Int || cj.neg || cj.u == 0 || cj.u > (uint64_t) std::numeric_limits<int32_t>::max()) {
        err = "safetensors: weight_block_size entries must be positive 32-bit integers"; return false;
    }
    wb_r = (int) rj.u; wb_c = (int) cj.u;
    return true;
}
bool is_safe_rel_shard(std::string_view sv) {
    if (sv.empty() || sv.front() == '/' || sv.front() == '\\' || (sv.size() >= 2 && sv[1] == ':')) return false;
    for (size_t pos = 0; pos < sv.size();) {
        const size_t sep = sv.find_first_of("/\\", pos);
        if (sv.substr(pos, sep == std::string_view::npos ? sv.size() - pos : sep - pos) == "..") return false;
        if (sep == std::string_view::npos) break;
        pos = sep + 1;
    }
    return true;
}
bool scan_st_header(const char* p, const char* e, int shard_idx, uint64_t data_base, uint64_t shard_size,
                    RawTensorIndex* out, std::set<std::string>* index_shards, std::string& err) {
    auto ws = [&]() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; };
    auto str = [&](std::string_view& sv) -> bool {
        ws(); if (p >= e || *p != '"') return false;
        const char* s = ++p; while (p < e && *p != '"') { if (*p == '\\' && p + 1 < e) ++p; ++p; }
        if (p >= e) return false;
        sv = std::string_view(s, (size_t) (p - s)); ++p; return true;
    };
    auto u64 = [&](uint64_t& v) -> bool {
        ws(); if (p >= e || *p < '0' || *p > '9') return false;
        v = 0;
        while (p < e && *p >= '0' && *p <= '9') {
            const uint64_t d = (uint64_t) (*p++ - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) { err = "integer overflow"; return false; }
            v = v * 10ull + d;
        }
        return true;
    };
    auto skip_val = [&](auto&& self) -> void {
        ws(); if (p >= e) return;
        if (*p == '"') { std::string_view d; str(d); return; }
        if (*p == '{' || *p == '[') {
            const char cl = (*p++ == '{') ? '}' : ']';
            while (p < e) { ws(); if (p < e && *p == cl) { ++p; return; } if (*p == ',' || *p == ':') { ++p; continue; } self(self); }
            return;
        }
        while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    };
    ws(); if (p >= e || *p++ != '{') { err = "header does not start with '{'"; return false; }
    for (;;) {
        ws(); if (p < e && *p == '}') return shard_idx >= 0;
        std::string_view name; if (!str(name)) { err = "expected tensor key"; return false; }
        ws(); if (p >= e || *p++ != ':') { err = "expected ':'"; return false; }
        if (shard_idx < 0) {
            if (name != "weight_map") { skip_val(skip_val); ws(); if (p < e && *p == ',') ++p; continue; }
            ws(); if (p >= e || *p++ != '{') { err = "expected weight_map object"; return false; }
            for (;;) {
                ws(); if (p < e && *p == '}') return true;
                std::string_view tk, tv;
                if (!str(tk)) { err = "expected weight_map key"; return false; }
                ws(); if (p >= e || *p++ != ':') { err = "expected weight_map ':'"; return false; }
                if (!str(tv)) { err = "expected weight_map shard"; return false; }
                if (out) out->emplace(tk, ShardTensor{});
                if (index_shards) index_shards->emplace(tv);
                ws(); if (p < e && *p == ',') ++p;
            }
        }
        if (name == "__metadata__") { skip_val(skip_val); } else {
            ws(); if (p >= e || *p++ != '{') { err = "expected tensor object"; return false; }
            ShardTensor st; st.shard_idx = shard_idx; uint64_t b0 = 0, b1 = 0;
            for (;;) {
                ws(); if (p < e && *p == '}') { ++p; break; }
                std::string_view fk; if (!str(fk)) { err = "expected field key"; return false; }
                ws(); if (p >= e || *p++ != ':') { err = "expected field ':'"; return false; }
                if (fk == "dtype") { std::string_view dv; if (!str(dv)) return false; st.dtype = parse_dtype(dv); }
                else if (fk == "shape") { ws(); if (p >= e || *p++ != '[') return false; for (;;) { ws(); if (p < e && *p == ']') { ++p; break; } uint64_t d = 0; if (!u64(d)) return false; st.shape.push_back(d); ws(); if (p < e && *p == ',') ++p; } }
                else if (fk == "data_offsets") { ws(); if (p >= e || *p++ != '[') return false; if (!u64(b0)) return false; ws(); if (p < e && *p == ',') ++p; if (!u64(b1)) return false; ws(); if (p < e && *p == ']') ++p; }
                else skip_val(skip_val);
                ws(); if (p < e && *p == ',') ++p;
            }
            if (b1 < b0) { err = "bad data_offsets"; return false; }
            if (shard_idx >= 0 && (data_base > shard_size || b0 > std::numeric_limits<uint64_t>::max() - data_base || b1 > shard_size - data_base)) {
                err = "data_offsets exceed shard size"; return false;
            }
            st.data_offset = data_base + b0; st.nbytes = b1 - b0;
            if (out) out->emplace(name, std::move(st));
        }
        ws(); if (p < e && *p == ',') ++p;
    }
}

bool tile_nvfp4_scales_in_reader(const uint8_t* raw_scales, int64_t rows, int64_t cols, uint8_t* tiled_out, std::string& err) {
    if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 64) != 0) { err = "safetensors: NVFP4_PLANES requires rows % 128 == 0 and cols % 64 == 0"; return false; }
    const int64_t groups = cols / 16, k_blocks = cols / 64;
    for (int64_t r = 0; r < rows; ++r) {
        const size_t src_row = (size_t) r * (size_t) groups;
        const int64_t rb = (r / 128) * k_blocks, r_off = (r & 31) * 16 + ((r & 127) >> 5) * 4;
        for (int64_t g = 0; g < groups; ++g) {
            const uint8_t u = raw_scales[src_row + (size_t) g];
            if ((u & 0x80u) != 0 || u == 0x7Fu) { err = "safetensors: invalid UE4M3 NVFP4 scale byte (sign bit or NaN)"; return false; }
            tiled_out[(size_t) ((rb + (g / 4)) * 512 + r_off + (g & 3))] = u;
        }
    }
    return true;
}

struct ProviderRegistry { std::mutex mu; std::vector<std::unique_ptr<SafetensorsLayoutProvider>> items; };
ProviderRegistry& provider_registry() { static ProviderRegistry reg; return reg; }
}  // namespace

void register_safetensors_provider(std::unique_ptr<SafetensorsLayoutProvider> provider) {
    if (!provider || !provider->arch()) return;
    ProviderRegistry& reg = provider_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const std::string_view key(provider->arch());
    for (const auto& existing : reg.items) if (existing->arch() && std::string_view(existing->arch()) == key) return;
    reg.items.push_back(std::move(provider));
}

const SafetensorsLayoutProvider* find_safetensors_provider(const Json& config_json, const SafetensorsDir& dir, std::string& err) {
    ProviderRegistry& reg = provider_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto& p : reg.items) {
        std::string perr;
        const auto m = p->match_config(config_json, dir, perr);
        if (m == SafetensorsLayoutProvider::Match::Yes) return p.get();
        if (m == SafetensorsLayoutProvider::Match::Reject) {
            err = perr.empty() ? (dir.root() + ": rejected by layout provider '" + p->arch() + "'") : perr;
            return nullptr;
        }
    }
    const std::string mt = js(dir.text_config(), "model_type", js(config_json, "model_type").c_str());
    err = dir.root() + ": unsupported Hugging Face architecture" + (mt.empty() ? "" : (" '" + mt + "'")) +
          "; convert to a .basalt pack with tools/convert/convert.py";
    return nullptr;
}

float f8_e4m3_to_f32(uint8_t code) {
    const uint32_t s = (uint32_t) (code >> 7), e = (code >> 3) & 0xFu, m = code & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    const float v = (e == 0u) ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, (int) e - 7);
    return s ? -v : v;
}
float bf16_bits_to_f32(uint16_t bits) { const uint32_t u = (uint32_t) bits << 16; float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
uint16_t f64_to_bf16_rn(double v) {
    uint64_t u = 0; std::memcpy(&u, &v, 8);
    const uint16_t sign = (uint16_t) ((u >> 48) & 0x8000u);
    const int exp = (int) ((u >> 52) & 0x7FFu);
    const uint64_t frac = u & 0x000FFFFFFFFFFFFFull;
    if (exp == 0x7FF) return frac != 0 ? (uint16_t) (sign | 0x7FC0u | (uint16_t) (frac >> 45)) : (uint16_t) (sign | 0x7F80u);
    if (exp >= 897) {
        const int bf_exp = exp - 896;
        if (bf_exp >= 255) return (uint16_t) (sign | 0x7F80u);
        uint32_t res = ((uint32_t) bf_exp << 7) | (uint32_t) (frac >> 45);
        const uint64_t rem = frac & ((1ull << 45) - 1ull);
        constexpr uint64_t half = 1ull << 44;
        if (rem > half || (rem == half && (res & 1u) != 0u)) ++res;
        return (uint16_t) (sign | (uint16_t) res);
    }
    if (exp >= 889) {
        const uint64_t sig = (1ull << 52) | frac;
        const int shift = 45 + (897 - exp);
        uint32_t mant = (uint32_t) (sig >> shift);
        const uint64_t rem = sig & ((1ull << shift) - 1ull);
        const uint64_t half = 1ull << (shift - 1);
        if (rem > half || (rem == half && (mant & 1u) != 0u)) ++mant;
        return (uint16_t) (sign | (uint16_t) mant);
    }
    return sign;
}
void unpack_f8_e4m3_to_bf16(const uint8_t* codes, uint64_t rows, uint64_t cols, const float* scales,
                            int scale_mode, int block_r, int block_c, uint16_t* out) {
    const uint64_t ncb = (scale_mode == 2 && block_c > 0) ? (cols + (uint64_t) block_c - 1) / (uint64_t) block_c : 1;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t br = (scale_mode == 2 && block_r > 0) ? (r / (uint64_t) block_r) : 0;
        for (uint64_t c = 0; c < cols; ++c) {
            const double sc = scale_mode == 0 ? (double) scales[0] : scale_mode == 1 ? (double) scales[r] : (double) scales[br * ncb + c / (uint64_t) block_c];
            out[r * cols + c] = f64_to_bf16_rn((double) f8_e4m3_to_f32(codes[r * cols + c]) * sc);
        }
    }
}
bool unpack_nvfp4_to_bf16(const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t cols,
                          double scale_2, uint16_t* out, std::string& err) {
    if (!codes || !scales || !out || rows == 0 || cols == 0 || (cols % 16ull) != 0 ||
        rows > (uint64_t) std::numeric_limits<size_t>::max() / cols || !std::isfinite(scale_2) || scale_2 <= 0.0) {
        err = "safetensors: invalid arguments for NVFP4->BF16 unpack"; return false;
    }
    static constexpr double kE2M1[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    const uint64_t groups = cols / 16ull, half_cols = cols / 2ull;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint8_t* row_c = codes + (size_t) (r * half_cols);
        const uint8_t* row_s = scales + (size_t) (r * groups);
        uint16_t* row_o = out + (size_t) (r * cols);
        for (uint64_t g = 0; g < groups; ++g) {
            const uint8_t u = row_s[g];
            if ((u & 0x80u) != 0 || u == 0x7Fu) { err = "safetensors: invalid UE4M3 NVFP4 scale byte (sign bit or NaN)"; return false; }
            const double sc = (double) f8_e4m3_to_f32(u) * scale_2;
            if (!std::isfinite(sc)) { err = "safetensors: non-finite NVFP4 effective scale"; return false; }
            const uint8_t* gc = row_c + (size_t) (g * 8ull);
            uint16_t* go = row_o + (size_t) (g * 16ull);
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = gc[j];
                const uint16_t bf0 = f64_to_bf16_rn(kE2M1[b & 0xFu] * sc);
                const uint16_t bf1 = f64_to_bf16_rn(kE2M1[b >> 4] * sc);
                if (((bf0 & 0x7F80u) == 0x7F80u) || ((bf1 & 0x7F80u) == 0x7F80u)) {
                    err = "safetensors: NVFP4->BF16 unpack overflowed to Inf/NaN"; return false;
                }
                go[2 * j] = bf0; go[2 * j + 1] = bf1;
            }
        }
    }
    return true;
}
void apply_norm_one_plus_bf16_to_f32(const uint16_t* in, uint64_t n, float* out) { for (uint64_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(in[i]) + 1.0f; }
void apply_neg_exp_alog_bf16_to_f32(const uint16_t* in, uint64_t n, float* out) { for (uint64_t i = 0; i < n; ++i) out[i] = (float) (-std::exp((double) bf16_bits_to_f32(in[i]))); }
std::vector<int> gdn_vhead_source_map(int v_heads, int k_heads) {
    std::vector<int> src((size_t) v_heads); const int ratio = k_heads > 0 ? v_heads / k_heads : 1;
    for (int j = 0; j < v_heads; ++j) src[(size_t) j] = (j % k_heads) * ratio + (j / k_heads);
    return src;
}
void permute_gdn_rows(const uint8_t* in, uint8_t* out, int64_t rows, size_t row_bytes, int64_t first_row, int v_heads, int k_heads, int head_dim) {
    if (first_row > 0) std::memcpy(out, in, (size_t) first_row * row_bytes);
    const auto src = gdn_vhead_source_map(v_heads, k_heads); const size_t blk = (size_t) head_dim * row_bytes;
    for (int64_t j = 0; j < (rows - first_row) / head_dim; ++j)
        std::memcpy(out + ((size_t) first_row + (size_t) j * (size_t) head_dim) * row_bytes, in + ((size_t) first_row + (size_t) src[(size_t) j] * (size_t) head_dim) * row_bytes, blk);
}
void permute_gdn_cols(const uint8_t* in, uint8_t* out, int64_t rows, size_t row_bytes, size_t head_col_bytes, int v_heads, int k_heads) {
    const auto src = gdn_vhead_source_map(v_heads, k_heads);
    for (int64_t r = 0; r < rows; ++r) for (int j = 0; j < v_heads; ++j)
        std::memcpy(out + (size_t) r * row_bytes + (size_t) j * head_col_bytes, in + (size_t) r * row_bytes + (size_t) src[(size_t) j] * head_col_bytes, head_col_bytes);
}
bool is_safetensors_path(const std::string& path) {
    std::error_code ec; const fs::path p = utf8_path(path);
    if (!fs::is_directory(p, ec)) return p.extension() == ".safetensors";
    if (fs::exists(p / "config.json", ec) || fs::exists(p / "model.safetensors.index.json", ec) ||
        fs::exists(p / "tensors" / "model.safetensors.index.json", ec)) return true;
    for (const auto& entry : fs::directory_iterator(p, ec)) if (entry.path().extension() == ".safetensors") return true;
    return false;
}

ShardFdCache::ShardFdCache(std::vector<std::string> shard_paths)
    : shard_paths_(std::move(shard_paths)), fds_(shard_paths_.size(), -1) {}
ShardFdCache::~ShardFdCache() { close(); }
void ShardFdCache::close() {
    std::lock_guard<std::mutex> lk(mu_);
    for (int& fd : fds_) if (fd >= 0) { platform::close_fd(fd); fd = -1; }
}
size_t ShardFdCache::open_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0; for (int fd : fds_) if (fd >= 0) ++n;
    return n;
}
bool ShardFdCache::pread(int shard_idx, void* dst, uint64_t bytes, uint64_t offset, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (shard_idx < 0 || (size_t) shard_idx >= shard_paths_.size()) { err = "safetensors: shard index out of range"; return false; }
    if (bytes == 0) return true;
    int& fd = fds_[(size_t) shard_idx];
    if (fd < 0) {
        fd = platform::open_fd_utf8(shard_paths_[(size_t) shard_idx]);
        if (fd < 0) { err = "cannot open shard " + shard_paths_[(size_t) shard_idx]; return false; }
    }
    if (!platform::pread_all(fd, dst, bytes, offset)) { err = "short read from shard " + shard_paths_[(size_t) shard_idx]; return false; }
    return true;
}

bool SafetensorsDir::open(const std::string& path, std::string& err) {
    root_ = path; arch_.clear(); prefix_.clear();
    shard_paths_.clear(); header_bufs_.clear(); raw_tensors_.clear(); mapped_tensors_.clear();
    quant_ = QuantManifest{}; provider_ = nullptr; metadata_only_ = false;
    n_layers_ = n_embd_ = n_vocab_ = n_experts_ = n_experts_used_ = moe_ff_ = 0;
    gdn_k_heads_ = gdn_v_heads_ = gdn_head_dim_ = 0; gdn_conv_ = 4; has_mtp_ = false;
    if (!parse_config_and_quant(err) || !scan_shards(err)) return false;
    provider_ = find_safetensors_provider(config_, *this, err);
    if (!provider_) return false;
    DirSummary sum;
    if (!provider_->populate_dir(*this, config_, sum, err)) { provider_ = nullptr; return false; }
    arch_ = sum.arch.empty() ? std::string(provider_->arch()) : std::move(sum.arch);
    prefix_ = std::move(sum.layer_prefix);
    n_layers_ = (int) sum.n_layers; n_embd_ = (int) sum.n_embd; n_vocab_ = (int) sum.n_vocab;
    n_experts_ = (int) sum.n_experts; n_experts_used_ = (int) sum.n_experts_used; moe_ff_ = (int) sum.moe_ff;
    gdn_k_heads_ = sum.gdn_k_heads; gdn_v_heads_ = sum.gdn_v_heads; gdn_head_dim_ = sum.gdn_head_dim; gdn_conv_ = sum.gdn_conv;
    has_mtp_ = sum.has_mtp; mapped_tensors_ = std::move(sum.mapped_tensors);
    return true;
}

bool SafetensorsDir::parse_config_and_quant(std::string& err) {
    std::error_code ec; const fs::path p = utf8_path(root_), dir = fs::is_directory(p, ec) ? p : p.parent_path();
    if (!fs::exists(dir / "config.json", ec)) { err = root_ + ": missing config.json"; return false; }
    if (!read_json_file(dir / "config.json", config_, err)) return false;
    const Json& tc = text_config();
    auto ingest_quant = [&](const Json& q) {
        if (!q.is_object()) return;
        if (const Json* v = q.get("quant_method"); v && v->is_string()) quant_.quant_method = v->s;
        if (const Json* v = q.get("quant_algo"); v && v->is_string()) quant_.quant_algo = v->s;
        if (const Json* v = q.get("kv_cache_quant_algo"); v && v->is_string()) quant_.kv_cache_quant_algo = v->s;
        if (const Json* v = q.get("group_size"); v && v->is_number()) quant_.group_size = (int) v->i64();
        auto ingest_excl = [&](const Json* arr) { if (!arr || !arr->is_array()) return; quant_.exclude_modules.clear(); for (const Json& x : arr->items) if (x.is_string()) quant_.exclude_modules.push_back(x.s); };
        if (const Json* ex = q.get("exclude_modules")) ingest_excl(ex);
        else if (const Json* ig = q.get("ignore"); ig && quant_.exclude_modules.empty()) ingest_excl(ig);
        if (const Json* ql = q.get("quantized_layers"); ql && ql->is_object()) {
            quant_.quantized_layers.clear(); quant_.fp8_layer_count = quant_.nvfp4_layer_count = 0;
            for (const auto& [k, v] : ql->members) {
                const std::string algo = v.is_object() ? to_upper(js(v, "quant_algo")) : to_upper(v.s);
                quant_.quantized_layers[k] = algo;
                if (algo.find("FP8") != std::string::npos) ++quant_.fp8_layer_count; else if (algo.find("FP4") != std::string::npos) ++quant_.nvfp4_layer_count;
            }
        }
    };
    if (const Json* qc = config_.get("quantization_config")) ingest_quant(*qc);
    if (&tc != &config_) { if (const Json* tqc = tc.get("quantization_config")) ingest_quant(*tqc); }
    if (fs::exists(dir / "hf_quant_config.json", ec)) { Json hq; if (!read_json_file(dir / "hf_quant_config.json", hq, err)) return false; ingest_quant(hq.get("quantization") ? *hq.get("quantization") : hq); }
    quant_.is_mixed_precision = (to_upper(quant_.quant_algo) == "MIXED_PRECISION");
    return true;
}

bool SafetensorsDir::scan_shards(std::string& err) {
    std::error_code ec; const fs::path p = utf8_path(root_), dir = fs::is_directory(p, ec) ? p : p.parent_path();
    std::vector<fs::path> candidates;
    if (!fs::is_directory(p, ec)) { candidates.push_back(p); } else {
        fs::path index_path;
        if (fs::exists(dir / "model.safetensors.index.json", ec)) index_path = dir / "model.safetensors.index.json";
        else if (fs::exists(dir / "tensors" / "model.safetensors.index.json", ec)) index_path = dir / "tensors" / "model.safetensors.index.json";
        if (!index_path.empty()) {
            std::ifstream f(index_path, std::ios::binary | std::ios::ate);
            if (!f) { err = root_ + ": failed to open " + path_utf8(index_path); return false; }
            const std::streamoff sz = f.tellg(); f.seekg(0);
            auto txt = std::make_unique<std::string>(sz > 0 ? (size_t) sz : 0, '\0');
            if (sz > 0 && !f.read(txt->data(), sz)) { err = root_ + ": failed to read index"; return false; }
            std::set<std::string> shard_names;
            if (!scan_st_header(txt->data(), txt->data() + txt->size(), -1, 0, 0, nullptr, &shard_names, err) || shard_names.empty()) {
                if (err.empty()) err = root_ + ": empty weight_map";
                return false;
            }
            const fs::path base_dir = index_path.parent_path();
            size_t n_exist = 0; std::string first_missing;
            for (const std::string& sn : shard_names) {
                if (!is_safe_rel_shard(sn)) { err = root_ + ": unsafe shard path in index: " + sn; return false; }
                const fs::path sp = base_dir / utf8_path(sn);
                if (fs::exists(sp, ec)) { ++n_exist; candidates.push_back(sp); } else if (first_missing.empty()) first_missing = sn;
            }
            if (n_exist == 0) {
                metadata_only_ = true; raw_tensors_.reserve(163840);
                header_bufs_.push_back(std::move(txt)); const std::string& tb = *header_bufs_.back();
                if (!scan_st_header(tb.data(), tb.data() + tb.size(), -1, 0, 0, &raw_tensors_, nullptr, err) || raw_tensors_.size() == 0) {
                    raw_tensors_.clear(); if (err.empty()) err = root_ + ": empty weight_map"; return false;
                }
                return true;
            }
            if (n_exist < shard_names.size()) { err = root_ + ": missing shard listed in index: " + first_missing; return false; }
        } else {
            for (const auto& e : fs::directory_iterator(dir, ec)) if (e.path().extension() == ".safetensors") candidates.push_back(e.path());
            if (candidates.empty() && fs::is_directory(dir / "tensors", ec))
                for (const auto& e : fs::directory_iterator(dir / "tensors", ec)) if (e.path().extension() == ".safetensors") candidates.push_back(e.path());
            std::sort(candidates.begin(), candidates.end());
            if (candidates.size() > 1)
                candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [](const fs::path& sp) { return sp.filename() == "mtp.safetensors"; }), candidates.end());
            if (candidates.empty()) { err = root_ + ": no .safetensors files or index found"; return false; }
        }
    }
    raw_tensors_.reserve(163840);
    for (const fs::path& sp : candidates) {
        const int idx = (int) shard_paths_.size(); const std::string sp_str = path_utf8(sp); shard_paths_.push_back(sp_str);
        uint64_t shard_size = 0;
        if (!platform::file_size(sp_str, shard_size)) { err = "cannot stat shard " + sp_str; return false; }
        const int fd = platform::open_fd_utf8(sp_str); if (fd < 0) { err = "cannot open shard " + sp_str; return false; }
        uint64_t hlen = 0; const bool ok_len = platform::pread_all(fd, &hlen, 8, 0) && hlen > 0 && hlen <= (256ull << 20);
        auto hbuf = std::make_unique<std::string>(ok_len ? (size_t) hlen : 0, '\0');
        const bool ok = ok_len && platform::pread_all(fd, hbuf->data(), hlen, 8);
        platform::close_fd(fd);
        if (!ok) { err = sp_str + ": invalid or truncated safetensors header"; return false; }
        header_bufs_.push_back(std::move(hbuf)); const std::string& hb = *header_bufs_.back();
        if (!scan_st_header(hb.data(), hb.data() + hb.size(), idx, 8 + hlen, shard_size, &raw_tensors_, nullptr, err)) { raw_tensors_.clear(); err = sp_str + ": " + err; return false; }
    }
    return true;
}

const ShardTensor* SafetensorsDir::find_raw(std::string_view hf_name) const { return raw_tensors_.find(hf_name); }
const MappedTensor* SafetensorsDir::find_mapped(const std::string& gguf_name) const { const auto it = mapped_tensors_.find(gguf_name); return it == mapped_tensors_.end() ? nullptr : &it->second; }

bool SafetensorsDir::read_raw_bytes(const std::string& hf_name, std::vector<uint8_t>& out, std::string& err,
                                    ShardFdCache* fd_cache) const {
    const ShardTensor* st = find_raw(hf_name);
    if (!st || st->shard_idx < 0 || (size_t) st->shard_idx >= shard_paths_.size()) { err = "safetensors: '" + hf_name + "' unavailable"; return false; }
    out.resize((size_t) st->nbytes); if (st->nbytes == 0) return true;
    if (fd_cache) return fd_cache->pread(st->shard_idx, out.data(), st->nbytes, st->data_offset, err);
    const int fd = platform::open_fd_utf8(shard_paths_[(size_t) st->shard_idx]);
    if (fd < 0) { err = "cannot open shard " + shard_paths_[(size_t) st->shard_idx]; return false; }
    const bool ok = platform::pread_all(fd, out.data(), st->nbytes, st->data_offset);
    platform::close_fd(fd);
    if (!ok) err = "short read for tensor '" + hf_name + "'";
    return ok;
}
bool SafetensorsDir::direct_shard_slice(const MappedTensor& mt, uint64_t want_bytes, int& shard_idx, uint64_t& data_offset) const {
    if (want_bytes == 0 || mt.is_scale_tensor || mt.unpack_fp8_to_bf16 || mt.unpack_nvfp4_to_bf16 || mt.transform != StTransform::Identity) return false;
    if (mt.ggml_type != kGgmlBf16 && mt.ggml_type != kGgmlF32 && mt.ggml_type != kGgmlF8) return false;
    const ShardTensor* raw = find_raw(mt.hf_weight);
    if (!raw || raw->shard_idx < 0 || (size_t) raw->shard_idx >= shard_paths_.size() || raw->nbytes != want_bytes) return false;
    const bool dtype_ok = (mt.ggml_type == kGgmlBf16 && raw->dtype == StDtype::BF16) ||
                          (mt.ggml_type == kGgmlF32 && raw->dtype == StDtype::F32) ||
                          (mt.ggml_type == kGgmlF8 && raw->dtype == StDtype::F8_E4M3);
    if (!dtype_ok) return false;
    shard_idx = raw->shard_idx; data_offset = raw->data_offset;
    return true;
}
bool SafetensorsDir::read_raw_scalar_f32(const std::string& hf_name, float& out, std::string& err) const {
    const ShardTensor* st = find_raw(hf_name);
    if (!st) { err = "safetensors: missing scalar '" + hf_name + "'"; return false; }
    const size_t db = float_dtype_bytes(st->dtype);
    if (db == 0 || shape_numel(st->shape) != 1ull || st->nbytes != db) { err = "safetensors: invalid scalar tensor '" + hf_name + "'"; return false; }
    std::vector<uint8_t> raw;
    return read_raw_bytes(hf_name, raw, err) && checked_convert_raw_to_f32(raw, st->dtype, 1, &out, hf_name, err);
}

bool SafetensorsDir::read_mapped_tensor(const MappedTensor& mt, std::vector<uint8_t>& out, std::string& err,
                                        ShardFdCache* fd_cache) const {
    out.clear();
    const std::string& gguf_name = mt.gguf_name;
    if (mt.is_scale_tensor) {
        const ShardTensor* st = find_raw(mt.hf_weight);
        if (!st) { err = "safetensors: missing scale tensor '" + mt.hf_weight + "'"; return false; }
        const uint64_t n = mt.gguf_shape.empty() ? 0ull : shape_numel(mt.gguf_shape); const size_t db = float_dtype_bytes(st->dtype);
        if (n == 0 || n > (uint64_t) (std::numeric_limits<size_t>::max() / 4) || db == 0 || n > std::numeric_limits<uint64_t>::max() / (uint64_t) db || st->nbytes != n * (uint64_t) db) {
            err = "safetensors: invalid scale tensor '" + gguf_name + "'"; return false;
        }
        std::vector<uint8_t> raw; if (!read_raw_bytes(mt.hf_weight, raw, err, fd_cache)) return false;
        out.resize((size_t) n * 4); float* dst = reinterpret_cast<float*>(out.data());
        if (!checked_convert_raw_to_f32(raw, st->dtype, n, dst, gguf_name, err)) { out.clear(); return false; }
        if (mt.scale_2_reciprocal) for (uint64_t i = 0; i < n; ++i) dst[i] = dst[i] != 0.0f ? (float) (1.0 / (double) dst[i]) : 0.0f;
        return true;
    }
    auto apply_perm = [&](std::vector<uint8_t>& buf, int64_t rows, size_t row_bytes, size_t head_col_bytes) -> bool {
        if (mt.transform == StTransform::Identity || mt.transform == StTransform::NormOnePlus) return true;
        auto bad = [&]() { err = "safetensors: invalid GDN permutation bounds for '" + gguf_name + "'"; return false; };
        if (rows <= 0 || row_bytes == 0 || (uint64_t) rows > std::numeric_limits<size_t>::max() / row_bytes ||
            buf.size() != (size_t) rows * row_bytes ||
            gdn_k_heads_ <= 0 || gdn_v_heads_ <= 0 || (gdn_v_heads_ % gdn_k_heads_) != 0) return bad();
        std::vector<uint8_t> tmp(buf.size());
        if (mt.transform == StTransform::GdnHeads || mt.transform == StTransform::NegExpALog) {
            if ((uint64_t) rows != (uint64_t) gdn_v_heads_) return bad();
            permute_gdn_rows(buf.data(), tmp.data(), rows, row_bytes, 0, gdn_v_heads_, gdn_k_heads_, 1);
        } else if (mt.transform == StTransform::GdnConv || mt.transform == StTransform::GdnVRows) {
            if (gdn_head_dim_ <= 0) return bad();
            const uint64_t first_v_u = 2ull * (uint64_t) gdn_k_heads_ * (uint64_t) gdn_head_dim_;
            const uint64_t v_rows_u = (uint64_t) gdn_v_heads_ * (uint64_t) gdn_head_dim_;
            if (first_v_u > (uint64_t) std::numeric_limits<int64_t>::max() ||
                v_rows_u > (uint64_t) std::numeric_limits<int64_t>::max() - first_v_u || (uint64_t) rows != first_v_u + v_rows_u) return bad();
            permute_gdn_rows(buf.data(), tmp.data(), rows, row_bytes, (int64_t) first_v_u, gdn_v_heads_, gdn_k_heads_, gdn_head_dim_);
        } else if (mt.transform == StTransform::GdnZRows) {
            if (gdn_head_dim_ <= 0 || (uint64_t) rows != (uint64_t) gdn_v_heads_ * (uint64_t) gdn_head_dim_) return bad();
            permute_gdn_rows(buf.data(), tmp.data(), rows, row_bytes, 0, gdn_v_heads_, gdn_k_heads_, gdn_head_dim_);
        } else if (mt.transform == StTransform::GdnVCols) {
            if (gdn_head_dim_ <= 0 || head_col_bytes == 0 ||
                (size_t) gdn_v_heads_ > std::numeric_limits<size_t>::max() / head_col_bytes ||
                (size_t) gdn_v_heads_ * head_col_bytes != row_bytes) return bad();
            permute_gdn_cols(buf.data(), tmp.data(), rows, row_bytes, head_col_bytes, gdn_v_heads_, gdn_k_heads_);
        } else return bad();
        buf.swap(tmp);
        return true;
    };
    if (mt.ggml_type == kGgmlNvfp4Split || mt.ggml_type == kGgmlNvfp4Planes) {
        if (mt.gguf_shape.size() != 2) { err = "safetensors: invalid NVFP4 shape for '" + gguf_name + "'"; return false; }
        const uint64_t cols_u = mt.gguf_shape[0], rows_u = mt.gguf_shape[1];
        const bool is_planes = mt.ggml_type == kGgmlNvfp4Planes;
        if (rows_u == 0 || cols_u == 0 || rows_u > (uint64_t) std::numeric_limits<int64_t>::max() ||
            cols_u > (uint64_t) std::numeric_limits<int64_t>::max() || (cols_u % 16ull) != 0 ||
            (is_planes && ((rows_u % 128ull) != 0 || (cols_u % 64ull) != 0))) {
            err = "safetensors: invalid NVFP4 dimensions for '" + gguf_name + "'"; return false;
        }
        const uint64_t half_cols = cols_u / 2ull, groups = cols_u / 16ull;
        if (rows_u > (uint64_t) std::numeric_limits<size_t>::max() / half_cols) { err = "safetensors: NVFP4 size overflow for '" + gguf_name + "'"; return false; }
        const uint64_t want_codes = rows_u * half_cols, want_scales = rows_u * groups;
        if (want_codes > (uint64_t) std::numeric_limits<size_t>::max() - want_scales) { err = "safetensors: NVFP4 total overflow for '" + gguf_name + "'"; return false; }
        const int64_t cols = (int64_t) cols_u, rows = (int64_t) rows_u;
        const bool gdn_ok = gdn_k_heads_ > 0 && gdn_v_heads_ > 0 && (gdn_v_heads_ % gdn_k_heads_) == 0 && gdn_head_dim_ > 0;
        const uint64_t first_v_u = gdn_ok ? 2ull * (uint64_t) gdn_k_heads_ * (uint64_t) gdn_head_dim_ : 0ull;
        const uint64_t v_rows_u = gdn_ok ? (uint64_t) gdn_v_heads_ * (uint64_t) gdn_head_dim_ : 0ull;
        const bool tr_ok = mt.transform == StTransform::Identity ||
            (mt.transform == StTransform::GdnVRows && gdn_ok && first_v_u <= (uint64_t) std::numeric_limits<int64_t>::max() &&
             v_rows_u <= (uint64_t) std::numeric_limits<int64_t>::max() - first_v_u && rows_u == first_v_u + v_rows_u) ||
            (mt.transform == StTransform::GdnZRows && gdn_ok && rows_u == v_rows_u) ||
            (mt.transform == StTransform::GdnVCols && gdn_ok && (gdn_head_dim_ % 16) == 0 && cols_u == v_rows_u);
        if (!tr_ok) { err = "safetensors: invalid GDN bounds for NVFP4 tensor '" + gguf_name + "'"; return false; }
        std::vector<uint8_t> codes, scales;
        if (!read_raw_bytes(mt.hf_weight, codes, err, fd_cache) || !read_raw_bytes(mt.hf_scale, scales, err, fd_cache)) return false;
        if (codes.size() != (size_t) want_codes || scales.size() != (size_t) want_scales) { err = "safetensors: NVFP4 codes/scales byte size mismatch for '" + gguf_name + "'"; return false; }
        if (!apply_perm(codes, rows, (size_t) half_cols, gdn_head_dim_ > 0 ? (size_t) (gdn_head_dim_ / 2) : 0) ||
            !apply_perm(scales, rows, (size_t) groups, gdn_head_dim_ > 0 ? (size_t) (gdn_head_dim_ / 16) : 0)) { out.clear(); return false; }
        out.resize(codes.size() + scales.size()); std::memcpy(out.data(), codes.data(), codes.size());
        if (is_planes) { if (!tile_nvfp4_scales_in_reader(scales.data(), rows, cols, out.data() + codes.size(), err)) { out.clear(); return false; } }
        else std::memcpy(out.data() + codes.size(), scales.data(), scales.size());
        return true;
    }
    const ShardTensor* rw = find_raw(mt.hf_weight);
    if (!rw) { err = "safetensors: missing tensor '" + mt.hf_weight + "'"; return false; }
    std::vector<uint8_t> raw; if (!read_raw_bytes(mt.hf_weight, raw, err, fd_cache)) return false;
    if (mt.unpack_fp8_to_bf16) {
        if (mt.gguf_shape.size() < 2) { err = "safetensors: invalid FP8 tensor shape for '" + gguf_name + "'"; return false; }
        const uint64_t cols = mt.gguf_shape[0], rows = mt.gguf_shape[1];
        if (rows == 0 || cols == 0 || rows > (uint64_t) (std::numeric_limits<size_t>::max() / 2) ||
            cols > (uint64_t) (std::numeric_limits<size_t>::max() / 2) / rows || raw.size() != (size_t) (rows * cols)) {
            err = "safetensors: invalid FP8 tensor size for '" + gguf_name + "'"; return false;
        }
        float unit = 1.0f; std::vector<float> sf; const float* sc_ptr = &unit; int scale_mode = 0, block_r = 1, block_c = 1;
        if (!mt.hf_scale.empty()) {
            const ShardTensor* rs = find_raw(mt.hf_scale);
            if (!rs) { err = "safetensors: missing FP8 scale '" + mt.hf_scale + "'"; return false; }
            const uint64_t sn = shape_numel(rs->shape); const size_t sdb = float_dtype_bytes(rs->dtype);
            if (sn == 0 || sn > (uint64_t) (std::numeric_limits<size_t>::max() / sizeof(float)) ||
                sdb == 0 || sn > std::numeric_limits<uint64_t>::max() / (uint64_t) sdb || rs->nbytes != sn * (uint64_t) sdb) {
                err = "safetensors: invalid FP8 scale tensor '" + mt.hf_scale + "'"; return false;
            }
            std::vector<uint8_t> sraw; if (!read_raw_bytes(mt.hf_scale, sraw, err, fd_cache)) return false;
            sf.resize((size_t) sn); if (!checked_convert_raw_to_f32(sraw, rs->dtype, sn, sf.data(), mt.hf_scale, err)) return false;
            sc_ptr = sf.data();
            if (sn == 1) { scale_mode = 0; }
            else if ((rs->shape.size() == 1 && rs->shape[0] == rows) || (rs->shape.size() == 2 && rs->shape[0] == rows && rs->shape[1] == 1)) { scale_mode = 1; }
            else if (rs->shape.size() == 2 && rs->shape[0] == 1 && rs->shape[1] == cols && rows <= (uint64_t) std::numeric_limits<int32_t>::max()) { scale_mode = 2; block_r = (int) rows; block_c = 1; }
            else if (rs->shape.size() == 2 && rs->shape[0] <= rows && rs->shape[1] <= cols) {
                const uint64_t sr = rs->shape[0], sc = rs->shape[1]; int wb_r = 0, wb_c = 0; bool declared = false;
                if (!read_weight_block_size(config_, text_config(), wb_r, wb_c, declared, err)) return false;
                if (declared) {
                    if (ceil_div_u64(rows, (uint64_t) wb_r) != sr || ceil_div_u64(cols, (uint64_t) wb_c) != sc) { err = "safetensors: FP8 scale shape mismatches weight_block_size for '" + gguf_name + "'"; return false; }
                    block_r = wb_r; block_c = wb_c;
                } else {
                    if (rows % sr != 0 || cols % sc != 0) { err = "safetensors: non-divisible FP8 block scale without weight_block_size for '" + gguf_name + "'"; return false; }
                    const uint64_t br = rows / sr, bc = cols / sc;
                    if (br > (uint64_t) std::numeric_limits<int32_t>::max() || bc > (uint64_t) std::numeric_limits<int32_t>::max()) { err = "safetensors: FP8 block size out of range for '" + gguf_name + "'"; return false; }
                    block_r = (int) br; block_c = (int) bc;
                }
                scale_mode = 2;
            } else { err = "safetensors: unsupported FP8 scale shape for '" + gguf_name + "'"; return false; }
        }
        out.resize((size_t) (rows * cols) * 2);
        unpack_f8_e4m3_to_bf16(raw.data(), rows, cols, sc_ptr, scale_mode, block_r, block_c, reinterpret_cast<uint16_t*>(out.data()));
        if (!apply_perm(out, (int64_t) rows, (size_t) cols * 2, gdn_head_dim_ > 0 ? (size_t) gdn_head_dim_ * 2 : 0)) { out.clear(); return false; }
        return true;
    }
    if (mt.unpack_nvfp4_to_bf16) {
        if (mt.gguf_shape.size() != 2) { err = "safetensors: invalid NVFP4->BF16 shape for '" + gguf_name + "'"; return false; }
        const uint64_t cols = mt.gguf_shape[0], rows = mt.gguf_shape[1];
        if (rows == 0 || cols == 0 || (cols % 16ull) != 0 || rows > (uint64_t) std::numeric_limits<int64_t>::max() ||
            rows > (uint64_t) (std::numeric_limits<size_t>::max() / 2) || cols > (uint64_t) (std::numeric_limits<size_t>::max() / 2) / rows) {
            err = "safetensors: invalid NVFP4->BF16 dimensions for '" + gguf_name + "'"; return false;
        }
        if (rw->dtype != StDtype::U8 || rw->shape.size() != 2 || rw->shape[0] != rows || rw->shape[1] != cols / 2ull ||
            raw.size() != (size_t) (rows * (cols / 2ull))) {
            err = "safetensors: invalid NVFP4->BF16 weight tensor for '" + gguf_name + "'"; return false;
        }
        const ShardTensor* rs = find_raw(mt.hf_scale);
        if (!rs || rs->dtype != StDtype::F8_E4M3 || rs->shape.size() != 2 || rs->shape[0] != rows || rs->shape[1] != cols / 16ull) {
            err = "safetensors: invalid NVFP4->BF16 scale tensor '" + mt.hf_scale + "'"; return false;
        }
        const ShardTensor* rs2 = find_raw(mt.hf_scale_2);
        const size_t s2db = rs2 ? float_dtype_bytes(rs2->dtype) : 0u;
        if (!rs2 || s2db == 0 || shape_numel(rs2->shape) != 1ull || rs2->nbytes != s2db) {
            err = "safetensors: invalid NVFP4->BF16 scale_2 tensor '" + mt.hf_scale_2 + "'"; return false;
        }
        std::vector<uint8_t> scales, s2_raw;
        if (!read_raw_bytes(mt.hf_scale, scales, err, fd_cache) || !read_raw_bytes(mt.hf_scale_2, s2_raw, err, fd_cache)) return false;
        if (scales.size() != (size_t) (rows * (cols / 16ull))) { err = "safetensors: NVFP4->BF16 scale byte size mismatch for '" + gguf_name + "'"; return false; }
        float s2_f = 0.0f;
        if (!checked_convert_raw_to_f32(s2_raw, rs2->dtype, 1, &s2_f, mt.hf_scale_2, err)) return false;
        if (!std::isfinite(s2_f) || s2_f <= 0.0f) { err = "safetensors: non-positive or non-finite NVFP4 scale_2 for '" + gguf_name + "'"; return false; }
        const double s2 = mt.scale_2_reciprocal ? (1.0 / (double) s2_f) : (double) s2_f;
        if (!std::isfinite(s2) || s2 <= 0.0) { err = "safetensors: invalid NVFP4 effective scale_2 for '" + gguf_name + "'"; return false; }
        out.resize((size_t) (rows * cols) * 2);
        if (!unpack_nvfp4_to_bf16(raw.data(), scales.data(), rows, cols, s2, reinterpret_cast<uint16_t*>(out.data()), err) ||
            !apply_perm(out, (int64_t) rows, (size_t) cols * 2, gdn_head_dim_ > 0 ? (size_t) gdn_head_dim_ * 2 : 0)) {
            out.clear(); return false;
        }
        return true;
    }
    if (mt.ggml_type == kGgmlF32) {
        const uint64_t n = mt.gguf_shape.empty() ? 0ull : shape_numel(mt.gguf_shape); const size_t db = float_dtype_bytes(rw->dtype);
        if (n == 0 || n > (uint64_t) (std::numeric_limits<size_t>::max() / 4) || db == 0 ||
            n > std::numeric_limits<uint64_t>::max() / (uint64_t) db || rw->nbytes != n * (uint64_t) db || raw.size() != (size_t) (n * (uint64_t) db)) {
            err = "safetensors: invalid F32 source tensor '" + gguf_name + "'"; return false;
        }
        out.resize((size_t) n * 4); float* dst = reinterpret_cast<float*>(out.data());
        if (mt.transform == StTransform::NormOnePlus && rw->dtype == StDtype::BF16) apply_norm_one_plus_bf16_to_f32(reinterpret_cast<const uint16_t*>(raw.data()), n, dst);
        else if (mt.transform == StTransform::NegExpALog && rw->dtype == StDtype::BF16) apply_neg_exp_alog_bf16_to_f32(reinterpret_cast<const uint16_t*>(raw.data()), n, dst);
        else {
            if (!checked_convert_raw_to_f32(raw, rw->dtype, n, dst, gguf_name, err)) { out.clear(); return false; }
            if (mt.transform == StTransform::NormOnePlus) for (uint64_t i = 0; i < n; ++i) dst[i] += 1.0f;
            else if (mt.transform == StTransform::NegExpALog) for (uint64_t i = 0; i < n; ++i) dst[i] = (float) (-std::exp((double) dst[i]));
        }
        const int64_t rows = mt.gguf_shape.size() >= 2 ? (int64_t) mt.gguf_shape[1] : (int64_t) mt.gguf_shape[0];
        if (!apply_perm(out, rows, mt.gguf_shape.size() >= 2 ? (size_t) mt.gguf_shape[0] * 4 : 4, gdn_head_dim_ > 0 ? (size_t) gdn_head_dim_ * 4 : 0)) { out.clear(); return false; }
        return true;
    }
    const uint64_t ne = mt.gguf_shape.empty() ? 0ull : shape_numel(mt.gguf_shape);
    if (ne == 0) { err = "safetensors: invalid shape for '" + gguf_name + "'"; return false; }
    if (mt.ggml_type == kGgmlBf16 && rw->dtype != StDtype::BF16) {
        const size_t rdb = (rw->dtype == StDtype::F32) ? 4u : (rw->dtype == StDtype::F16 ? 2u : 0u);
        if (rdb == 0 || ne > (uint64_t) (std::numeric_limits<size_t>::max() / 4) || raw.size() != (size_t) ne * rdb) {
            err = "safetensors: invalid dtype/size for BF16 tensor '" + gguf_name + "'"; return false;
        }
        std::vector<float> tmp((size_t) ne); if (!checked_convert_raw_to_f32(raw, rw->dtype, ne, tmp.data(), gguf_name, err)) return false;
        out.resize((size_t) ne * 2); auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (uint64_t i = 0; i < ne; ++i) dst[i] = f32_to_bf16_rn(tmp[(size_t) i]);
    } else out = std::move(raw);
    const size_t eb = (mt.ggml_type == kGgmlF8) ? 1 : 2;
    if (ne > (uint64_t) (std::numeric_limits<size_t>::max() / eb) || out.size() != (size_t) ne * eb) { err = "safetensors: byte size mismatch for '" + gguf_name + "'"; out.clear(); return false; }
    const int64_t rows = mt.gguf_shape.size() >= 2 ? (int64_t) mt.gguf_shape[1] : (int64_t) mt.gguf_shape[0];
    if (!apply_perm(out, rows, mt.gguf_shape.size() >= 2 ? (size_t) mt.gguf_shape[0] * eb : eb, gdn_head_dim_ > 0 ? (size_t) gdn_head_dim_ * eb : 0)) { out.clear(); return false; }
    return true;
}

bool SafetensorsDir::read_tensor_bytes(const std::string& gguf_name, std::vector<uint8_t>& out, std::string& err) const {
    if (!provider_) { err = root_ + ": no safetensors layout provider"; return false; }
    return provider_->read_tensor_bytes(*this, gguf_name, out, err);
}
bool SafetensorsDir::build_model_meta(Json& out_meta, std::vector<ModelFile::Section>& out_sections, std::string& err) const {
    if (!provider_) { err = root_ + ": no safetensors layout provider"; return false; }
    return provider_->build_pack_meta(*this, config_, out_meta, out_sections, err);
}
std::shared_ptr<VirtualGguf> SafetensorsDir::build_virtual_gguf(std::string& err) const {
    if (!provider_) { err = root_ + ": no safetensors layout provider"; return nullptr; }
    auto view = std::make_shared<VirtualGguf>(); view->no_mmap = true;
    return provider_->build_virtual_gguf(*this, config_, *view, err) ? view : nullptr;
}
TokenizerLayoutOptions SafetensorsDir::tokenizer_options() const {
    return provider_ ? provider_->tokenizer_options(*this, config_) : TokenizerLayoutOptions{};
}
}  // namespace basalt::core
