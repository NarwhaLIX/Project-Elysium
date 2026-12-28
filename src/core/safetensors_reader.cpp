// src/core/safetensors_reader.cpp - direct multi-shard Hugging Face .safetensors reader and exact HF->Basalt transforms.
#include "basalt/core/safetensors_reader.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>

namespace basalt::core {
namespace fs = std::filesystem;

namespace {
constexpr uint32_t kGgmlF32 = 0, kGgmlBf16 = 30, kGgmlF8 = 44, kGgmlNvfp4Split = 47;
fs::path utf8_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string path_utf8(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }
std::string to_upper(std::string s) { for (char& c : s) c = (char) std::toupper((unsigned char) c); return s; }
StDtype parse_dtype(std::string_view s) {
    if (s == "F32") return StDtype::F32;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "F8_E4M3") return StDtype::F8_E4M3;
    if (s == "U8") return StDtype::U8;
    if (s == "I8") return StDtype::I8;
    if (s == "I32") return StDtype::I32;
    return s == "I64" ? StDtype::I64 : StDtype::Unknown;
}
template <class Seq>
uint64_t shape_numel(const Seq& s) {
    uint64_t n = 1;
    for (uint64_t d : s) {
        if (d == 0 || d > std::numeric_limits<uint64_t>::max() / n) return 0;
        n *= d;
    }
    return n;
}
size_t float_dtype_bytes(StDtype dt) {
    if (dt == StDtype::F32) return 4;
    if (dt == StDtype::BF16 || dt == StDtype::F16) return 2;
    return 0;
}
uint64_t ceil_div_u64(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return (a - 1) / b + 1;
}
bool read_json_file(const fs::path& p, Json& out, std::string& err) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { err = "cannot open " + path_utf8(p); return false; }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse_json(text.data(), text.size(), out, err, /*keep_all_arrays=*/true);
}
int ji(const Json& o, const char* k, int d = 0) { const Json* v = o.get(k); return v && v->is_number() ? (int) v->i64() : d; }
float jf(const Json& o, const char* k, float d = 0.0f) { const Json* v = o.get(k); return v && v->is_number() ? (float) v->num() : d; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }
MetaValue mv_u32(uint32_t v) { MetaValue m; m.type = MetaType::U32; m.u = v; return m; }
MetaValue mv_f32(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_str(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
Json j_int(uint64_t u) { Json j; j.type = Json::Type::Int; j.u = u; return j; }
Json j_flt(double f) { Json j; j.type = Json::Type::Float; j.f = f; return j; }
Json j_str(std::string s) { Json j; j.type = Json::Type::String; j.s = std::move(s); return j; }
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
    if (db == 0) {
        err = "safetensors: unsupported float dtype for '" + name + "'";
        return false;
    }
    if (n > std::numeric_limits<uint64_t>::max() / (uint64_t) db ||
        n * (uint64_t) db > (uint64_t) std::numeric_limits<size_t>::max() ||
        raw.size() != (size_t) (n * (uint64_t) db)) {
        err = "safetensors: byte size mismatch for '" + name + "'";
        return false;
    }
    if (n == 0) return true;
    convert_raw_to_f32(raw.data(), dt, n, out);
    return true;
}
bool read_weight_block_size(const Json& root, const Json& tc, int& wb_r, int& wb_c, bool& declared,
                            std::string& err) {
    declared = false;
    wb_r = wb_c = 0;
    const Json* wbs = nullptr;
    if (const Json* tqc = tc.get("quantization_config"); tqc && tqc->is_object()) {
        wbs = tqc->get("weight_block_size");
    }
    if (!wbs) {
        if (const Json* rqc = root.get("quantization_config"); rqc && rqc->is_object()) {
            wbs = rqc->get("weight_block_size");
        }
    }
    if (!wbs) return true;
    declared = true;
    if (!wbs->is_array() || wbs->items.size() != 2 || wbs->count != 2) {
        err = "safetensors: invalid quantization_config.weight_block_size";
        return false;
    }
    const Json& rj = wbs->items[0];
    const Json& cj = wbs->items[1];
    if (rj.type != Json::Type::Int || rj.neg || rj.u == 0 ||
        rj.u > (uint64_t) std::numeric_limits<int32_t>::max() ||
        cj.type != Json::Type::Int || cj.neg || cj.u == 0 ||
        cj.u > (uint64_t) std::numeric_limits<int32_t>::max()) {
        err = "safetensors: weight_block_size entries must be positive 32-bit integers";
        return false;
    }
    wb_r = (int) rj.u;
    wb_c = (int) cj.u;
    return true;
}
bool scan_st_header(const char* p, const char* e, int shard_idx, uint64_t data_base, uint64_t shard_size,
                    RawTensorIndex& out, std::string& err) {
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
                std::string_view tk, tv; if (!str(tk)) return false; ws(); if (p >= e || *p++ != ':') return false; if (!str(tv)) return false;
                out.emplace(tk, ShardTensor{}); ws(); if (p < e && *p == ',') ++p;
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
            if (shard_idx >= 0 && (data_base > shard_size || b0 > std::numeric_limits<uint64_t>::max() - data_base ||
                                   b1 > shard_size - data_base)) {
                err = "data_offsets exceed shard size"; return false;
            }
            st.data_offset = data_base + b0; st.nbytes = b1 - b0; out.emplace(name, std::move(st));
        }
        ws(); if (p < e && *p == ',') ++p;
    }
}
}  // namespace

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
void unpack_f8_e4m3_to_bf16(const uint8_t* codes, uint64_t rows, uint64_t cols, const float* scales,
                            int scale_mode, int block_r, int block_c, uint16_t* out) {
    const uint64_t ncb = (scale_mode == 2 && block_c > 0) ? (cols + (uint64_t) block_c - 1) / (uint64_t) block_c : 1;
    for (uint64_t r = 0; r < rows; ++r) {
        const uint64_t br = (scale_mode == 2 && block_r > 0) ? (r / (uint64_t) block_r) : 0;
        for (uint64_t c = 0; c < cols; ++c) {
            const double sc = scale_mode == 0 ? (double) scales[0] : scale_mode == 1 ? (double) scales[r] : (double) scales[br * ncb + c / (uint64_t) block_c];
            out[r * cols + c] = f32_to_bf16_rn((float) ((double) f8_e4m3_to_f32(codes[r * cols + c]) * sc));
        }
    }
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
    if (fs::exists(p / "config.json", ec) || fs::exists(p / "model.safetensors.index.json", ec)) return true;
    for (const auto& entry : fs::directory_iterator(p, ec)) if (entry.path().extension() == ".safetensors") return true;
    return false;
}

bool SafetensorsDir::open(const std::string& path, std::string& err) {
    root_ = path; shard_paths_.clear(); header_bufs_.clear(); raw_tensors_.clear(); mapped_tensors_.clear(); quant_ = QuantManifest{}; metadata_only_ = false;
    return parse_config_and_quant(err) && scan_shards(err) && build_mapping(err);
}

bool SafetensorsDir::parse_config_and_quant(std::string& err) {
    std::error_code ec; const fs::path p = utf8_path(root_), dir = fs::is_directory(p, ec) ? p : p.parent_path();
    if (!fs::exists(dir / "config.json", ec)) { err = root_ + ": missing config.json"; return false; }
    if (!read_json_file(dir / "config.json", config_, err)) return false;
    const Json& tc = text_config();
    std::string mt = js(tc, "model_type", js(config_, "model_type").c_str());
    if (mt.size() > 5 && mt.compare(mt.size() - 5, 5, "_text") == 0) mt.resize(mt.size() - 5);
    arch_.clear(); for (char c : mt) if (c != '_') arch_.push_back(c);
    if (arch_.empty()) arch_ = "unknown";
    n_layers_ = ji(tc, "num_hidden_layers"); n_embd_ = ji(tc, "hidden_size"); n_vocab_ = ji(tc, "vocab_size");
    n_head_ = ji(tc, "num_attention_heads"); n_kv_ = ji(tc, "num_key_value_heads"); head_dim_ = ji(tc, "head_dim", n_head_ > 0 ? n_embd_ / n_head_ : 0);
    n_experts_ = ji(tc, "num_experts"); n_experts_used_ = ji(tc, "num_experts_per_tok");
    moe_ff_ = ji(tc, "moe_intermediate_size"); shared_ff_ = ji(tc, "shared_expert_intermediate_size", moe_ff_); dense_ff_ = ji(tc, "intermediate_size", moe_ff_);
    gdn_k_heads_ = ji(tc, "linear_num_key_heads"); gdn_v_heads_ = ji(tc, "linear_num_value_heads");
    gdn_head_dim_ = ji(tc, "linear_key_head_dim", 128); gdn_conv_ = ji(tc, "linear_conv_kernel_dim", 4);
    full_attn_interval_ = ji(tc, "full_attention_interval", 4); context_length_ = ji(tc, "max_position_embeddings", 262144);
    rms_eps_ = jf(tc, "rms_norm_eps", 1e-6f); rope_theta_ = jf(tc, "rope_theta", 1e7f); partial_rotary_ = jf(tc, "partial_rotary_factor", 0.25f);
    if (const Json* rp = tc.get("rope_parameters"); rp && rp->is_object()) {
        rope_theta_ = jf(*rp, "rope_theta", rope_theta_); partial_rotary_ = jf(*rp, "partial_rotary_factor", partial_rotary_);
        if (const Json* ms = rp->get("mrope_section"); ms && ms->is_array() && ms->items.size() >= 3) for (int i = 0; i < 3; ++i) mrope_section_[i] = (int) ms->items[(size_t) i].i64();
    }
    const int rot_half = (int) std::lround((double) head_dim_ * partial_rotary_) / 2;
    if (mrope_section_[0] + mrope_section_[1] + mrope_section_[2] != rot_half) { mrope_section_[0] = rot_half; mrope_section_[1] = mrope_section_[2] = 0; }
    layer_types_.clear();
    if (const Json* lt = tc.get("layer_types"); lt && lt->is_array()) for (const Json& x : lt->items) layer_types_.push_back(x.s);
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
    if (&tc != &config_) {
        if (const Json* tqc = tc.get("quantization_config")) ingest_quant(*tqc);
    }
    if (fs::exists(dir / "hf_quant_config.json", ec)) { Json hq; if (!read_json_file(dir / "hf_quant_config.json", hq, err)) return false; ingest_quant(hq.get("quantization") ? *hq.get("quantization") : hq); }
    quant_.is_mixed_precision = (to_upper(quant_.quant_algo) == "MIXED_PRECISION");
    return true;
}

bool SafetensorsDir::scan_shards(std::string& err) {
    std::error_code ec; const fs::path p = utf8_path(root_), dir = fs::is_directory(p, ec) ? p : p.parent_path();
    std::vector<fs::path> candidates;
    if (!fs::is_directory(p, ec)) candidates.push_back(p);
    else { for (const auto& e : fs::directory_iterator(dir, ec)) if (e.path().extension() == ".safetensors") candidates.push_back(e.path()); std::sort(candidates.begin(), candidates.end()); }
    if (candidates.empty()) {
        std::ifstream f(dir / "model.safetensors.index.json", std::ios::binary | std::ios::ate);
        if (!f) { err = root_ + ": no .safetensors files or index found"; return false; }
        const std::streamoff sz = f.tellg(); f.seekg(0);
        auto txt = std::make_unique<std::string>(sz > 0 ? (size_t) sz : 0, '\0');
        if (sz > 0 && !f.read(txt->data(), sz)) { err = root_ + ": failed to read index"; return false; }
        metadata_only_ = true; raw_tensors_.reserve(163840);
        header_bufs_.push_back(std::move(txt)); const std::string& tb = *header_bufs_.back();
        if (!scan_st_header(tb.data(), tb.data() + tb.size(), -1, 0, 0, raw_tensors_, err) || raw_tensors_.size() == 0) { raw_tensors_.clear(); if (err.empty()) err = root_ + ": empty weight_map"; return false; }
        return true;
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
        if (!scan_st_header(hb.data(), hb.data() + hb.size(), idx, 8 + hlen, shard_size, raw_tensors_, err)) { raw_tensors_.clear(); err = sp_str + ": " + err; return false; }
    }
    return true;
}

void SafetensorsDir::map_norm_or_vec(const std::string& gguf_name, const std::string& hf_name, uint32_t ggml_type,
                                     StTransform tr, std::vector<uint64_t> fallback_shape) {
    const ShardTensor* raw = find_raw(hf_name); if (!raw) return;
    MappedTensor m{gguf_name, hf_name, "", "", false, ggml_type, {}, tr, false, false};
    if (!raw->shape.empty()) {
        if (tr == StTransform::GdnConv && raw->shape.size() == 3) m.gguf_shape = {raw->shape[2], raw->shape[0]};
        else for (size_t i = raw->shape.size(); i-- > 0;) m.gguf_shape.push_back(raw->shape[i]);
    } else m.gguf_shape = std::move(fallback_shape);
    mapped_tensors_[gguf_name] = std::move(m);
}

void SafetensorsDir::map_projection(const std::string& gguf_base, const std::string& hf_base, StTransform tr,
                                    uint64_t fallback_rows, uint64_t fallback_cols) {
    std::string w_key = hf_base + ".weight";
    if (!find_raw(w_key) && find_raw(hf_base + ".weight_packed")) w_key = hf_base + ".weight_packed";
    const ShardTensor* rw = find_raw(w_key); if (!rw) return;
    const std::string sc_key = hf_base + ".weight_scale", sc_inv_key = hf_base + ".weight_scale_inv";
    const std::string sc2_key = hf_base + ".weight_scale_2", gs_key = hf_base + ".weight_global_scale";
    const ShardTensor *rsc = find_raw(sc_key), *rsc_inv = find_raw(sc_inv_key), *rsc2 = find_raw(sc2_key), *rgs = find_raw(gs_key);
    MappedTensor m{gguf_base + ".weight", w_key, "", "", false, kGgmlBf16, {}, tr, false, false};
    uint64_t rows = rw->shape.size() == 2 ? rw->shape[0] : fallback_rows, cols = rw->shape.size() == 2 ? rw->shape[1] : fallback_cols;
    const bool is_nvfp4 = (rw->dtype == StDtype::U8) || (metadata_only_ && rsc && (rsc2 || rgs));
    const bool is_fp8 = (rw->dtype == StDtype::F8_E4M3) || (metadata_only_ && !is_nvfp4 && (rsc || rsc_inv));
    if (is_nvfp4) {
        if (rw->shape.size() == 2) cols = rw->shape[1] * 2;
        m.ggml_type = kGgmlNvfp4Split; m.hf_scale = sc_key; m.hf_scale_2 = rsc2 ? sc2_key : gs_key;
        m.scale_2_reciprocal = (!rsc2 && rgs != nullptr); m.gguf_shape = {cols, rows};
        mapped_tensors_[m.gguf_name] = m;
        mapped_tensors_[gguf_base + ".scale"] = {gguf_base + ".scale", m.hf_scale_2, "", "", m.scale_2_reciprocal, kGgmlF32, {1}, StTransform::Identity, true, false};
        return;
    }
    if (is_fp8) {
        const ShardTensor* s = rsc ? rsc : rsc_inv;
        const uint64_t s_numel = s ? shape_numel(s->shape) : 1ull;
        const bool is_scalar = !s || (s_numel == 1ull);
        const bool is_per_row =
            s && rows > 0 &&
            ((s->shape.size() == 1 && s->shape[0] == rows) ||
             (s->shape.size() == 2 && s->shape[0] == rows && s->shape[1] == 1));
        m.hf_scale = rsc ? sc_key : (rsc_inv ? sc_inv_key : "");
        m.gguf_shape = {cols, rows};
        if ((is_scalar && gguf_base != "token_embd") || (gguf_base == "output" && is_per_row)) {
            m.ggml_type = kGgmlF8;
            mapped_tensors_[m.gguf_name] = m;
            if (s) {
                mapped_tensors_[gguf_base + ".scale"] = {gguf_base + ".scale", m.hf_scale, "", "", false, kGgmlF32,
                                                         {is_scalar ? 1ull : rows}, StTransform::Identity, true, false};
            }
        } else {
            m.ggml_type = kGgmlBf16;
            m.unpack_fp8_to_bf16 = true;
            mapped_tensors_[m.gguf_name] = std::move(m);
        }
        return;
    }
    m.gguf_shape = {cols, rows}; mapped_tensors_[m.gguf_name] = std::move(m);
}

bool SafetensorsDir::build_mapping(std::string&) {
    prefix_ = find_raw("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    has_mtp_ = find_raw("mtp.fc.weight") != nullptr;
    const uint64_t H = (uint64_t) n_embd_, AQ = (uint64_t) n_head_ * head_dim_, KV = (uint64_t) n_kv_ * head_dim_;
    const uint64_t VD = (uint64_t) gdn_v_heads_ * gdn_head_dim_, C = 2ull * gdn_k_heads_ * gdn_head_dim_ + VD, FF = (uint64_t) (n_experts_ > 0 ? shared_ff_ : dense_ff_);
    map_projection("token_embd", prefix_ + "embed_tokens", StTransform::Identity, (uint64_t) n_vocab_, H);
    const std::string out_src = (find_raw("lm_head.weight") || find_raw("lm_head.weight_packed")) ? "lm_head" : (prefix_ + "embed_tokens");
    map_projection("output", out_src, StTransform::Identity, (uint64_t) n_vocab_, H);
    map_norm_or_vec("output_norm.weight", prefix_ + "norm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
    auto map_block = [&](const std::string& gp, const std::string& hp, bool is_gdn) {
        map_norm_or_vec(gp + "attn_norm.weight", hp + "input_layernorm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
        map_norm_or_vec(gp + "post_attention_norm.weight", hp + "post_attention_layernorm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
        if (is_gdn) {
            map_projection(gp + "attn_qkv", hp + "linear_attn.in_proj_qkv", StTransform::GdnVRows, C, H);
            map_projection(gp + "attn_gate", hp + "linear_attn.in_proj_z", StTransform::GdnZRows, VD, H);
            map_projection(gp + "ssm_out", hp + "linear_attn.out_proj", StTransform::GdnVCols, H, VD);
            map_norm_or_vec(gp + "ssm_alpha.weight", hp + "linear_attn.in_proj_a.weight", kGgmlBf16, StTransform::GdnHeads, {H, (uint64_t) gdn_v_heads_});
            map_norm_or_vec(gp + "ssm_beta.weight", hp + "linear_attn.in_proj_b.weight", kGgmlBf16, StTransform::GdnHeads, {H, (uint64_t) gdn_v_heads_});
            map_norm_or_vec(gp + "ssm_a", hp + "linear_attn.A_log", kGgmlF32, StTransform::NegExpALog, {(uint64_t) gdn_v_heads_});
            map_norm_or_vec(gp + "ssm_dt.bias", hp + "linear_attn.dt_bias", kGgmlF32, StTransform::GdnHeads, {(uint64_t) gdn_v_heads_});
            map_norm_or_vec(gp + "ssm_conv1d.weight", hp + "linear_attn.conv1d.weight", kGgmlF32, StTransform::GdnConv, {(uint64_t) gdn_conv_, C});
            map_norm_or_vec(gp + "ssm_norm.weight", hp + "linear_attn.norm.weight", kGgmlF32, StTransform::Identity, {(uint64_t) gdn_head_dim_});
        } else {
            map_norm_or_vec(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight", kGgmlF32, StTransform::NormOnePlus, {(uint64_t) head_dim_});
            map_norm_or_vec(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight", kGgmlF32, StTransform::NormOnePlus, {(uint64_t) head_dim_});
            map_projection(gp + "attn_q", hp + "self_attn.q_proj", StTransform::Identity, 2 * AQ, H);
            map_projection(gp + "attn_k", hp + "self_attn.k_proj", StTransform::Identity, KV, H);
            map_projection(gp + "attn_v", hp + "self_attn.v_proj", StTransform::Identity, KV, H);
            map_projection(gp + "attn_output", hp + "self_attn.o_proj", StTransform::Identity, H, AQ);
        }
        if (n_experts_ > 0) {
            map_norm_or_vec(gp + "ffn_gate_inp.weight", hp + "mlp.gate.weight", kGgmlBf16, StTransform::Identity, {H, (uint64_t) n_experts_});
            map_norm_or_vec(gp + "ffn_gate_inp_shexp.weight", hp + "mlp.shared_expert_gate.weight", kGgmlBf16, StTransform::Identity, {H, 1});
            map_projection(gp + "ffn_gate_shexp", hp + "mlp.shared_expert.gate_proj", StTransform::Identity, FF, H);
            map_projection(gp + "ffn_up_shexp", hp + "mlp.shared_expert.up_proj", StTransform::Identity, FF, H);
            map_projection(gp + "ffn_down_shexp", hp + "mlp.shared_expert.down_proj", StTransform::Identity, H, FF);
        } else {
            map_projection(gp + "ffn_gate", hp + "mlp.gate_proj", StTransform::Identity, FF, H);
            map_projection(gp + "ffn_up", hp + "mlp.up_proj", StTransform::Identity, FF, H);
            map_projection(gp + "ffn_down", hp + "mlp.down_proj", StTransform::Identity, H, FF);
        }
    };
    for (int l = 0; l < n_layers_; ++l) {
        const bool is_gdn = ((size_t) l < layer_types_.size()) ? (layer_types_[(size_t) l] == "linear_attention")
                                                               : (gdn_v_heads_ > 0 && ((l + 1) % full_attn_interval_ != 0));
        map_block("blk." + std::to_string(l) + ".", prefix_ + "layers." + std::to_string(l) + ".", is_gdn);
    }
    if (has_mtp_) {
        map_projection("mtp.fc", "mtp.fc", StTransform::Identity, H, 2 * H);
        map_norm_or_vec("mtp.norm.weight", "mtp.norm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
        map_norm_or_vec("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", kGgmlF32, StTransform::NormOnePlus, {H});
        map_norm_or_vec("mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", kGgmlF32, StTransform::NormOnePlus, {H});
        map_block("mtp.", "mtp.layers.0.", false);
    }
    return true;
}

const ShardTensor* SafetensorsDir::find_raw(std::string_view hf_name) const { return raw_tensors_.find(hf_name); }
const MappedTensor* SafetensorsDir::find_mapped(const std::string& gguf_name) const { const auto it = mapped_tensors_.find(gguf_name); return it == mapped_tensors_.end() ? nullptr : &it->second; }

bool SafetensorsDir::read_raw_bytes(const std::string& hf_name, std::vector<uint8_t>& out, std::string& err) const {
    const ShardTensor* st = find_raw(hf_name);
    if (!st || st->shard_idx < 0 || (size_t) st->shard_idx >= shard_paths_.size()) { err = "safetensors: '" + hf_name + "' unavailable"; return false; }
    out.resize((size_t) st->nbytes); if (st->nbytes == 0) return true;
    const int fd = platform::open_fd_utf8(shard_paths_[(size_t) st->shard_idx]);
    if (fd < 0) { err = "cannot open shard " + shard_paths_[(size_t) st->shard_idx]; return false; }
    const bool ok = platform::pread_all(fd, out.data(), st->nbytes, st->data_offset);
    platform::close_fd(fd);
    if (!ok) err = "short read for tensor '" + hf_name + "'";
    return ok;
}
bool SafetensorsDir::read_raw_scalar_f32(const std::string& hf_name, float& out, std::string& err) const {
    const ShardTensor* st = find_raw(hf_name);
    if (!st) {
        err = "safetensors: missing scalar '" + hf_name + "'";
        return false;
    }
    const size_t db = float_dtype_bytes(st->dtype);
    if (db == 0 || shape_numel(st->shape) != 1ull || st->nbytes != db) {
        err = "safetensors: invalid scalar tensor '" + hf_name + "'";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_raw_bytes(hf_name, raw, err)) return false;
    return checked_convert_raw_to_f32(raw, st->dtype, 1, &out, hf_name, err);
}

bool SafetensorsDir::read_tensor_bytes(const std::string& gguf_name, std::vector<uint8_t>& out, std::string& err) const {
    const MappedTensor* mt = find_mapped(gguf_name);
    if (!mt) {
        err = "safetensors: unmapped tensor '" + gguf_name + "'";
        return false;
    }
    if (mt->is_scale_tensor) {
        const ShardTensor* st = find_raw(mt->hf_weight);
        if (!st) {
            err = "safetensors: missing scale tensor '" + mt->hf_weight + "'";
            return false;
        }
        const uint64_t n = mt->gguf_shape.empty() ? 0ull : shape_numel(mt->gguf_shape);
        const size_t db = float_dtype_bytes(st->dtype);
        if (n == 0 || n > (uint64_t) (std::numeric_limits<size_t>::max() / 4) ||
            db == 0 || n > std::numeric_limits<uint64_t>::max() / (uint64_t) db ||
            st->nbytes != n * (uint64_t) db) {
            err = "safetensors: invalid scale tensor '" + gguf_name + "'";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!read_raw_bytes(mt->hf_weight, raw, err)) return false;
        out.resize((size_t) n * 4);
        float* dst = reinterpret_cast<float*>(out.data());
        if (!checked_convert_raw_to_f32(raw, st->dtype, n, dst, gguf_name, err)) return false;
        if (mt->scale_2_reciprocal) {
            for (uint64_t i = 0; i < n; ++i) dst[i] = dst[i] != 0.0f ? (float) (1.0 / (double) dst[i]) : 0.0f;
        }
        return true;
    }
    const int64_t first_v = 2ll * gdn_k_heads_ * gdn_head_dim_;
    auto apply_perm = [&](std::vector<uint8_t>& buf, int64_t rows, size_t row_bytes, size_t head_col_bytes) {
        if (mt->transform == StTransform::Identity || mt->transform == StTransform::NormOnePlus) return;
        std::vector<uint8_t> tmp(buf.size());
        if (mt->transform == StTransform::GdnHeads || mt->transform == StTransform::NegExpALog) permute_gdn_rows(buf.data(), tmp.data(), rows, row_bytes, 0, gdn_v_heads_, gdn_k_heads_, 1);
        else if (mt->transform == StTransform::GdnConv || mt->transform == StTransform::GdnVRows) permute_gdn_rows(buf.data(), tmp.data(), rows, row_bytes, first_v, gdn_v_heads_, gdn_k_heads_, gdn_head_dim_);
        else if (mt->transform == StTransform::GdnZRows) permute_gdn_rows(buf.data(), tmp.data(), rows, row_bytes, 0, gdn_v_heads_, gdn_k_heads_, gdn_head_dim_);
        else if (mt->transform == StTransform::GdnVCols) permute_gdn_cols(buf.data(), tmp.data(), rows, row_bytes, head_col_bytes, gdn_v_heads_, gdn_k_heads_);
        buf.swap(tmp);
    };
    if (mt->ggml_type == kGgmlNvfp4Split) {
        std::vector<uint8_t> codes, scales;
        if (!read_raw_bytes(mt->hf_weight, codes, err) || !read_raw_bytes(mt->hf_scale, scales, err)) return false;
        const int64_t cols = (int64_t) mt->gguf_shape[0], rows = (int64_t) mt->gguf_shape[1];
        apply_perm(codes, rows, (size_t) cols / 2, (size_t) gdn_head_dim_ / 2);
        apply_perm(scales, rows, (size_t) cols / 16, (size_t) gdn_head_dim_ / 16);
        out.resize(codes.size() + scales.size());
        std::memcpy(out.data(), codes.data(), codes.size());
        std::memcpy(out.data() + codes.size(), scales.data(), scales.size());
        return true;
    }
    const ShardTensor* rw = find_raw(mt->hf_weight);
    if (!rw) {
        err = "safetensors: missing tensor '" + mt->hf_weight + "'";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!read_raw_bytes(mt->hf_weight, raw, err)) return false;
    if (mt->unpack_fp8_to_bf16) {
        if (mt->gguf_shape.size() < 2) {
            err = "safetensors: invalid FP8 tensor shape for '" + gguf_name + "'";
            return false;
        }
        const uint64_t cols = mt->gguf_shape[0], rows = mt->gguf_shape[1];
        if (rows == 0 || cols == 0 ||
            rows > (uint64_t) (std::numeric_limits<size_t>::max() / 2) ||
            cols > (uint64_t) (std::numeric_limits<size_t>::max() / 2) / rows ||
            raw.size() != (size_t) (rows * cols)) {
            err = "safetensors: invalid FP8 tensor size for '" + gguf_name + "'";
            return false;
        }
        float unit = 1.0f;
        std::vector<float> sf;
        const float* sc_ptr = &unit;
        int scale_mode = 0, block_r = 1, block_c = 1;
        if (!mt->hf_scale.empty()) {
            const ShardTensor* rs = find_raw(mt->hf_scale);
            if (!rs) {
                err = "safetensors: missing FP8 scale '" + mt->hf_scale + "'";
                return false;
            }
            const uint64_t sn = shape_numel(rs->shape);
            const size_t sdb = float_dtype_bytes(rs->dtype);
            if (sn == 0 || sn > (uint64_t) (std::numeric_limits<size_t>::max() / sizeof(float)) ||
                sdb == 0 || sn > std::numeric_limits<uint64_t>::max() / (uint64_t) sdb ||
                rs->nbytes != sn * (uint64_t) sdb) {
                err = "safetensors: invalid FP8 scale tensor '" + mt->hf_scale + "'";
                return false;
            }
            std::vector<uint8_t> sraw;
            if (!read_raw_bytes(mt->hf_scale, sraw, err)) return false;
            sf.resize((size_t) sn);
            if (!checked_convert_raw_to_f32(sraw, rs->dtype, sn, sf.data(), mt->hf_scale, err)) return false;
            sc_ptr = sf.data();
            if (sn == 1) {
                scale_mode = 0;
                block_r = 1;
                block_c = 1;
            } else if ((rs->shape.size() == 1 && rs->shape[0] == rows) ||
                       (rs->shape.size() == 2 && rs->shape[0] == rows && rs->shape[1] == 1)) {
                scale_mode = 1;
                block_r = 1;
                block_c = 1;
            } else if (rs->shape.size() == 2 && rs->shape[0] == 1 && rs->shape[1] == cols &&
                       rows <= (uint64_t) std::numeric_limits<int32_t>::max()) {
                scale_mode = 2;
                block_r = (int) rows;
                block_c = 1;
            } else if (rs->shape.size() == 2 && rs->shape[0] <= rows && rs->shape[1] <= cols) {
                const uint64_t sr = rs->shape[0], sc = rs->shape[1];
                int wb_r = 0, wb_c = 0;
                bool declared = false;
                if (!read_weight_block_size(config_, text_config(), wb_r, wb_c, declared, err)) return false;
                if (declared) {
                    if (ceil_div_u64(rows, (uint64_t) wb_r) != sr || ceil_div_u64(cols, (uint64_t) wb_c) != sc) {
                        err = "safetensors: FP8 scale shape mismatches weight_block_size for '" + gguf_name + "'";
                        return false;
                    }
                    block_r = wb_r;
                    block_c = wb_c;
                } else {
                    if (rows % sr != 0 || cols % sc != 0) {
                        err = "safetensors: non-divisible FP8 block scale without weight_block_size for '" + gguf_name + "'";
                        return false;
                    }
                    const uint64_t br = rows / sr, bc = cols / sc;
                    if (br > (uint64_t) std::numeric_limits<int32_t>::max() ||
                        bc > (uint64_t) std::numeric_limits<int32_t>::max()) {
                        err = "safetensors: FP8 block size out of range for '" + gguf_name + "'";
                        return false;
                    }
                    block_r = (int) br;
                    block_c = (int) bc;
                }
                scale_mode = 2;
            } else {
                err = "safetensors: unsupported FP8 scale shape for '" + gguf_name + "'";
                return false;
            }
        }
        out.resize((size_t) (rows * cols) * 2);
        unpack_f8_e4m3_to_bf16(raw.data(), rows, cols, sc_ptr, scale_mode, block_r, block_c,
                               reinterpret_cast<uint16_t*>(out.data()));
        apply_perm(out, (int64_t) rows, (size_t) cols * 2, (size_t) gdn_head_dim_ * 2);
        return true;
    }
    if (mt->ggml_type == kGgmlF32) {
        const uint64_t n = mt->gguf_shape.empty() ? 0ull : shape_numel(mt->gguf_shape);
        const size_t db = float_dtype_bytes(rw->dtype);
        if (n == 0 || n > (uint64_t) (std::numeric_limits<size_t>::max() / 4) ||
            db == 0 || n > std::numeric_limits<uint64_t>::max() / (uint64_t) db ||
            rw->nbytes != n * (uint64_t) db || raw.size() != (size_t) (n * (uint64_t) db)) {
            err = "safetensors: invalid F32 source tensor '" + gguf_name + "'";
            return false;
        }
        out.resize((size_t) n * 4);
        float* dst = reinterpret_cast<float*>(out.data());
        if (mt->transform == StTransform::NormOnePlus && rw->dtype == StDtype::BF16) {
            apply_norm_one_plus_bf16_to_f32(reinterpret_cast<const uint16_t*>(raw.data()), n, dst);
        } else if (mt->transform == StTransform::NegExpALog && rw->dtype == StDtype::BF16) {
            apply_neg_exp_alog_bf16_to_f32(reinterpret_cast<const uint16_t*>(raw.data()), n, dst);
        } else {
            if (!checked_convert_raw_to_f32(raw, rw->dtype, n, dst, gguf_name, err)) return false;
            if (mt->transform == StTransform::NormOnePlus) {
                for (uint64_t i = 0; i < n; ++i) dst[i] += 1.0f;
            } else if (mt->transform == StTransform::NegExpALog) {
                for (uint64_t i = 0; i < n; ++i) dst[i] = (float) (-std::exp((double) dst[i]));
            }
        }
        const int64_t rows = mt->gguf_shape.size() >= 2 ? (int64_t) mt->gguf_shape[1] : (int64_t) mt->gguf_shape[0];
        apply_perm(out, rows, mt->gguf_shape.size() >= 2 ? (size_t) mt->gguf_shape[0] * 4 : 4, (size_t) gdn_head_dim_ * 4);
        return true;
    }
    const uint64_t ne = mt->gguf_shape.empty() ? 0ull : shape_numel(mt->gguf_shape);
    if (ne == 0) {
        err = "safetensors: invalid shape for '" + gguf_name + "'";
        return false;
    }
    if (mt->ggml_type == kGgmlBf16 && rw->dtype != StDtype::BF16) {
        const size_t rdb = (rw->dtype == StDtype::F32) ? 4u : (rw->dtype == StDtype::F16 ? 2u : 0u);
        if (rdb == 0 || ne > (uint64_t) (std::numeric_limits<size_t>::max() / 4) ||
            raw.size() != (size_t) ne * rdb) {
            err = "safetensors: invalid dtype/size for BF16 tensor '" + gguf_name + "'";
            return false;
        }
        std::vector<float> tmp((size_t) ne);
        if (!checked_convert_raw_to_f32(raw, rw->dtype, ne, tmp.data(), gguf_name, err)) return false;
        out.resize((size_t) ne * 2);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (uint64_t i = 0; i < ne; ++i) dst[i] = f32_to_bf16_rn(tmp[(size_t) i]);
    } else {
        out = std::move(raw);
    }
    const size_t eb = (mt->ggml_type == kGgmlF8) ? 1 : 2;
    if (ne > (uint64_t) (std::numeric_limits<size_t>::max() / eb) || out.size() != (size_t) ne * eb) {
        err = "safetensors: byte size mismatch for '" + gguf_name + "'";
        return false;
    }
    const int64_t rows = mt->gguf_shape.size() >= 2 ? (int64_t) mt->gguf_shape[1] : (int64_t) mt->gguf_shape[0];
    apply_perm(out, rows, mt->gguf_shape.size() >= 2 ? (size_t) mt->gguf_shape[0] * eb : eb, (size_t) gdn_head_dim_ * eb);
    return true;
}

void SafetensorsDir::build_model_meta(Json& out) const {
    std::string err; auto view = build_virtual_gguf(err);
    out = Json{}; out.type = Json::Type::Object; Json kv; kv.type = Json::Type::Object;
    for (const auto& [k, v] : view->meta) {
        if (v.type == MetaType::STRING) kv.members[k] = j_str(v.s);
        else if (v.type == MetaType::F32 || v.type == MetaType::F64) kv.members[k] = j_flt(v.f);
        else if (v.type == MetaType::ARRAY) { Json arr; arr.type = Json::Type::Array; arr.count = v.count; for (const auto& it : v.items) arr.items.push_back(it.type == MetaType::STRING ? j_str(it.s) : j_int(it.u)); kv.members[k] = std::move(arr); }
        else kv.members[k] = j_int(v.u);
    }
    out.members["gguf_kv"] = std::move(kv); Json tensors; tensors.type = Json::Type::Object;
    for (const auto& [name, mt] : mapped_tensors_) {
        Json tj; tj.type = Json::Type::Object; tj.members["type_id"] = j_int(mt.ggml_type); tj.members["offset"] = j_int(0);
        Json sh; sh.type = Json::Type::Array; for (uint64_t d : mt.gguf_shape) sh.items.push_back(j_int(d)); sh.count = sh.items.size();
        tj.members["shape"] = std::move(sh); tensors.members[name] = std::move(tj);
    }
    out.members["tensors"] = std::move(tensors);
}

std::shared_ptr<VirtualGguf> SafetensorsDir::build_virtual_gguf(std::string&) const {
    auto view = std::make_shared<VirtualGguf>(); view->no_mmap = true;
    const std::string a = arch_ + "."; auto& M = view->meta;
    M["general.architecture"] = mv_str(arch_); M[a + "block_count"] = mv_u32((uint32_t) n_layers_);
    M[a + "embedding_length"] = mv_u32((uint32_t) n_embd_); M[a + "context_length"] = mv_u32((uint32_t) context_length_);
    M[a + "attention.head_count"] = mv_u32((uint32_t) n_head_); M[a + "attention.head_count_kv"] = mv_u32((uint32_t) n_kv_);
    M[a + "attention.key_length"] = mv_u32((uint32_t) head_dim_); M[a + "attention.value_length"] = mv_u32((uint32_t) head_dim_);
    M[a + "attention.layer_norm_rms_epsilon"] = mv_f32(rms_eps_); M[a + "rope.freq_base"] = mv_f32(rope_theta_);
    M[a + "rope.dimension_count"] = mv_u32((uint32_t) std::lround((double) head_dim_ * partial_rotary_)); M[a + "full_attention_interval"] = mv_u32((uint32_t) full_attn_interval_);
    MetaValue secs; secs.type = MetaType::ARRAY; secs.elem = MetaType::U32; secs.count = 3; for (int i = 0; i < 3; ++i) secs.items.push_back(mv_u32((uint32_t) mrope_section_[i])); M[a + "rope.dimension_sections"] = std::move(secs);
    MetaValue toks; toks.type = MetaType::ARRAY; toks.elem = MetaType::STRING; toks.count = (uint64_t) n_vocab_; M["tokenizer.ggml.tokens"] = std::move(toks);
    if ((int) layer_types_.size() == n_layers_) { MetaValue rec; rec.type = MetaType::ARRAY; rec.elem = MetaType::U32; rec.count = (uint64_t) n_layers_; for (const std::string& lt : layer_types_) rec.items.push_back(mv_u32(lt == "linear_attention" ? 1u : 0u)); M[a + "attention.recurrent_layers"] = std::move(rec); }
    if (gdn_v_heads_ > 0) { M[a + "ssm.conv_kernel"] = mv_u32((uint32_t) gdn_conv_); M[a + "ssm.state_size"] = mv_u32((uint32_t) gdn_head_dim_); M[a + "ssm.group_count"] = mv_u32((uint32_t) gdn_k_heads_); M[a + "ssm.time_step_rank"] = mv_u32((uint32_t) gdn_v_heads_); M[a + "ssm.inner_size"] = mv_u32((uint32_t) (gdn_v_heads_ * gdn_head_dim_)); }
    if (n_experts_ > 0) { M[a + "expert_count"] = mv_u32((uint32_t) n_experts_); M[a + "expert_used_count"] = mv_u32((uint32_t) n_experts_used_); M[a + "expert_feed_forward_length"] = mv_u32((uint32_t) moe_ff_); M[a + "expert_shared_feed_forward_length"] = mv_u32((uint32_t) shared_ff_); }
    else M[a + "feed_forward_length"] = mv_u32((uint32_t) dense_ff_);
    for (const auto& [name, mt] : mapped_tensors_) view->tensors.push_back(TensorInfo{name, mt.gguf_shape, mt.ggml_type, 0});
    return view;
}
}  // namespace basalt::core
