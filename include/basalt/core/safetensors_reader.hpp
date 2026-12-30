// include/basalt/core/safetensors_reader.hpp - direct multi-shard Hugging Face .safetensors reader,
// ModelOpt manifest parser, exact host transforms, and layout-provider dispatch.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_provider.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core {

enum class StDtype : uint8_t {
    Unknown = 0,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E8M0,
    U8,
    I8,
    I32,
    U32,
    I64,
};

enum class StTransform : uint8_t {
    Identity = 0,
    NormOnePlus,      ///< 0-centered BF16 norm -> F32: 1.0f + bf16_to_f32(w)
    NegExpALog,       ///< A_log -> F32: -exp(double(w)), plus GDN value-head permute
    GdnHeads,         ///< 1D or [v_heads, ...] rows in GDN value-head order
    GdnConv,          ///< [C, 1, K] -> [C, K] F32, value channels in GDN head order
    GdnVRows,         ///< rows after 2*k_heads*head_dim in GDN value-head order
    GdnZRows,         ///< all rows in GDN value-head order
    GdnVCols,         ///< all cols in GDN value-head order
};

struct SmallShape {
    uint64_t d[4]{};
    uint8_t n = 0;
    bool empty() const { return n == 0; }
    size_t size() const { return n; }
    uint64_t operator[](size_t i) const { return d[i]; }
    const uint64_t* begin() const { return d; }
    const uint64_t* end() const { return d + n; }
    void push_back(uint64_t v) { if (n < 4) d[n++] = v; }
};

struct ShardTensor {
    int shard_idx = -1;            ///< index into SafetensorsDir::shard_paths() (-1 when metadata-only)
    uint64_t data_offset = 0;      ///< absolute byte offset inside shard file
    uint64_t nbytes = 0;
    StDtype dtype = StDtype::Unknown;
    SmallShape shape;              ///< HF row-major shape [rows, cols, ...]
};

struct RawTensorIndex {
    std::vector<std::pair<std::string_view, ShardTensor>> items;
    std::vector<uint32_t> buckets;
    static uint64_t fnv(std::string_view k) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char c : k) h = (h ^ c) * 1099511628211ull;
        return h;
    }
    void clear() { items.clear(); buckets.clear(); }
    void rehash(size_t nb) {
        size_t cap = 1024; while (cap < nb) cap <<= 1;
        buckets.assign(cap, 0u); const size_t mask = cap - 1;
        for (uint32_t i = 0; i < (uint32_t) items.size(); ++i) {
            size_t s = (size_t) fnv(items[i].first) & mask;
            while (buckets[s]) s = (s + 1) & mask;
            buckets[s] = i + 1u;
        }
    }
    void reserve(size_t n) { items.reserve(n); if (buckets.size() < n * 2) rehash(n * 2); }
    void emplace(std::string_view k, ShardTensor v) {
        if ((items.size() + 1) * 2 > buckets.size()) rehash(buckets.size() ? buckets.size() * 2 : 1024);
        const size_t mask = buckets.size() - 1; size_t s = (size_t) fnv(k) & mask;
        while (uint32_t id = buckets[s]) {
            if (items[id - 1].first == k) { items[id - 1].second = std::move(v); return; }
            s = (s + 1) & mask;
        }
        items.emplace_back(k, std::move(v)); buckets[s] = (uint32_t) items.size();
    }
    const ShardTensor* find(std::string_view k) const {
        if (buckets.empty()) return nullptr;
        const size_t mask = buckets.size() - 1; size_t s = (size_t) fnv(k) & mask;
        while (uint32_t id = buckets[s]) {
            if (items[id - 1].first == k) return &items[id - 1].second;
            s = (s + 1) & mask;
        }
        return nullptr;
    }
    size_t size() const { return items.size(); }
};

struct QuantManifest {
    std::string quant_method;
    std::string quant_algo;
    std::string kv_cache_quant_algo;
    int group_size = 0;
    bool is_mixed_precision = false;
    std::vector<std::string> exclude_modules;
    std::map<std::string, std::string> quantized_layers;   ///< layer pattern -> quant_algo
    size_t fp8_layer_count = 0;
    size_t nvfp4_layer_count = 0;
};

struct MappedTensor {
    std::string gguf_name;
    std::string hf_weight;
    std::string hf_scale;
    std::string hf_scale_2;
    bool scale_2_reciprocal = false;   ///< true for compressed-tensors weight_global_scale (ws2 = 1/g)
    uint32_t ggml_type = 0;            ///< F32=0, BF16=30, F8_E4M3=44, NVFP4_PLANES=45, NVFP4_SPLIT=47
    std::vector<uint64_t> gguf_shape;  ///< fastest dimension first
    StTransform transform = StTransform::Identity;
    bool is_scale_tensor = false;      ///< synthetic F32 `.scale` sidecar tensor
    bool unpack_fp8_to_bf16 = false;   ///< per-channel or 2D blockwise FP8 unpacked to BF16 (0-ULP vs FP64)
    bool unpack_nvfp4_to_bf16 = false; ///< small NVFP4 matrix (e.g. ModelOpt in_proj_a/b) unpacked to BF16 (0-ULP vs FP64)
};

// ---- Exact host conversion primitives (used by SafetensorsDir, layout providers, and FP64 parity tests)
float f8_e4m3_to_f32(uint8_t code);
float bf16_bits_to_f32(uint16_t bits);
uint16_t f32_to_bf16_rn(float v);
/// Exact single-round IEEE-754 FP64 -> BF16 round-to-nearest-even (0-ULP vs FP64; no intermediate float cast).
uint16_t f64_to_bf16_rn(double v);

/// Unpack FP8 E4M3FN codes to BF16 in FP64 precision (0-ULP vs FP64).
/// `scale_mode`: 0 = scalar (`scales[0]`), 1 = per-row (`scales[r]`), 2 = 2D blockwise (`scales[(r/br)*nc + c/bc]`).
void unpack_f8_e4m3_to_bf16(const uint8_t* codes, uint64_t rows, uint64_t cols, const float* scales,
                            int scale_mode, int block_r, int block_c, uint16_t* out);

/// Unpack row-major NVFP4 E2M1 codes (`[rows, cols/2]`) + UE4M3 group-16 scales (`[rows, cols/16]`) + positive
/// tensor `scale_2` to BF16 via single-round IEEE-754 FP64 -> BF16 RNE. Fails closed on null pointers, invalid
/// geometry, rows*cols overflow, non-finite/non-positive `scale_2`, UE4M3 sign/NaN bytes, or BF16 overflow to Inf/NaN.
bool unpack_nvfp4_to_bf16(const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t cols,
                          double scale_2, uint16_t* out, std::string& err);

/// Exact 0-centered BF16 norm -> F32: out[i] = 1.0f + bf16_to_f32(in[i]).
void apply_norm_one_plus_bf16_to_f32(const uint16_t* in, uint64_t n, float* out);

/// Exact HF A_log -> ssm_a: out[i] = float(-exp(double(bf16_to_f32(in[i])))).
void apply_neg_exp_alog_bf16_to_f32(const uint16_t* in, uint64_t n, float* out);

/// HF value-head index for each strided value head `j`: `(j % k_heads) * (v_heads / k_heads) + (j / k_heads)`.
std::vector<int> gdn_vhead_source_map(int v_heads, int k_heads);

/// Permute rows `[first_row, rows)` in blocks of `head_dim` rows from HF value-head order to runtime order.
void permute_gdn_rows(const uint8_t* in, uint8_t* out, int64_t rows, size_t row_bytes, int64_t first_row,
                      int v_heads, int k_heads, int head_dim);

/// Permute columns of every row in blocks of `head_col_bytes` from HF value-head order to runtime order.
void permute_gdn_cols(const uint8_t* in, uint8_t* out, int64_t rows, size_t row_bytes, size_t head_col_bytes,
                      int v_heads, int k_heads);

/// Returns true when `path` is a Hugging Face safetensors directory or `.safetensors` file.
bool is_safetensors_path(const std::string& path);

/// RAII cache of lazily opened read-only shard file descriptors (owns shard paths by value).
class ShardFdCache {
public:
    explicit ShardFdCache(std::vector<std::string> shard_paths);
    ~ShardFdCache();
    ShardFdCache(const ShardFdCache&) = delete;
    ShardFdCache& operator=(const ShardFdCache&) = delete;
    bool pread(int shard_idx, void* dst, uint64_t bytes, uint64_t offset, std::string& err);
    void close();
    size_t open_count() const;

private:
    mutable std::mutex mu_;
    std::vector<std::string> shard_paths_;
    std::vector<int> fds_;
};

class SafetensorsDir {
public:
    SafetensorsDir() = default;
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;
    SafetensorsDir(SafetensorsDir&&) = delete;
    SafetensorsDir& operator=(SafetensorsDir&&) = delete;
    bool open(const std::string& path, std::string& err);

    const std::string& root() const { return root_; }
    const std::string& arch() const { return arch_; }
    const std::string& layer_prefix() const { return prefix_; }
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }
    const Json& config() const { return config_; }
    const Json& text_config() const { const Json* tc = config_.get("text_config"); return (tc && tc->is_object()) ? *tc : config_; }
    const QuantManifest& quant() const { return quant_; }
    const SafetensorsLayoutProvider* provider() const { return provider_; }
    bool metadata_only() const { return metadata_only_; }

    int n_layers() const { return n_layers_; }
    int n_embd() const { return n_embd_; }
    int n_vocab() const { return n_vocab_; }
    int n_experts() const { return n_experts_; }
    int n_experts_used() const { return n_experts_used_; }
    int moe_ff() const { return moe_ff_; }
    int gdn_k_heads() const { return gdn_k_heads_; }
    int gdn_v_heads() const { return gdn_v_heads_; }
    int gdn_head_dim() const { return gdn_head_dim_; }
    int gdn_conv() const { return gdn_conv_; }
    bool has_mtp() const { return has_mtp_; }

    const ShardTensor* find_raw(std::string_view hf_name) const;
    const MappedTensor* find_mapped(const std::string& gguf_name) const;
    const RawTensorIndex& raw_tensors() const { return raw_tensors_; }
    const std::map<std::string, MappedTensor>& mapped_tensors() const { return mapped_tensors_; }

    /// Raw bytes of a single HF tensor (reads only that tensor's byte range from its shard).
    bool read_raw_bytes(const std::string& hf_name, std::vector<uint8_t>& out, std::string& err,
                        ShardFdCache* fd_cache = nullptr) const;

    /// Read a scalar FP32 (or BF16/F16) value from a raw HF tensor (e.g. `weight_scale_2` / `weight_global_scale`).
    bool read_raw_scalar_f32(const std::string& hf_name, float& out, std::string& err) const;

    /// Generic reader for a MappedTensor entry applying exact float/FP8/NVFP4/GDN host transforms.
    bool read_mapped_tensor(const MappedTensor& mt, std::vector<uint8_t>& out, std::string& err,
                            ShardFdCache* fd_cache = nullptr) const;

    /// Returns true with shard index and byte offset when `mt` can be streamed verbatim from disk via LoadItem.
    bool direct_shard_slice(const MappedTensor& mt, uint64_t want_bytes, int& shard_idx, uint64_t& data_offset) const;

    /// Read a canonical-named tensor via the matched layout provider.
    bool read_tensor_bytes(const std::string& gguf_name, std::vector<uint8_t>& out, std::string& err) const;

    /// Build `ModelFile::meta()`-compatible JSON plus optional eager held sections via the matched provider.
    bool build_model_meta(Json& out_meta, std::vector<ModelFile::Section>& out_sections, std::string& err) const;

    /// Build a `VirtualGguf` view (`no_mmap = true`) for `gguf_register_virtual`.
    std::shared_ptr<VirtualGguf> build_virtual_gguf(std::string& err) const;

    /// Tokenizer layout options provided by the matched layout provider.
    TokenizerLayoutOptions tokenizer_options() const;

private:
    bool parse_config_and_quant(std::string& err);
    bool scan_shards(std::string& err);

    std::string root_;
    std::string arch_;
    std::string prefix_;
    std::vector<std::string> shard_paths_;
    Json config_;
    QuantManifest quant_;
    const SafetensorsLayoutProvider* provider_ = nullptr;
    bool metadata_only_ = false;

    int n_layers_ = 0, n_embd_ = 0, n_vocab_ = 0;
    int n_experts_ = 0, n_experts_used_ = 0, moe_ff_ = 0;
    int gdn_k_heads_ = 0, gdn_v_heads_ = 0, gdn_head_dim_ = 0, gdn_conv_ = 4;
    bool has_mtp_ = false;

    std::vector<std::unique_ptr<std::string>> header_bufs_;
    RawTensorIndex raw_tensors_;
    std::map<std::string, MappedTensor> mapped_tensors_;
};

}  // namespace basalt::core
