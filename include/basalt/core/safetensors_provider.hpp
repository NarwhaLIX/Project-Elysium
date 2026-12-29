// include/basalt/core/safetensors_provider.hpp - model-agnostic plugin registry for direct HF .safetensors layouts.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

class SafetensorsDir;
struct MappedTensor;

struct DirSummary {
    std::string arch;        ///< canonical architecture id (defaults to provider->arch() if empty)
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_experts = 0;
    int64_t n_experts_used = 0;
    int64_t moe_ff = 0;
    int gdn_k_heads = 0;
    int gdn_v_heads = 0;
    int gdn_head_dim = 0;
    int gdn_conv = 4;
    bool has_mtp = false;
    std::string layer_prefix;
    std::map<std::string, MappedTensor> mapped_tensors;
};

struct TokenizerLayoutOptions {
    std::string pre;                     ///< pre-tokenizer name written into tokenizer/tokenizer.json
    std::string ignore_merges_pre;       ///< if non-empty, promotes `pre` when ignore_merges=true or tiktoken synthesized
    std::string expected_split_regex;    ///< validated against tokenizer.json Split regex (empty = skip)
    bool allow_ignore_merges = false;    ///< honor model.ignore_merges == true
    bool angle_pipe_specials = true;     ///< mark <|...|> added tokens as CONTROL (false = use added.special only)
    bool sentencepiece_respell = false;  ///< respell U+2581 tokens into byte alphabet and mark <0xNN> as BYTE
    bool fullwidth_specials = false;     ///< mark full-width pipe-delimited added tokens as CONTROL
    bool tiktoken_fallback = false;      ///< synthesize BPE from tiktoken.model when tokenizer.json absent
    bool compat_subdir_fallback = false; ///< fall back to tokenizer-compat/tokenizer.json if root file absent
    int64_t unpadded_vocab_size = 0;     ///< >0 truncates vocab to unpadded size; 0 uses config vocab_size
};

struct SafetensorsLayoutProvider {
    virtual ~SafetensorsLayoutProvider() = default;
    virtual const char* arch() const = 0;

    enum class Match { No, Yes, Reject };
    virtual Match match_config(const Json& config_json, const SafetensorsDir& dir, std::string& err) const = 0;

    /// Populates DirSummary (preserving SafetensorsDir geometry & tensor-map accessors).
    virtual bool populate_dir(const SafetensorsDir& dir, const Json& config_json,
                              DirSummary& out, std::string& err) const = 0;

    /// Populates pack meta and optional eager in-memory sections via existing ModelFile::Section::held.
    /// Providers without eager sections append nothing; tokenizer/* sections remain lazy.
    virtual bool build_pack_meta(const SafetensorsDir& dir, const Json& config_json,
                                 Json& out_meta, std::vector<ModelFile::Section>& out_sections,
                                 std::string& err) const = 0;

    /// Builds VirtualGguf with exact GGUF MetaTypes.
    virtual bool build_virtual_gguf(const SafetensorsDir& dir, const Json& config_json,
                                    basalt::VirtualGguf& out, std::string& err) const = 0;

    virtual TokenizerLayoutOptions tokenizer_options(const SafetensorsDir& dir,
                                                     const Json& config_json) const = 0;

    /// Optional canonical-name tensor byte reader.
    virtual bool read_tensor_bytes(const SafetensorsDir& dir, const std::string& canonical_name,
                                   std::vector<uint8_t>& out, std::string& err) const {
        (void) dir;
        (void) canonical_name;
        (void) out;
        err = "unsupported tensor read";
        return false;
    }
};

/// Registers a safetensors layout provider (idempotent by arch(); thread-safe).
void register_safetensors_provider(std::unique_ptr<SafetensorsLayoutProvider> provider);

/// Finds the provider matching `config_json` / `dir`.
/// Returns nullptr with `err` populated on Match::Reject or when no registered provider matches.
const SafetensorsLayoutProvider* find_safetensors_provider(const Json& config_json,
                                                           const SafetensorsDir& dir,
                                                           std::string& err);

}  // namespace basalt::core
