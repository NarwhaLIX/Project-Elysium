// src/core/safetensors_tiktoken.hpp - pure-host all-splits tiktoken.model synthesizer (model-agnostic).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct TiktokenVocab {
    std::vector<std::string> tokens;
    std::vector<int> types;
    std::string merges;
    std::string split_regex;
};

/// Synthesizes full-splits BPE vocab, token types, merges, and pretokenize_regex from
/// `<root_dir>/tiktoken.model` + `<root_dir>/tokenizer_config.json`.
/// `vocab_size <= 0` defaults to the base rank count.
bool load_tiktoken_vocab(const std::string& root_dir, int64_t vocab_size,
                         TiktokenVocab& out, std::string& err);

}  // namespace basalt::core
