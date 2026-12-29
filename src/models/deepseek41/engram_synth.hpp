// src/models/deepseek41/engram_synth.hpp - bit-exact portable C++20 DeepSeek-V4.1 Engram hash synthesis.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::models::deepseek41 {

/// Synthesizes flattened per-(layer, order, head) prime bucket sizes and prefix-sum offsets,
/// tracking a single global `seen` set across all layers/orders/heads and asserting per-layer sums.
bool synthesize_engram_primes(const std::vector<uint64_t>& expected_num_embeddings, int max_ngram, int n_heads,
                              uint64_t vocab_size, std::vector<uint64_t>& out_sizes,
                              std::vector<uint64_t>& out_offsets, std::string& err);

/// Synthesizes odd Engram hash multipliers matching NumPy PCG64 default_rng(10007 * layer).integers(0, bound) * 2 + 1.
std::vector<uint64_t> synthesize_engram_multipliers(const std::vector<int>& layer_ids, int max_ngram,
                                                    uint64_t compressed_vocab);

/// Exact Unicode normalizer matching tools/convert/deepseek41_release.py::engram_key_text().
std::string engram_key_text(std::string_view utf8);

/// Builds compressed token map matching tools/convert/deepseek41_release.py::engram_token_map().
bool synthesize_engram_token_map(const std::vector<std::string>& tokens, const std::vector<uint8_t>& is_added,
                                 std::vector<int32_t>& out_map, uint64_t& out_compressed_vocab, std::string& err);

/// Reads `tokenizer.json` under `root_dir`, computes `engram_token_map`, and asserts `expected_compressed_vocab`.
bool synthesize_engram_token_map_from_dir(const std::string& root_dir, int64_t n_vocab,
                                          uint64_t expected_compressed_vocab, std::vector<int32_t>& out_map,
                                          std::string& err);

}  // namespace basalt::models::deepseek41
