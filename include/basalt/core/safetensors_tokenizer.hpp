#pragma once
// Lazy synthesis of .basalt-compatible held tokenizer/* sections from a Hugging Face tokenizer.json.

#include "basalt/core/model_file.hpp"

#include <string>
#include <vector>

namespace basalt::core {

class SafetensorsDir;

/// Synthesizes in-memory `tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json}` sections from
/// `<dir>/tokenizer.json` (fallback `<dir>/tokenizer-compat/tokenizer.json`) into `sections`.
/// Logs one warning and leaves `sections` unchanged if missing or invalid.
void populate_safetensors_tokenizer(const std::string& model_path, const SafetensorsDir& dir,
                                    std::vector<ModelFile::Section>& sections);

}  // namespace basalt::core
