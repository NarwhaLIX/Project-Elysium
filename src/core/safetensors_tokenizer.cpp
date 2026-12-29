// src/core/safetensors_tokenizer.cpp - options-driven lazy .basalt tokenizer/* synthesis from HF tokenizer.json.
#include "basalt/core/safetensors_tokenizer.hpp"

#include "basalt/core/safetensors_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr uint64_t kMaxTokenizerBytes = 64ull << 20;
constexpr int64_t kMaxVocabSize = 16ll << 20;

std::string root_dir_of(const std::string& model_path) {
    uint64_t dummy = 0;
    if (platform::file_size(model_path, dummy)) {
        const size_t sep = model_path.find_last_of("/\\");
        if (sep == std::string::npos) return ".";
        if (sep == 0) return "/";
        if (sep == 2 && model_path[1] == ':') return model_path.substr(0, 3);
        return model_path.substr(0, sep);
    }
    std::string d = model_path;
    while (d.size() > 1 && (d.back() == '/' || d.back() == '\\') && !(d.size() == 3 && d[1] == ':')) d.pop_back();
    return d;
}

std::string join_path(const std::string& dir, const char* rel) {
    return (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) ? (dir + rel) : (dir + "/" + rel);
}

bool nonneg_i64(const Json* j, int64_t& out) {
    if (!j || j->type != Json::Type::Int || j->neg || j->u >= (uint64_t) kMaxVocabSize)
        return false;
    out = (int64_t) j->u;
    return true;
}

void append_json_str(std::string& out, std::string_view s) {
    out += '"';
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned) c); out += buf; }
        else out += (char) c;
    }
    out += '"';
}

void push_held(std::vector<ModelFile::Section>& sections, const std::string& model_path,
               const char* name, std::string_view bytes) {
    auto buf = std::make_shared<std::vector<uint8_t>>(bytes.begin(), bytes.end());
    sections.push_back(ModelFile::Section{name, 0, buf->size(), model_path, std::move(buf)});
}

bool matches_split_regex(const Json& tj, const std::string& expected) {
    if (expected.empty()) return true;
    const Json* pre = tj.get("pre_tokenizer");
    if (!pre || !pre->is_object()) return false;
    std::vector<std::string> splits;
    auto collect = [&](const Json& node) {
        if (!node.is_object()) return;
        const Json* t = node.get("type");
        if (!t || !t->is_string() || t->s != "Split") return;
        const Json* pat = node.get("pattern");
        const Json* rx = (pat && pat->is_object()) ? pat->get("Regex") : nullptr;
        splits.push_back((rx && rx->is_string()) ? rx->s : std::string());
    };
    const Json* pt = pre->get("type");
    if (pt && pt->is_string() && pt->s == "Sequence") {
        const Json* arr = pre->get("pretokenizers");
        if (arr && arr->is_array()) {
            for (const Json& item : arr->items) collect(item);
        }
    } else {
        collect(*pre);
    }
    return splits.size() == 1 && splits[0] == expected;
}

}  // namespace

void populate_safetensors_tokenizer(const std::string& model_path, const SafetensorsDir& dir,
                                    std::vector<ModelFile::Section>& sections) {
    const TokenizerLayoutOptions opts = dir.tokenizer_options();
    const std::string root = root_dir_of(model_path);
    std::string tok_path = join_path(root, "tokenizer.json");
    uint64_t fsize = 0;
    if (!platform::file_size(tok_path, fsize)) {
        if (!opts.compat_subdir_fallback) {
            basalt::log::warn("basalt", "safetensors tokenizer: no tokenizer.json under %s", root.c_str());
            return;
        }
        tok_path = join_path(root, "tokenizer-compat/tokenizer.json");
        if (!platform::file_size(tok_path, fsize)) {
            basalt::log::warn("basalt", "safetensors tokenizer: no tokenizer.json under %s", root.c_str());
            return;
        }
    }
    if (fsize == 0 || fsize > kMaxTokenizerBytes) {
        basalt::log::warn("basalt", "safetensors tokenizer: %s size %llu out of bounds",
                          tok_path.c_str(), (unsigned long long) fsize);
        return;
    }
    std::string raw((size_t) fsize, '\0');
    const int fd = platform::open_fd_utf8(tok_path);
    const bool read_ok = fd >= 0 && platform::pread_all(fd, raw.data(), fsize, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!read_ok) {
        basalt::log::warn("basalt", "safetensors tokenizer: cannot read %s", tok_path.c_str());
        return;
    }
    Json tj;
    std::string perr;
    if (!parse_json(raw.data(), raw.size(), tj, perr, /*keep_all_arrays=*/true) || !tj.is_object()) {
        basalt::log::warn("basalt", "safetensors tokenizer: invalid %s (%s)", tok_path.c_str(), perr.c_str());
        return;
    }
    const Json* model = tj.get("model");
    if (!model || !model->is_object()) {
        basalt::log::warn("basalt", "safetensors tokenizer: missing model object in %s", tok_path.c_str());
        return;
    }
    const Json* mtype = model->get("type");
    if (!mtype || !mtype->is_string() || mtype->s != "BPE") {
        basalt::log::warn("basalt", "safetensors tokenizer: unsupported model.type '%s' in %s",
                          (mtype && mtype->is_string()) ? mtype->s.c_str() : "", tok_path.c_str());
        return;
    }
    if (const Json* ign = model->get("ignore_merges"); ign && ign->type != Json::Type::Null) {
        if (ign->type != Json::Type::Bool || (ign->b && !opts.allow_ignore_merges)) {
            basalt::log::warn("basalt", "safetensors tokenizer: ignore_merges=true unsupported for pre='%s' (%s)",
                              opts.pre.c_str(), tok_path.c_str());
            return;
        }
    }
    if (!matches_split_regex(tj, opts.expected_split_regex)) {
        basalt::log::warn("basalt", "safetensors tokenizer: pre_tokenizer split regex mismatch for pre='%s' (%s)",
                          opts.pre.c_str(), tok_path.c_str());
        return;
    }
    const Json *vocab_j = model->get("vocab"), *merges_j = model->get("merges"), *added_j = tj.get("added_tokens");
    if (!vocab_j || !vocab_j->is_object() || !merges_j || !merges_j->is_array() ||
        (added_j && added_j->type != Json::Type::Null && !added_j->is_array())) {
        basalt::log::warn("basalt", "safetensors tokenizer: malformed vocab/merges/added_tokens in %s", tok_path.c_str());
        return;
    }
    int64_t max_id = -1;
    for (const auto& [_, vj] : vocab_j->members) {
        int64_t id = -1;
        if (!nonneg_i64(&vj, id)) {
            basalt::log::warn("basalt", "safetensors tokenizer: invalid vocab id in %s", tok_path.c_str());
            return;
        }
        if (id > max_id) max_id = id;
    }
    struct AddedEntry { int64_t id; std::string content; bool special; };
    std::vector<AddedEntry> added;
    if (added_j && added_j->is_array()) {
        added.reserve(added_j->items.size());
        for (const Json& a : added_j->items) {
            int64_t id = -1;
            const Json* content = a.is_object() ? a.get("content") : nullptr;
            const Json* sp = a.is_object() ? a.get("special") : nullptr;
            if (!a.is_object() || !nonneg_i64(a.get("id"), id) || !content || !content->is_string() ||
                (sp && sp->type != Json::Type::Bool && sp->type != Json::Type::Null)) {
                basalt::log::warn("basalt", "safetensors tokenizer: invalid added_tokens entry in %s", tok_path.c_str());
                return;
            }
            if (id > max_id) max_id = id;
            added.push_back({id, content->s, sp && sp->type == Json::Type::Bool && sp->b});
        }
    }
    const int64_t cfg_vocab = opts.unpadded_vocab_size > 0 ? opts.unpadded_vocab_size : (int64_t) dir.n_vocab();
    const int64_t n_vocab = cfg_vocab > 0 ? cfg_vocab : (max_id + 1);
    if (n_vocab <= 0 || n_vocab > kMaxVocabSize || max_id >= n_vocab) {
        basalt::log::warn("basalt", "safetensors tokenizer: max id %lld outside n_vocab=%lld",
                          (long long) max_id, (long long) n_vocab);
        return;
    }
    std::vector<std::string> tokens((size_t) n_vocab);
    std::vector<uint8_t> present((size_t) n_vocab, 0), is_added((size_t) n_vocab, 0);
    std::vector<int> types((size_t) n_vocab, 5);
    for (const auto& [tok, vj] : vocab_j->members) {
        const size_t id = (size_t) vj.u;
        tokens[id] = tok;
        present[id] = 1;
        types[id] = 1;
    }
    for (auto& a : added) {
        const size_t id = (size_t) a.id;
        const bool angle = opts.angle_pipe_specials && a.content.starts_with("<|") && a.content.ends_with("|>");
        const bool ctrl = a.special || angle;
        tokens[id] = std::move(a.content);
        present[id] = 1;
        is_added[id] = 1;
        types[id] = ctrl ? 3 : 4;
    }
    for (int64_t i = 0; i < n_vocab; ++i)
        if (!present[(size_t) i]) tokens[(size_t) i] = "[PAD" + std::to_string(i) + "]";

    std::unordered_map<std::string, int64_t> seen;
    seen.reserve((size_t) n_vocab);
    for (int64_t i = 0; i < n_vocab; ++i) {
        auto it = seen.find(tokens[(size_t) i]);
        if (it == seen.end()) { seen.emplace(tokens[(size_t) i], i); continue; }
        const int64_t prev = it->second;
        const int64_t loser = (is_added[(size_t) prev] && !is_added[(size_t) i]) ? i : prev;
        if (loser == prev) { it->second = i; is_added[(size_t) prev] = 0; }
        std::string dup = "[DUP" + std::to_string(loser) + "]";
        for (int k = 1; seen.find(dup) != seen.end(); ++k)
            dup = "[DUP" + std::to_string(loser) + "_" + std::to_string(k) + "]";
        tokens[(size_t) loser] = dup;
        types[(size_t) loser] = 5;
        seen.emplace(std::move(dup), loser);
    }

    std::string mj;
    mj.reserve(merges_j->items.size() * 8);
    for (size_t i = 0; i < merges_j->items.size(); ++i) {
        const Json& m = merges_j->items[i];
        if (i) mj += '\n';
        if (m.is_string() && m.s.find_first_of("\r\n") == std::string::npos) {
            mj += m.s;
        } else if (m.is_array() && m.items.size() == 2 && m.items[0].is_string() && m.items[1].is_string() &&
                   m.items[0].s.find_first_of(" \r\n") == std::string::npos &&
                   m.items[1].s.find_first_of(" \r\n") == std::string::npos) {
            mj += m.items[0].s;
            mj += ' ';
            mj += m.items[1].s;
        } else {
            basalt::log::warn("basalt", "safetensors tokenizer: invalid merge entry in %s", tok_path.c_str());
            return;
        }
    }

    std::string vocab_json, type_json;
    vocab_json.reserve((size_t) n_vocab * 16);
    vocab_json += '{';
    type_json.reserve((size_t) n_vocab * 2 + 2);
    type_json += '[';
    for (int64_t i = 0; i < n_vocab; ++i) {
        if (i) { vocab_json += ','; type_json += ','; }
        append_json_str(vocab_json, tokens[(size_t) i]);
        vocab_json += ':';
        vocab_json += std::to_string(i);
        type_json += (char) ('0' + types[(size_t) i]);
    }
    vocab_json += '}';
    type_json += ']';

    std::string pre_json = "{\"pre\": ";
    append_json_str(pre_json, opts.pre.empty() ? std::string_view("default") : std::string_view(opts.pre));
    pre_json += '}';

    push_held(sections, model_path, "tokenizer/vocab.json", vocab_json);
    push_held(sections, model_path, "tokenizer/token_type.json", type_json);
    push_held(sections, model_path, "tokenizer/merges.txt", mj);
    push_held(sections, model_path, "tokenizer/tokenizer.json", pre_json);
}

}  // namespace basalt::core
