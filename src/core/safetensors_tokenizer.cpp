// src/core/safetensors_tokenizer.cpp - options-driven lazy .basalt tokenizer/* synthesis from HF tokenizer.json.
#include "basalt/core/safetensors_tokenizer.hpp"

#include "basalt/core/safetensors_reader.hpp"
#include "safetensors_tiktoken.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <array>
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
    if (!j || j->type != Json::Type::Int || j->neg || j->u >= (uint64_t) kMaxVocabSize) return false;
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
        if (const Json* arr = pre->get("pretokenizers"); arr && arr->is_array())
            for (const Json& item : arr->items) collect(item);
    } else collect(*pre);
    return splits.size() == 1 && splits[0] == expected;
}

std::array<std::string, 256> build_byte_spelling() {
    std::array<std::string, 256> out;
    uint32_t nxt = 256u;
    for (uint32_t b = 0; b < 256u; ++b) {
        const bool plain = (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u);
        const uint32_t cp = plain ? b : nxt++;
        out[b] = (cp < 0x80u) ? std::string(1, (char) cp)
                              : std::string{(char) (0xC0u | (cp >> 6)), (char) (0x80u | (cp & 0x3Fu))};
    }
    return out;
}

bool parse_byte_token(std::string_view s, uint8_t& out) {
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
    auto hex = [](char c) -> int { return (c >= '0' && c <= '9') ? (c - '0') : (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1; };
    const int hi = hex(s[3]), lo = hex(s[4]);
    if (hi < 0 || lo < 0) return false;
    out = (uint8_t) ((hi << 4) | lo);
    return true;
}

std::string spell_spm_piece(std::string_view piece, const std::array<std::string, 256>& spell) {
    std::string out;
    out.reserve(piece.size() * 2);
    for (size_t i = 0; i < piece.size();) {
        if (i + 2 < piece.size() && (uint8_t) piece[i] == 0xE2u &&
            (uint8_t) piece[i + 1] == 0x96u && (uint8_t) piece[i + 2] == 0x81u) {
            out += spell[(uint8_t) ' '];
            i += 3;
        } else {
            out += spell[(uint8_t) piece[i++]];
        }
    }
    return out;
}

bool validate_spm_config(const Json& tj, const Json& model, const std::string& tok_path) {
    const Json* bf = model.get("byte_fallback");
    if (!bf || bf->type != Json::Type::Bool || !bf->b) {
        basalt::log::warn("basalt", "safetensors tokenizer: byte_fallback must be true for sentencepiece BPE (%s)", tok_path.c_str());
        return false;
    }
    const Json* norm = tj.get("normalizer");
    const Json* nt = (norm && norm->is_object()) ? norm->get("type") : nullptr;
    const Json* np = (norm && norm->is_object()) ? norm->get("pattern") : nullptr;
    const Json* ns = (np && np->is_object()) ? np->get("String") : nullptr;
    const Json* nc = (norm && norm->is_object()) ? norm->get("content") : nullptr;
    if (!nt || !nt->is_string() || nt->s != "Replace" || !ns || !ns->is_string() || ns->s != " " ||
        !nc || !nc->is_string() || nc->s != "\xE2\x96\x81") {
        basalt::log::warn("basalt", "safetensors tokenizer: normalizer is not space->U+2581 Replace (%s)", tok_path.c_str());
        return false;
    }
    if (const Json* pre = tj.get("pre_tokenizer"); pre && pre->type != Json::Type::Null) {
        const Json* pt = pre->is_object() ? pre->get("type") : nullptr;
        const Json* pp = pre->is_object() ? pre->get("pattern") : nullptr;
        const Json* ps = (pp && pp->is_object()) ? pp->get("String") : nullptr;
        if (!pt || !pt->is_string() || pt->s != "Split" || !ps || !ps->is_string() || ps->s != " ") {
            basalt::log::warn("basalt", "safetensors tokenizer: unsupported sentencepiece pre_tokenizer (%s)", tok_path.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

void populate_safetensors_tokenizer(const std::string& model_path, const SafetensorsDir& dir,
                                    std::vector<ModelFile::Section>& sections) {
    const TokenizerLayoutOptions opts = dir.tokenizer_options();
    const std::string root = root_dir_of(model_path);
    std::string tok_path = join_path(root, "tokenizer.json");
    uint64_t fsize = 0;
    if (!platform::file_size(tok_path, fsize)) {
        const std::string tt_path = join_path(root, "tiktoken.model");
        uint64_t tt_size = 0;
        if (opts.tiktoken_fallback && platform::file_size(tt_path, tt_size)) {
            const int64_t cfg_vocab = opts.unpadded_vocab_size > 0 ? opts.unpadded_vocab_size : (int64_t) dir.n_vocab();
            TiktokenVocab tv;
            std::string terr;
            if (!load_tiktoken_vocab(root, cfg_vocab, tv, terr)) {
                basalt::log::warn("basalt", "safetensors tokenizer: %s", terr.c_str());
                return;
            }
            if (!opts.expected_split_regex.empty() && tv.split_regex != opts.expected_split_regex) {
                basalt::log::warn("basalt", "safetensors tokenizer: pretokenize_regex mismatch for pre='%s' (%s)",
                                  opts.pre.c_str(), tt_path.c_str());
                return;
            }
            std::string vocab_json, type_json;
            vocab_json.reserve(tv.tokens.size() * 16); vocab_json += '{';
            type_json.reserve(tv.types.size() * 2 + 2); type_json += '[';
            for (size_t i = 0; i < tv.tokens.size(); ++i) {
                if (i) { vocab_json += ','; type_json += ','; }
                append_json_str(vocab_json, tv.tokens[i]);
                vocab_json += ':'; vocab_json += std::to_string(i);
                type_json += (char) ('0' + tv.types[i]);
            }
            vocab_json += '}'; type_json += ']';
            const std::string& pre_eff = !opts.ignore_merges_pre.empty() ? opts.ignore_merges_pre : opts.pre;
            std::string pre_json = "{\"pre\": ";
            append_json_str(pre_json, pre_eff.empty() ? std::string_view("default") : std::string_view(pre_eff));
            pre_json += '}';
            push_held(sections, model_path, "tokenizer/vocab.json", vocab_json);
            push_held(sections, model_path, "tokenizer/token_type.json", type_json);
            push_held(sections, model_path, "tokenizer/merges.txt", tv.merges);
            push_held(sections, model_path, "tokenizer/tokenizer.json", pre_json);
            return;
        }
        if (!opts.compat_subdir_fallback || !platform::file_size(tok_path = join_path(root, "tokenizer-compat/tokenizer.json"), fsize)) {
            basalt::log::warn("basalt", "safetensors tokenizer: no tokenizer.json under %s", root.c_str());
            return;
        }
    }
    if (fsize == 0 || fsize > kMaxTokenizerBytes) {
        basalt::log::warn("basalt", "safetensors tokenizer: %s size %llu out of bounds", tok_path.c_str(), (unsigned long long) fsize);
        return;
    }
    std::string raw((size_t) fsize, '\0');
    const int fd = platform::open_fd_utf8(tok_path);
    const bool read_ok = fd >= 0 && platform::pread_all(fd, raw.data(), fsize, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!read_ok) { basalt::log::warn("basalt", "safetensors tokenizer: cannot read %s", tok_path.c_str()); return; }
    Json tj;
    std::string perr;
    if (!parse_json(raw.data(), raw.size(), tj, perr, /*keep_all_arrays=*/true) || !tj.is_object()) {
        basalt::log::warn("basalt", "safetensors tokenizer: invalid %s (%s)", tok_path.c_str(), perr.c_str());
        return;
    }
    const Json* model = tj.get("model");
    const Json* mtype = (model && model->is_object()) ? model->get("type") : nullptr;
    if (!model || !model->is_object() || !mtype || !mtype->is_string() || mtype->s != "BPE") {
        basalt::log::warn("basalt", "safetensors tokenizer: unsupported model.type in %s", tok_path.c_str());
        return;
    }
    bool ignore_merges = false;
    if (const Json* ign = model->get("ignore_merges"); ign && ign->type != Json::Type::Null) {
        if (ign->type != Json::Type::Bool || (ign->b && !opts.allow_ignore_merges)) {
            basalt::log::warn("basalt", "safetensors tokenizer: ignore_merges=true unsupported for pre='%s' (%s)",
                              opts.pre.c_str(), tok_path.c_str());
            return;
        }
        ignore_merges = ign->b;
    }
    if (!matches_split_regex(tj, opts.expected_split_regex)) {
        basalt::log::warn("basalt", "safetensors tokenizer: pre_tokenizer split regex mismatch for pre='%s' (%s)",
                          opts.pre.c_str(), tok_path.c_str());
        return;
    }
    if (opts.sentencepiece_respell && !validate_spm_config(tj, *model, tok_path)) return;
    const Json *vocab_j = model->get("vocab"), *merges_j = model->get("merges"), *added_j = tj.get("added_tokens");
    if (!vocab_j || !vocab_j->is_object() || !merges_j || !merges_j->is_array() ||
        (added_j && added_j->type != Json::Type::Null && !added_j->is_array())) {
        basalt::log::warn("basalt", "safetensors tokenizer: malformed vocab/merges/added_tokens in %s", tok_path.c_str());
        return;
    }
    int64_t max_id = -1;
    for (const auto& [_, vj] : vocab_j->members) {
        int64_t id = -1;
        if (!nonneg_i64(&vj, id)) { basalt::log::warn("basalt", "safetensors tokenizer: invalid vocab id in %s", tok_path.c_str()); return; }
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
        basalt::log::warn("basalt", "safetensors tokenizer: max id %lld outside n_vocab=%lld", (long long) max_id, (long long) n_vocab);
        return;
    }
    std::vector<std::string> tokens((size_t) n_vocab);
    std::vector<uint8_t> present((size_t) n_vocab, 0), is_added((size_t) n_vocab, 0);
    std::vector<int> types((size_t) n_vocab, 5);
    std::unordered_map<std::string, std::string> spm_raw_of;
    if (opts.sentencepiece_respell) {
        const auto spell = build_byte_spelling();
        std::vector<uint8_t> added_slot((size_t) n_vocab, 0);
        for (const auto& a : added) added_slot[(size_t) a.id] = 1;
        spm_raw_of.reserve(vocab_j->members.size());
        for (const auto& [tok, vj] : vocab_j->members) {
            const size_t id = (size_t) vj.u;
            if (added_slot[id]) continue;
            uint8_t bval = 0;
            if (parse_byte_token(tok, bval)) { spm_raw_of.emplace(tok, spell[bval]); tokens[id] = tok; types[id] = 6; }
            else { std::string sp = spell_spm_piece(tok, spell); spm_raw_of.emplace(tok, sp); tokens[id] = std::move(sp); types[id] = 1; }
            present[id] = 1;
        }
    } else {
        for (const auto& [tok, vj] : vocab_j->members) {
            const size_t id = (size_t) vj.u;
            tokens[id] = tok; present[id] = 1; types[id] = 1;
        }
    }
    for (auto& a : added) {
        const size_t id = (size_t) a.id;
        const bool angle = opts.angle_pipe_specials && a.content.starts_with("<|") && a.content.ends_with("|>");
        const bool fw = opts.fullwidth_specials && a.content.starts_with("<\xef\xbd\x9c") && a.content.ends_with("\xef\xbd\x9c>");
        tokens[id] = std::move(a.content); present[id] = 1; is_added[id] = 1;
        types[id] = (a.special || angle || fw) ? 3 : 4;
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
        tokens[(size_t) loser] = dup; types[(size_t) loser] = 5;
        seen.emplace(std::move(dup), loser);
    }

    std::string mj;
    mj.reserve(merges_j->items.size() * 8);
    for (size_t i = 0; i < merges_j->items.size(); ++i) {
        const Json& m = merges_j->items[i];
        if (i) mj += '\n';
        if (opts.sentencepiece_respell) {
            std::string a, b;
            if (m.is_string() && m.s.find_first_of("\r\n") == std::string::npos) {
                const size_t sp = m.s.find(' ');
                if (sp == std::string::npos || m.s.find(' ', sp + 1) != std::string::npos) {
                    basalt::log::warn("basalt", "safetensors tokenizer: invalid sentencepiece merge in %s", tok_path.c_str());
                    return;
                }
                a = m.s.substr(0, sp); b = m.s.substr(sp + 1);
            } else if (m.is_array() && m.items.size() == 2 && m.items[0].is_string() && m.items[1].is_string()) {
                a = m.items[0].s; b = m.items[1].s;
            } else {
                basalt::log::warn("basalt", "safetensors tokenizer: invalid merge entry in %s", tok_path.c_str());
                return;
            }
            const auto ia = spm_raw_of.find(a), ib = spm_raw_of.find(b);
            if (ia == spm_raw_of.end() || ib == spm_raw_of.end() || spm_raw_of.find(a + b) == spm_raw_of.end()) {
                basalt::log::warn("basalt", "safetensors tokenizer: sentencepiece merge outside vocab in %s", tok_path.c_str());
                return;
            }
            mj += ia->second; mj += ' '; mj += ib->second;
        } else if (m.is_string() && m.s.find_first_of("\r\n") == std::string::npos) {
            mj += m.s;
        } else if (m.is_array() && m.items.size() == 2 && m.items[0].is_string() && m.items[1].is_string() &&
                   m.items[0].s.find_first_of(" \r\n") == std::string::npos &&
                   m.items[1].s.find_first_of(" \r\n") == std::string::npos) {
            mj += m.items[0].s; mj += ' '; mj += m.items[1].s;
        } else {
            basalt::log::warn("basalt", "safetensors tokenizer: invalid merge entry in %s", tok_path.c_str());
            return;
        }
    }

    std::string vocab_json, type_json;
    vocab_json.reserve((size_t) n_vocab * 16); vocab_json += '{';
    type_json.reserve((size_t) n_vocab * 2 + 2); type_json += '[';
    for (int64_t i = 0; i < n_vocab; ++i) {
        if (i) { vocab_json += ','; type_json += ','; }
        append_json_str(vocab_json, tokens[(size_t) i]);
        vocab_json += ':'; vocab_json += std::to_string(i);
        type_json += (char) ('0' + types[(size_t) i]);
    }
    vocab_json += '}'; type_json += ']';
    const std::string& pre_eff = (ignore_merges && !opts.ignore_merges_pre.empty()) ? opts.ignore_merges_pre : opts.pre;
    std::string pre_json = "{\"pre\": ";
    append_json_str(pre_json, pre_eff.empty() ? std::string_view("default") : std::string_view(pre_eff));
    pre_json += '}';
    push_held(sections, model_path, "tokenizer/vocab.json", vocab_json);
    push_held(sections, model_path, "tokenizer/token_type.json", type_json);
    push_held(sections, model_path, "tokenizer/merges.txt", mj);
    push_held(sections, model_path, "tokenizer/tokenizer.json", pre_json);
}

}  // namespace basalt::core
