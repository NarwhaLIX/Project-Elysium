// src/core/safetensors_tiktoken.cpp - exact all-splits tiktoken.model synthesizer (model-agnostic, zero CUDA).
#include "safetensors_tiktoken.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr uint64_t kMaxFileBytes = 64ull << 20;
constexpr int64_t kMaxVocabSize = 16ll << 20;

std::string join_file(const std::string& dir, const char* rel) {
    return (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) ? (dir + rel) : (dir + "/" + rel);
}

bool read_small_file(const std::string& path, std::string& out, std::string& err) {
    uint64_t sz = 0;
    if (!platform::file_size(path, sz) || sz > kMaxFileBytes) { err = "tiktoken: cannot stat " + path; return false; }
    out.resize((size_t) sz);
    if (sz == 0) return true;
    const int fd = platform::open_fd_utf8(path);
    const bool ok = fd >= 0 && platform::pread_all(fd, out.data(), sz, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!ok) err = "tiktoken: cannot read " + path;
    return ok;
}

int b64_val(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (c - 'A') : (c >= 'a' && c <= 'z') ? (c - 'a' + 26)
         : (c >= '0' && c <= '9') ? (c - '0' + 52) : (c == '+' ? 62 : (c == '/' ? 63 : -1));
}

bool b64_decode_strict(std::string_view s, std::string& out) {
    if (s.empty() || (s.size() & 3u) != 0) return false;
    out.clear(); out.reserve((s.size() / 4) * 3);
    for (size_t i = 0; i < s.size(); i += 4) {
        const int a = b64_val((unsigned char) s[i]), b = b64_val((unsigned char) s[i + 1]);
        const bool p2 = s[i + 2] == '=', p3 = s[i + 3] == '=';
        if (a < 0 || b < 0 || (p2 && !p3) || ((p2 || p3) && i + 4 != s.size())) return false;
        out.push_back((char) ((a << 2) | (b >> 4)));
        if (p2) return (b & 0x0F) == 0;
        const int c = b64_val((unsigned char) s[i + 2]); if (c < 0) return false;
        out.push_back((char) (((b & 0x0F) << 4) | (c >> 2)));
        if (p3) return (c & 0x03) == 0;
        const int d = b64_val((unsigned char) s[i + 3]); if (d < 0) return false;
        out.push_back((char) (((c & 0x03) << 6) | d));
    }
    return true;
}

bool parse_nonneg_int(std::string_view sv, int64_t& out) {
    if (sv.empty()) return false;
    uint64_t v = 0;
    for (unsigned char c : sv) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + (uint64_t) (c - '0');
        if (v >= (uint64_t) kMaxVocabSize) return false;
    }
    out = (int64_t) v;
    return true;
}

}  // namespace

bool load_tiktoken_vocab(const std::string& root_dir, int64_t vocab_size,
                         TiktokenVocab& out, std::string& err) {
    out = TiktokenVocab{};
    const std::string model_path = join_file(root_dir, "tiktoken.model");
    const std::string cfg_path = join_file(root_dir, "tokenizer_config.json");
    std::string raw_model, raw_cfg;
    if (!read_small_file(model_path, raw_model, err) || !read_small_file(cfg_path, raw_cfg, err)) return false;

    std::unordered_map<std::string, int64_t> ranks;
    ranks.reserve(262144);
    for (size_t pos = 0, line_no = 1; pos < raw_model.size(); ++line_no) {
        const size_t end = std::min(raw_model.size(), raw_model.find('\n', pos));
        std::string_view line(raw_model.data() + pos, end - pos); pos = end + (end < raw_model.size() ? 1 : 0);
        while (!line.empty() && std::isspace((unsigned char) line.back())) line.remove_suffix(1);
        while (!line.empty() && std::isspace((unsigned char) line.front())) line.remove_prefix(1);
        if (line.empty()) continue;
        size_t sp = 0; while (sp < line.size() && !std::isspace((unsigned char) line[sp])) ++sp;
        const std::string_view b64 = line.substr(0, sp);
        while (sp < line.size() && std::isspace((unsigned char) line[sp])) ++sp;
        const std::string_view rsv = line.substr(sp);
        int64_t rank = -1; std::string tok;
        if (rsv.find_first_of(" \t\r") != std::string_view::npos || !parse_nonneg_int(rsv, rank) || !b64_decode_strict(b64, tok)) {
            err = model_path + ":" + std::to_string(line_no) + ": malformed entry"; return false;
        }
        if (!ranks.emplace(std::move(tok), rank).second) { err = model_path + ":" + std::to_string(line_no) + ": duplicate token"; return false; }
    }
    const int64_t base = (int64_t) ranks.size();
    if (base < 256 || base > kMaxVocabSize) { err = model_path + ": invalid vocabulary size"; return false; }
    std::vector<const std::string*> by_rank((size_t) base, nullptr);
    for (const auto& [tok, r] : ranks) {
        if (r < 0 || r >= base || by_rank[(size_t) r] != nullptr) { err = model_path + ": ranks not 0..n-1"; return false; }
        by_rank[(size_t) r] = &tok;
    }
    for (int b = 0; b < 256; ++b)
        if (ranks.find(std::string(1, (char) b)) == ranks.end()) { err = model_path + ": missing single byte"; return false; }
    const int64_t n_vocab = vocab_size > 0 ? vocab_size : base;
    if (n_vocab < base || n_vocab > kMaxVocabSize) { err = model_path + ": base vocab exceeds vocab_size"; return false; }

    Json cfg;
    if (!parse_json(raw_cfg.data(), raw_cfg.size(), cfg, err, /*keep_all_arrays=*/true) || !cfg.is_object()) {
        err = cfg_path + ": invalid JSON (" + err + ")"; return false;
    }
    if (const Json* rx = cfg.get("pretokenize_regex"); rx && rx->is_string()) out.split_regex = rx->s;
    std::unordered_map<int64_t, std::string> special_names;
    if (const Json* dec = cfg.get("added_tokens_decoder"); dec && dec->is_object()) {
        for (const auto& [k, v] : dec->members) {
            int64_t id = -1;
            const Json* content = v.is_object() ? v.get("content") : nullptr;
            if (!parse_nonneg_int(k, id) || !content || !content->is_string() || id < base || id >= n_vocab) {
                err = cfg_path + ": invalid added_tokens_decoder entry '" + k + "'"; return false;
            }
            special_names[id] = content->s;
        }
    }

    std::array<std::string, 256> alpha;
    for (uint32_t b = 0, nxt = 256u; b < 256u; ++b) {
        const bool plain = (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u);
        const uint32_t cp = plain ? b : nxt++;
        alpha[b] = (cp < 0x80u) ? std::string(1, (char) cp)
                                : std::string{(char) (0xC0u | (cp >> 6)), (char) (0x80u | (cp & 0x3Fu))};
    }
    out.tokens.resize((size_t) n_vocab); out.types.assign((size_t) n_vocab, 1);
    for (int64_t r = 0; r < base; ++r)
        for (unsigned char c : *by_rank[(size_t) r]) out.tokens[(size_t) r] += alpha[c];
    std::unordered_set<std::string> special_seen;
    special_seen.reserve((size_t) (n_vocab - base));
    for (int64_t i = base; i < n_vocab; ++i) {
        const auto it = special_names.find(i);
        std::string name = (it != special_names.end()) ? it->second : ("<|reserved_token_" + std::to_string(i) + "|>");
        if (!special_seen.insert(name).second) { err = cfg_path + ": duplicate special token '" + name + "'"; return false; }
        out.tokens[(size_t) i] = std::move(name); out.types[(size_t) i] = 3;
    }

    // All valid two-part splits per entry in ascending entry-rank order, sorted by (rank[left], rank[right]) (NO rank < r filter).
    struct Split { int64_t ra, rb; };
    std::vector<Split> splits; std::string key;
    out.merges.reserve((size_t) base * 24u);
    for (int64_t r = 0; r < base; ++r) {
        const std::string& tok = *by_rank[(size_t) r];
        if (tok.size() < 2) continue;
        splits.clear();
        for (size_t i = 1; i < tok.size(); ++i) {
            key.assign(tok, 0, i);
            const auto ia = ranks.find(key);
            if (ia == ranks.end()) continue;
            key.assign(tok, i, tok.size() - i);
            if (const auto ib = ranks.find(key); ib != ranks.end()) splits.push_back({ia->second, ib->second});
        }
        std::sort(splits.begin(), splits.end(), [](const Split& x, const Split& y) { return x.ra != y.ra ? x.ra < y.ra : x.rb < y.rb; });
        for (const Split& sp : splits) {
            if (!out.merges.empty()) out.merges.push_back('\n');
            out.merges += out.tokens[(size_t) sp.ra]; out.merges.push_back(' '); out.merges += out.tokens[(size_t) sp.rb];
        }
    }
    return true;
}

}  // namespace basalt::core
