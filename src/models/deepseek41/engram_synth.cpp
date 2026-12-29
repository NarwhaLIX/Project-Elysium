// src/models/deepseek41/engram_synth.cpp - portable C++20 Engram primes, 256-bit PCG64 multipliers, & Unicode token map.
#include "models/deepseek41/engram_synth.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

#include "models/deepseek41/engram_unicode_data.inc"

struct U128 { uint64_t hi = 0, lo = 0; };
inline U128 u128_add(U128 a, U128 b) { const uint64_t lo = a.lo + b.lo; return {a.hi + b.hi + (lo < a.lo ? 1ull : 0ull), lo}; }
inline U128 mul64_u128(uint64_t a, uint64_t b) {
    const uint64_t a0 = a & 0xFFFFFFFFull, a1 = a >> 32, b0 = b & 0xFFFFFFFFull, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    return {p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (p00 & 0xFFFFFFFFull) | (mid << 32)};
}
inline U128 u128_mul(U128 a, U128 b) { U128 r = mul64_u128(a.lo, b.lo); r.hi += a.hi * b.lo + a.lo * b.hi; return r; }

std::array<uint64_t, 4> numpy_seed_sequence_u64x4(uint64_t seed) {
    std::vector<uint32_t> ent;
    if (seed == 0) ent.push_back(0u);
    else for (uint64_t s = seed; s != 0; s >>= 32) ent.push_back((uint32_t) s);
    uint32_t pool[4] = {}, hc = 0x43b0d7e5u;
    auto hmix = [&](uint32_t v) { v ^= hc; hc *= 0x931e8875u; v *= hc; return v ^ (v >> 16); };
    auto mix = [](uint32_t x, uint32_t y) { const uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y; return r ^ (r >> 16); };
    for (size_t i = 0; i < 4; ++i) pool[i] = hmix(i < ent.size() ? ent[i] : 0u);
    for (size_t s = 0; s < 4; ++s) for (size_t d = 0; d < 4; ++d) if (s != d) pool[d] = mix(pool[d], hmix(pool[s]));
    for (size_t s = 4; s < ent.size(); ++s) for (size_t d = 0; d < 4; ++d) pool[d] = mix(pool[d], hmix(ent[s]));
    uint32_t w[8] = {}, hc2 = 0x8b51f9ddu;
    for (size_t k = 0; k < 8; ++k) { uint32_t v = pool[k % 4] ^ hc2; hc2 *= 0x58f38dedu; v *= hc2; w[k] = v ^ (v >> 16); }
    std::array<uint64_t, 4> out{};
    for (size_t j = 0; j < 4; ++j) out[j] = (uint64_t) w[2 * j] | ((uint64_t) w[2 * j + 1] << 32);
    return out;
}

class Pcg64 {
public:
    explicit Pcg64(uint64_t seed) {
        const auto s = numpy_seed_sequence_u64x4(seed);
        const U128 initstate{s[0], s[1]}, initseq{s[2], s[3]};
        inc_ = {(initseq.hi << 1) | (initseq.lo >> 63), (initseq.lo << 1) | 1ull};
        state_ = {0, 0}; step(); state_ = u128_add(state_, initstate); step();
    }
    uint64_t next64() {
        step();
        const uint64_t x = state_.hi ^ state_.lo;
        const unsigned rot = (unsigned) (state_.hi >> 58);
        return rot == 0 ? x : ((x >> rot) | (x << (64u - rot)));
    }
    uint64_t bounded(uint64_t bound) {
        if (bound <= 1) return 0;
        U128 m = mul64_u128(next64(), bound);
        if (m.lo < bound) { const uint64_t thr = (0ull - bound) % bound; while (m.lo < thr) m = mul64_u128(next64(), bound); }
        return m.hi;
    }
private:
    static constexpr U128 kMult{2549297995355413924ull, 4865540595714422341ull};
    void step() { state_ = u128_add(u128_mul(state_, kMult), inc_); }
    U128 state_{}, inc_{};
};

bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    if (n == 2) return true;
    if ((n & 1ull) == 0) return false;
    for (uint64_t k = 3; k <= n / k; k += 2) if (n % k == 0) return false;
    return true;
}

bool decode_utf8_strict(std::string_view s, std::vector<uint32_t>& out, bool& has_fffd) {
    out.clear(); has_fffd = false;
    for (size_t i = 0, n = s.size(); i < n;) {
        const uint8_t b0 = (uint8_t) s[i]; uint32_t cp = 0;
        if (b0 < 0x80u) { cp = b0; ++i; }
        else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= n || ((uint8_t) s[i + 1] & 0xC0u) != 0x80u) return false;
            cp = ((uint32_t) (b0 & 0x1Fu) << 6) | ((uint8_t) s[i + 1] & 0x3Fu);
            if (cp < 0x80u) return false; else i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= n || ((uint8_t) s[i + 1] & 0xC0u) != 0x80u || ((uint8_t) s[i + 2] & 0xC0u) != 0x80u) return false;
            cp = ((uint32_t) (b0 & 0x0Fu) << 12) | (((uint8_t) s[i + 1] & 0x3Fu) << 6) | ((uint8_t) s[i + 2] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false; else i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= n || ((uint8_t) s[i + 1] & 0xC0u) != 0x80u || ((uint8_t) s[i + 2] & 0xC0u) != 0x80u || ((uint8_t) s[i + 3] & 0xC0u) != 0x80u) return false;
            cp = ((uint32_t) (b0 & 0x07u) << 18) | (((uint8_t) s[i + 1] & 0x3Fu) << 12) | (((uint8_t) s[i + 2] & 0x3Fu) << 6) | ((uint8_t) s[i + 3] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false; else i += 4;
        } else return false;
        if (cp == 0xFFFDu) has_fffd = true;
        out.push_back(cp);
    }
    return true;
}

void encode_cp_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80u) { out.push_back((char) cp); return; }
    if (cp < 0x800u) { out.push_back((char) (0xC0u | (cp >> 6))); out.push_back((char) (0x80u | (cp & 0x3Fu))); return; }
    if (cp < 0x10000u) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu))); out.push_back((char) (0x80u | (cp & 0x3Fu))); return;
    }
    out.push_back((char) (0xF0u | (cp >> 18))); out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu))); out.push_back((char) (0x80u | (cp & 0x3Fu)));
}

bool in_u32_ranges(uint32_t cp, const uint32_t* pairs, size_t n_pairs) {
    size_t lo = 0, hi = n_pairs;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (cp < pairs[2 * mid]) hi = mid; else if (cp > pairs[2 * mid + 1]) lo = mid + 1; else return true;
    }
    return false;
}

bool lookup_affine(uint32_t cp, uint32_t& dst) {
    size_t lo = 0, hi = sizeof(kEngramAffineRuns) / (3 * sizeof(int32_t));
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const uint32_t a = (uint32_t) kEngramAffineRuns[3 * mid], b = (uint32_t) kEngramAffineRuns[3 * mid + 1];
        if (cp < a) hi = mid; else if (cp > b) lo = mid + 1;
        else { dst = (uint32_t) ((int32_t) cp + kEngramAffineRuns[3 * mid + 2]); return true; }
    }
    return false;
}

struct IndividualTable { struct Entry { uint32_t cp, off; uint8_t len; }; std::vector<Entry> entries; std::vector<uint8_t> utf8; };

const IndividualTable& individual_table() {
    static const IndividualTable tbl = [] {
        IndividualTable t; t.entries.reserve(kEngramMapCount); t.utf8.reserve(kEngramMapBytes);
        std::vector<uint8_t> raw(kEngramMapBytes);
        for (size_t i = 0; i < kEngramMapBytes; ++i) raw[i] = (uint8_t) ((kEngramMapWords[i / 8] >> ((i % 8) * 8)) & 0xFFu);
        size_t pos = 0; uint32_t prev = 0;
        while (pos < kEngramMapBytes) {
            uint32_t d = 0, sh = 0;
            for (;;) { const uint8_t b = raw[pos++]; d |= (uint32_t) (b & 0x7Fu) << sh; sh += 7; if ((b & 0x80u) == 0) break; }
            prev += d; const uint8_t len = raw[pos++]; const uint32_t off = (uint32_t) t.utf8.size();
            t.utf8.insert(t.utf8.end(), raw.begin() + (ptrdiff_t) pos, raw.begin() + (ptrdiff_t) (pos + len));
            pos += len; t.entries.push_back({prev, off, len});
        }
        return t;
    }();
    return tbl;
}

std::array<int16_t, 324> build_byte_of_cp() {
    std::array<int16_t, 324> tbl; tbl.fill(-1); uint32_t nxt = 256;
    for (uint32_t b = 0; b < 256; ++b)
        tbl[((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) ? b : nxt++] = (int16_t) b;
    return tbl;
}

std::string root_dir_of(const std::string& p) {
    uint64_t dummy = 0;
    if (platform::file_size(p, dummy)) {
        const size_t sep = p.find_last_of("/\\");
        return sep == std::string::npos ? "." : (sep == 0 ? "/" : (sep == 2 && p[1] == ':' ? p.substr(0, 3) : p.substr(0, sep)));
    }
    std::string d = p;
    while (d.size() > 1 && (d.back() == '/' || d.back() == '\\') && !(d.size() == 3 && d[1] == ':')) d.pop_back();
    return d;
}

}  // namespace

bool synthesize_engram_primes(const std::vector<uint64_t>& expected_num_embeddings, int max_ngram, int n_heads,
                              uint64_t vocab_size, std::vector<uint64_t>& out_sizes,
                              std::vector<uint64_t>& out_offsets, std::string& err) {
    out_sizes.clear(); out_offsets.clear();
    if (expected_num_embeddings.empty() || max_ngram < 2 || n_heads <= 0 || vocab_size == 0) {
        err = "deepseek41: invalid Engram prime parameters"; return false;
    }
    std::unordered_set<uint64_t> seen;
    seen.reserve(expected_num_embeddings.size() * (size_t) (max_ngram - 1) * (size_t) n_heads * 2u);
    uint64_t total_off = 0;
    for (size_t li = 0; li < expected_num_embeddings.size(); ++li) {
        uint64_t layer_sum = 0;
        for (int ord = 0; ord < max_ngram - 1; ++ord) {
            uint64_t cur = vocab_size - 1;
            for (int h = 0; h < n_heads; ++h) {
                ++cur;
                while (!is_prime_u64(cur) || seen.count(cur) != 0) ++cur;
                seen.insert(cur); out_sizes.push_back(cur); out_offsets.push_back(total_off);
                total_off += cur; layer_sum += cur;
            }
        }
        if (layer_sum != expected_num_embeddings[li]) {
            err = "deepseek41: Engram layer " + std::to_string(li) + " prime sum " + std::to_string(layer_sum) +
                  " != engram_num_embeddings " + std::to_string(expected_num_embeddings[li]);
            return false;
        }
    }
    return true;
}

std::vector<uint64_t> synthesize_engram_multipliers(const std::vector<int>& layer_ids, int max_ngram,
                                                    uint64_t compressed_vocab) {
    std::vector<uint64_t> out;
    if (layer_ids.empty() || max_ngram <= 0 || compressed_vocab == 0) return out;
    const uint64_t half_lim = ((uint64_t) std::numeric_limits<int64_t>::max() / compressed_vocab) / 2ull;
    const uint64_t bound = half_lim > 1ull ? half_lim : 1ull;
    out.reserve(layer_ids.size() * (size_t) max_ngram);
    for (int layer : layer_ids) {
        Pcg64 rng(10007ull * (uint64_t) layer);
        for (int i = 0; i < max_ngram; ++i) out.push_back(rng.bounded(bound) * 2ull + 1ull);
    }
    return out;
}

std::string engram_key_text(std::string_view utf8) {
    std::vector<uint32_t> in_cps, cps;
    bool has_fffd = false;
    if (!decode_utf8_strict(utf8, in_cps, has_fffd)) return std::string(utf8);
    cps.reserve(in_cps.size() + 8);
    const IndividualTable& tbl = individual_table();
    const size_t n_empty = sizeof(kEngramEmptyRanges) / (2 * sizeof(uint32_t));
    for (uint32_t cp : in_cps) {
        if (cp >= 0xAC00u && cp <= 0xD7A3u) {
            const uint32_t s = cp - 0xAC00u;
            cps.push_back(0x1100u + s / 588u); cps.push_back(0x1161u + (s % 588u) / 28u);
            if (const uint32_t t = s % 28u; t != 0) cps.push_back(0x11A7u + t);
            continue;
        }
        if (in_u32_ranges(cp, kEngramEmptyRanges, n_empty)) continue;
        uint32_t mapped = 0;
        if (lookup_affine(cp, mapped)) { cps.push_back(mapped); continue; }
        auto it = std::lower_bound(tbl.entries.begin(), tbl.entries.end(), cp,
                                   [](const IndividualTable::Entry& e, uint32_t v) { return e.cp < v; });
        if (it != tbl.entries.end() && it->cp == cp) {
            std::vector<uint32_t> sub; bool sf = false;
            decode_utf8_strict(std::string_view(reinterpret_cast<const char*>(tbl.utf8.data() + it->off), it->len), sub, sf);
            cps.insert(cps.end(), sub.begin(), sub.end());
        } else cps.push_back(cp);
    }
    const size_t n_cased = sizeof(kEngramCasedRanges) / (2 * sizeof(uint32_t));
    const size_t n_ci = sizeof(kEngramCaseIgnorableRanges) / (2 * sizeof(uint32_t));
    for (size_t i = 0; i < cps.size(); ++i) {
        if (cps[i] != 0x03A3u) continue;
        bool bef = false, aft = false;
        for (size_t j = i; j-- > 0;) {
            if (in_u32_ranges(cps[j], kEngramCasedRanges, n_cased)) { bef = true; break; }
            if (!in_u32_ranges(cps[j], kEngramCaseIgnorableRanges, n_ci)) break;
        }
        for (size_t j = i + 1; j < cps.size(); ++j) {
            if (in_u32_ranges(cps[j], kEngramCasedRanges, n_cased)) { aft = true; break; }
            if (!in_u32_ranges(cps[j], kEngramCaseIgnorableRanges, n_ci)) break;
        }
        cps[i] = (bef && !aft) ? 0x03C2u : 0x03C3u;
    }
    std::vector<uint32_t> col; col.reserve(cps.size());
    bool in_run = false;
    for (uint32_t cp : cps) {
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') { if (!in_run) { col.push_back(' '); in_run = true; } }
        else { col.push_back(cp); in_run = false; }
    }
    if (col.size() == 1 && col[0] == ' ') col[0] = 0xE000u;
    const auto is_ws = [](uint32_t cp) {
        return std::binary_search(kEngramWhiteSpace, kEngramWhiteSpace + sizeof(kEngramWhiteSpace) / sizeof(uint32_t), cp);
    };
    size_t a = 0, b = col.size();
    while (a < b && is_ws(col[a])) ++a;
    while (b > a && is_ws(col[b - 1])) --b;
    std::string out; out.reserve((b - a) * 2);
    for (size_t i = a; i < b; ++i) encode_cp_utf8(col[i] == 0xE000u ? (uint32_t) ' ' : col[i], out);
    return out;
}

bool synthesize_engram_token_map(const std::vector<std::string>& tokens, const std::vector<uint8_t>& is_added,
                                 std::vector<int32_t>& out_map, uint64_t& out_compressed_vocab, std::string& err) {
    out_map.clear(); out_compressed_vocab = 0;
    if (tokens.size() != is_added.size()) { err = "deepseek41: token/added size mismatch"; return false; }
    static const auto byte_of = build_byte_of_cp();
    std::unordered_map<std::string, int32_t> key_to_new;
    key_to_new.reserve(tokens.size()); out_map.reserve(tokens.size());
    std::vector<uint32_t> tmp; std::string dec, key;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string& tok = tokens[i]; bool fffd = false, valid = true;
        if (is_added[i] != 0) { valid = decode_utf8_strict(tok, tmp, fffd); dec = tok; }
        else {
            bool tf = false;
            if (!decode_utf8_strict(tok, tmp, tf)) { err = "deepseek41: non-UTF8 token in tokenizer.json"; return false; }
            dec.clear(); dec.reserve(tmp.size());
            for (uint32_t cp : tmp) {
                if (cp >= byte_of.size() || byte_of[cp] < 0) { err = "deepseek41: token outside byte alphabet"; return false; }
                dec.push_back((char) (uint8_t) byte_of[cp]);
            }
            valid = decode_utf8_strict(dec, tmp, fffd);
        }
        if (!valid || fffd) key = tok;
        else { std::string norm = engram_key_text(dec); key = norm.empty() ? dec : std::move(norm); }
        auto [it, _] = key_to_new.emplace(key, (int32_t) key_to_new.size());
        out_map.push_back(it->second);
    }
    out_compressed_vocab = key_to_new.size();
    return true;
}

bool synthesize_engram_token_map_from_dir(const std::string& root_dir, int64_t n_vocab,
                                          uint64_t expected_compressed_vocab, std::vector<int32_t>& out_map, std::string& err) {
    const std::string root = root_dir_of(root_dir);
    const std::string tok_path = (!root.empty() && (root.back() == '/' || root.back() == '\\')) ? (root + "tokenizer.json") : (root + "/tokenizer.json");
    uint64_t fsz = 0;
    if (!platform::file_size(tok_path, fsz) || fsz == 0 || fsz > (64ull << 20)) { err = "deepseek41: cannot read " + tok_path; return false; }
    std::string raw((size_t) fsz, '\0');
    const int fd = platform::open_fd_utf8(tok_path);
    const bool rok = fd >= 0 && platform::pread_all(fd, raw.data(), fsz, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!rok) { err = "deepseek41: failed reading " + tok_path; return false; }
    core::Json tj;
    if (!core::parse_json(raw.data(), raw.size(), tj, err, true) || !tj.is_object()) { err = "deepseek41: invalid tokenizer.json"; return false; }
    const core::Json *model = tj.get("model"), *mtype = (model && model->is_object()) ? model->get("type") : nullptr;
    const core::Json *dec = tj.get("decoder"), *dtype = (dec && dec->is_object()) ? dec->get("type") : nullptr;
    const core::Json* vocab = (model && model->is_object()) ? model->get("vocab") : nullptr;
    if (!mtype || !mtype->is_string() || mtype->s != "BPE" || !dtype || !dtype->is_string() || dtype->s != "ByteLevel" || !vocab || !vocab->is_object()) {
        err = "deepseek41: tokenizer.json is not a ByteLevel BPE tokenizer"; return false;
    }
    if (n_vocab <= 0 || n_vocab > (16ll << 20)) { err = "deepseek41: invalid vocab_size"; return false; }
    std::vector<std::string> tokens((size_t) n_vocab);
    std::vector<uint8_t> present((size_t) n_vocab, 0), is_added((size_t) n_vocab, 0);
    for (const auto& [tok, vj] : vocab->members) {
        if (vj.type != core::Json::Type::Int || vj.neg || vj.u >= (uint64_t) n_vocab) { err = "deepseek41: vocab id out of range"; return false; }
        tokens[(size_t) vj.u] = tok; present[(size_t) vj.u] = 1;
    }
    if (const core::Json* added = tj.get("added_tokens"); added && added->is_array()) {
        for (const core::Json& a : added->items) {
            const core::Json *id = a.is_object() ? a.get("id") : nullptr, *c = a.is_object() ? a.get("content") : nullptr;
            if (!id || id->type != core::Json::Type::Int || id->neg || id->u >= (uint64_t) n_vocab || !c || !c->is_string()) { err = "deepseek41: invalid added_tokens"; return false; }
            tokens[(size_t) id->u] = c->s; present[(size_t) id->u] = 1; is_added[(size_t) id->u] = 1;
        }
    }
    for (int64_t i = 0; i < n_vocab; ++i) if (!present[(size_t) i]) tokens[(size_t) i] = "[PAD" + std::to_string(i) + "]";
    uint64_t cvocab = 0;
    if (!synthesize_engram_token_map(tokens, is_added, out_map, cvocab, err)) return false;
    if (cvocab != expected_compressed_vocab) { err = "deepseek41: compressed token map has " + std::to_string(cvocab) + " ids, config.json says " + std::to_string(expected_compressed_vocab); return false; }
    return true;
}

}  // namespace basalt::models::deepseek41
