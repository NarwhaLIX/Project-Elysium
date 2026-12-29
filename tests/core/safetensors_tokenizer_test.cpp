// tests/core/safetensors_tokenizer_test.cpp - pure-host CPU tests for lazy ModelFile::Section::held
// HF safetensors tokenizer synthesis, unique-key collision handling, grammar PackVocab, and BPE round-trip.
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_provider.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"

#ifdef BASALT_HAS_QWEN35
#include "models/qwen35/safetensors_layout.hpp"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace basalt::core;

[[maybe_unused]] fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / (std::string("basalt_st_tok_") + tag + "_" + std::to_string(ns));
        fs::create_directories(dir);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

bool write_text(const fs::path& p, const std::string& s) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), (std::streamsize) s.size());
    return (bool) f;
}

bool write_dummy_shard(const fs::path& p) {
    const std::string hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[0,4]}}";
    const uint64_t hlen = hdr.size();
    const uint8_t payload[4] = {0, 0, 0, 0};
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    f.write(reinterpret_cast<const char*>(payload), sizeof payload);
    return (bool) f;
}

std::string utf8_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80) out += (char) cp;
    else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    else { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
    return out;
}

std::string json_quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned) c); out += buf; }
        else out += (char) c;
    }
    out += '"';
    return out;
}

// Build a valid byte-level BPE tokenizer.json with all 256 byte tokens, 76 mixed string/array merges,
// duplicate added-token collision, special=true & special=false added tokens, and sparse gap IDs.
std::string make_mock_tokenizer_json(bool ignore_merges = false, const char* model_type = "BPE") {
    std::vector<std::string> byte_tok(256);
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        byte_tok[(size_t) b] = utf8_cp(plain ? (uint32_t) b : next_cp++);
    }
    std::vector<std::pair<std::string, int>> vocab;
    for (int b = 0; b < 256; ++b) vocab.emplace_back(byte_tok[(size_t) b], b);
    struct MergeSpec { std::string a, b; bool as_array; };
    std::vector<MergeSpec> merges = {
        {"H", "e", false}, {"l", "l", true}, {"ll", "o", false}, {"He", "llo", true},
        {"u", "s", false}, {"e", "r", true}, {"us", "er", false},
    };
    for (int i = 0; i < 69; ++i) {
        const std::string lhs = byte_tok[(size_t) ('a' + (i % 13))];
        const std::string rhs = byte_tok[(size_t) ('n' + ((i / 13) % 13))];
        merges.push_back({lhs, rhs, (i % 2) == 1});
    }
    int next_id = 256;
    for (const auto& m : merges) vocab.emplace_back(m.a + m.b, next_id++);
    // Duplicate string collision: "<think>" in model.vocab at 340 AND added_tokens at 350.
    vocab.emplace_back("<think>", 340);

    std::string js = "{\"version\":\"1.0\",\"added_tokens\":[";
    js += "{\"id\":350,\"content\":\"<think>\",\"special\":false},";
    js += "{\"id\":351,\"content\":\"</think>\",\"special\":false},";
    js += "{\"id\":352,\"content\":\"<|im_start|>\",\"special\":true},";
    js += "{\"id\":353,\"content\":\"<|im_end|>\",\"special\":true},";
    js += "{\"id\":354,\"content\":\"<|endoftext|>\",\"special\":false}";
    js += "],\"model\":{\"type\":";
    js += json_quote(model_type);
    js += ",\"ignore_merges\":";
    js += ignore_merges ? "true" : "false";
    js += ",\"vocab\":{";
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (i) js += ',';
        js += json_quote(vocab[i].first) + ":" + std::to_string(vocab[i].second);
    }
    js += "},\"merges\":[";
    for (size_t i = 0; i < merges.size(); ++i) {
        if (i) js += ',';
        if (merges[i].as_array) js += "[" + json_quote(merges[i].a) + "," + json_quote(merges[i].b) + "]";
        else js += json_quote(merges[i].a + " " + merges[i].b);
    }
    js += "]}}";
    return js;
}

void test_mock_provider_tokenizer_options() {
    class MockTokProvider final : public SafetensorsLayoutProvider {
    public:
        const char* arch() const override { return "mock_tok_arch"; }
        Match match_config(const Json& cfg, const SafetensorsDir&, std::string&) const override {
            const Json* mt = cfg.get("model_type"); return (mt && mt->is_string() && mt->s == "mock_tok_arch") ? Match::Yes : Match::No;
        }
        bool populate_dir(const SafetensorsDir&, const Json&, DirSummary& out, std::string&) const override { out.arch = "mock_tok_arch"; out.n_vocab = 360; return true; }
        bool build_pack_meta(const SafetensorsDir&, const Json&, Json& m, std::vector<ModelFile::Section>&, std::string&) const override { m = Json{}; m.type = Json::Type::Object; return true; }
        bool build_virtual_gguf(const SafetensorsDir&, const Json&, basalt::VirtualGguf& v, std::string&) const override { v.no_mmap = true; return true; }
        TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json&) const override {
            TokenizerLayoutOptions o; o.pre = "mockpre"; o.allow_ignore_merges = true; o.angle_pipe_specials = false; o.expected_split_regex = "\\s+|\\S+"; return o;
        }
    };
    register_safetensors_provider(std::make_unique<MockTokProvider>());
    const std::string cfg = "{\"model_type\":\"mock_tok_arch\",\"vocab_size\":360}", tok = make_mock_tokenizer_json(true, "BPE");
    {
        TempDir td("mock_opts_ok"); std::string good_tok = tok;
        good_tok.insert(good_tok.size() - 1, ",\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\s+|\\\\S+\"}}]}");
        check(write_text(td.dir / "config.json", cfg) && write_text(td.dir / "tokenizer.json", good_tok) && write_dummy_shard(td.dir / "m.safetensors"), "mock_opts: write fixture");
        ModelFile mf; std::string err; std::vector<uint8_t> cj, tj; Json jt;
        check(mf.open(from_path(td.dir), err, true) && read_range(mf.range("tokenizer/tokenizer.json"), cj, err) && read_range(mf.range("tokenizer/token_type.json"), tj, err) &&
              std::string_view((const char*) cj.data(), cj.size()) == "{\"pre\": \"mockpre\"}" &&
              parse_json((const char*) tj.data(), tj.size(), jt, err, true) && jt.items[352].i64() == 3 && jt.items[354].i64() == 4,
              "mock_opts: pre='mockpre', ignore_merges=true, angle_pipe_specials=false");
    }
    {
        TempDir td("mock_opts_bad"); std::string bad_tok = tok;
        bad_tok.insert(bad_tok.size() - 1, ",\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\"wrong\"}}");
        check(write_text(td.dir / "config.json", cfg) && write_text(td.dir / "tokenizer.json", bad_tok) && write_dummy_shard(td.dir / "m.safetensors"), "mock_opts: bad split");
        ModelFile mf; std::string err;
        check(mf.open(from_path(td.dir), err, true) && mf.find("tokenizer/vocab.json") == nullptr, "mock_opts: split mismatch rejected");
    }
}

void test_filerange_held_empty() {
    FileRange empty_r;
    check(empty_r.empty(), "default FileRange is empty");
    FileRange held_r;
    held_r.held = std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{'o', 'k'});
    held_r.bytes = 2;
    check(!held_r.empty(), "FileRange with held bytes and empty path is non-empty");
    check(held_r.exists() && held_r.size() == 2, "FileRange with held bytes reports exists() and size()");
    std::vector<uint8_t> out;
    std::string err;
    check(read_range(held_r, out, err) && out.size() == 2 && out[0] == 'o' && out[1] == 'k',
          "read_range returns held bytes");
}

#ifdef BASALT_HAS_QWEN35
const std::string kMockConfig =
    "{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\","
    "\"num_hidden_layers\":1,\"hidden_size\":64,\"vocab_size\":360,\"num_attention_heads\":2,"
    "\"num_key_value_heads\":1,\"head_dim\":32,\"num_experts\":2,\"num_experts_per_tok\":1,"
    "\"moe_intermediate_size\":64,\"shared_expert_intermediate_size\":64}}";

void test_mock_hf_tokenizer_synthesis() {
    TempDir td("mock");
    check(write_text(td.dir / "config.json", kMockConfig) &&
          write_text(td.dir / "tokenizer.json", make_mock_tokenizer_json()) &&
          write_dummy_shard(td.dir / "model-00001-of-00001.safetensors"),
          "mock: wrote HF checkpoint fixture");

    ModelFile mf;
    std::string err;
    check(mf.open(from_path(td.dir), err, true), "mock: ModelFile::open succeeds");
    check(mf.sections().empty(), "mock: ModelFile::open stays lazy (0 sections parsed on open)");
    check(mf.find("dense") == nullptr && mf.sections().empty(),
          "mock: non-tokenizer lookup does not trigger tokenizer synthesis");

    const FileRange vr = mf.range("tokenizer/vocab.json");
    check(!vr.empty() && vr.held != nullptr && vr.exists() && vr.size() > 0,
          "mock: lazy range(tokenizer/vocab.json) returns non-empty held FileRange");

    std::vector<uint8_t> vj, mj, tj, cj, vj2;
    check(read_range(vr, vj, err) && mf.read("tokenizer/vocab.json", vj2, err) && vj == vj2,
          "mock: ModelFile::read and read_range(range) match for tokenizer/vocab.json");
    check(read_range(mf.range("tokenizer/merges.txt"), mj, err) &&
          read_range(mf.range("tokenizer/token_type.json"), tj, err) &&
          read_range(mf.range("tokenizer/tokenizer.json"), cj, err),
          "mock: all 4 tokenizer/* sections readable via range/read_range");

    const std::string_view cfg_sv(reinterpret_cast<const char*>(cj.data()), cj.size());
    check(cfg_sv.find("\"pre\": \"qwen35\"") != std::string_view::npos,
          "mock: tokenizer/tokenizer.json matches protocol.cpp '\"pre\": \"qwen35\"' contract");

    const std::string_view merges_sv(reinterpret_cast<const char*>(mj.data()), mj.size());
    check(!merges_sv.empty() && merges_sv.back() != '\n',
          "mock: tokenizer/merges.txt has NO trailing newline");
    size_t n_lines = 1;
    for (char c : merges_sv) if (c == '\n') ++n_lines;
    check(n_lines == 76, "mock: tokenizer/merges.txt keeps all 76 (> 64) mixed string/array merges");

    Json jv, jt;
    check(parse_json(reinterpret_cast<const char*>(vj.data()), vj.size(), jv, err, true) && jv.is_object(),
          "mock: vocab.json parses as JSON object");
    check(parse_json(reinterpret_cast<const char*>(tj.data()), tj.size(), jt, err, true) && jt.is_array(),
          "mock: token_type.json parses as JSON array");
    check(jv.members.size() == 360 && jt.items.size() == 360,
          "mock: dense unique vocab invariant len(vocab) == len(types) == n_vocab (360)");

    auto id_of = [&](const std::string& k) -> int64_t {
        const Json* p = jv.get(k);
        return p ? p->i64() : -1;
    };
    check(id_of("[DUP340]") == 340 && jt.items[340].i64() == 5,
          "mock: duplicate token collision replaces shadowed ID 340 with [DUP340] / UNUSED(5)");
    check(id_of("<think>") == 350 && jt.items[350].i64() == 4 &&
          id_of("</think>") == 351 && jt.items[351].i64() == 4,
          "mock: special=false added tokens get USER_DEFINED(4)");
    check(id_of("<|im_start|>") == 352 && jt.items[352].i64() == 3 &&
          id_of("<|im_end|>") == 353 && jt.items[353].i64() == 3 &&
          id_of("<|endoftext|>") == 354 && jt.items[354].i64() == 3,
          "mock: special=true and <|...|> added tokens get CONTROL(3)");
    check(id_of("[PAD345]") == 345 && jt.items[345].i64() == 5 &&
          id_of("[PAD359]") == 359 && jt.items[359].i64() == 5,
          "mock: sparse gaps filled with [PADi] / UNUSED(5)");

    // Grammar decode_pack_bytes & vocab_from_pack
    const std::string_view vj_sv(reinterpret_cast<const char*>(vj.data()), vj.size());
    const std::string_view tj_sv(reinterpret_cast<const char*>(tj.data()), tj.size());
    std::vector<std::string> decoded;
    basalt::program::grammar::PackVocab pv;
    const std::vector<int32_t> ends{353, 354};
    check(basalt::program::grammar::decode_pack_bytes(vj_sv, tj_sv, 360, ends, decoded, pv, err),
          "mock: grammar::decode_pack_bytes succeeds");
    check(basalt::program::grammar::vocab_from_pack(vj_sv, tj_sv, 360, ends, pv, err) &&
          pv.vocab != nullptr && pv.think_open == 350 && pv.think_close == 351,
          "mock: grammar::vocab_from_pack succeeds with think markers");

    // C++ BPE Tokenizer load & round-trip
    basalt::program::Tokenizer tok;
    tok.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
    check(tok.load(vj_sv, merges_sv, tj_sv, err), "mock: BPE Tokenizer::load succeeds");
    std::vector<int32_t> ids;
    const std::string prompt = "<|im_start|>user\nHello<|im_end|>";
    check(tok.encode(prompt, true, {}, {}, ids, err), "mock: BPE Tokenizer::encode succeeds");
    std::string rebuilt;
    for (int32_t id : ids) rebuilt += tok.token_bytes(id);
    check(rebuilt == prompt && !ids.empty() && ids.front() == 352 && ids.back() == 353 && ids.size() == 5,
          "mock: BPE round-trip exact and merges 'user' & 'Hello' (5 tokens total)");
}

void test_compat_and_single_shard() {
    TempDir td("compat");
    const fs::path shard = td.dir / "model.safetensors";
    check(write_text(td.dir / "config.json", kMockConfig) &&
          write_text(td.dir / "tokenizer-compat" / "tokenizer.json", make_mock_tokenizer_json()) &&
          write_dummy_shard(shard),
          "compat: wrote tokenizer-compat fixture");
    ModelFile mf_dir, mf_file;
    std::string err;
    check(mf_dir.open(from_path(td.dir), err, true) && !mf_dir.range("tokenizer/vocab.json").empty(),
          "compat: directory path resolves tokenizer-compat/tokenizer.json");
    check(mf_file.open(from_path(shard), err, true) && !mf_file.range("tokenizer/vocab.json").empty(),
          "compat: single .safetensors file path resolves parent tokenizer-compat/tokenizer.json");
}

void test_graceful_degradation() {
    // 1. Missing tokenizer.json
    {
        TempDir td("missing");
        check(write_text(td.dir / "config.json", kMockConfig) && write_dummy_shard(td.dir / "m.safetensors"),
              "degrade: write missing-tokenizer fixture");
        ModelFile mf;
        std::string err;
        check(mf.open(from_path(td.dir), err, true), "degrade: open succeeds without tokenizer.json");
        check(mf.find("tokenizer/vocab.json") == nullptr && mf.range("tokenizer/vocab.json").empty(),
              "degrade: missing tokenizer.json degrades cleanly");
    }
    // 2. Malformed JSON
    {
        TempDir td("badjson");
        check(write_text(td.dir / "config.json", kMockConfig) &&
              write_text(td.dir / "tokenizer.json", "{not valid json") &&
              write_dummy_shard(td.dir / "m.safetensors"),
              "degrade: write malformed tokenizer.json fixture");
        ModelFile mf;
        std::string err;
        check(mf.open(from_path(td.dir), err, true) && mf.find("tokenizer/vocab.json") == nullptr,
              "degrade: malformed tokenizer.json degrades cleanly");
    }
    // 3. Non-BPE model.type
    {
        TempDir td("wordpiece");
        check(write_text(td.dir / "config.json", kMockConfig) &&
              write_text(td.dir / "tokenizer.json", make_mock_tokenizer_json(false, "WordPiece")) &&
              write_dummy_shard(td.dir / "m.safetensors"),
              "degrade: write WordPiece fixture");
        ModelFile mf;
        std::string err;
        check(mf.open(from_path(td.dir), err, true) && mf.find("tokenizer/vocab.json") == nullptr,
              "degrade: non-BPE model.type rejected cleanly");
    }
    // 4. ignore_merges: true refused
    {
        TempDir td("ignmerges");
        check(write_text(td.dir / "config.json", kMockConfig) &&
              write_text(td.dir / "tokenizer.json", make_mock_tokenizer_json(true, "BPE")) &&
              write_dummy_shard(td.dir / "m.safetensors"),
              "degrade: write ignore_merges=true fixture");
        ModelFile mf;
        std::string err;
        check(mf.open(from_path(td.dir), err, true) && mf.find("tokenizer/vocab.json") == nullptr,
              "degrade: ignore_merges=true refused cleanly (never emits qwen4)");
    }
    // 5. Out-of-range / negative ID
    {
        TempDir td("badid");
        const std::string bad = "{\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":-1},\"merges\":[]}}";
        check(write_text(td.dir / "config.json", kMockConfig) &&
              write_text(td.dir / "tokenizer.json", bad) &&
              write_dummy_shard(td.dir / "m.safetensors"),
              "degrade: write negative-id fixture");
        ModelFile mf;
        std::string err;
        check(mf.open(from_path(td.dir), err, true) && mf.find("tokenizer/vocab.json") == nullptr,
              "degrade: negative vocab id rejected cleanly");
    }
    // 6. INT64_MAX token ID with vocab_size omitted (dir.n_vocab() == 0) must not overflow max_id + 1
    {
        TempDir td("maxid_ovf");
        const std::string cfg_no_vocab = "{\"model_type\":\"qwen3_5_moe\",\"text_config\":{\"model_type\":\"qwen3_5_moe_text\"}}";
        const std::string bad = "{\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":9223372036854775807},\"merges\":[]}}";
        check(write_text(td.dir / "config.json", cfg_no_vocab) &&
              write_text(td.dir / "tokenizer.json", bad) &&
              write_dummy_shard(td.dir / "m.safetensors"),
              "degrade: write INT64_MAX id without vocab_size fixture");
        ModelFile mf;
        std::string err;
        check(mf.open(from_path(td.dir), err, true) && mf.safetensors()->n_vocab() == 0 &&
              mf.find("tokenizer/vocab.json") == nullptr,
              "degrade: INT64_MAX vocab id rejected without signed overflow UB");
    }
}

void test_live_cached_snapshot() {
    std::string home;
    if (const char* up = std::getenv("USERPROFILE")) home = up;
    else if (const char* hm = std::getenv("HOME")) home = hm;
    if (home.empty()) return;
    const fs::path snap = to_path(home) / ".cache" / "huggingface" / "hub" /
                          "models--Cadododoom--Qwen3.6-35B-A3B-TextOnly-FP4" / "snapshots" /
                          "d5a133031b08a21f59c8c57478c1ef1134e66e64";
    if (!fs::exists(snap)) {
        std::printf("skip live cached snapshot (not present)\n");
        return;
    }
    ModelFile mf_cold, mf;
    std::string err;
    check(mf_cold.open(from_path(snap), err, true), "live35b: cold ModelFile::open");
    const auto t0 = std::chrono::steady_clock::now();
    check(mf.open(from_path(snap), err, true), "live35b: warm ModelFile::open");
    const double ms_open = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("info live35b warm_open=%.2f ms sections=%zu\n", ms_open, mf.sections().size());
    check(ms_open < 150.0 && mf.sections().empty(), "live35b: warm open < 150ms with 0 eager tokenizer work");

    const auto t1 = std::chrono::steady_clock::now();
    std::vector<uint8_t> vj, mj, tj, cj;
    check(read_range(mf.range("tokenizer/vocab.json"), vj, err) &&
          read_range(mf.range("tokenizer/merges.txt"), mj, err) &&
          read_range(mf.range("tokenizer/token_type.json"), tj, err) &&
          read_range(mf.range("tokenizer/tokenizer.json"), cj, err),
          "live35b: lazy tokenizer/* synthesis reads all 4 sections");
    const double ms_tok = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("info live35b lazy_tok=%.2f ms vocab_bytes=%zu merges_bytes=%zu\n", ms_tok, vj.size(), mj.size());
    check(!mj.empty() && mj.back() != '\n', "live35b: merges.txt has no trailing newline");
    const std::string_view vj_sv(reinterpret_cast<const char*>(vj.data()), vj.size());
    const std::string_view mj_sv(reinterpret_cast<const char*>(mj.data()), mj.size());
    const std::string_view tj_sv(reinterpret_cast<const char*>(tj.data()), tj.size());
    basalt::program::grammar::PackVocab pv;
    check(basalt::program::grammar::vocab_from_pack(vj_sv, tj_sv, (size_t) mf.safetensors()->n_vocab(), {}, pv, err) &&
          pv.vocab != nullptr,
          "live35b: grammar::vocab_from_pack succeeds on 248,320-token Qwen3.6 vocab");
    basalt::program::Tokenizer tok;
    tok.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
    std::vector<int32_t> ids;
    const std::string s = "<|im_start|>user\nHello<|im_end|>";
    check(tok.load(vj_sv, mj_sv, tj_sv, err) && tok.encode(s, true, {}, {}, ids, err),
          "live35b: BPE Tokenizer::load & encode succeed on real Qwen3.6 tokenizer");
    std::string rebuilt;
    for (int32_t id : ids) rebuilt += tok.token_bytes(id);
    check(rebuilt == s && ids.size() < s.size(), "live35b: BPE round-trip exact");
}
#endif

}  // namespace

int main() {
    test_filerange_held_empty();
    test_mock_provider_tokenizer_options();
#ifdef BASALT_HAS_QWEN35
    basalt::models::qwen35::register_safetensors_provider();
    test_mock_hf_tokenizer_synthesis();
    test_compat_and_single_shard();
    test_graceful_degradation();
    test_live_cached_snapshot();
#endif
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
