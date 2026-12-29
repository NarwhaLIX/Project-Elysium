// tests/models/deepseek41/safetensors_test.cpp - gated pure-host parity & negative tests for deepseek41 direct HF.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "models/deepseek41/engram_synth.hpp"
#include "models/deepseek41/safetensors_layout.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace ds = basalt::models::deepseek41;
namespace ng = basalt::ngram;
using namespace basalt::core;

fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }

int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }

struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        dir = to_path(basalt::platform::temp_dir()) / (std::string("basalt_ds41_st_") + tag + "_" +
              std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};
bool write_text(const fs::path& p, const std::string& s) { std::ofstream f(p, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize) s.size()); return (bool) f; }

struct SynTensor { std::string name, dtype; std::vector<uint64_t> shape; std::vector<uint8_t> data; };
bool write_shard(const fs::path& p, const std::vector<SynTensor>& ts) {
    std::string hdr = "{"; uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) hdr += (j ? "," : "") + std::to_string(ts[i].shape[j]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].data.size()) + "]}";
        off += ts[i].data.size();
    }
    hdr += "}"; const uint64_t hlen = hdr.size();
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& t : ts) if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    return (bool) f;
}

std::string find_python_with_numpy() {
    const fs::path root = to_path(BASALT_SOURCE_DIR);
    for (const std::string& c : {from_path(root / ".venv" / "Scripts" / "python.exe"),
                                 from_path(root / ".venv" / "bin" / "python"), std::string("python3"), std::string("python")})
        if (basalt::platform::spawn_and_wait({c, "-c", "import numpy"}) == 0) return c;
    return {};
}

void test_engram_synth_golden() {
    // 1. Primes with global `seen` set vs DeepSeek-V4.1-Flash-1017 golden values.
    std::vector<uint64_t> sizes, offs, bad_s, bad_o; std::string err;
    check(ds::synthesize_engram_primes({384006168ull, 384016682ull}, 4, 8, 16000000ull, sizes, offs, err), "engram_primes: DeepSeek-V4.1-Flash-1017 sums match");
    const std::vector<uint64_t> head10 = {16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189, 16000207};
    check(sizes.size() == 48 && std::vector<uint64_t>(sizes.begin(), sizes.begin() + 10) == head10 && offs[0] == 0 && offs[1] == 16000057 && offs[2] == 16000057 + 16000079, "engram_primes: head10 & prefix-sum offsets exact");
    check(!ds::synthesize_engram_primes({384006167ull, 384016682ull}, 4, 8, 16000000ull, bad_s, bad_o, err), "engram_primes: rejects mismatched engram_num_embeddings");
    // 2. 256-bit PCG64 multipliers (x*2+1) vs NumPy golden values.
    const std::vector<uint64_t> want_m = {76632096046245ull, 4839876093313ull, 35959672319349ull, 73987337458391ull, 67716810739261ull, 51510806800915ull, 30921347202721ull, 82619226485591ull};
    check(ds::synthesize_engram_multipliers({1, 14}, 4, 99092ull) == want_m, "engram_multipliers: 256-bit PCG64 matches NumPy golden bit-for-bit");
    // 3. Unicode engram_key_text: Hangul, NFKC, NFD(strip M*), Greek Final Sigma, RUNS, SENTINEL, 25-cp WHITE_SPACE.
    check(ds::engram_key_text("  The\tCat ") == "the cat", "key_text: RUNS + ASCII lower + strip");
    check(ds::engram_key_text(" ") == " " && ds::engram_key_text("\n\n") == " " && ds::engram_key_text("\t \r\n") == " ", "key_text: SENTINEL single-space preservation");
    check(ds::engram_key_text("Caf\xC3\xA9") == "cafe", "key_text: NFD strip Mn combining acute");
    check(ds::engram_key_text("\xE0\xA6\xBE\xE0\xA6\xB0") == "\xE0\xA6\xB0", "key_text: strip Mc spacing mark");
    check(ds::engram_key_text("\xEF\xAC\x81") == "fi", "key_text: NFKC ligature fi");
    check(ds::engram_key_text("\x1c""a\x1c") == "\x1c""a\x1c", "key_text: non-White_Space U+001C preserved");
    check(ds::engram_key_text("\xC2\xA0\xE2\x80\x83hi\xE3\x80\x80") == "hi", "key_text: 25-cp WHITE_SPACE trimmed");
    check(ds::engram_key_text("\xEA\xB0\x80") == "\xE1\x84\x80\xE1\x85\xA1" && ds::engram_key_text("\xED\x95\x9C") == "\xE1\x84\x92\xE1\x85\xA1\xE1\x86\xAB", "key_text: Hangul algorithmic LV / LVT decomposition");
    check(ds::engram_key_text("\xCE\xA3") == "\xCF\x83" && ds::engram_key_text("\xCE\x91\xCE\xA3") == "\xCE\xB1\xCF\x82" &&
          ds::engram_key_text("\xCE\x91\xCE\xA3\xCE\x91") == "\xCE\xB1\xCF\x83\xCE\xB1" && ds::engram_key_text("\xCE\x91\xCE\xA3'") == "\xCE\xB1\xCF\x82'" &&
          ds::engram_key_text("\xCE\x91\xCE\xA3'\xCE\x91") == "\xCE\xB1\xCF\x83'\xCE\xB1" && ds::engram_key_text("\xCE\xA3\xCE\xA3") == "\xCF\x83\xCF\x82" &&
          ds::engram_key_text("1\xCE\xA3") == "1\xCF\x83" && ds::engram_key_text("A\xF0\x9D\x9A\xBA") == "a\xCF\x82",
          "key_text: SpecialCasing Greek Final Sigma (Cased/Case_Ignorable + NFKC math sigma)");

    // 4. engram_token_map: exact test_checkpoint_deepseek41.py:397 vector + U+FFFD & empty fallback.
    const std::vector<std::string> toks = {"a", "A", "\xC4\xA0""a", "\xC4\xA0", "\xC4\xA0\xC4\xA0", "\xC3\xA0\xC2\xA6", "<x>"};
    const std::vector<uint8_t> added = {0, 0, 0, 0, 0, 0, 1};
    std::vector<int32_t> tmap; uint64_t cv = 0;
    check(ds::synthesize_engram_token_map(toks, added, tmap, cv, err) &&
          tmap == std::vector<int32_t>({0, 0, 0, 1, 1, 2, 3}) && cv == 4,
          "engram_token_map: exact golden vector & invalid-UTF8 fallback");
    // Combining-mark-only token normalizes to "" -> falls back to decoded text (distinct from "a").
    const std::vector<std::string> toks2 = {"a", "\xC3\xA0\xC2\xA6\xC2\xBE", "\xE0\xA6\xBE"};
    const std::vector<uint8_t> added2 = {0, 0, 1};
    check(ds::synthesize_engram_token_map(toks2, added2, tmap, cv, err) &&
          tmap == std::vector<int32_t>({0, 1, 1}) && cv == 2,
          "engram_token_map: empty-normalization fallback preserves decoded text");
}

void test_convert_py_full_parity() {
    const std::string py = find_python_with_numpy();
    if (py.empty()) return;
    TempDir td("pypar");
    const fs::path hf = td.dir / "hf", pack = td.dir / "ref.basalt";
    const std::string tools = from_path(to_path(BASALT_SOURCE_DIR) / "tools" / "convert");
    const std::string py_code =
        "import shutil, sys, pathlib; sys.path.insert(0, r'" + tools + "'); "
        "import test_checkpoint_deepseek41 as T, checkpoint_deepseek41 as D, convert as C; "
        "t = T.ReleaseTest(); t.setUp(); shutil.copytree(t.ck, r'" + from_path(hf) + "'); "
        "D.build(type('A', (), dict(checkpoint=r'" + from_path(hf) + "', out=r'" + from_path(pack) +
        "', stream_shards=False, workers=2, name='Tiny-DS', force=True))(), C.Job, C.source_record); t.tearDown()";
    check(basalt::platform::spawn_and_wait({py, "-c", py_code}) == 0, "parity: build synthetic HF dir + convert.py .basalt");

    ModelFile mf, ref;
    std::string err;
    check(mf.open(from_path(hf), err, true) && mf.source_kind() == ModelSourceKind::Safetensors &&
          mf.register_gguf_view(err) && ref.open(from_path(pack), err) && ref.load_meta(err),
          "parity: open HF dir & ref .basalt");
    const SafetensorsDir& st = *mf.safetensors();

    // 1. Verify experts.layout & byte-exact Type-39 MXFP4 experts vs ref "experts" section.
    std::vector<uint8_t> hf_lay, ref_lay;
    check(mf.read("experts.layout", hf_lay, err) && ref.read("experts.layout", ref_lay, err) && hf_lay == ref_lay,
          "parity: experts.layout byte-exact");
    std::vector<std::vector<RepackExpertSpec>> specs;
    check(ds::build_st_expert_specs(st, 0, 2, 4, 128, 128, specs, err), "parity: build_st_expert_specs");
    const auto* exp_sec = ref.find("experts");
    uint64_t off = 0; bool exp_eq = exp_sec != nullptr;
    for (int l = 0; l < 2 && exp_eq; ++l) {
        for (int e = 0; e < 4 && exp_eq; ++e) {
            const auto& sp = specs[(size_t) l][(size_t) e];
            std::vector<uint8_t> raw((size_t) sp.raw_bytes), got((size_t) sp.blob_bytes), want((size_t) sp.blob_bytes);
            for (uint8_t si = 0; si < sp.n_slices; ++si) {
                const auto& sl = sp.slices[si];
                if (!read_range_at(FileRange(st.shard_paths()[(size_t) sl.shard_idx], sl.file_offset, sl.bytes),
                                   0, raw.data() + sl.raw_offset, sl.bytes, err)) exp_eq = false;
            }
            if (!repack_expert_blob(sp.repack, raw.data(), raw.size(), got.data(), err) ||
                !read_range_at(FileRange(exp_sec->path, exp_sec->offset + off, want.size()), 0, want.data(), want.size(), err) ||
                got != want) exp_eq = false;
            off += sp.blob_bytes;
        }
    }
    check(exp_eq, "parity: all Type-39 MXFP4 experts byte-exact vs .basalt");

    // 2. Verify ALL dense tensors in ref "gguf" section (MXFP8, FP8->BF16, BF16, F32 widenings, engram_gate, embed).
    const auto* gg_sec = ref.find("gguf");
    const Json* rt = ref.meta().get("tensors");
    const Json* ht = mf.meta().get("tensors");
    bool dense_ok = gg_sec != nullptr && rt != nullptr && ht != nullptr;
    int checked_dense = 0;
    if (dense_ok) {
        for (const auto& [name, rj] : rt->members) {
            if (name == "per_layer_token_embd.weight") continue;
            const Json* hj = ht->get(name);
            if (!hj || hj->get("type_id")->u64() != rj.get("type_id")->u64() ||
                hj->get("bytes")->u64() != rj.get("bytes")->u64()) { dense_ok = false; break; }
            const uint64_t nb = rj.get("bytes")->u64();
            std::vector<uint8_t> want((size_t) nb), got((size_t) nb);
            if (!read_range_at(FileRange(gg_sec->path, gg_sec->offset + rj.get("offset")->u64(), nb), 0, want.data(), nb, err))
                { dense_ok = false; break; }
            if (name == "token_embd.weight") {
                const std::string ep = ds::st_embed_shard_path(st);
                if (ep.empty() || !read_range_at(FileRange(ep, hj->get("offset")->u64(), nb), 0, got.data(), nb, err) || got != want)
                    { dense_ok = false; break; }
            } else if (!ds::read_st_dense_tensor(st, name, (int) rj.get("type_id")->u64(), nb, got.data(), err) || got != want) {
                dense_ok = false; break;
            }
            ++checked_dense;
        }
    }
    check(dense_ok && checked_dense >= 20, "parity: all dense tensors (MXFP8/BF16/F32/engram_gate/embed) byte-exact vs .basalt");

    // 3. Verify Type-43 Engram rows via PleReader::open_split (Direct) AND open_ram_split vs ref "engram" section.
    const Json* re = ref.meta().get("engram");
    const uint64_t erows = re ? re->get("rows")->u64() : 0;
    std::vector<ds::StEngramShardSeg> esegs;
    check(ds::build_st_engram_segments(st, {1}, erows, esegs, err) && esegs.size() == 1, "parity: build_st_engram_segments");
    std::vector<uint8_t> ref_engram;
    check(ref.read("engram", ref_engram, err) && ref_engram.size() == erows * 264ull, "parity: read ref engram");
    ng::SplitTableSpec sspec;
    sspec.shard_paths = st.shard_paths();
    sspec.segments = {{esegs[0].row_start, esegs[0].row_count, esegs[0].codes_shard, esegs[0].codes_off,
                       esegs[0].scales_shard, esegs[0].scales_off}};
    sspec.code_row_bytes = 256; sspec.scale_row_bytes = 8; sspec.out_row_bytes = 264; sspec.assemble = &ds::engram_row_assemble;
    ng::PleReader pr;
    std::vector<uint32_t> all_r((size_t) erows);
    for (uint32_t r = 0; r < erows; ++r) all_r[r] = r;
    std::vector<uint8_t> got_dir((size_t) erows * 264), got_ram((size_t) erows * 264);
    check(pr.open_split(sspec, 16, 16, err) && pr.collect(pr.issue(all_r.data(), all_r.size(), got_dir.data()), err) &&
          got_dir == ref_engram, "parity: Type-43 Engram rows via PleReader::open_split byte-exact vs .basalt");
    std::vector<uint8_t> ecodes, escales;
    check(st.read_raw_bytes("layers.1.engram.embed.weight", ecodes, err) &&
          st.read_raw_bytes("layers.1.engram.embed.scale", escales, err) &&
          pr.open_ram_split(ecodes.data(), 256, escales.data(), 8, erows, 264, &ds::engram_row_assemble, err) &&
          pr.collect(pr.issue(all_r.data(), all_r.size(), got_ram.data()), err) && got_ram == ref_engram,
          "parity: Type-43 Engram rows via PleReader::open_ram_split byte-exact vs .basalt");

    // 4. Verify engram_token_map, primes, multipliers & <｜...｜> tokenizer parity vs .basalt.
    std::vector<int32_t> hf_tmap;
    check(ds::read_st_engram_token_map(mf, hf_tmap, err) && hf_tmap.size() == (size_t) st.n_vocab(),
          "parity: held engram.token_map matches vocab size");
    const Json* ref_tm = ref.meta().get("gguf_kv")->get("deepseek41.engram.token_map");
    bool tm_ok = ref_tm && ref_tm->items.size() == hf_tmap.size();
    for (size_t i = 0; tm_ok && i < hf_tmap.size(); ++i)
        if ((int64_t) hf_tmap[i] != ref_tm->items[i].i64()) tm_ok = false;
    const Json *he = mf.meta().get("engram");
    check(tm_ok && he && he->get("ple.layer_multipliers")->items.size() == re->get("ple.layer_multipliers")->items.size() &&
          he->get("ple.layer_multipliers")->items[0].u64() == re->get("ple.layer_multipliers")->items[0].u64() &&
          he->get("ple.head_vocab_sizes")->items[0].u64() == re->get("ple.head_vocab_sizes")->items[0].u64(),
          "parity: engram_token_map, multipliers & primes exact vs .basalt");

    std::vector<uint8_t> vj, tj, cj; Json jv, jt;
    check(mf.read("tokenizer/vocab.json", vj, err) && mf.read("tokenizer/token_type.json", tj, err) &&
          mf.read("tokenizer/tokenizer.json", cj, err) &&
          std::string_view((const char*) cj.data(), cj.size()) == "{\"pre\": \"joyai-llm\"}" &&
          parse_json((const char*) vj.data(), vj.size(), jv, err, true) &&
          parse_json((const char*) tj.data(), tj.size(), jt, err, true) &&
          jt.items.size() == 9 && jt.items[6].u64() == 3 && jt.items[7].u64() == 3 && jt.items[8].u64() == 3,
          "parity: joyai-llm tokenizer & full-width <｜...｜> specials == CONTROL (3)");
    basalt::program::grammar::PackVocab pv;
    check(basalt::program::grammar::vocab_from_pack({(const char*) vj.data(), vj.size()},
                                                    {(const char*) tj.data(), tj.size()}, 9, {7}, pv, err),
          "parity: grammar::vocab_from_pack accepts deepseek41 tokenizer");
}

void test_negatives() {
    std::string err;
    // 1. Hard-reject E4M3 NaN (0x7F / 0xFF) & E8M0 0xFF in fp8_block_to_mxfp8 and fp8_block_to_bf16.
    std::vector<uint8_t> codes(32 * 128, 0), scales(1 * 4, 127), out_mx(32 * 132);
    std::vector<uint16_t> out_bf(32 * 128);
    codes[5] = 0x7Fu;
    check(!ds::fp8_block_to_mxfp8(codes.data(), scales.data(), 32, 128, out_mx.data(), err) &&
          !ds::fp8_block_to_bf16(codes.data(), scales.data(), 32, 128, out_bf.data(), err),
          "neg: hard-reject E4M3 +NaN (0x7F)");
    codes[5] = 0xFFu;
    check(!ds::fp8_block_to_mxfp8(codes.data(), scales.data(), 32, 128, out_mx.data(), err) &&
          !ds::fp8_block_to_bf16(codes.data(), scales.data(), 32, 128, out_bf.data(), err),
          "neg: hard-reject E4M3 -NaN (0xFF)");
    codes[5] = 0x38u; scales[2] = 0xFFu;
    check(!ds::fp8_block_to_mxfp8(codes.data(), scales.data(), 32, 128, out_mx.data(), err) &&
          !ds::fp8_block_to_bf16(codes.data(), scales.data(), 32, 128, out_bf.data(), err),
          "neg: hard-reject E8M0 0xFF scale");
    // 2. Hard-reject non-exact BF16 (subnormal FP32 with low 16 bits != 0: E4M3 0x03 = 3/8 * 2^-6, sc = 0 -> 2^-127).
    codes[5] = 0x03u; scales[2] = 0x00u; scales[0] = 0x00u;
    check(!ds::fp8_block_to_bf16(codes.data(), scales.data(), 32, 128, out_bf.data(), err) &&
          err.find("BF16") != std::string::npos, "neg: hard-reject non-exact BF16");
    // 3. Hard-reject E8M0 0xFF in engram_row_assemble.
    std::vector<uint8_t> ec(256, 0), es(8, 127), eo(264);
    es[4] = 0xFFu;
    check(!ds::engram_row_assemble(nullptr, ec.data(), es.data(), eo.data(), err), "neg: engram_row_assemble rejects 0xFF");

    // 4. Hard-reject engram_compressed_vocab_size mismatch & raw BF16 experts on ModelFile::open().
    TempDir td("neg");
    const std::string tj = R"({"model":{"type":"BPE","vocab":{"a":0,"A":1,"b":2},"merges":[]},"decoder":{"type":"ByteLevel"},"added_tokens":[]})";
    const std::string cfg_bad_cv =
        R"({"model_type":"deepseek_v41","text_config":{"vocab_size":3,"hidden_size":128,"moe_intermediate_size":128,)"
        R"("num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"qk_rope_head_dim":16,)"
        R"("q_lora_rank":32,"o_lora_rank":32,"o_groups":2,"hidden_act":"silu","swiglu_limit":10.0,"rms_norm_eps":1e-20,)"
        R"("max_position_embeddings":4096,"rope_theta":10000,"rope_scaling":{"rope_type":"yarn","factor":16,"beta_fast":32,"beta_slow":1,"original_max_position_embeddings":1024},)"
        R"("n_routed_experts":1,"n_shared_experts":1,"num_experts_per_tok":1,"scoring_func":"sqrtsoftplus","norm_topk_prob":true,)"
        R"("routed_scaling_factor":1.0,"sliding_window":128,"compress_ratios":[0],"compress_rope_theta":160000,)"
        R"("kv_source_layer_ids":[0],"index_source_layer_ids":[0],"index_n_heads":2,"index_head_dim":32,"index_topk":16,)"
        R"("hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,"engram_layer_ids":[0],"engram_num_embeddings":[17],)"
        R"("engram_max_ngram_size":2,"engram_vocab_size":16,"engram_n_heads":1,"engram_head_dim":256,)"
        R"("engram_pad_token_id":0,"engram_compressed_vocab_size":999}})";
    std::vector<SynTensor> ts = {
        {"embed.weight", "BF16", {3, 128}, std::vector<uint8_t>(3 * 128 * 2, 0)},
        {"head.weight", "BF16", {3, 128}, std::vector<uint8_t>(3 * 128 * 2, 0)},
        {"norm.weight", "BF16", {128}, std::vector<uint8_t>(128 * 2, 0)},
        {"layers.0.ffn.experts.0.w1.weight", "I8", {128, 64}, std::vector<uint8_t>(128 * 64, 0)},
        {"layers.0.ffn.experts.0.w1.scale", "F8_E8M0", {128, 4}, std::vector<uint8_t>(128 * 4, 127)},
        {"layers.0.engram.embed.weight", "F8_E4M3", {17, 256}, std::vector<uint8_t>(17 * 256, 0)},
        {"layers.0.engram.embed.scale", "F8_E8M0", {17, 8}, std::vector<uint8_t>(17 * 8, 127)},
    };
    check(write_text(td.dir / "config.json", cfg_bad_cv) && write_text(td.dir / "tokenizer.json", tj) &&
          write_shard(td.dir / "model-00001-of-00001.safetensors", ts), "neg: write bad_cv fixture");
    ModelFile mf; err.clear();
    check(!mf.open(from_path(td.dir), err, true) && err.find("compressed token map") != std::string::npos,
          "neg: reject engram_compressed_vocab_size mismatch");

    // Raw BF16 experts rejected.
    ts[3] = {"layers.0.ffn.experts.0.w1.weight", "BF16", {128, 128}, std::vector<uint8_t>(128 * 128 * 2, 0)};
    check(write_shard(td.dir / "model-00001-of-00001.safetensors", ts), "neg: write bf16_exp fixture");
    err.clear();
    check(!mf.open(from_path(td.dir), err, true), "neg: reject non-MXFP4 experts");

    // 5. Truncated FP8 data_offsets rejected without over-read; metadata_only preserves BF16_LAYER (30) & MXFP8 (46).
    const std::string cfg_ok = cfg_bad_cv.substr(0, cfg_bad_cv.rfind("999")) + "2}}";
    ts[3] = {"layers.0.ffn.experts.0.w1.weight", "I8", {128, 64}, std::vector<uint8_t>(128 * 64, 0)};
    ts.push_back({"layers.0.attn.wq_a.weight", "F8_E4M3", {32, 128}, std::vector<uint8_t>(16, 0)});  // truncated!
    ts.push_back({"layers.0.attn.wq_a.scale", "F8_E8M0", {1, 4}, std::vector<uint8_t>(4, 127)});
    check(write_text(td.dir / "config.json", cfg_ok) && write_shard(td.dir / "model-00001-of-00001.safetensors", ts) &&
          mf.open(from_path(td.dir), err, true) && !ds::read_st_dense_tensor(*mf.safetensors(), "blk.0.attn_q_a.weight", 46, 32 * 132, out_mx.data(), err),
          "neg: reject truncated FP8 data_offsets without over-read");
    TempDir md("metaonly");
    const std::string idx = R"({"weight_map":{"embed.weight":"s.safetensors","head.weight":"s.safetensors","norm.weight":"s.safetensors",)"
                            R"("layers.0.ffn.experts.0.w1.weight":"s.safetensors","layers.0.ffn.experts.0.w1.scale":"s.safetensors",)"
                            R"("layers.0.engram.embed.weight":"s.safetensors","layers.0.engram.embed.scale":"s.safetensors",)"
                            R"("layers.0.attn.wq_a.weight":"s.safetensors","layers.0.attn.wq_a.scale":"s.safetensors",)"
                            R"("layers.0.attn.indexer.wk.weight":"s.safetensors","layers.0.attn.indexer.wk.scale":"s.safetensors"}})";
    ModelFile mm;
    check(write_text(md.dir / "config.json", cfg_ok) && write_text(md.dir / "tokenizer.json", tj) &&
          write_text(md.dir / "model.safetensors.index.json", idx) && mm.open(from_path(md.dir), err, true) &&
          mm.meta().get("tensors")->get("blk.0.indexer.attn_k.weight")->get("type_id")->u64() == 30 &&
          mm.meta().get("tensors")->get("blk.0.attn_q_a.weight")->get("type_id")->u64() == 46,
          "meta_only: preserves BF16_LAYER (30) & MXFP8 (46) types");
}
}  // namespace
int main() {
    ds::register_safetensors_provider(); test_engram_synth_golden(); test_convert_py_full_parity(); test_negatives();
    std::printf("%s\n", g_fail ? "FAILED" : "safetensors_deepseek41_test: ok"); return g_fail ? 1 : 0;
}
