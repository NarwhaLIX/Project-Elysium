// tests/models/qwen4exp/safetensors_test.cpp - gated pure-host parity & negative tests for qwen4exp direct HF (zero CUDA).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "models/qwen4exp/safetensors_layout.hpp"
#include "models/qwen4exp/safetensors_quant.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
namespace {
namespace fs = std::filesystem; namespace q4 = basalt::models::qwen4exp; namespace ng = basalt::ngram; using namespace basalt::core;
fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }
int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }
struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        dir = to_path(basalt::platform::temp_dir()) / (std::string("basalt_q4exp_st_") + tag + "_" + std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};
bool write_text(const fs::path& p, const std::string& s) { fs::create_directories(p.parent_path()); std::ofstream f(p, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize) s.size()); return (bool) f; }
std::vector<uint8_t> read_bin(const fs::path& p) { std::ifstream f(p, std::ios::binary); return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {}); }
struct SynTensor { std::string name, dtype; std::vector<uint64_t> shape; std::vector<uint8_t> data; };
bool write_shard(const fs::path& p, const std::vector<SynTensor>& ts) {
    fs::create_directories(p.parent_path()); std::string hdr = "{"; uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) hdr += (j ? "," : "") + std::to_string(ts[i].shape[j]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].data.size()) + "]}"; off += ts[i].data.size();
    }
    hdr += "}"; const uint64_t hlen = hdr.size(); std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8); f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& t : ts) if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    return (bool) f;
}
std::string find_python_with_numpy() {
    const fs::path r = to_path(BASALT_SOURCE_DIR);
    for (const std::string& c : {from_path(r / ".venv" / "Scripts" / "python.exe"), from_path(r / ".venv" / "bin" / "python"), std::string("python3"), std::string("python")})
        if (basalt::platform::spawn_and_wait({c, "-c", "import numpy"}) == 0) return c;
    return {};
}
bool dense_idx_has(const std::string& txt, const std::string& name, int kind, int64_t ne0, int64_t ne1) {
    std::istringstream iss(txt); std::string line, nm;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line); int f0 = 0, k = 0, f2 = 0; uint64_t a = 0, b = 0, c = 0; int64_t n0 = -1, n1 = -1;
        if ((ls >> nm >> f0 >> k >> f2 >> a >> b >> c >> n0 >> n1) && nm == name) return k == kind && n0 == ne0 && n1 == ne1;
    }
    return false;
}
std::string q4_cfg_json(bool flash, int vocab, int kv = 2, const char* ple_ids = "[2]", int h_ovr = 0) {
    const int H = h_ovr ? h_ovr : (flash ? 2560 : 2048), nh = flash ? 24 : 16, gv = flash ? 48 : 32, ff = flash ? 640 : 512, lr = flash ? 320 : 256;
    char b[1024];
    std::snprintf(b, sizeof b, R"({"model_type":"qwen4_moe","image_token_id":7,"text_config":{"model_type":"qwen4_moe_text","hidden_size":%d,"num_hidden_layers":4,"num_attention_heads":%d,"num_key_value_heads":%d,"head_dim":256,"vocab_size":%d,"num_experts":2,"num_experts_per_tok":2,"moe_intermediate_size":%d,"shared_expert_intermediate_size":%d,"hc_count":4,"hc_lowrank":%d,"linear_num_key_heads":16,"linear_num_value_heads":%d,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_compress_ratio":4,"indexer_budget":2048,"eos_token_id":250,"ngram_vocab_size_base":16,"make_ngram_vocab_size_divisible_by":16,"rope_parameters":{"rope_theta":1e6,"partial_rotary_factor":0.25},"ple_layer_ids":%s}})", H, nh, kv, vocab, ff, ff, lr, gv, ple_ids);
    return b;
}

void test_python_converter_parity() {
    const std::string py = find_python_with_numpy();
    if (py.empty()) { std::printf("SKIP python parity (numpy unavailable)\n"); return; }
    TempDir td("pypar");
    const std::string tools = from_path(to_path(BASALT_SOURCE_DIR) / "tools" / "convert");
    const fs::path script = td.dir / "gen.py";
    const std::string py_src = R"PY(
import base64, json, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import checkpoint as C, checkpoint_experts as CE, checkpoint_tensors as CT, hc8 as HC8, quant_codecs as QC, qwen4moe_spec as Q, tiktoken_tokenizer as TT
from test_checkpoint import write_safetensors
bf16 = C._round_bf16
out, rng, P = Path(sys.argv[2]), np.random.default_rng(42), "model.language_model."
def mk_cfg(fl, v):
    H, nh, gv, ff, lr = (2560, 24, 48, 640, 320) if fl else (2048, 16, 32, 512, 256)
    return {"model_type": "qwen4_moe", "image_token_id": 7, "text_config": {"model_type": "qwen4_moe_text", "hidden_size": H, "num_hidden_layers": 4, "num_attention_heads": nh, "num_key_value_heads": 2, "head_dim": 256, "vocab_size": v, "num_experts": 2, "num_experts_per_tok": 2, "moe_intermediate_size": ff, "shared_expert_intermediate_size": ff, "hc_count": 4, "hc_lowrank": lr, "linear_num_key_heads": 16, "linear_num_value_heads": gv, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048, "eos_token_id": 250, "ngram_vocab_size_base": 16, "make_ngram_vocab_size_divisible_by": 16, "rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.25}, "ple_layer_ids": [2]}}
def enc_csf(sc):
    rows, ng = sc.shape; fx = np.zeros((rows // 16, 16 + ng * 8), np.uint8); ex = []
    for s in range(rows // 16):
        for r in range(16):
            row = sc[s * 16 + r]; base = int(min(int(row.min()), 240)); fx[s, r] = base
            for g in range(ng):
                v = int(row[g]); d = v - base; nib = d if 0 <= d <= 14 else 15
                if nib == 15: ex.append(((s * 16 + r) * ng + g) | (v << 24))
                off = 16 + (r * ng + g) // 2; fx[s, off] |= (nib << 4) if ((r * ng + g) & 1) else nib
    return fx, np.array(ex, "<u4")
df = out / "flash_csf"; (df / "tensors").mkdir(parents=True)
cfg_f = mk_cfg(True, 266); (df / "config.json").write_text(json.dumps(cfg_f)); sp_f = Q.Spec.from_text_config(cfg_f["text_config"])
H, FF, pstem = 2560, 640, P + "layers.1.ple.ple_embedding.ngram_embedding."
t0 = {P + "embed_tokens.weight": ("BF16", (266, H), bf16(rng.normal(0, 0.2, (266, H)).astype(np.float32)).tobytes()), P + "layers.1.ple.key_proj.weight": ("BF16", (4 * H, H), np.zeros((4 * H, H), "<u2").tobytes()), P + "layers.1.ple.ple_embedding.layer_multipliers": ("I64", (3,), np.array(sp_f.ple_multipliers(0), "<i8").tobytes()), P + "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": ("I64", (16,), np.array(sp_f.ple_head_vocab(0)[0], "<i8").tobytes()), P + "layers.1.ple.ple_embedding.ngram_heads_offsets": ("I64", (16,), np.array(sp_f.ple_head_vocab(0)[1], "<i8").tobytes())}
rexp = {}
for role, (r, c) in (("gate_proj", (FF, H)), ("up_proj", (FF, H)), ("down_proj", (H, FF))):
    rp = f"{P}layers.0.mlp.experts.0.{role}."; w = rng.integers(0, 256, (r, c // 2), np.uint8); sc = rng.integers(10, 0x60, (r, c // 16), np.uint8); sc[0, 3] = 0x70; sc[15, 7] = 0x05; ws2 = np.float32(0.0125); fx, ex = enc_csf(sc)
    t0[rp + "weight"] = ("U8", w.shape, w.tobytes()); t0[rp + "weight_scale_2"] = ("F32", (), ws2.tobytes()); t0[rp + "weight_scale.nvfp4_csf_fixed"] = ("U8", fx.shape, fx.tobytes()); t0[rp + "weight_scale.nvfp4_csf_exceptions"] = ("U32", ex.shape, ex.tobytes()); rexp[role] = (w, sc, float(ws2))
gw, gs, g2 = rexp["gate_proj"]; uw, us, u2 = rexp["up_proj"]; dw, ds, d2 = rexp["down_proj"]
(out / "ref_csf_t40.bin").write_bytes(CE.nvfp4_rows(np.concatenate([gw, uw]), np.concatenate([gs, us])).tobytes() + CE.nvfp4_rows(dw, ds).tobytes() + struct.pack("<4f", g2, u2, d2, 0.0))
ple_ws2 = np.float32(0.025); pc0, ps0, pc1, ps1 = rng.integers(0, 256, (3, 80), np.uint8), rng.integers(1, 0x70, (3, 10), np.uint8), rng.integers(0, 256, (2, 80), np.uint8), rng.integers(1, 0x70, (2, 10), np.uint8)
t1 = {pstem + "weight_scale_2": ("F32", (), ple_ws2.tobytes()), pstem + "shard_0.weight": ("U8", (3, 80), pc0.tobytes()), pstem + "shard_0.weight_scale": ("F8_E4M3", (3, 10), ps0.tobytes())}
t2 = {pstem + "shard_1.weight": ("U8", (2, 80), pc1.tobytes()), pstem + "shard_1.weight_scale": ("F8_E4M3", (2, 10), ps1.tobytes())}
for fn, td in (("s0.safetensors", t0), ("s1.safetensors", t1), ("s2.safetensors", t2)): write_safetensors(df / "tensors" / fn, td)
(df / "tensors" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {**{k: "s0.safetensors" for k in t0}, **{k: "s1.safetensors" for k in t1}, **{k: "s2.safetensors" for k in t2}}}))
e2m1 = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], np.float32); ca, sa = np.concatenate([pc0, pc1]), np.concatenate([ps0, ps1])
(out / "ref_ple_nvfp4_rows.bin").write_bytes(np.concatenate([ca, sa], axis=1).tobytes()); nb = np.empty((5, 160), np.uint8); nb[:, 0::2], nb[:, 1::2] = ca & 15, ca >> 4
(out / "ref_ple_nvfp4_f32.bin").write_bytes(((e2m1[nb] * C.E4M3[sa].repeat(16, axis=1)) * ple_ws2).astype("<f4").tobytes())
entries = [(bytes([b]), b) for b in range(256)] + [(b"abc", 256), (b"ab", 257), (b"bc", 258)]
(df / "tiktoken.model").write_bytes(b"".join(base64.b64encode(t) + f" {r}\n".encode() for t, r in entries))
(df / "tokenizer_config.json").write_text(json.dumps({"pretokenize_regex": C.QWEN35_HF_SPLIT, "added_tokens_decoder": {"259": {"content": "<|im_start|>"}, "260": {"content": "<|im_end|>"}}}))
(out / "ref_tiktoken_merges.txt").write_bytes("\n".join(TT.tokenizer_json(df, 266)["model"]["merges"]).encode("utf-8"))
da = out / "a3b_nv"; da.mkdir(); (da / "config.json").write_text(json.dumps(mk_cfg(False, 256)))
pf32 = rng.normal(0, 1, (4, 128)).astype("<f4"); (out / "ref_ple_f32_bf16.bin").write_bytes(bf16(pf32).tobytes())
ta = {P + "embed_tokens.weight": ("BF16", (256, 2048), np.zeros((256, 2048), "<u2").tobytes()), P + "layers.1.ple.key_proj.weight": ("BF16", (4 * 2048, 2048), np.zeros((4 * 2048, 2048), "<u2").tobytes()), pstem + "weight": ("F32", (4, 128), pf32.tobytes())}
for role, (r, c) in (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)), ("down_proj", (2048, 512))):
    rp = f"{P}layers.0.mlp.experts.0.{role}."; ta[rp + "weight"] = ("U8", (r, c // 2), np.zeros((r, c // 2), np.uint8).tobytes()); ta[rp + "weight_scale"] = ("F8_E4M3", (r, c // 16), np.full((r, c // 16), 0x38, np.uint8).tobytes()); ta[rp + "weight_scale_2"] = ("F32", (), np.float32(0.01).tobytes())
xq = rng.normal(0, 2.0, (4, 64)).astype(np.float32); xq[1, 0], xq[2, :], xq[3, :] = -0.0, 0.0, 1e-35; (out / "q_in.bin").write_bytes(xq.astype("<f4").tobytes())
iq, isc = CT.i8_quantize(xq, "fp32"); (out / "ref_i8_c.bin").write_bytes(iq.tobytes()); (out / "ref_i8_s.bin").write_bytes(isc.astype("<f4").tobytes()); (out / "ref_q80.bin").write_bytes(QC.q8_0(xq))
xq_f8 = xq.copy(); xq_f8[3, :] = 1e-38; xq_f8[3, 1] = 0.0; (out / "qf8_in.bin").write_bytes(xq_f8.astype("<f4").tobytes())
fq, fw = CT.fp8_row_quantize(xq_f8); (out / "ref_hcfp8_c.bin").write_bytes(fq.tobytes()); (out / "ref_hcfp8_s.bin").write_bytes(fw.astype("<u2").tobytes())
bfi = bf16(xq); (out / "hc8_in.bin").write_bytes(bfi.tobytes()); (out / "ref_hc8.bin").write_bytes(HC8.quantize(bfi)); (out / "ref_hc8_srow.txt").write_text(str(HC8.srow_of(64)))
gv = rng.normal(0, 1.0, (32, 16)).astype(np.float32); gbf = bf16(gv); gf = C.S._bf16_to_f32(gbf)
ta["test.gdn_qkv.weight"] = ("BF16", (32, 16), gbf.tobytes()); ta["test.gdn_out.weight"] = ("BF16", (16, 16), gbf[:16].tobytes())
(out / "ref_gdn_vrows.bin").write_bytes(gf[CT._index("vrows", 32, 16, 4, 2, 4)].astype("<f4").tobytes()); (out / "ref_gdn_zrows.bin").write_bytes(gf[:16][CT._index("zrows", 16, 0, 4, 2, 4)].astype("<f4").tobytes()); (out / "ref_gdn_vcols.bin").write_bytes(gf[:16][:, CT._index("vcols", 16, 0, 4, 2, 4)].astype("<f4").tobytes())
mc, ms = rng.integers(0, 0x7E, (4, 32), np.uint8), rng.integers(120, 132, (4, 1), np.uint8); ta["test.mxfp8.weight"] = ("F8_E4M3", (4, 32), mc.tobytes()); ta["test.mxfp8.weight_scale"] = ("F8_E8M0", (4, 1), ms.tobytes()); (out / "ref_mxfp8_f32.bin").write_bytes((C.E4M3[mc] * np.ldexp(np.float32(1.0), ms.astype(np.int32) - 127)).astype("<f4").tobytes())
f8c, f8s, f8r = rng.integers(0, 0x7E, (4, 32), np.uint8), np.float32(0.25), rng.uniform(0.1, 0.5, (4, 1)).astype("<f4")
ta["test.fp8_sc.weight"] = ("F8_E4M3", (4, 32), f8c.tobytes()); ta["test.fp8_sc.weight_scale"] = ("F32", (), f8s.tobytes()); (out / "ref_fp8_sc.bin").write_bytes((C.E4M3[f8c] * f8s).astype("<f4").tobytes())
ta["test.fp8_row.weight"] = ("F8_E4M3", (4, 32), f8c.tobytes()); ta["test.fp8_row.weight_scale"] = ("F32", (4, 1), f8r.tobytes()); (out / "ref_fp8_row.bin").write_bytes((C.E4M3[f8c] * f8r).astype("<f4").tobytes())
nc, ns, n2 = rng.integers(0, 256, (4, 16), np.uint8), rng.integers(1, 0x70, (4, 2), np.uint8), np.float32(0.05)
ta["test.nvfp4.weight"] = ("U8", (4, 16), nc.tobytes()); ta["test.nvfp4.weight_scale"] = ("F8_E4M3", (4, 2), ns.tobytes()); ta["test.nvfp4.weight_scale_2"] = ("F32", (), n2.tobytes())
nn = np.empty((4, 32), np.uint8); nn[:, 0::2], nn[:, 1::2] = nc & 15, nc >> 4; (out / "ref_nvfp4_f32.bin").write_bytes((e2m1[nn] * (C.E4M3[ns] * n2).repeat(16, axis=1)).astype("<f4").tobytes())
write_safetensors(da / "model-00001-of-00001.safetensors", ta)
for tag, ple_t in (("flash_fp8_ple", {pstem + "shard_0.weight": ("F8_E4M3", (4, 160), (pf8c := rng.integers(0, 0x7E, (4, 160), np.uint8)).tobytes()), pstem + "weight_scale": ("F32", (1,), np.float32(0.125).tobytes())}), ("flash_bf16_ple", {pstem + "shard_0.weight": ("BF16", (4, 160), (pbfc := bf16(rng.normal(0, 1, (4, 160)).astype(np.float32))).tobytes())})):
    dd = out / tag; dd.mkdir(); (dd / "config.json").write_text(json.dumps(cfg_f))
    tt = {P + "embed_tokens.weight": t0[P + "embed_tokens.weight"], P + "layers.1.ple.key_proj.weight": t0[P + "layers.1.ple.key_proj.weight"], **ple_t}
    for r in ("gate_proj", "up_proj", "down_proj"):
        for sfx in ("weight", "weight_scale_2", "weight_scale.nvfp4_csf_fixed", "weight_scale.nvfp4_csf_exceptions"): tt[f"{P}layers.0.mlp.experts.0.{r}.{sfx}"] = t0[f"{P}layers.0.mlp.experts.0.{r}.{sfx}"]
    write_safetensors(dd / "model-00001-of-00001.safetensors", tt)
(out / "ref_ple_fp8_f32.bin").write_bytes((C.E4M3[pf8c] * np.float32(0.125)).astype("<f4").tobytes()); (out / "ref_ple_bf16_raw.bin").write_bytes(pbfc.tobytes())
)PY";
    check(write_text(script, py_src) && basalt::platform::spawn_and_wait({py, from_path(script), tools, from_path(td.dir)}) == 0,
          "parity: generate shipping-width kFlash/kA3b fixtures via tools/convert/");

    // A. kFlash FP4-Local CSF under tensors/ + tiktoken.model + multi-shard NVFP4 PLE
    ModelFile mf_f; std::string err;
    check(mf_f.open(from_path(td.dir / "flash_csf"), err, true) && mf_f.source_kind() == ModelSourceKind::Safetensors && mf_f.register_gguf_view(err),
          "parity: open kFlash FP4-Local CSF under tensors/");
    const SafetensorsDir& st_f = *mf_f.safetensors(); q4::Qwen4ExpSpec sp_f; int ety = 0; bool has_csf = false;
    check(q4::parse_qwen4exp_spec(st_f.config(), st_f, sp_f, err) && q4::detect_st_expert_kind(st_f, sp_f, ety, has_csf, err) &&
          ety == 40 && has_csf && !sp_f.use_head_i8() && !sp_f.use_hc_fp8(), "parity: kFlash spec & CSF Type-40 detection");
    RepackSpec rcsf; rcsf.mode = RepackMode::Nvfp4Type40Csf; rcsf.hidden = 2560; rcsf.ff = 640; rcsf.csf_mask = 0x7u;
    std::vector<uint8_t> raw_csf; const char* roles[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int i = 0; i < 3; ++i) {
        const std::string rp = "model.language_model.layers.0.mlp.experts.0." + std::string(roles[i]) + ".";
        std::vector<uint8_t> bw, bf, be;
        check(st_f.read_raw_bytes(rp + "weight", bw, err) && st_f.read_raw_bytes(rp + "weight_scale.nvfp4_csf_fixed", bf, err) &&
              st_f.read_raw_bytes(rp + "weight_scale.nvfp4_csf_exceptions", be, err) && st_f.read_raw_scalar_f32(rp + "weight_scale_2", rcsf.ws2[i], err), "parity: read CSF tensors");
        rcsf.csf_exc_counts[i] = (uint32_t) (be.size() / 4u);
        raw_csf.insert(raw_csf.end(), bw.begin(), bw.end()); raw_csf.insert(raw_csf.end(), bf.begin(), bf.end()); raw_csf.insert(raw_csf.end(), be.begin(), be.end());
    }
    std::vector<uint8_t> got_t40((size_t) repack_blob_bytes(rcsf));
    check(repack_expert_blob(rcsf, raw_csf.data(), raw_csf.size(), got_t40.data(), err) && got_t40 == read_bin(td.dir / "ref_csf_t40.bin"),
          "parity: FP4-Local CSF Type-40 blob byte-exact vs checkpoint_experts.py");
    auto vg_f = st_f.build_virtual_gguf(err);
    check(vg_f && vg_f->no_mmap && vg_f->meta.at("qwen4exp.ple.eos_token_id").type == basalt::MetaType::U32 && vg_f->meta.at("qwen4exp.ple.eos_token_id").u == 250 &&
          vg_f->meta.at("qwen4exp.ple.image_token_id").u == 7 && vg_f->meta.at("qwen4exp.rope.freq_base").type == basalt::MetaType::F32 &&
          vg_f->meta.at("qwen4exp.ple.layer_multipliers").elem == basalt::MetaType::U64 && vg_f->meta.at("qwen4exp.ple.layer_multipliers").count == 3 &&
          vg_f->meta.at("qwen4exp.ple.head_vocab_sizes").count == 16 && vg_f->tensors.size() == 2 && vg_f->tensors[1].type == 8u,
          "parity: kFlash VirtualGguf MetaTypes/elem/count/ple ids/output.weight Q8_0");
    std::vector<uint8_t> di_b, el_b; check(mf_f.read("dense.index", di_b, err) && mf_f.read("experts.layout", el_b, err), "parity: held dense.index & experts.layout");
    const std::string di_s(di_b.begin(), di_b.end()), el_s(el_b.begin(), el_b.end());
    check(dense_idx_has(di_s, "blk.1.ple_key.weight", 4, 2560, 10240) && dense_idx_has(di_s, "blk.1.ple_value.weight", 4, 2560, 2560) &&
          dense_idx_has(di_s, "blk.1.ple_norm_key.weight", 2, 10240, 0) && dense_idx_has(di_s, "blk.1.ple_norm_query.weight", 2, 10240, 0) &&
          dense_idx_has(di_s, "blk.1.ple_norm_conv.weight", 2, 10240, 0) && dense_idx_has(di_s, "blk.1.ple_conv1d.weight", 5, 4, 10240) &&
          dense_idx_has(di_s, "output_hc_down.weight", 4, 10240, 320) && el_s.find("# experts v6:") == 0 && !mf_f.meta().get("head_i8") && !mf_f.meta().get("hc_fp8"),
          "parity: kFlash dense.index corrected PLE dims & experts.layout v6");

    // NVFP4 PLE compaction (2 of 3 shards!), st_ple_table_bytes, PleReader open_split + open_ram_split, decode_st_ple_nvfp4
    q4::StPleInfo ple_nv; const uint32_t rids[5] = {0, 1, 2, 3, 4}; ng::PleReader pr;
    check(q4::parse_st_ple(st_f, sp_f, ple_nv, err) && ple_nv.kind == q4::StPleKind::Nvfp4 && ple_nv.head_dim == 160 && ple_nv.total_rows == 5 &&
          ple_nv.code_row_bytes == 80 && ple_nv.scale_row_bytes == 10 && ple_nv.direct_row_bytes == 90 && ple_nv.shard_paths.size() == 2 &&
          st_f.shard_paths().size() == 3 && ple_nv.ram_bytes() == 450 && q4::st_ple_table_bytes(from_path(td.dir / "flash_csf")) == 450,
          "parity: NVFP4 PLE compacted shard_paths (2/3), 90 B/row, st_ple_table_bytes");
    std::vector<uint8_t> got_ple(5 * 90), got_pram(5 * 90), c_ram, s_ram, c0, s0, c1, s1; const auto ref_ple_rows = read_bin(td.dir / "ref_ple_nvfp4_rows.bin");
    check(pr.open_split({ple_nv.shard_paths, ple_nv.segments, 80, 10, 90, &q4::ple_assemble_nvfp4_cb, &ple_nv.head_dim}, 8, 8, err) &&
          pr.collect(pr.issue(rids, 5, got_ple.data()), err) && got_ple == ref_ple_rows, "parity: NVFP4 PLE PleReader::open_split byte-exact");
    const std::string pstem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    check(st_f.read_raw_bytes(pstem + "shard_0.weight", c0, err) && st_f.read_raw_bytes(pstem + "shard_1.weight", c1, err) &&
          st_f.read_raw_bytes(pstem + "shard_0.weight_scale", s0, err) && st_f.read_raw_bytes(pstem + "shard_1.weight_scale", s1, err), "parity: read PLE planes");
    c_ram.insert(c_ram.end(), c0.begin(), c0.end()); c_ram.insert(c_ram.end(), c1.begin(), c1.end());
    s_ram.insert(s_ram.end(), s0.begin(), s0.end()); s_ram.insert(s_ram.end(), s1.begin(), s1.end());
    check(pr.open_ram_split(c_ram.data(), 80, s_ram.data(), 10, 5, 90, &q4::ple_assemble_nvfp4_cb, err, &ple_nv.head_dim) &&
          pr.collect(pr.issue(rids, 5, got_pram.data()), err) && got_pram == ref_ple_rows, "parity: NVFP4 PLE open_ram_split byte-exact");
    std::vector<float> dec_nv(5 * 160);
    for (int r = 0; r < 5; ++r) q4::decode_st_ple_nvfp4(got_ple.data() + r * 90, got_ple.data() + r * 90 + 80, 160, ple_nv.global_scale, dec_nv.data() + r * 160);
    const auto ref_nv_f32 = read_bin(td.dir / "ref_ple_nvfp4_f32.bin");
    check(ref_nv_f32.size() == dec_nv.size() * 4 && std::memcmp(dec_nv.data(), ref_nv_f32.data(), ref_nv_f32.size()) == 0, "parity: decode_st_ple_nvfp4 bit-exact");

    // tiktoken.model all-splits (inverted rank!) + CONTROL reserved + pre="qwen4" + grammar::vocab_from_pack
    std::vector<uint8_t> tvj, ttj, tmj, tcj; Json jv, jt;
    check(mf_f.read("tokenizer/vocab.json", tvj, err) && mf_f.read("tokenizer/token_type.json", ttj, err) &&
          mf_f.read("tokenizer/merges.txt", tmj, err) && mf_f.read("tokenizer/tokenizer.json", tcj, err) &&
          std::string_view((const char*) tcj.data(), tcj.size()) == "{\"pre\": \"qwen4\"}" && tmj == read_bin(td.dir / "ref_tiktoken_merges.txt") &&
          parse_json((const char*) tvj.data(), tvj.size(), jv, err, true) && parse_json((const char*) ttj.data(), ttj.size(), jt, err, true) &&
          jv.get("<|reserved_token_261|>") && jv.get("<|reserved_token_261|>")->u64() == 261 && jt.items.size() == 266 && jt.items[259].u64() == 3 && jt.items[261].u64() == 3,
          "parity: tiktoken.model all-splits (inverted rank), CONTROL reserved, pre=qwen4");
    basalt::program::grammar::PackVocab pv;
    check(basalt::program::grammar::vocab_from_pack({(const char*) tvj.data(), tvj.size()}, {(const char*) ttj.data(), ttj.size()}, 266, {260}, pv, err),
          "parity: grammar::vocab_from_pack accepts tiktoken.model tokenizer");

    // B. kA3b (2048/256): head_i8, hc_fp8, hc_fp8_set_table, F32->BF16 PLE, FP8 PLE, BF16 PLE, all 4 quantizers, mixed-precision + chunked GDN reader
    ModelFile mf_a; check(mf_a.open(from_path(td.dir / "a3b_nv"), err, true) && mf_a.register_gguf_view(err), "parity: open kA3b ModelOpt NVFP4");
    const SafetensorsDir& st_a = *mf_a.safetensors(); q4::Qwen4ExpSpec sp_a; auto vg_a = st_a.build_virtual_gguf(err);
    std::vector<uint8_t> di_a;
    check(q4::parse_qwen4exp_spec(st_a.config(), st_a, sp_a, err) && sp_a.use_head_i8() && sp_a.use_hc_fp8() &&
          mf_a.meta().get("head_i8") && mf_a.meta().get("hc_fp8") && vg_a && vg_a->tensors[1].type == 30u && mf_a.read("dense.index", di_a, err) &&
          std::string_view((const char*) di_a.data(), di_a.size()).find("output_hc_down.weight") == std::string_view::npos,
          "parity: kA3b head_i8, hc_fp8, VirtualGguf BF16 head, dense.index omits hc_fp8");
    hc_fp8_set_table(q4::build_st_hc_fp8_entries(sp_a));
    check(hc_fp8_all().size() == 18 && hc_fp8_find("output_hc_down.weight", 256, 8192) != nullptr, "parity: hc_fp8_set_table populates global table");
    hc_fp8_set_table({});
    q4::StPleInfo ple_f32; std::vector<uint8_t> got_f32bf(4 * 256);
    check(q4::parse_st_ple(st_a, sp_a, ple_f32, err) && ple_f32.kind == q4::StPleKind::F32 && ple_f32.code_row_bytes == 512 &&
          ple_f32.direct_row_bytes == 256 && ple_f32.ram_bytes() == 2048 &&
          pr.open_split({ple_f32.shard_paths, ple_f32.segments, 512, 0, 256, &q4::ple_assemble_f32_to_bf16_cb, &ple_f32.head_dim}, 4, 4, err) &&
          pr.collect(pr.issue(rids, 4, got_f32bf.data()), err) && got_f32bf == read_bin(td.dir / "ref_ple_f32_bf16.bin"),
          "parity: F32->BF16 PLE ram_bytes vs direct_row_bytes & open_split byte-exact");

    SafetensorsDir st_fp8, st_bf16; q4::Qwen4ExpSpec sp_tmp; q4::StPleInfo ple_fp8, ple_bf16;
    std::vector<uint8_t> got_fp8(4 * 160), got_bf16(4 * 320); std::vector<float> dec_fp8(4 * 160);
    check(st_fp8.open(from_path(td.dir / "flash_fp8_ple"), err) && q4::parse_qwen4exp_spec(st_fp8.config(), st_fp8, sp_tmp, err) &&
          q4::parse_st_ple(st_fp8, sp_tmp, ple_fp8, err) && ple_fp8.kind == q4::StPleKind::Fp8 && ple_fp8.code_row_bytes == 160 &&
          pr.open_split({ple_fp8.shard_paths, ple_fp8.segments, 160, 0, 160, &q4::ple_assemble_fp8_cb, &ple_fp8.code_row_bytes}, 4, 4, err) &&
          pr.collect(pr.issue(rids, 4, got_fp8.data()), err), "parity: single-plane FP8 PLE open_split");
    for (int r = 0; r < 4; ++r) q4::decode_st_ple_fp8(got_fp8.data() + r * 160, 160, ple_fp8.global_scale, dec_fp8.data() + r * 160);
    const auto ref_fp8 = read_bin(td.dir / "ref_ple_fp8_f32.bin");
    check(ref_fp8.size() == dec_fp8.size() * 4 && std::memcmp(dec_fp8.data(), ref_fp8.data(), ref_fp8.size()) == 0, "parity: decode_st_ple_fp8 bit-exact");
    check(st_bf16.open(from_path(td.dir / "flash_bf16_ple"), err) && q4::parse_qwen4exp_spec(st_bf16.config(), st_bf16, sp_tmp, err) &&
          q4::parse_st_ple(st_bf16, sp_tmp, ple_bf16, err) && ple_bf16.kind == q4::StPleKind::Bf16 && ple_bf16.direct_row_bytes == 320 &&
          pr.open_split({ple_bf16.shard_paths, ple_bf16.segments, 320, 0, 320, &q4::ple_assemble_copy_cb, &ple_bf16.code_row_bytes}, 4, 4, err) &&
          pr.collect(pr.issue(rids, 4, got_bf16.data()), err) && got_bf16 == read_bin(td.dir / "ref_ple_bf16_raw.bin"), "parity: BF16 PLE open_split byte-exact");

    const auto qin_b = read_bin(td.dir / "q_in.bin"), qf8_b = read_bin(td.dir / "qf8_in.bin"), bf_b = read_bin(td.dir / "hc8_in.bin");
    std::vector<float> qin(4 * 64), qf8(4 * 64); std::memcpy(qin.data(), qin_b.data(), qin_b.size()); std::memcpy(qf8.data(), qf8_b.data(), qf8_b.size());
    std::vector<int8_t> i8c(256), hc8c(256); std::vector<float> i8s(4); std::vector<uint8_t> q80(4 * 2 * 34), f8c(256); std::vector<uint16_t> f8s(4);
    const auto srow_b = read_bin(td.dir / "ref_hc8_srow.txt"); const uint32_t srow = (uint32_t) std::stoul(std::string(srow_b.begin(), srow_b.end()));
    std::vector<uint16_t> hc8s(4 * srow);
    q4::quantize_i8_rows(qin.data(), 4, 64, i8c.data(), i8s.data()); q4::quantize_q8_0_rows(qin.data(), 4, 64, q80.data());
    q4::quantize_hc_fp8_rows(qf8.data(), 4, 64, f8c.data(), f8s.data());
    q4::quantize_hc8_matrix(reinterpret_cast<const uint16_t*>(bf_b.data()), 4, 64, hc8c.data(), hc8s.data(), srow);
    const auto ref_hc8 = read_bin(td.dir / "ref_hc8.bin");
    check(std::memcmp(i8c.data(), read_bin(td.dir / "ref_i8_c.bin").data(), 256) == 0 && std::memcmp(i8s.data(), read_bin(td.dir / "ref_i8_s.bin").data(), 16) == 0 &&
          q80 == read_bin(td.dir / "ref_q80.bin") && f8c == read_bin(td.dir / "ref_hcfp8_c.bin") &&
          std::memcmp(f8s.data(), read_bin(td.dir / "ref_hcfp8_s.bin").data(), 8) == 0 &&
          ref_hc8.size() == 256 + hc8s.size() * 2 && std::memcmp(hc8c.data(), ref_hc8.data(), 256) == 0 &&
          std::memcmp(hc8s.data(), ref_hc8.data() + 256, hc8s.size() * 2) == 0,
          "parity: all 4 CPU quantizers (i8, q8_0, hc_fp8, hc8) byte-exact vs tools/convert/");

    q4::StShardCache cache(st_a);
    std::vector<float> gmx(128), gf8s(128), gf8r(128), gnv(128), gvr(32 * 16), gzr(16 * 16), gvc(16 * 16);
    check(q4::read_st_matrix_rows_f32(st_a, cache, "test.mxfp8.weight", 32, 0, 4, gmx.data(), err) &&
          std::memcmp(gmx.data(), read_bin(td.dir / "ref_mxfp8_f32.bin").data(), 512) == 0 &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.fp8_sc.weight", 32, 0, 4, gf8s.data(), err) &&
          std::memcmp(gf8s.data(), read_bin(td.dir / "ref_fp8_sc.bin").data(), 512) == 0 &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.fp8_row.weight", 32, 0, 4, gf8r.data(), err) &&
          std::memcmp(gf8r.data(), read_bin(td.dir / "ref_fp8_row.bin").data(), 512) == 0 &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.nvfp4.weight", 32, 0, 4, gnv.data(), err) &&
          std::memcmp(gnv.data(), read_bin(td.dir / "ref_nvfp4_f32.bin").data(), 512) == 0,
          "parity: StShardCache read_st_matrix_rows_f32 (MXFP8/FP8-scalar/FP8-row/NVFP4) bit-exact");
    check(q4::read_st_matrix_rows_f32(st_a, cache, "test.gdn_qkv.weight", 16, 0, 13, gvr.data(), err, q4::GdnOrder::VRows, 2, 4, 4) &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.gdn_qkv.weight", 16, 13, 12, gvr.data() + 13 * 16, err, q4::GdnOrder::VRows, 2, 4, 4) &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.gdn_qkv.weight", 16, 25, 7, gvr.data() + 25 * 16, err, q4::GdnOrder::VRows, 2, 4, 4) &&
          std::memcmp(gvr.data(), read_bin(td.dir / "ref_gdn_vrows.bin").data(), gvr.size() * 4) == 0 &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.gdn_out.weight", 16, 0, 16, gzr.data(), err, q4::GdnOrder::ZRows, 2, 4, 4) &&
          std::memcmp(gzr.data(), read_bin(td.dir / "ref_gdn_zrows.bin").data(), gzr.size() * 4) == 0 &&
          q4::read_st_matrix_rows_f32(st_a, cache, "test.gdn_out.weight", 16, 0, 16, gvc.data(), err, q4::GdnOrder::VCols, 2, 4, 4) &&
          std::memcmp(gvc.data(), read_bin(td.dir / "ref_gdn_vcols.bin").data(), gvc.size() * 4) == 0,
          "parity: chunked GDN VRows, ZRows & VCols bit-exact vs checkpoint_tensors._index");
}

void test_negatives_and_metadata_only() {
    std::string err;
    q4::Qwen4ExpSpec sp; sp.hidden = 2048; sp.vocab = 256; check(sp.use_head_i8(), "neg: use_head_i8 true (2048, vocab=256)");
    sp.vocab = 250; check(!sp.use_head_i8(), "neg: use_head_i8 false when vocab % 128 != 0");
    std::vector<uint8_t> pc(80, 0), ps(10, 0x38), po(90), f8(160, 0x38), f8o(160), csf_fx(16 + 16, 0), csf_out(16 * 2); int hd = 160; uint32_t nb = 160;
    ps[3] = 0x80u; check(!q4::ple_assemble_nvfp4_cb(&hd, pc.data(), ps.data(), po.data(), err), "neg: ple_assemble_nvfp4_cb rejects sign bit 0x80");
    ps[3] = 0x7Fu; check(!q4::ple_assemble_nvfp4_cb(&hd, pc.data(), ps.data(), po.data(), err), "neg: ple_assemble_nvfp4_cb rejects UE4M3 NaN 0x7F");
    f8[9] = 0xFFu; check(!q4::ple_assemble_fp8_cb(&nb, f8.data(), nullptr, f8o.data(), err), "neg: ple_assemble_fp8_cb rejects E4M3 NaN");
    uint32_t bad_ex = (999u & 0xFFFFFFu) | (0x38u << 24);
    check(!csf_decode_scales(csf_fx.data(), csf_fx.size(), reinterpret_cast<const uint8_t*>(&bad_ex), 3, 16, 32, csf_out.data(), err) &&
          !csf_decode_scales(csf_fx.data(), csf_fx.size(), reinterpret_cast<const uint8_t*>(&bad_ex), 4, 16, 32, csf_out.data(), err),
          "neg: csf_decode_scales rejects misaligned & OOB exceptions");

    TempDir td("neg"); const std::string p = "model.language_model.", ep = p + "layers.0.mlp.experts.0.", pstem = p + "layers.1.ple.ple_embedding.ngram_embedding.";
    auto mk_mx8 = [&]() -> std::vector<SynTensor> {
        std::vector<SynTensor> ts = {{p + "embed_tokens.weight", "BF16", {256, 2048}, std::vector<uint8_t>(256 * 2048 * 2, 0)}};
        for (const char* r : {"gate_proj", "up_proj", "down_proj"}) {
            ts.push_back({ep + r + ".weight", "F8_E4M3", {16, 32}, std::vector<uint8_t>(512, 0)});
            ts.push_back({ep + r + ".weight_scale", "F8_E8M0", {16, 1}, std::vector<uint8_t>(16, 127)});
        }
        return ts;
    };
    ModelFile mf;
    check(write_text(td.dir / "config.json", q4_cfg_json(false, 256, 2, "[]")) && write_shard(td.dir / "s.safetensors", mk_mx8()) &&
          mf.open(from_path(td.dir), err, true) && mf.safetensors()->arch() == "qwen4exp", "pos: MXFP8 qwen4exp without PLE opens cleanly");
    auto ts_bf = mk_mx8(); ts_bf[1] = {ep + "gate_proj.weight", "BF16", {16, 16}, std::vector<uint8_t>(512, 0)}; ts_bf.erase(ts_bf.begin() + 2);
    check(write_shard(td.dir / "s.safetensors", ts_bf) && !mf.open(from_path(td.dir), err, true), "neg: reject raw BF16 experts");
    check(write_text(td.dir / "config.json", R"({"model_type":"qwen4","vocab_size":256})") && write_shard(td.dir / "s.safetensors", mk_mx8()) &&
          !mf.open(from_path(td.dir), err, true), "neg: reject dense qwen4");
    check(write_text(td.dir / "config.json", q4_cfg_json(false, 256, 2, "[]", 256)) && !mf.open(from_path(td.dir), err, true), "neg: reject non-shipping shape");
    check(write_text(td.dir / "config.json", q4_cfg_json(false, 256, 4, "[]")) && !mf.open(from_path(td.dir), err, true), "neg: reject kv_heads!=2 contract");
    check(write_text(td.dir / "config.json", q4_cfg_json(false, 256, 2, "[2,3]")) && !mf.open(from_path(td.dir), err, true), "neg: reject >1 PLE layer");
    auto ts_gap = mk_mx8();
    ts_gap.push_back({pstem + "shard_0.weight", "BF16", {2, 128}, std::vector<uint8_t>(512, 0)});
    ts_gap.push_back({pstem + "shard_2.weight", "BF16", {2, 128}, std::vector<uint8_t>(512, 0)});
    check(write_text(td.dir / "config.json", q4_cfg_json(false, 256)) && write_shard(td.dir / "s.safetensors", ts_gap) &&
          !mf.open(from_path(td.dir), err, true), "neg: reject PLE shard index gap");
    auto ts_gs = mk_mx8(); float zero_s = 0.0f; std::vector<uint8_t> zb(4); std::memcpy(zb.data(), &zero_s, 4);
    ts_gs.push_back({pstem + "shard_0.weight", "F8_E4M3", {2, 128}, std::vector<uint8_t>(256, 0)}); ts_gs.push_back({pstem + "weight_scale", "F32", {1}, zb});
    check(write_shard(td.dir / "s.safetensors", ts_gs) && !mf.open(from_path(td.dir), err, true), "neg: reject non-positive FP8 PLE scale");
    ts_gs.back() = {pstem + "weight_scale", "F16", {1}, {0x00, 0x3C}};
    check(write_shard(td.dir / "s.safetensors", ts_gs) && !mf.open(from_path(td.dir), err, true), "neg: reject F16 PLE scale dtype");

    TempDir md("metaonly");
    std::string idx = R"({"weight_map":{"model.language_model.embed_tokens.weight":"s.safetensors")";
    for (const char* r : {"gate_proj", "up_proj", "down_proj"})
        for (const char* sfx : {"weight", "weight_scale", "weight_scale_2"}) idx += std::string(",\"") + ep + r + "." + sfx + "\":\"s.safetensors\"";
    for (const char* sfx : {"shard_0.weight", "shard_0.weight_scale", "weight_scale_2"}) idx += std::string(",\"") + pstem + sfx + "\":\"s.safetensors\"";
    idx += "}}";
    ModelFile mm; q4::Qwen4ExpSpec spm; q4::StPleInfo plem;
    check(write_text(md.dir / "config.json", q4_cfg_json(false, 256)) && write_text(md.dir / "model.safetensors.index.json", idx) &&
          mm.open(from_path(md.dir), err, true) && mm.safetensors()->metadata_only() &&
          q4::parse_qwen4exp_spec(mm.safetensors()->config(), *mm.safetensors(), spm, err) && q4::parse_st_ple(*mm.safetensors(), spm, plem, err) &&
          plem.total_rows > 0 && plem.ram_bytes() == plem.total_rows * 72ull, "meta_only: derives PLE total_rows > 0 from prime-size sum");

    // PS5-05: build_pack_meta emits qwen4exp.embedding_length matching kFlash/kMoe/kA3b & registry_table.cpp shapes
    auto check_shape_meta = [&](const char* tag, int L, int H, int nh, int gv, int ff, int lr, int ne, int idim) {
        TempDir sd(tag); char buf[1024];
        std::snprintf(buf, sizeof buf, R"({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":%d,"num_hidden_layers":%d,"num_attention_heads":%d,"num_key_value_heads":2,"head_dim":256,"vocab_size":256,"num_experts":%d,"num_experts_per_tok":8,"moe_intermediate_size":%d,"shared_expert_intermediate_size":%d,"hc_count":4,"hc_lowrank":%d,"linear_num_key_heads":16,"linear_num_value_heads":%d,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":%d,"indexer_compress_ratio":4,"indexer_budget":2048,"rope_parameters":{"rope_theta":1e6,"partial_rotary_factor":0.25},"ple_layer_ids":[]}})", H, L, nh, ne, ff, ff, lr, gv, idim);
        ModelFile ms; std::string serr;
        const bool ok = write_text(sd.dir / "config.json", buf) && write_text(sd.dir / "model.safetensors.index.json", idx) &&
                        ms.open(from_path(sd.dir), serr, true);
        const Json* kv = ok ? ms.meta().get("gguf_kv") : nullptr;
        return kv && kv->get("qwen4exp.block_count") && kv->get("qwen4exp.block_count")->u64() == (uint64_t) L &&
               kv->get("qwen4exp.embedding_length") && kv->get("qwen4exp.embedding_length")->u64() == (uint64_t) H &&
               kv->get("qwen4exp.expert_count") && kv->get("qwen4exp.expert_count")->u64() == (uint64_t) ne;
    };
    check(check_shape_meta("sh_flash", 48, 2560, 24, 48, 640, 320, 512, 128) &&
          check_shape_meta("sh_moe", 40, 2048, 16, 32, 512, 320, 256, 256) &&
          check_shape_meta("sh_a3b", 40, 2048, 16, 32, 512, 256, 256, 128),
          "PS5-05: build_pack_meta emits qwen4exp.embedding_length across kFlash(48/2560/512), kMoe(2048), kA3b(40/2048/256)");
}
}  // namespace
int main() {
    q4::register_safetensors_provider(); test_python_converter_parity(); test_negatives_and_metadata_only();
    std::printf("%s\n", g_fail ? "FAILED" : "safetensors_qwen4exp_test: ok"); return g_fail ? 1 : 0;
}
