// src/models/qwen4exp/load/safetensors_weights.cpp - Option 4A-Hybrid GPU weight upload for direct HF .safetensors.
#include "safetensors_weights.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/safetensors_load.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "models/qwen4exp/safetensors_layout.hpp"
#include "models/qwen4exp/safetensors_quant.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {
using namespace core;

enum class Tf : uint8_t { Id, Norm, NegExp, Heads, ConvF16, GConv, SplitQ, SplitK };
struct HfMap { std::string hf; Tf tf = Tf::Id; GdnOrder gdn = GdnOrder::None; int64_t row_off = 0; };

bool open_spec(const SafetensorsDir& dir, Qwen4ExpSpec& sp, std::string& err) {
    if (dir.metadata_only()) { err = "qwen4exp: metadata-only checkpoint has no weights"; return false; }
    return parse_qwen4exp_spec(dir.config(), dir, sp, err, true);
}

template <class Fn>
bool run_parallel(int count, int cap, Fn&& fn, std::string& err) {
    if (count <= 0) return true;
    const int nt = std::max(1, std::min({count, cap, std::max(1, (int) std::thread::hardware_concurrency())}));
    if (nt <= 1) { for (int i = 0; i < count; ++i) if (!fn(i, err)) return false; return true; }
    std::atomic<int> next{0}; std::atomic<bool> failed{false}; std::mutex mu;
    std::vector<std::thread> pool; pool.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) pool.emplace_back([&]() {
        for (int i = next.fetch_add(1, std::memory_order_relaxed); i < count && !failed.load(std::memory_order_acquire); i = next.fetch_add(1, std::memory_order_relaxed)) {
            std::string lerr;
            if (!fn(i, lerr)) {
                std::lock_guard<std::mutex> lk(mu);
                if (err.empty()) err = lerr.empty() ? "parallel load failed" : std::move(lerr);
                failed.store(true, std::memory_order_release); break;
            }
        }
    });
    for (std::thread& th : pool) th.join();
    return !failed.load(std::memory_order_acquire);
}

bool resolve_hf(const Qwen4ExpSpec& sp, const std::string& gname, HfMap& out, std::string& err) {
    out = HfMap{};
    if (gname == "output_hc_norm.weight") { out = {sp.prefix + "hyper_connection_mixer.hc_norm.weight", Tf::Norm}; return true; }
    if (gname == "output_hc_down.weight") { out = {sp.prefix + "hyper_connection_mixer.input_mix_weight_down.weight", Tf::Id}; return true; }
    if (gname == "output_hc_up.weight") { out = {sp.prefix + "hyper_connection_mixer.input_mix_weight_up.weight", Tf::Id}; return true; }
    if (gname.rfind("blk.", 0) != 0) { err = "qwen4exp: unmapped tensor " + gname; return false; }
    const size_t dot = gname.find('.', 4);
    if (dot == std::string::npos) { err = "qwen4exp: malformed name " + gname; return false; }
    const std::string lp = sp.prefix + "layers." + gname.substr(4, dot - 4) + ".", suf = gname.substr(dot + 1);
    if (suf == "indexer.q_proj.weight") { out = {lp + "self_attn.indexer.index_qk_proj.weight", Tf::SplitQ, GdnOrder::None, 0}; return true; }
    if (suf == "indexer.k_proj.weight") { out = {lp + "self_attn.indexer.index_qk_proj.weight", Tf::SplitK, GdnOrder::None, sp.idx_heads * sp.idx_dim}; return true; }
    struct Rule { const char *g, *h; Tf tf; GdnOrder gdn; };
    static constexpr Rule kRules[] = {
        {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", Tf::Norm, GdnOrder::None},
        {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", Tf::Id, GdnOrder::None},
        {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight", Tf::Id, GdnOrder::None},
        {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", Tf::Id, GdnOrder::None},
        {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", Tf::Norm, GdnOrder::None},
        {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", Tf::Id, GdnOrder::None},
        {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight", Tf::Id, GdnOrder::None},
        {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", Tf::Id, GdnOrder::None},
        {"ffn_gate_inp.weight", "mlp.gate.weight", Tf::Id, GdnOrder::None},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", Tf::Id, GdnOrder::None},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", Tf::Id, GdnOrder::None},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", Tf::Id, GdnOrder::None},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", Tf::Id, GdnOrder::None},
        {"attn_q.weight", "self_attn.q_proj.weight", Tf::Id, GdnOrder::None},
        {"attn_k.weight", "self_attn.k_proj.weight", Tf::Id, GdnOrder::None},
        {"attn_v.weight", "self_attn.v_proj.weight", Tf::Id, GdnOrder::None},
        {"attn_output.weight", "self_attn.o_proj.weight", Tf::Id, GdnOrder::None},
        {"attn_q_norm.weight", "self_attn.q_norm.weight", Tf::Norm, GdnOrder::None},
        {"attn_k_norm.weight", "self_attn.k_norm.weight", Tf::Norm, GdnOrder::None},
        {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", Tf::Norm, GdnOrder::None},
        {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", Tf::Norm, GdnOrder::None},
        {"attn_qkv.weight", "linear_attn.in_proj_qkv.weight", Tf::Id, GdnOrder::VRows},
        {"attn_gate.weight", "linear_attn.in_proj_z.weight", Tf::Id, GdnOrder::ZRows},
        {"ssm_out.weight", "linear_attn.out_proj.weight", Tf::Id, GdnOrder::VCols},
        {"ssm_conv1d.weight", "linear_attn.conv1d.weight", Tf::GConv, GdnOrder::None},
        {"ssm_alpha.weight", "linear_attn.in_proj_a.weight", Tf::Heads, GdnOrder::None},
        {"ssm_beta.weight", "linear_attn.in_proj_b.weight", Tf::Heads, GdnOrder::None},
        {"ssm_a", "linear_attn.A_log", Tf::NegExp, GdnOrder::None},
        {"ssm_dt.bias", "linear_attn.dt_bias", Tf::Heads, GdnOrder::None},
        {"ssm_norm.weight", "linear_attn.norm.weight", Tf::Id, GdnOrder::None},
        {"ple_key.weight", "ple.key_proj.weight", Tf::Id, GdnOrder::None},
        {"ple_value.weight", "ple.value_proj.weight", Tf::Id, GdnOrder::None},
        {"ple_norm_key.weight", "ple.norm_key.weight", Tf::Norm, GdnOrder::None},
        {"ple_norm_query.weight", "ple.norm_query.weight", Tf::Norm, GdnOrder::None},
        {"ple_norm_conv.weight", "ple.norm_conv.weight", Tf::Norm, GdnOrder::None},
        {"ple_conv1d.weight", "ple.conv1d.weight", Tf::ConvF16, GdnOrder::None},
    };
    for (const Rule& r : kRules) if (suf == r.g) { out = {lp + r.h, r.tf, r.gdn, 0}; return true; }
    err = "qwen4exp: unmapped layer tensor " + gname;
    return false;
}

bool read_flat_f32(const SafetensorsDir& dir, StShardCache& cache, const std::string& hf, uint64_t want,
                   std::vector<float>& out, std::string& err) {
    const ShardTensor* st = dir.find_raw(hf);
    if (!st || (st->dtype != StDtype::F32 && st->dtype != StDtype::BF16)) { err = "qwen4exp: missing/non-float " + hf; return false; }
    const uint64_t eb = st->dtype == StDtype::F32 ? 4ull : 2ull;
    if (st->nbytes != want * eb) { err = "qwen4exp: byte mismatch on " + hf; return false; }
    out.resize((size_t) want);
    if (st->dtype == StDtype::F32) { if (!cache.pread(st->shard_idx, out.data(), st->nbytes, st->data_offset, err)) return false; }
    else {
        std::vector<uint16_t> raw((size_t) want);
        if (!cache.pread(st->shard_idx, raw.data(), st->nbytes, st->data_offset, err)) return false;
        for (size_t i = 0; i < (size_t) want; ++i) out[i] = bf16_bits_to_f32(raw[i]);
    }
    for (float v : out) if (!std::isfinite(v)) { err = "qwen4exp: non-finite value in " + hf; return false; }
    return true;
}

bool write_float_kind(WeightKind kind, const std::vector<float>& v, uint8_t* out) {
    if (kind == WeightKind::F32) { std::memcpy(out, v.data(), v.size() * 4u); return true; }
    auto* dst = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < v.size(); ++i) dst[i] = f32_to_bf16_rn(v[i]);
    return true;
}

bool load_arena_tensor(const SafetensorsDir& dir, const Qwen4ExpSpec& sp, const std::string& name,
                       const WeightRef& ref, const HfMap& hm, uint8_t* out, std::string& err) {
    StShardCache cache(dir); const int64_t ne0 = ref.ne0, ne1 = ref.ne1; std::vector<float> v;
    if (hm.tf == Tf::Norm) {
        if (!read_flat_f32(dir, cache, hm.hf, (uint64_t) ref.elements, v, err)) return false;
        for (float& x : v) x += 1.0f;
        std::memcpy(out, v.data(), v.size() * 4u); return true;
    }
    if (hm.tf == Tf::NegExp || (hm.tf == Tf::Heads && ne1 <= 1)) {
        if (!read_flat_f32(dir, cache, hm.hf, (uint64_t) ref.elements, v, err)) return false;
        const auto smap = gdn_vhead_source_map((int) sp.gdn_v_heads, (int) sp.gdn_k_heads);
        if (smap.size() != v.size()) { err = "qwen4exp: GDN head mismatch on " + name; return false; }
        auto* dst = reinterpret_cast<float*>(out);
        for (size_t i = 0; i < v.size(); ++i) {
            const float y = hm.tf == Tf::NegExp ? (float) (-std::exp((double) v[(size_t) smap[i]])) : v[(size_t) smap[i]];
            if (!std::isfinite(y)) { err = "qwen4exp: non-finite transform on " + name; return false; }
            dst[i] = y;
        }
        return true;
    }
    if (hm.tf == Tf::GConv || hm.tf == Tf::ConvF16) {
        const ShardTensor* st = dir.find_raw(hm.hf);
        if (!st || st->shape.size() != 3 || st->shape[1] != 1 || (int64_t) st->shape[0] != ne1 || (int64_t) st->shape[2] != ne0) {
            err = "qwen4exp: invalid conv1d shape on " + hm.hf; return false;
        }
        if (!read_flat_f32(dir, cache, hm.hf, (uint64_t) (ne0 * ne1), v, err)) return false;
        if (hm.tf == Tf::GConv) { permute_gdn_rows(reinterpret_cast<const uint8_t*>(v.data()), out, ne1, (size_t) ne0 * 4u, 2 * sp.gdn_key_width(), (int) sp.gdn_v_heads, (int) sp.gdn_k_heads, (int) sp.gdn_k_dim); return true; }
        auto* dst = reinterpret_cast<uint16_t*>(out);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = kernels::f16_from_f32(v[i]);
            if ((h & 0x7C00u) == 0x7C00u) { err = "qwen4exp: F16 overflow on " + name; return false; }
            dst[i] = h;
        }
        return true;
    }
    if (ne1 <= 1) return read_flat_f32(dir, cache, hm.hf, (uint64_t) ref.elements, v, err) && write_float_kind(ref.kind, v, out);
    v.resize((size_t) (ne0 * ne1));
    const GdnOrder gdn = (hm.tf == Tf::Heads) ? GdnOrder::ZRows : hm.gdn;
    if (!read_st_matrix_rows_f32(dir, cache, hm.hf, ne0, hm.row_off, ne1, v.data(), err,
                                 gdn, (int) sp.gdn_k_heads, (int) sp.gdn_v_heads, hm.tf == Tf::Heads ? 1 : (int) sp.gdn_k_dim))
        return false;
    return write_float_kind(ref.kind, v, out);
}

bool parallel_quant_i8_chunk(const SafetensorsDir& dir, const Qwen4ExpSpec& sp, const std::string& hf,
                             int64_t cols, int64_t row_begin, int64_t row_count, GdnOrder gdn,
                             int8_t* codes_out, float* scales_out, std::string& err, uint8_t* q8_out = nullptr) {
    const int st = (int) std::max<int64_t>(1, std::min<int64_t>(64, row_count));
    return run_parallel((int) ((row_count + st - 1) / st), 8, [&](int ci, std::string& lerr) {
        const int64_t r0 = (int64_t) ci * st, rn = std::min<int64_t>(st, row_count - r0);
        StShardCache cache(dir); std::vector<float> f32((size_t) (rn * cols));
        if (!read_st_matrix_rows_f32(dir, cache, hf, cols, row_begin + r0, rn, f32.data(), lerr,
                                     gdn, (int) sp.gdn_k_heads, (int) sp.gdn_v_heads, (int) sp.gdn_k_dim)) return false;
        quantize_i8_rows(f32.data(), (int) rn, (int) cols, codes_out + r0 * cols, scales_out + r0);
        if (q8_out != nullptr) quantize_q8_0_rows(f32.data(), (int) rn, (int) cols, q8_out + (size_t) r0 * (size_t) (cols / 32) * 34u);
        return true;
    }, err);
}

void add_scales_copy(SafetensorsLoadBatch& batch, void* dst, int dev, const std::shared_ptr<std::vector<float>>& sc) {
    batch.add_transform(dst, (uint64_t) sc->size() * 4ull, dev, [sc](uint8_t* out, std::string&) {
        std::memcpy(out, sc->data(), sc->size() * 4u); return true;
    });
}
uint64_t fp8_codes_room(const HcFp8Copy& c) { return ((uint64_t) c.rows * c.cols + 255ull) & ~255ull; }
uint64_t fp8_room(const HcFp8Copy& c) { return fp8_codes_room(c) + (((uint64_t) c.rows * 2ull + 255ull) & ~255ull); }
bool fp8_held(const std::string& n, int64_t lb, int64_t le) {
    return n.rfind("mtp.", 0) != 0 && (n.rfind("blk.", 0) != 0 || (std::atoll(n.c_str() + 4) >= lb && std::atoll(n.c_str() + 4) < le));
}

}  // namespace

bool build_st_hc8_table(const SafetensorsDir& dir, std::map<std::string, Hc8Copy>& out, std::string& err) {
    out.clear(); Qwen4ExpSpec sp;
    if (!open_spec(dir, sp, err)) return false;
    struct Job { std::string gname, hf; int rows = 0, cols = 0; };
    std::vector<Job> jobs; const int lr = (int) sp.hc_lowrank, d = (int) sp.hc_dim(), hc = (int) sp.hc;
    for (int64_t l = 0; l < sp.layers; ++l) {
        const std::string gp = "blk." + std::to_string(l) + ".", lp = sp.prefix + "layers." + std::to_string(l) + ".";
        jobs.push_back({gp + "hc_attn_down.weight", lp + "attn_hyper_connection.input_mix_weight_down.weight", lr, d});
        jobs.push_back({gp + "hc_attn_up.weight", lp + "attn_hyper_connection.input_mix_weight_up.weight", d, lr});
        jobs.push_back({gp + "hc_attn_inject.weight", lp + "attn_hyper_connection.block_inject_weight.weight", hc, d});
        jobs.push_back({gp + "hc_ffn_down.weight", lp + "mlp_hyper_connection.input_mix_weight_down.weight", lr, d});
        jobs.push_back({gp + "hc_ffn_up.weight", lp + "mlp_hyper_connection.input_mix_weight_up.weight", d, lr});
        jobs.push_back({gp + "hc_ffn_inject.weight", lp + "mlp_hyper_connection.block_inject_weight.weight", hc, d});
    }
    jobs.push_back({"output_hc_down.weight", sp.prefix + "hyper_connection_mixer.input_mix_weight_down.weight", lr, d});
    jobs.push_back({"output_hc_up.weight", sp.prefix + "hyper_connection_mixer.input_mix_weight_up.weight", d, lr});
    std::vector<Hc8Copy> results(jobs.size());
    if (!run_parallel((int) jobs.size(), 8, [&](int idx, std::string& lerr) {
        const Job& jb = jobs[(size_t) idx];
        if (jb.cols % 32 != 0) { lerr = "hc8: cols not divisible by 32 on " + jb.gname; return false; }
        StShardCache cache(dir); const ShardTensor* st = dir.find_raw(jb.hf);
        if (!st) { lerr = "hc8: missing " + jb.hf; return false; }
        std::vector<uint16_t> bf16((size_t) jb.rows * (size_t) jb.cols);
        if (st->dtype == StDtype::BF16 && st->nbytes == bf16.size() * 2u) {
            if (!cache.pread(st->shard_idx, bf16.data(), st->nbytes, st->data_offset, lerr)) return false;
            for (uint16_t u : bf16) if ((u & 0x7F80u) == 0x7F80u) { lerr = "hc8: non-finite BF16 in " + jb.hf; return false; }
        } else {
            std::vector<float> f32(bf16.size());
            if (!read_st_matrix_rows_f32(dir, cache, jb.hf, jb.cols, 0, jb.rows, f32.data(), lerr)) return false;
            for (size_t i = 0; i < f32.size(); ++i) bf16[i] = f32_to_bf16_rn(f32[i]);
        }
        const uint32_t srow = (((uint32_t) jb.cols / 32u) + 7u) & ~7u;
        Hc8Copy c{jb.gname, (uint32_t) jb.rows, (uint32_t) jb.cols, srow, {}};
        c.data.resize((size_t) jb.rows * (size_t) jb.cols + (size_t) jb.rows * (size_t) srow * 2u);
        quantize_hc8_matrix(bf16.data(), jb.rows, jb.cols, reinterpret_cast<int8_t*>(c.data.data()),
                            reinterpret_cast<uint16_t*>(c.data.data() + (size_t) jb.rows * (size_t) jb.cols), srow);
        results[(size_t) idx] = std::move(c); return true;
    }, err)) return false;
    for (Hc8Copy& c : results) out[c.name] = std::move(c);
    return true;
}

bool queue_st_weight_table(const SafetensorsDir& dir, const WeightTable& wt, int dev, LoadPlan& reads, std::string& err) {
    Qwen4ExpSpec sp; if (!open_spec(dir, sp, err)) return false;
    SafetensorsLoadBatch batch("qwen4exp-arena");
    for (const auto& [name, ref] : wt.all()) {
        if (!ref.resident || ref.data == nullptr || ref.bytes == 0) continue;
        HfMap hm; if (!resolve_hf(sp, name, hm, err)) return false;
        const ShardTensor* st = dir.find_raw(hm.hf);
        if (!st) { err = "qwen4exp: missing " + hm.hf; return false; }
        const bool direct_id = hm.tf == Tf::Id && hm.gdn == GdnOrder::None && st->shard_idx >= 0 && st->nbytes == ref.bytes &&
                               ((ref.kind == WeightKind::Bf16InF32 && st->dtype == StDtype::BF16) || (ref.kind == WeightKind::F32 && st->dtype == StDtype::F32));
        const bool direct_split = (hm.tf == Tf::SplitQ || hm.tf == Tf::SplitK) && st->shard_idx >= 0 &&
                                  ref.kind == WeightKind::Bf16InF32 && st->dtype == StDtype::BF16 && st->shape.size() == 2 &&
                                  (int64_t) st->shape[1] == ref.ne0 && (uint64_t) (hm.row_off + ref.ne1) <= st->shape[0];
        if (direct_id || direct_split) {
            LoadItem it; it.file = reads.file(dir.shard_paths()[(size_t) st->shard_idx]);
            it.off = st->data_offset + (direct_split ? (uint64_t) hm.row_off * (uint64_t) ref.ne0 * 2ull : 0ull);
            it.bytes = ref.bytes; it.dev = const_cast<void*>(ref.data); it.device = dev; reads.add(it);
        } else {
            batch.add_transform(const_cast<void*>(ref.data), ref.bytes, dev,
                                [&dir, sp, name, ref, hm](uint8_t* out, std::string& e) { return load_arena_tensor(dir, sp, name, ref, hm, out, e); });
        }
    }
    batch.attach(reads); return true;
}

bool place_st_hc_fp8(const SafetensorsDir& dir, WeightTable& wt, int64_t lb, int64_t le, int dev, LoadPlan& reads, std::string& err) {
    Qwen4ExpSpec sp; if (!open_spec(dir, sp, err)) return false;
    const OnDevice on(dev); const uint64_t bytes = hc_fp8_bytes(lb, le); uint8_t* slab = nullptr;
    if (bytes > 0 && cudaMalloc((void**) &slab, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError(); err = "hc_fp8: no room for " + std::to_string(bytes >> 20) + " MiB"; return false;
    }
    uint8_t* at = slab; SafetensorsLoadBatch batch("qwen4exp-hc-fp8");
    for (const auto& [name, c] : hc_fp8_all()) {
        if (name.rfind("mtp.", 0) == 0) continue;
        uint8_t *codes = nullptr, *scales = nullptr;
        if (fp8_held(name, lb, le)) {
            HfMap hm; if (!resolve_hf(sp, name, hm, err)) { if (slab) cudaFree(slab); return false; }
            codes = at; scales = at + fp8_codes_room(c); at += fp8_room(c);
            kernels::hc_fp8_mix_register(codes, codes, reinterpret_cast<const uint16_t*>(scales));
            auto sc = std::make_shared<std::vector<uint16_t>>(c.rows);
            const int rows = (int) c.rows, cols = (int) c.cols;
            batch.add_transform(codes, (uint64_t) rows * (uint64_t) cols, dev,
                                [&dir, hf = hm.hf, rows, cols, sc](uint8_t* out, std::string& e) {
                                    const int st = std::max(1, std::min(64, rows));
                                    return run_parallel((rows + st - 1) / st, 8, [&](int ci, std::string& le) {
                                        const int r0 = ci * st, rn = std::min(st, rows - r0);
                                        StShardCache cache(dir); std::vector<float> f32((size_t) rn * (size_t) cols);
                                        if (!read_st_matrix_rows_f32(dir, cache, hf, cols, r0, rn, f32.data(), le)) return false;
                                        quantize_hc_fp8_rows(f32.data(), rn, cols, out + (size_t) r0 * (size_t) cols, sc->data() + r0);
                                        return true;
                                    }, e);
                                });
            batch.add_transform(scales, (uint64_t) rows * 2ull, dev, [sc](uint8_t* out, std::string&) {
                std::memcpy(out, sc->data(), sc->size() * 2u); return true;
            });
        }
        if (!wt.add_fp8(name, c.cols, c.rows, codes, scales)) { if (slab) cudaFree(slab); err = "hc_fp8: duplicate " + name; return false; }
    }
    batch.attach(reads); return true;
}

bool queue_st_dense_i8(const SafetensorsDir& dir, const std::vector<StDenseI8Item>& items, int dev, LoadPlan& reads, std::string& err) {
    Qwen4ExpSpec sp; if (!open_spec(dir, sp, err)) return false;
    SafetensorsLoadBatch batch("qwen4exp-dense-i8");
    for (const StDenseI8Item& it : items) {
        HfMap hm; if (!resolve_hf(sp, it.name, hm, err)) return false;
        auto sc = std::make_shared<std::vector<float>>((size_t) it.out);
        const uint64_t q8_row = it.q8 ? (it.in / 32ull) * 34ull : 0ull;
        const int64_t step = std::max<int64_t>(1, (int64_t) (SafetensorsLoadBatch::kSlabBytes / std::max<uint64_t>({it.in, q8_row, 1ull})));
        for (int64_t r0 = 0; r0 < (int64_t) it.out; r0 += step) {
            const int64_t rn = std::min<int64_t>(step, (int64_t) it.out - r0);
            auto q8b = it.q8 ? std::make_shared<std::vector<uint8_t>>() : nullptr;
            batch.add_transform(it.codes + (uint64_t) r0 * it.in, (uint64_t) rn * it.in, dev,
                                [&dir, sp, hf = hm.hf, gdn = hm.gdn, in = (int64_t) it.in, base = hm.row_off, r0, rn, q8_row, sc, q8b](uint8_t* out, std::string& e) {
                                    if (q8b) q8b->resize((size_t) ((uint64_t) rn * q8_row));
                                    return parallel_quant_i8_chunk(dir, sp, hf, in, base + r0, rn, gdn, reinterpret_cast<int8_t*>(out), sc->data() + r0, e, q8b ? q8b->data() : nullptr);
                                });
            if (it.q8) batch.add_transform(it.q8 + (uint64_t) r0 * q8_row, (uint64_t) rn * q8_row, dev, [q8b](uint8_t* out, std::string&) {
                std::memcpy(out, q8b->data(), q8b->size()); q8b->clear(); q8b->shrink_to_fit(); return true;
            });
        }
        add_scales_copy(batch, it.scales, dev, sc);
    }
    batch.attach(reads); return true;
}

bool queue_st_dense_i8_tp2(const SafetensorsDir& dir, const std::vector<StDenseI8Tp2Item>& items,
                           const ModelGeometry& g_full, int dev1, LoadPlan& reads, std::string& err) {
    Qwen4ExpSpec sp; if (!open_spec(dir, sp, err)) return false;
    const GdnHeadSlice sl0{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads, (int) g_full.ssm_state_size, 0, (int) (g_full.ssm_k_heads / 2)};
    const GdnHeadSlice sl1{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads, (int) g_full.ssm_state_size, (int) (g_full.ssm_k_heads / 2), (int) (g_full.ssm_k_heads / 2)};
    const std::vector<GdnRun> qkv_r[2] = {gdn_qkv_runs(sl0), gdn_qkv_runs(sl1)};
    const std::vector<GdnRun> vh_r[2] = {gdn_vhead_runs(sl0, g_full.ssm_state_size), gdn_vhead_runs(sl1, g_full.ssm_state_size)};
    const int devs[2] = {0, dev1};
    SafetensorsLoadBatch batch("qwen4exp-dense-i8-tp2");
    for (const StDenseI8Tp2Item& it : items) {
        HfMap hm; if (!resolve_hf(sp, it.name, hm, err)) return false;
        uint8_t *codes[2] = {it.codes0, it.codes1}, *scales[2] = {it.scales0, it.scales1};
        const int64_t step = std::max<int64_t>(1, (int64_t) (SafetensorsLoadBatch::kSlabBytes / std::max<uint64_t>(it.in_sub, 1)));
        if (it.kind == 0 || it.kind == 2 || it.kind == 5) {
            auto sc = std::make_shared<std::vector<float>>((size_t) it.out);
            for (int64_t r0 = 0; r0 < (int64_t) it.out; r0 += step) {
                const int64_t rn = std::min<int64_t>(step, (int64_t) it.out - r0);
                auto c1 = std::make_shared<std::vector<uint8_t>>();
                batch.add_transform(it.codes0 + (uint64_t) r0 * it.in_sub, (uint64_t) rn * it.in_sub, 0,
                                    [&dir, sp, hf = hm.hf, gdn = hm.gdn, in = (int64_t) it.in, in_sub = (int64_t) it.in_sub,
                                     base = hm.row_off, r0, rn, k = it.kind, v0 = vh_r[0], v1 = vh_r[1], sc, c1](uint8_t* out0, std::string& e) {
                                        if (k == 0) {
                                            if (!parallel_quant_i8_chunk(dir, sp, hf, in, base + r0, rn, gdn, reinterpret_cast<int8_t*>(out0), sc->data() + r0, e)) return false;
                                            c1->assign(out0, out0 + (size_t) (rn * in)); return true;
                                        }
                                        std::vector<int8_t> full((size_t) (rn * in));
                                        if (!parallel_quant_i8_chunk(dir, sp, hf, in, base + r0, rn, gdn, full.data(), sc->data() + r0, e)) return false;
                                        c1->resize((size_t) (rn * in_sub));
                                        if (k == 5) { gdn_gather_cols(full.data(), rn, in, 1, 1, v0, out0); gdn_gather_cols(full.data(), rn, in, 1, 1, v1, c1->data()); }
                                        else for (int64_t r = 0; r < rn; ++r) {
                                            std::memcpy(out0 + (size_t) r * (size_t) in_sub, full.data() + (size_t) r * (size_t) in, (size_t) in_sub);
                                            std::memcpy(c1->data() + (size_t) r * (size_t) in_sub, full.data() + (size_t) r * (size_t) in + (size_t) in_sub, (size_t) in_sub);
                                        }
                                        return true;
                                    });
                batch.add_transform(it.codes1 + (uint64_t) r0 * it.in_sub, (uint64_t) rn * it.in_sub, dev1,
                                    [c1](uint8_t* out1, std::string&) { std::memcpy(out1, c1->data(), c1->size()); c1->clear(); c1->shrink_to_fit(); return true; });
            }
            for (int r = 0; r < 2; ++r) add_scales_copy(batch, scales[r], devs[r], sc);
        } else {
            for (int rank = 0; rank < 2; ++rank) {
                const std::vector<GdnRun> runs = (it.kind == 1) ? std::vector<GdnRun>{{rank == 0 ? 0 : (int64_t) it.out_sub, (int64_t) it.out_sub}} : (it.kind == 3 ? qkv_r[rank] : vh_r[rank]);
                auto sc = std::make_shared<std::vector<float>>((size_t) it.out_sub); uint64_t drow = 0;
                for (const GdnRun& run : runs)
                    for (int64_t off = 0; off < run.len; off += step) {
                        const int64_t rn = std::min<int64_t>(step, run.len - off);
                        batch.add_transform(codes[rank] + drow * it.in, (uint64_t) rn * it.in, devs[rank],
                                            [&dir, sp, hf = hm.hf, gdn = hm.gdn, in = (int64_t) it.in, src_r = hm.row_off + run.start + off, rn, drow, sc](uint8_t* out, std::string& e) {
                                                return parallel_quant_i8_chunk(dir, sp, hf, in, src_r, rn, gdn, reinterpret_cast<int8_t*>(out), sc->data() + drow, e);
                                            });
                        drow += (uint64_t) rn;
                    }
                add_scales_copy(batch, scales[rank], devs[rank], sc);
            }
        }
    }
    batch.attach(reads); return true;
}

bool queue_st_tp2_head(const SafetensorsDir& dir, int64_t n_embd, int row0, int n_rows, void* head_w, int dev, LoadPlan& reads, std::string& err) {
    Qwen4ExpSpec sp; if (!open_spec(dir, sp, err)) return false;
    std::string hf = "lm_head.weight";
    if (!dir.find_raw(hf)) {
        const Json* tie = dir.text_config().get("tie_word_embeddings") ? dir.text_config().get("tie_word_embeddings") : dir.config().get("tie_word_embeddings");
        if (tie && tie->type == Json::Type::Bool && tie->b) hf = sp.prefix + "embed_tokens.weight";
        else { err = "qwen4exp: missing lm_head.weight"; return false; }
    }
    auto sc = std::make_shared<std::vector<float>>((size_t) n_rows);
    uint8_t* base = static_cast<uint8_t*>(head_w);
    const int64_t step = std::max<int64_t>(1, (int64_t) (SafetensorsLoadBatch::kSlabBytes / (uint64_t) n_embd));
    SafetensorsLoadBatch batch("qwen4exp-tp2-head");
    for (int64_t r = 0; r < n_rows; r += step) {
        const int64_t rn = std::min<int64_t>(step, (int64_t) n_rows - r);
        batch.add_transform(base + (uint64_t) r * (uint64_t) n_embd, (uint64_t) rn * (uint64_t) n_embd, dev,
                            [&dir, sp, hf, n_embd, row0, r, rn, sc](uint8_t* out, std::string& e) {
                                return parallel_quant_i8_chunk(dir, sp, hf, n_embd, (int64_t) row0 + r, rn, GdnOrder::None, reinterpret_cast<int8_t*>(out), sc->data() + r, e);
                            });
    }
    add_scales_copy(batch, base + (((uint64_t) n_rows * (uint64_t) n_embd + 15ull) & ~15ull), dev, sc);
    batch.attach(reads); return true;
}

}  // namespace basalt::models::qwen4exp
