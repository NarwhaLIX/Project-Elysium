// src/models/gemma4/safetensors_load.cpp - GPU upload & expert source wiring for direct HF Option-C gemma4.
#include "models/gemma4/safetensors_load.hpp"

#include "models/gemma4/safetensors_layout.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {
namespace {

using namespace basalt::core;
namespace nvfp4p = basalt::kernels::nvfp4p;

bool read_f32_or_bf16_vec(const SafetensorsDir& dir, const std::string& name, std::vector<float>& out, std::string& err) {
    const ShardTensor* st = dir.find_raw(name);
    if (!st || (st->dtype != StDtype::F32 && st->dtype != StDtype::BF16)) {
        err = "gemma4: '" + name + "' missing or not F32/BF16"; return false;
    }
    const size_t eb = st->dtype == StDtype::F32 ? 4 : 2;
    if (st->nbytes == 0 || st->nbytes % eb != 0) { err = "gemma4: '" + name + "' invalid byte size"; return false; }
    std::vector<uint8_t> raw;
    if (!dir.read_raw_bytes(name, raw, err)) return false;
    out.resize(raw.size() / eb);
    if (st->dtype == StDtype::F32) std::memcpy(out.data(), raw.data(), raw.size());
    else for (size_t i = 0; i < out.size(); ++i) { uint16_t b = 0; std::memcpy(&b, raw.data() + i * 2, 2); out[i] = bf16_bits_to_f32(b); }
    for (float v : out) if (!std::isfinite(v) || v <= 0.0f) { err = "gemma4: scale '" + name + "' must be finite positive"; return false; }
    return true;
}

}  // namespace

bool open_st_gemma4_experts(const SafetensorsDir& dir, const Geometry& g,
                            std::unique_ptr<SafetensorsExpertSource>& out, std::string& err) {
    std::vector<std::vector<RepackExpertSpec>> specs;
    if (!build_st_expert_specs(dir, g.n_layers, g.n_expert, g.n_embd, g.n_ff_exp, specs, err)) return false;
    auto src = std::make_unique<SafetensorsExpertSource>();
    if (!src->open_repacked(dir, g.n_embd, g.n_ff_exp, specs, err)) return false;
    out = std::move(src);
    return true;
}

bool queue_st_embed(const SafetensorsDir& dir, int64_t n_vocab, int64_t n_embd,
                    uint8_t* dev_dst, uint8_t* host_dst, int device, LoadPlan& reads, std::string& err) {
    const std::string hf = dir.layer_prefix() + "embed_tokens.weight";
    const ShardTensor* st = dir.find_raw(hf);
    const uint64_t want = (uint64_t) n_vocab * (uint64_t) n_embd * 2ull;
    if (!st || st->shard_idx < 0 || st->dtype != StDtype::BF16 || st->nbytes != want) {
        err = "gemma4: embed_tokens.weight missing or not BF16 [V, H]"; return false;
    }
    LoadItem it;
    it.file = reads.file(dir.shard_paths()[(size_t) st->shard_idx]);
    it.off = st->data_offset; it.bytes = want; it.dev = dev_dst; it.host = host_dst; it.device = device;
    reads.add(it);
    return true;
}

bool queue_st_head(const SafetensorsDir& dir, int64_t n_vocab, int64_t n_embd, int device,
                   const DevAllocFn& alloc_fn, LoadPlan& reads, SafetensorsLoadBatch& batch,
                   Mat& out_head, uint64_t& weight_bytes, std::string& err) {
    const uint64_t code_bytes = (uint64_t) n_vocab * (uint64_t) n_embd;
    const uint64_t scale_bytes = (uint64_t) n_vocab * 4ull;
    void* w_dev = alloc_fn(code_bytes);
    void* s_dev = alloc_fn(scale_bytes);
    if (!w_dev || !s_dev) { err = "out of device memory loading output head"; return false; }
    out_head.w = static_cast<const uint8_t*>(w_dev);
    out_head.scale = static_cast<const float*>(s_dev);
    out_head.rows = n_vocab; out_head.K = n_embd;
    out_head.fmt = basalt::kernels::wgemm::Format::F8;
    weight_bytes += code_bytes;

    if (const ShardTensor* lm = dir.find_raw("lm_head.weight")) {
        if (lm->shard_idx < 0 || lm->dtype != StDtype::F8_E4M3 || lm->nbytes != code_bytes) {
            err = "gemma4: untied lm_head.weight must be pre-quantized FP8 E4M3 [V, H]"; return false;
        }
        LoadItem it;
        it.file = reads.file(dir.shard_paths()[(size_t) lm->shard_idx]);
        it.off = lm->data_offset; it.bytes = code_bytes; it.dev = w_dev; it.device = device;
        reads.add(it);
        const SafetensorsDir* dir_ptr = &dir;
        batch.add_transform(s_dev, scale_bytes, device, [dir_ptr, n_vocab](uint8_t* out, std::string& e) -> bool {
            std::vector<float> sc;
            if (!read_f32_or_bf16_vec(*dir_ptr, "lm_head.weight_scale", sc, e)) return false;
            float* dst = reinterpret_cast<float*>(out);
            if (sc.size() == 1) { for (int64_t i = 0; i < n_vocab; ++i) dst[i] = sc[0]; return true; }
            if (sc.size() == (size_t) n_vocab) { std::memcpy(dst, sc.data(), sc.size() * 4); return true; }
            e = "gemma4: lm_head.weight_scale must be scalar or [V]"; return false;
        });
        return true;
    }

    // Locked Decision #3: tied BF16 embed_tokens -> per-row FP8 E4M3FN head, strip-streamed across 8 CPU threads.
    const std::string emb_hf = dir.layer_prefix() + "embed_tokens.weight";
    const ShardTensor* emb = dir.find_raw(emb_hf);
    if (!emb || emb->shard_idx < 0 || emb->dtype != StDtype::BF16 || emb->nbytes != code_bytes * 2ull) {
        err = "gemma4: tied embed_tokens.weight missing or not BF16 [V, H]"; return false;
    }
    const std::string shard_path = dir.shard_paths()[(size_t) emb->shard_idx];
    const uint64_t data_off = emb->data_offset;
    reads.after_reads([shard_path, data_off, n_vocab, n_embd, device, w_dev, s_dev](std::string& e_out) -> bool {
        const int fd = platform::open_fd_utf8(shard_path);
        if (fd < 0) { e_out = "gemma4: cannot open shard for tied head quantization"; return false; }
        struct FdGuard { int fd; ~FdGuard() { platform::close_fd(fd); } } guard{fd};
        constexpr int64_t kStrip = 4096;
        std::vector<uint16_t> bf_buf((size_t) std::min(kStrip, n_vocab) * (size_t) n_embd);
        std::vector<uint8_t> code_buf((size_t) std::min(kStrip, n_vocab) * (size_t) n_embd);
        std::vector<float> sc_buf((size_t) std::min(kStrip, n_vocab));
        const OnDevice on(device);
        for (int64_t r0 = 0; r0 < n_vocab; r0 += kStrip) {
            const int64_t nr = std::min(kStrip, n_vocab - r0);
            const uint64_t bf_bytes = (uint64_t) nr * (uint64_t) n_embd * 2ull;
            if (!platform::pread_all(fd, bf_buf.data(), bf_bytes, data_off + (uint64_t) r0 * (uint64_t) n_embd * 2ull)) {
                e_out = "gemma4: short read on tied embed_tokens"; return false;
            }
            if (!quantize_tied_bf16_to_fp8_head(bf_buf.data(), nr, n_embd, code_buf.data(), sc_buf.data(), e_out, 8))
                return false;
            const cudaError_t c1 = cudaMemcpy(static_cast<uint8_t*>(w_dev) + (size_t) r0 * (size_t) n_embd,
                                              code_buf.data(), (size_t) nr * (size_t) n_embd, cudaMemcpyHostToDevice);
            const cudaError_t c2 = cudaMemcpy(static_cast<float*>(s_dev) + (size_t) r0,
                                              sc_buf.data(), (size_t) nr * 4, cudaMemcpyHostToDevice);
            if (c1 != cudaSuccess || c2 != cudaSuccess) {
                e_out = "gemma4: H2D copy failed for quantized tied head"; return false;
            }
        }
        return true;
    });
    return true;
}

bool queue_st_mat(const SafetensorsDir& dir, const std::string& gguf_base, int64_t src_rows, int64_t src_K,
                  int64_t dst_rows, int64_t dst_K, bool nvfp4, int device, const DevAllocFn& alloc_fn,
                  LoadPlan& reads, SafetensorsLoadBatch& batch, Mat& out_mat, uint64_t& weight_bytes, std::string& err) {
    const std::string hf_w = hf_tensor_name(dir, gguf_base + ".weight");
    if (hf_w.size() < 8 || !hf_w.ends_with(".weight")) { err = "gemma4: unknown matrix " + gguf_base; return false; }
    const std::string hf_base = hf_w.substr(0, hf_w.size() - 7);
    const SafetensorsDir* dir_ptr = &dir;
    if (nvfp4) {
        if (!nvfp4p::fits(dst_rows, dst_K) || src_rows != dst_rows || src_K != dst_K) {
            err = "gemma4: invalid NVFP4 matrix dims for " + gguf_base; return false;
        }
        const ShardTensor* rw = dir.find_raw(hf_w) ? dir.find_raw(hf_w) : dir.find_raw(hf_base + ".weight_packed");
        const uint64_t code_b = (uint64_t) dst_rows * (uint64_t) (dst_K / 2);
        if (!rw || rw->shard_idx < 0 || rw->dtype != StDtype::U8 || rw->nbytes != code_b) {
            err = "gemma4: NVFP4 '" + hf_base + "' weight missing or wrong size"; return false;
        }
        const uint64_t total_b = (uint64_t) nvfp4p::bytes(dst_rows, dst_K);
        void* dev_buf = alloc_fn(total_b); void* s_dev = alloc_fn(4ull);
        if (!dev_buf || !s_dev) { err = "out of device memory loading " + gguf_base; return false; }
        LoadItem it; it.file = reads.file(dir.shard_paths()[(size_t) rw->shard_idx]);
        it.off = rw->data_offset; it.bytes = code_b; it.dev = dev_buf; it.device = device;
        reads.add(it);
        auto s2_box = std::make_shared<float>(0.0f);
        batch.add_transform(static_cast<uint8_t*>(dev_buf) + nvfp4p::scale_offset(dst_rows, dst_K),
                            (uint64_t) dst_rows * (uint64_t) (dst_K / 16), device,
                            [dir_ptr, hf_base, dst_rows, dst_K, s2_box](uint8_t* out, std::string& e) {
                                return tile_st_nvfp4_scales(*dir_ptr, hf_base, dst_rows, dst_K, out, *s2_box, e);
                            });
        batch.add_transform(s_dev, 4ull, device, [dir_ptr, hf_base](uint8_t* out, std::string& e) {
            float v = 0.0f;
            if (dir_ptr->find_raw(hf_base + ".weight_scale_2")) { if (!read_st_pos_scalar(*dir_ptr, hf_base + ".weight_scale_2", v, e)) return false; }
            else { float gs = 0.0f; if (!read_st_pos_scalar(*dir_ptr, hf_base + ".weight_global_scale", gs, e)) return false; v = (float) (1.0 / (double) gs); }
            std::memcpy(out, &v, 4); return true;
        });
        out_mat = {static_cast<const uint8_t*>(dev_buf), static_cast<const float*>(s_dev), dst_rows, dst_K, basalt::kernels::wgemm::Format::Nvfp4};
        weight_bytes += total_b;
        return true;
    }

    const ShardTensor* rw = dir.find_raw(hf_w);
    const uint64_t src_b = (uint64_t) src_rows * (uint64_t) src_K, dst_b = (uint64_t) dst_rows * (uint64_t) dst_K;
    if (!rw || rw->shard_idx < 0 || rw->dtype != StDtype::F8_E4M3 || rw->nbytes != src_b) {
        err = "gemma4: FP8 '" + hf_w + "' missing or wrong size"; return false;
    }
    void* dev_buf = alloc_fn(dst_b); void* s_dev = alloc_fn(4ull);
    if (!dev_buf || !s_dev) { err = "out of device memory loading " + gguf_base; return false; }
    if (src_K == dst_K) {
        LoadItem it; it.file = reads.file(dir.shard_paths()[(size_t) rw->shard_idx]);
        it.off = rw->data_offset; it.bytes = src_b; it.dev = dev_buf; it.device = device;
        reads.add(it);
        if (dst_rows > src_rows) batch.add_zero_fill(static_cast<uint8_t*>(dev_buf) + src_b, dst_b - src_b, device);
    } else {
        batch.add_transform(dev_buf, dst_b, device,
                            [dir_ptr, hf_w, src_rows, src_K, dst_rows, dst_K](uint8_t* out, std::string& e) {
                                return read_st_fp8_padded(*dir_ptr, hf_w, src_rows, src_K, dst_rows, dst_K, out, e);
                            });
    }
    const std::string hf_sc = hf_base + ".weight_scale";
    batch.add_transform(s_dev, 4ull, device, [dir_ptr, hf_sc](uint8_t* out, std::string& e) {
        float v = 0.0f; if (!read_st_pos_scalar(*dir_ptr, hf_sc, v, e)) return false;
        std::memcpy(out, &v, 4); return true;
    });
    out_mat = {static_cast<const uint8_t*>(dev_buf), static_cast<const float*>(s_dev), dst_rows, dst_K, basalt::kernels::wgemm::Format::F8};
    weight_bytes += dst_b;
    return true;
}

bool queue_st_small(const SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                    uint64_t expected_floats, int device, const DevAllocFn& alloc_fn,
                    SafetensorsLoadBatch& batch, float*& out_dev, std::string& err) {
    void* p = alloc_fn(expected_floats * 4ull);
    if (!p) { err = "out of device memory loading " + gguf_name; return false; }
    out_dev = static_cast<float*>(p);
    const SafetensorsDir* dir_ptr = &dir;
    if (gguf_name.starts_with("blk.") && gguf_name.ends_with(".ffn_gate_inp.weight")) {
        const int l = std::stoi(gguf_name.substr(4, gguf_name.find('.', 4) - 4));
        const int ne = g.n_expert, h = g.n_embd;
        batch.add_transform(p, expected_floats * 4ull, device, [dir_ptr, l, ne, h](uint8_t* out, std::string& e) {
            return read_st_router_f32(*dir_ptr, l, ne, h, reinterpret_cast<float*>(out), e);
        });
        return true;
    }
    const std::string hf = hf_tensor_name(dir, gguf_name);
    if (hf.empty()) { err = "gemma4: unknown tensor " + gguf_name; return false; }
    batch.add_transform(p, expected_floats * 4ull, device, [dir_ptr, hf, expected_floats](uint8_t* out, std::string& e) {
        return read_st_f32_tensor(*dir_ptr, hf, expected_floats, reinterpret_cast<float*>(out), e);
    });
    return true;
}

}  // namespace basalt::models::gemma4
