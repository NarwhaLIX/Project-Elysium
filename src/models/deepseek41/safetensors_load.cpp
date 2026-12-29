// src/models/deepseek41/safetensors_load.cpp - GPU dense upload, MXFP4 expert source, & split-plane Engram loading.
#include "models/deepseek41/safetensors_load.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/safetensors_load.hpp"
#include "basalt/core/shared_ram.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/safetensors_layout.hpp"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

using namespace basalt::core;

bool load_st_deepseek41(const DsModel& m, const Pack& pack, LoadPlan& plan, bool ple_ram,
                        std::map<std::string, DevTensor>& dev,
                        std::array<std::unique_ptr<SafetensorsExpertSource>, 2>& st_exp,
                        RamTable& engram_codes_ram, RamTable& engram_scales_ram,
                        std::unique_ptr<ngram::PleReader>& engram, std::string& err) {
    const SafetensorsDir* dir = pack.file.safetensors();
    if (!dir) { err = "deepseek41: missing safetensors handle"; return false; }
    if (dir->metadata_only()) { err = "deepseek41: metadata-only checkpoint has no weight shards"; return false; }

    const Geometry& g = pack.geo;
    for (int c = 0; c < m.cards(); ++c) {
        std::vector<std::vector<RepackExpertSpec>> specs;
        if (!build_st_expert_specs(*dir, m.tier_lo(c), m.tier_layers(c), g.n_expert, g.n_embd, g.n_ff_exp, specs, err))
            return false;
        auto src = std::make_unique<SafetensorsExpertSource>();
        if (!src->open_repacked(*dir, g.n_embd, g.n_ff_exp, specs, err)) return false;
        st_exp[(size_t) c] = std::move(src);
    }

    SafetensorsLoadBatch batch("deepseek41");
    uint64_t total = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") continue;
        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        const bool widen_router = t.type == 30 && name.find("ffn_gate_inp.weight") != std::string::npos;
        if (widen_router) {
            d.type = 0;
            d.bytes = t.bytes * 2;
        }
        const int tl = model::pack_json::tensor_layer(name);
        d.device = m.card_device(tl >= 0 ? m.card_of(tl) : m.head_card());
        {
            const OnDevice here(d.device);
            if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
                err = "out of device memory loading " + name;
                return false;
            }
        }
        const std::string hf = st_hf_tensor_name(name);
        const ShardTensor* st = hf.empty() ? nullptr : dir->find_raw(hf);
        const bool direct_copy = st != nullptr && st->shard_idx >= 0 && st->nbytes == d.bytes &&
                                 ((d.type == 30 && st->dtype == StDtype::BF16) ||
                                  (d.type == 0 && st->dtype == StDtype::F32));
        if (direct_copy) {
            LoadItem it;
            it.file = plan.file(dir->shard_paths()[(size_t) st->shard_idx]);
            it.off = st->data_offset;
            it.bytes = d.bytes;
            it.dev = d.ptr;
            it.device = d.device;
            plan.add(it);
        } else {
            const int dtype = d.type;
            const uint64_t dbytes = d.bytes;
            batch.add_transform(d.ptr, dbytes, d.device,
                                [dir, name, dtype, dbytes](uint8_t* out, std::string& e) {
                                    return read_st_dense_tensor(*dir, name, dtype, dbytes, out, e);
                                });
        }
        total += d.bytes;
        dev.emplace(name, std::move(d));
    }
    batch.attach(plan);
    basalt::log::info("basalt deepseek41", "%zu dense tensors, %.2f GiB on the GPU (direct safetensors)",
                      dev.size(), (double) total / (1024.0 * 1024.0 * 1024.0));

    if (pack.engram.present) {
        const EngramInfo& e = pack.engram;
        std::vector<StEngramShardSeg> segs;
        if (!build_st_engram_segments(*dir, e.layers, e.rows, segs, err)) return false;
        engram = std::make_unique<ngram::PleReader>();
        if (ple_ram) {
            std::vector<RamTable::Segment> c_segs, s_segs;
            c_segs.reserve(segs.size());
            s_segs.reserve(segs.size());
            for (const StEngramShardSeg& sg : segs) {
                c_segs.push_back({dir->shard_paths()[(size_t) sg.codes_shard], sg.codes_off, sg.row_count * 256ull});
                s_segs.push_back({dir->shard_paths()[(size_t) sg.scales_shard], sg.scales_off, sg.row_count * 8ull});
            }
            const std::string group = SharedRamRegion::env_group();
            if (!engram_codes_ram.open_segments_shared(c_segs, RamTable::kNgramPart, plan, group, err, /*defer_attach=*/true) ||
                !engram_scales_ram.open_segments_shared(s_segs, RamTable::kNgramPart, plan, group, err, /*defer_attach=*/true) ||
                !engram->open_ram_split(engram_codes_ram.data(), 256, engram_scales_ram.data(), 8,
                                        e.rows, e.row_bytes, &engram_row_assemble, err))
                return false;
        } else {
            const auto cache_rows = (uint32_t) m.tiers().ple_row_cache;
            bool known = false;
            const uint64_t budget = platform::ram_budget(&known, /*pinned=*/false);
            if (known && ngram::PleReader::cache_index_bytes(cache_rows) > budget) {
                err = "not enough RAM for --ple-row-cache";
                return false;
            }
            ngram::SplitTableSpec spec;
            spec.shard_paths = dir->shard_paths();
            spec.segments.reserve(segs.size());
            for (const StEngramShardSeg& sg : segs)
                spec.segments.push_back({sg.row_start, sg.row_count, sg.codes_shard, sg.codes_off,
                                         sg.scales_shard, sg.scales_off});
            spec.code_row_bytes = 256;
            spec.scale_row_bytes = 8;
            spec.out_row_bytes = e.row_bytes;
            spec.assemble = &engram_row_assemble;
            if (!engram->open_split(spec, 256, cache_rows, err)) return false;
        }
    }
    return true;
}

bool attach_st_engram_ram(const Pack& pack, RamTable& engram_codes_ram, RamTable& engram_scales_ram,
                          ngram::PleReader& engram, std::string& err) {
    if (!engram_codes_ram.await_ready(err) || !engram_scales_ram.await_ready(err)) return false;
    return engram.open_ram_split(engram_codes_ram.data(), 256, engram_scales_ram.data(), 8,
                                 pack.engram.rows, pack.engram.row_bytes, &engram_row_assemble, err);
}

}  // namespace basalt::models::deepseek41
