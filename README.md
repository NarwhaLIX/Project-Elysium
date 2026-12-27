<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
  <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="460">
</picture>

# Project Elysium

**Project Elysium** is a Blackwell-focused, lossless-first local LLM inference engine built on top of MIT-licensed **Basalt**'s core C++/CUDA pipework, advancing exact arithmetic, zero-conversion `.safetensors` loading, hybrid MoE offloading, speculative decoding, and mechanical purity CI.

> **Repository snapshot:** `main @ d7d6638` (Stage 2 "3-Layer" complete, including Wave E2b and Linux GCC 13 CI fix `6f9e967`). All benchmark tables below are intentionally **blank (`TBD`)** pending verified runs — no unbenchmarked performance, bandwidth, latency, compression, or accuracy numbers are published in this repository.

## Documentation

| Section | Guide |
| --- | --- |
| Overview & navigation | [docs/elysium/index.md](docs/elysium/index.md) |
| Architecture & moats | [docs/elysium/architecture-and-moats.md](docs/elysium/architecture-and-moats.md) |
| Adapter & model matrix | [docs/elysium/adapters-and-models.md](docs/elysium/adapters-and-models.md) |
| Engineering log (E0 -> E2b) | [docs/elysium/what-we-did.md](docs/elysium/what-we-did.md) |
| Benchmarks (blank template) | [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md) |
| Verification & CI | [docs/elysium/verification-and-ci.md](docs/elysium/verification-and-ci.md) |
| Building & CLI | [docs/elysium/building-and-cli.md](docs/elysium/building-and-cli.md) |
| Basalt attribution & licenses | [docs/elysium/attribution.md](docs/elysium/attribution.md) |

Additional retained engine reference docs: [about](docs/about.md), [building](docs/building.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md), [running](docs/running.md), [API](docs/api.md), [metrics](docs/metrics.md), [configuration](docs/configuration/index.md), [models & router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [examples](docs/configuration/examples.md), [`.basalt` format](docs/model-file.md), [model comparison](docs/models/index.md), [precision notes](docs/precision/index.md), and [adding a model](docs/architecture/adding-a-model.md).

## Honest Adapter & Model Support Matrix

Only `src/models/qwen35/` (4 files) was modified by Project Elysium; **the other 9 model directories are untouched upstream Basalt adapters**. The repository contains **11 architecture IDs** (`cmake/models.cmake`) covering **14 named model entries** (`src/models/registry_table.cpp`).

| Support Tier | Architecture IDs | What Runs |
| --- | --- | --- |
| **Full Elysium stack** | `qwen35moe` | Direct HF `.safetensors` (`SafetensorsDir` + `SafetensorsExpertSource`) or `.basalt`, `NVFP4_SPLIT=47`/`BF16`/`F8_E4M3`, `Ozaki-S3`, pure-FP32 GDN default, `TreeWY-SpecLA`, `ExpertTier` offload + `Layer-Outer` + `ComputeBufferAlias`, `RLS_ExactC_v05` + `kBusShareMin=0.0f` + portable staging, `open_shards` + narrow single-miss causal `GuReady`, `W6-02b` SSD leaf shedding + `SpecQuarantineRing`, zero-VRAM `CpuMtpDrafter` + host AVX2 `CertifiedQ8LmHead`, shared `--serve` stack. |
| **Partial Elysium stack** | `qwen35` (dense) | Direct HF `.safetensors` (`st_file_` dense linears only; no `st_exp_`) or `.basalt`, pure-FP32 GDN default, `TreeWY-SpecLA`, shared `--serve` stack. No MoE offload, `Ozaki-S3` MoE, or `CpuMtpDrafter`. |
| **Transitive upstream `.basalt`-only (GDN + `ExpertTier`)** | `qwen4exp` | Untouched upstream `.basalt` adapter; transitively inherits pure-FP32 GDN default (no `--lossy-gdn-tc` flag) and `RLS_ExactC_v05` + `kBusShareMin=0.0f` + portable staging via `core::ExpertTier`, plus shared `--serve` features. No `TreeWY-SpecLA`, direct safetensors, `Ozaki-S3`, `Layer-Outer`, `W6-02b`, or `CpuMtpDrafter`. |
| **Transitive upstream `.basalt`-only (`ExpertTier`)** | `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash`, `mistral5` | Untouched upstream `.basalt` adapters; transitively inherit `RLS_ExactC_v05` + `kBusShareMin=0.0f` + portable staging via `core::ExpertTier`, plus shared `--serve` features (`Gumbel-FGS` with `--seed` non-greedy, fail-closed purity badge, unitary grammar `forced_mask`, `freeze_prompt()`, admission guard). |
| **Upstream `.basalt`-only (no `ExpertTier`)** | `inkling2`, `museglimmer` | Untouched upstream `.basalt` adapters (`inkling2` links `tiers` only; `museglimmer` is dense and links neither); shared `--serve` features only. |

**Explicitly absent adapters and formats (not in `src/models/`, `cmake/models.cmake`, or `src/artifact/`):**

- Model families: `gpt-oss` (`gpt-oss-120b`), `DeepSeek-V3` / `R1` (only `deepseek41` exists), `Kimi-K2`, `Llama`, non-hybrid `Qwen2` / `Qwen3`, and dense `Qwen4` (only `qwen4exp` exists).
- Direct `.safetensors` scope: `SafetensorsDir::build_mapping` targets Qwen3.5 hybrid HF tensor layouts only; `src/artifact/{gguf_reader.cpp,dequant.cpp}` remain untouched upstream GGUF code.
- Quantization formats / kernels: `MXFP4_SPLIT`, absorbed-MLA NVFP4 (`mla_nvfp4_absorb.cu`), `S7A NF12`, `D2-3.5b-XM1`, and `ELNC-Row`.

### Model Registry Table (Metadata-Verified)

All `.basalt` packs and HF `.safetensors` checkpoints are supplied locally by the user; no external third-party pack download URLs are bundled here. See [docs/elysium/adapters-and-models.md](docs/elysium/adapters-and-models.md) for the full feature matrix.

| Model | Context | Arch & Elysium Support | Input | Pack / Source | Notes |
| --- | --- | --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (transitive FP32 GDN + `ExpertTier`) | text, image, video | local `.basalt` (upstream adapter) | YaRN extendable; MTP |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (transitive `ExpertTier`) | text, image | local `.basalt` (upstream adapter) | DSpark |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (partial: safetensors, FP32 GDN, `TreeWY`) | text, image, video | local `.basalt` or HF `.safetensors` | dense; DFlash 2 |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (transitive FP32 GDN + `ExpertTier`) | text, image, video | local `.basalt` (upstream adapter) | DFlash 2, MTP |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (full Elysium stack) | text, image, video | local `.basalt` or HF `.safetensors` | MoE offload, CPU MTP |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (transitive `ExpertTier`) | text, image | local `.basalt` (upstream adapter) | DFly2 |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (upstream `.basalt` + `--serve`) | text, image | local `.basalt` (upstream adapter) | no `ExpertTier` |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (transitive `ExpertTier`) | text | local `.basalt` (upstream adapter) | DSpark |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (transitive `ExpertTier`) | text, image (26B/31B) | local `.basalt` (upstream adapter) | 12B text-only |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (transitive `ExpertTier`) | text, image | local `.basalt` (upstream adapter) | MTP |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (upstream `.basalt` + `--serve`) | text, image, video | local `.basalt` (upstream adapter) | dense; no `ExpertTier` |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own (up to 1M in `models.json`) | `glm5next` (transitive `ExpertTier`) | text | local `.basalt` (upstream adapter) | next-n off by default |

## Unique Moats (What Project Elysium Built)

Verified directly against `main @ d7d6638`. Full implementation notes live in [docs/elysium/architecture-and-moats.md](docs/elysium/architecture-and-moats.md).

| Stage | Feature | Key Paths / Symbols / Flags | Status in `d7d6638` |
| --- | --- | --- | --- |
| E0 | Ratcheted lossless-purity linter | `tools/check_lossless_purity.py`, `tools/lossless_purity.allow` | `SHIPPED & WIRED` |
| E0 | Dead-ends graveyard blocklist (18 killed symbols) | `tools/check_graveyard_blocklist.py` | `SHIPPED & WIRED` |
| E0 | Linux pure-host ASan + UBSan + TSan CI | `.github/workflows/ci.yml` (`linux-sanitizers`) | `SHIPPED & WIRED` |
| E0 | 4-tool guard-band GPU sanitizer script | `tools/run_sanitizer.sh` (`--all-tools`, 64 KiB `--padding`) | `SHIPPED & WIRED` |
| E0/E1b | Fail-closed `/health` purity badge | `serve/purity.py`, `serve/handler.py`, `serve/web/topbar.js`, `INFO lossy=...` | `SHIPPED & WIRED` |
| E1a | Native multi-shard HF `.safetensors` reader | `src/core/safetensors_reader.cpp`, `VirtualGguf` (`no_mmap=true`) | `SHIPPED & WIRED` (`qwen35`/`qwen35moe`) |
| E1a | Zero-conversion expert slice source | `src/core/safetensors_expert_source.cpp` (`SliceSpec[2..6]`, variable `E_l`) | `SHIPPED & WIRED` (`qwen35moe`) |
| E1a | Flagship `qwen35`/`qwen35moe` format unlocks | `kTypeNvfp4Split=47`, `BF16`, `F8_E4M3`, `dequant_bf16.cu` | `SHIPPED & WIRED` |
| E1a | `Ozaki-FP4 (S=3)` dyadic EFT kernels | `src/prefill/moe_fp4_ozaki.{cu,cuh}`, `kMaxGridY=65535`, `T_SUB=5` | `SHIPPED & WIRED` (`qwen35moe`) |
| E1a | Pure-FP32 GDN prefill default (IEEE `expf`) | `src/kernels/cuda/gdn_prompt_fp32.cu`, `lossy_tc=false`, `--lossy-gdn-tc` | `SHIPPED & WIRED` (`qwen35*`, transitive `qwen4exp`) |
| E1a | Deterministic `CublasDec` capture warmup | `src/dense/forward_chunk.cpp` (`CUDA_MODULE_LOADING=LAZY`) | `SHIPPED & WIRED` |
| E1b | Single-pass `TreeWY-SpecLA` GDN commit | `src/kernels/cuda/gdn_specla_commit.{cu,cuh}` (`kMaxAcc=32`) | `SHIPPED & WIRED` (`qwen35*`) |
| E1b | Position-keyed FP64 `Gumbel-FGS` sampling | `src/kernels/cuda/gumbel_fgs.cuh`, `sampler_*.cuh`, `--seed` non-greedy | `SHIPPED & WIRED` (all `--serve`) |
| E1b | Unitary grammar `forced_mask` (`Terminal-Gk`) | `src/program/grammar/guard.cpp` (`unitary_in`) | `SHIPPED & WIRED` (`is_unitary_mask64` unwired) |
| E1b | `DualFormSAM` suffix drafter | `src/spec/suffix_drafter.cpp` (`freeze_prompt()` wired) | `PARTIAL` (`index_workspace_file`, `propose_copy_field_pinned` unwired) |
| E1b | GPU `CertifiedQ8LmHead` kernels | `src/core/certified_q8_vhead_cert.cpp`, `certified_q8_vhead_kernels.cu` | `UNWIRED HELPER` (host AVX2 path is wired) |
| E1b | `DICE` / pre-draw `q_max` helpers | `Controller::allow_pre_draw`, `DraftPolicy::{allow_pre_draw_qmax, window_dice}` | `UNWIRED HELPER` |
| E2a | `qwen35moe` `ExpertTier` offload | `src/dense/moe_tier.{hpp,cpp}`, `moe_tier_prompt.cpp` | `SHIPPED & WIRED` (`qwen35moe`) |
| E2a | Lossless FP32 AVX2 NVFP4 CPU kernels | `src/kernels/cpu/nvfp4_f32_avx2.cpp`, `--lossy-cpu-act-quant f32\|q8` | `SHIPPED & WIRED` |
| E2a | Zero-remap `ComputeBufferAlias` | `include/basalt/core/expert_tier_alias.hpp`, `src/core/expert_tier_alias.cpp` | `SHIPPED & WIRED` |
| E2a | Generic Layer-Outer offloaded prefill | `include/basalt/core/layer_outer_prefill.hpp`, `src/core/layer_outer_prefill.cpp` (`kLayerOuterTau=256`, 512 MiB cap) | `SHIPPED & WIRED` (`qwen35moe`) |
| E2a | `Loader` span coalescing & `--preload-mode` | `src/core/loader.cpp` (`256 KiB` gap -> `32 MiB` span), `2 GiB` headroom | `SHIPPED & WIRED` |
| E2a | Linux `SYS_mbind` NUMA helpers | `src/platform/memory.cpp` (`pci_device_numa_node`, `bind_numa_memory`) | `SHIPPED & WIRED` (Windows stubs) |
| E2b | `AllCPU` `kBusShareMin=0.0f` & coupled-IMC | `include/basalt/core/tier_policy.hpp`, `expert_tier_lookup.cpp` | `PARTIAL` (no CLI/auto-probe calls `set_coupled_imc`; `coupled_imc_bus_cap` unwired) |
| E2b | `RLS_ExactC_v05` + Belady Shield | `src/core/rls_cache_policy.cpp` (`0.80`/`0.995`, hysteresis `1.10`, TTL `8`) | `SHIPPED & WIRED` (8 `ExpertTier` models) |
| E2b | Serve ITL / slot admission guard | `src/program/serve/preempt_policy.hpp`, `--min-expert-slots`, `--max-itl-ms` | `SHIPPED & WIRED` |
| E2b | Multi-shard `DirectFile`/`io_uring` & staging | `src/platform/direct_file*.cpp`, `src/core/expert_tier_direct.cpp` | `SHIPPED & WIRED` |
| E2b | Causal `FileReads` (`GuReady` -> `Ready`) | `src/core/file_reads.cpp`, `expert_tier_lookup.cpp` (`causal_single`) | `SHIPPED & WIRED` (narrow single-miss trigger) |
| E2b | `W6-02b` SSD leaf shedding & `SpecQuarantineRing` | `src/spec/leaf_shedding.cpp` (64-entry ring) | `SHIPPED & WIRED` (`surv_probs=nullptr`; `select_root_lookahead_rows` unwired) |
| E2b | Zero-VRAM `CpuMtpDrafter` + host `CertifiedQ8LmHead` | `src/dense/cpu_mtp_drafter.cpp`, `cpu_mtp_kv.cpp`, `v_hot=4096` AVX2 | `SHIPPED & WIRED` (native BF16 MTP) |
| E2b | Lazy NVFP4 CPU MTP quantization cache | `lazy_nvfp4_`, `mtp_quantize_bf16_to_nvfp4_split_cpu`, `--abba-mtp` | `REMOVED` (ABBA-loser deleted prior to `d7d6638`) |
| E3 / P2 | Dekker ring, `8P+2×4E` pinning, WDDM Gaps 1/2, `2 MiB` IRP, `expert_f32_repro.cu`, Phase-2 backlog | Planned in E3 / Phase-2 specifications | `NOT IN d7d6638` |

## What We Did (E0 -> E2b Summary)

| Commit | Date | Summary |
| --- | --- | --- |
| `8799025` | 2026-12-26 | Import MIT-licensed Basalt v0.11.0 baseline (3,643 files). |
| `d69d2cf` | 2026-12-26 | **E0:** Ratcheted purity/graveyard linters, Linux sanitizer CI job, 4-tool GPU sanitizer script. |
| `2acbf9c` | 2026-12-26 | **E1a:** Native safetensors reader/expert source, `qwen35*` unlocks, `Ozaki-S3`, pure-FP32 GDN default. |
| `5ebff88` | 2026-12-26 | **E1b:** `TreeWY-SpecLA`, `Gumbel-FGS`, GPU `CertifiedQ8LmHead` helper, unitary grammar, `DualFormSAM`, purity badge. |
| `667b50d` | 2026-12-27 | **E2a:** `qwen35moe` `ExpertTier` offload, FP32 AVX2 NVFP4 kernels, `ComputeBufferAlias`, Layer-Outer prefill, `Loader` coalescing, `SYS_mbind`. |
| `b6d2586` | 2026-12-27 | **E2a-Hardening:** Linux GCC 13 fixes, safetensors FP8/scale batching, `Ozaki` `gridDim.y` chunking, `CublasDec` capture warmup, `CertifiedQ8` hardening. |
| `6f9e967` | 2026-12-27 | **CI Fix:** GCC 13 `-Werror` warning fixes in 2 test files + `moe_tile.cu` reverse link (`tail_offset`). |
| `d7d6638` | 2026-12-27 | **E2b:** RLS caching + Belady Shield, `kBusShareMin=0.0f`, admission guard, causal NVMe/`io_uring` + portable staging, `W6-02b` SSD leaf shedding, zero-VRAM `CpuMtpDrafter` + lazy AVX2 `CertifiedQ8LmHead` (`ensure_host_head`, `v_hot=4096`), `cpu_avx2_ok()` guard *(ABBA-loser lazy NVFP4 MTP cache removed prior to commit)*. |

Detailed commit notes: [docs/elysium/what-we-did.md](docs/elysium/what-we-did.md).

## Benchmarks (Execution Pipeline — Awaiting Verified Runs)

All measurement cells are intentionally blank (`—` / `TBD`) until cold, reproducible 1v1 runs against Stock Basalt (`8799025`) are captured and archived. Full model tables (`A1–A8`, `B1–B5`, `W1–W6`, `S1–S3`), fairness controls, required metadata headers, and reproduction commands live in [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md).

### 1v1 Benchmark Matrix Overview (`Stock Basalt 8799025` vs. `Project Elysium`)

| Class | Scope & Models | Regimes & Controls | Status |
| :--- | :--- | :--- | :---: |
| **Class A — VRAM + RAM** | `A1–A8` (`Qwen4-35B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `Mistral-5-Nano`, `Gemma-4-26B`, `Hy4-flash`, `DeepSeek-V4.1-Flash`, `Inkling-2-Mini` / `Muse-Glimmer`) | 0 SSD spill; `4K/16K/32K -> 256` (`N=3`), 3-turn Code/Diff, 50 OpenCode JSON (`--grammar on`), 4K KLD, `AR == SpecDec` (greedy + Gumbel-FGS), `/health` `lossless_certified == true` | `TBD` |
| **Class B — Fat Models (3-Tier NVMe)** | `B1–B5` (`Qwen3.8-FN` IQ1_S & NVFP4, `Mistral-5-Nano`, `ERNIE-5.5-Flash`, `DeepSeek-V4.1-Flash` IQ1_M, `GLM-5.3-Flash`) | Tight RAM forcing `placed file > 0` on aged-shard NVMe (`io_uring`, `FileReads`, `RLS_ExactC_v05`, `--min-expert-slots` / `--max-itl-ms`) | `TBD` |
| **Class C — Windows 11 Laptop** | `W1–W6` (`Qwen4-35B` NVFP4 & STQ, `Gemma-4-26B`, `Mistral-5-Nano`, `Qwen3.8-FN` IQ1_S) | Display-attached `12 GB` VRAM + `32 GB` RAM; Run C-pre (post-E2b) & Run C-post (post-E3); sequential execution on spillover, `--ple-io direct` vs. `ram`, `--preload-mode` A/B, `nsys` `cuEventSynchronize == 0` | `TBD` |
| **Direct-HF Side-Table** | `S1` (`Qwen3.5-122B-A10B` NVFP4, `9` shards; `S2`/`S3` deferred pending `qwen3moe` adapters) | Asymmetric `0×`-conversion Direct-HF `.safetensors` models Stock Basalt cannot load (never conflated with Stock Basalt 1v1s) | `TBD` |
| **Long-Horizon Core (`LH-1` – `LH-5`)** | `128K` 3-hop needle + `1K–2K` gen (`LH-1`), 12-turn coding agent loop (`LH-2`), 20-turn domain-shift NVMe spillover (`LH-3`), `2,048`-tok greedy + `1,024`-tok Gumbel exactness marathon (`LH-4`), 10-min mixed-load/leak check (`LH-5`) | `3/3` hops exact, `first_diff == -1`, `leak_delta_mib <= +64 MiB`, `handle_or_fd_delta == 0`, `0` stalls `> 60 s`, `check_output_sanity()` PASS | `TBD` |

### Quick Reproduction Commands

```sh
bin/basalt-bench --hardware
bin/basalt-bench --model <MODEL_DIR_OR_BASALT> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json
bin/basalt-bench --model <MODEL_DIR_OR_BASALT> --spec 0 -t conv,struct,prose -r 3 --seed 1 -o json
bin/basalt-bench --model <MODEL_DIR_OR_BASALT> --quality <REF_BF16_FILE> --smoke
python3 tools/ppl_gate.py --model <MODEL_DIR_OR_BASALT> --architecture other --base <BASE.kld> --out <DIR> --chunks 20 --t 3
python3 tools/serve_soak.py http://127.0.0.1:8080 topics --secs 300 --streams 4
```

## Build, Run & Verification Quickstart

### Requirements

- **GPU:** NVIDIA **Blackwell** primary GPU (`sm_120` discrete x64, or `sm_121` integrated GB10/N1X Arm64). Older NVIDIA cards are accepted only as optional peer expert-tier cards (`-DPEER_ADA=ON` for `sm_89`, `-DPEER_AMPERE=ON` for `sm_86;sm_80`).
- **Driver & CUDA:** NVIDIA driver `>= 580` (`data/min-driver.txt`), CUDA Toolkit `>= 13.0` (`cudart` static; `cuBLAS` loaded dynamically).
- **Toolchain:** C++20, CMake `>= 3.30` for presets (`>= 3.24` base), Ninja + GCC `13+` on Linux, or Visual Studio 2022 (`17.14+`, MSVC `19.44+`) on Windows. Python `>=3.12, <3.15` managed by `uv`. Optional FFmpeg runtime libraries for video input.

### Build & Run

```sh
# Release preset (builds bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv/)
cmake --workflow --preset release

# Single-model build with tests enabled
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=qwen35moe
cmake --build build -j

# Docker (note: container user, paths, and entrypoint retain upstream basalt naming)
docker build -t project-elysium --build-arg BASALT_MODELS=all .

# Check host readiness and start server (accepts .basalt file or qwen35/qwen35moe HF .safetensors dir)
bin/basalt doctor
bin/basalt serve --config basalt_config.json
```

### Elysium CLI Flags (`data/flags.toml`)

| Flag | Values / Default | Scope |
| --- | --- | --- |
| `--min-expert-slots N` | integer `>= 0`, default `0` (off) | all (`--serve` admission guard) |
| `--max-itl-ms MS` | float `>= 0`, default `0.0` (off) | all (`--serve` admission guard) |
| `--preload-mode MODE` | `auto\|on\|off`, default `auto` | all (RAM expert preload) |
| `--lossy-fp8-prefill` | switch, default off | `qwen35`, `qwen35moe` |
| `--lossy-fp4-prefill` | switch, default off | `qwen35`, `qwen35moe` |
| `--lossy-gdn-tc` | switch, default off | `qwen35`, `qwen35moe` |
| `--lossy-cpu-act-quant MODE` | `f32\|q8`, default `f32` | all (NVFP4 CPU expert acts) |

**Environment variable policy:** **0 `ELYSIUM_*` environment variables** are permitted (enforced by `tools/check_lossless_purity.py`). Seven ratcheted upstream `BASALT_*` env-var reads remain allowlisted from `8799025`. See [docs/elysium/building-and-cli.md](docs/elysium/building-and-cli.md).

### Verification

```sh
python3 tools/check_lossless_purity.py
python3 tools/check_graveyard_blocklist.py
python3 -m pytest tools/test_elysium_linters.py serve/tests/test_purity.py -q
ctest --test-dir build -L cpu -LE avx512 --output-on-failure
tools/run_sanitizer.sh --all-tools build/<gpu_parity_test>
```

`cmake/tests_elysium.cmake` adds **16 CTest targets** (6 `cpu`, 10 `gpu` with `SKIP_RETURN_CODE 77`). Full CI & allowlist details: [docs/elysium/verification-and-ci.md](docs/elysium/verification-and-ci.md).

## Attribution & Licensing

Project Elysium is built on top of **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT License), which provides the main C++/CUDA engine pipework, core runtime, serving stack, web console framework, tokenizer/grammar/vision infrastructure, and upstream `.basalt` model adapters. Internal `namespace basalt`, `include/basalt/`, `bin/basalt*`, `basalt_config.json`, `BASALT_*` build/env identifiers, and `.basalt` pack terminology are intentionally preserved as the credited upstream pipework seam.

Upstream Basalt branding, logo lockups, UI screenshots, sponsorship links, and community hub files have been removed. No endorsement by Basalt or its author is implied.

Additional MIT and Apache-2.0 third-party works (including **Strata**, **Infernix**, **ggml/llama.cpp**, **NInfer**, **ExLlamaV3**, **sushi**, **ingine-batch**, **Project Maya**, **stb_image**, **FFmpeg** runtime declarations, and **marked**) are documented in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and [docs/elysium/attribution.md](docs/elysium/attribution.md).

Licensed under the MIT License — see [LICENSE](LICENSE).
