# Adapter & Model Support Matrix

Project Elysium builds on upstream MIT-licensed Basalt's `10` model adapter directories under `src/models/`, registering `11` architecture IDs in `cmake/models.cmake`. **Only `src/models/qwen35/` carries full Project Elysium adapter integration** (plus two surgical PR-1 safety/purity fixes in `src/models/glm5next/session.cpp` and `src/models/qwen4exp/flags.cpp`); the other adapters remain upstream `.basalt` paths, and `src/artifact/` (`gguf_reader.cpp`, `dequant.cpp`) is untouched upstream GGUF/dequant code.

Shared infrastructure changes in `src/core/`, `src/platform/`, `src/kernels/cpu/pool.cpp` (E3 C++20 Dekker pool), `src/kernels/cuda/gdn_prompt_fp32.cu`, `src/program/serve/`, `src/program/grammar/`, and `serve/` apply transitively **only** where an adapter instantiates and enables those subsystems.

## Upfront 11-Model Ground Truth (`main @ 61160e8` + Epilogue PR-1/PR-2)

- **Full Elysium stack (`1` arch ID):** `qwen35moe` (`src/models/qwen35/`, `moe_=true`) — direct HF `.safetensors` directories (`basalt serve`, `basalt doctor`, `basalt --serve`, `--gpu-plan`, `basalt-bench -t conv,struct,prose,grammar`, text-only), `Ozaki-S3` (`Type-47` HF only), pure-FP32 GDN, `TreeWY-SpecLA`, `Layer-Outer` + `ComputeBufferAlias`, `ExpertTier` + **`RLS_ExactC_v05` ON**, `W6-02b` + Belady Shield (solo non-tree non-grammar-mutated), zero-VRAM `CpuMtpDrafter`, and E3 `--diag-residency-exact`.
- **Dense Elysium stack (`1` arch ID):** `qwen35` (dense, `src/models/qwen35/`, `moe_=false`) — direct HF `.safetensors` directories (`basalt serve`, `basalt doctor`, `basalt --serve`, `--gpu-plan`, `basalt-bench`, text-only), pure-FP32 GDN default, `TreeWY-SpecLA` (Tree + Linear), and certified `/health` purity on native FP16 KV.
- **Standalone async `adapt()` + OS `mmap` adapter (`1` arch ID):** `qwen4exp` (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`) — **`0` `core::ExpertTier` instances** (calls static `ExpertTier::bus_by_rows` only; uses standalone async `adapt()` cache and **OS `mmap` spillover**, zero `FileReads` or `io_uring` expert I/O). Inherits pure-FP32 GDN prefill transitively (`prefill/gdn.cpp:50,58`), uses sequential GDN commit (shares `gdn_window.cu` with `v_tilde`/`cum_g` unset), and runs `.basalt` `Type-40` `S=1` FP4 prefill (`INFO purity=unverified-upstream`).
- **`ExpertTier` `.basalt`-only adapter with RLS ON (`1` arch ID):** `gemma4` — pure-attention (SWA + FA, `0` recurrent state), `ExpertTier` + **`RLS_ExactC_v05` ON** + `kBusShareMin=0` + E3 `HOST_NUMA`/Dekker pool, `.basalt` `Type-40` `S=2` FP4 prefill (`INFO purity=unverified-upstream`).
- **`ExpertTier` `.basalt`-only adapters with RLS OFF (`5` arch IDs):** `deepseek41` (pure-attention MLA+DSA+Engram, `dcost` ON by default), `ernie55` (pure-attention HCA+MLA-DSA, MXFP4), `glm5next` (vector-decay KDA, `max_window <= 2` w/ `kda_first_` rollback), `hy4flash` (pure-attention + Engram, `Type-40` `S=2`), `mistral5` (DeltaProduct `GDP`, MXFP4, `dcost` ON by default, TP=2 `TpExpertStore`). All `5` set `victim_half_life > 0` / `admit_uses = 2` leaving `rls_active() == false` (pending E2C-A A/B); all `5` inherit `kBusShareMin=0` (+ 1-in-64 re-probe), E3 `HOST_NUMA`/Dekker pool, and emit `INFO purity=unverified-upstream`.
- **Non-`ExpertTier` `.basalt`-only adapters (`2` arch IDs):** `inkling2` (pure-attention, links `tiers`, `Type-40` `S=2`) and `museglimmer` (dense pure-attention, already ships `DraftTree`/`UBTree` + `DFlash 2`); both emit `INFO purity=unverified-upstream`.

## Complete 11-Model Matrix (`main @ 61160e8` + Epilogue PR-1/PR-2)

| Arch ID (`cmake/models.cmake`) | Recurrent Mixer & SpecDec/Tree | Input Format | `ExpertTier` / `RLS_ExactC_v05` | NVFP4 Prefill / `Ozaki-S3` | Pure-FP32 GDN / `TreeWY` | `Layer-Outer` / `W6-02b` / `CpuMtp` / `--diag-residency-exact` | `--max-itl-ms` `dcost` Default | Default `/health` `INFO purity=` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`qwen35moe`** | **GDN** (`gdn_window.cu`); Tree (VRAM-fit) + Linear (offload) | `.basalt` or HF `.safetensors` dir *(text-only)* | `ExpertTier` + **RLS ON** + `kBusShareMin=0` | `Type-47` HF: **Ozaki-S3**; `.basalt` `Type-40`: W4A16 | **FP32 GDN** + **`TreeWY-SpecLA`** | **All 4** (`W6-02b`/Belady solo non-tree non-grammar-mutated) | No | `certified` (`--kv fp16` / unset); `lossy-kv` on quantized `--kv` |
| **`qwen35`** (dense) | **GDN** (`gdn_window.cu`); Tree (`DraftTree`) + Linear | `.basalt` or HF `.safetensors` dir *(text-only)* | Dense (N/A) | Dense linears (`BF16`/`F8`/`Type-47`) | **FP32 GDN** + **`TreeWY-SpecLA`** | No (dense) | No | `certified` (`--kv fp16` / unset); `lossy-kv` on quantized `--kv` |
| **`qwen4exp`** | **GDN** (shares `gdn_window.cu`); Linear (`DFlash 2`/`MTP`, `T<=16`) | `.basalt` only | **`0` `ExpertTier` instances** (standalone `adapt()` + **OS `mmap`**) | `.basalt` `Type-40` (`S=1` FP4) | **FP32 GDN (transitive)**; sequential GDN commit (`v_tilde`/`cum_g` unset) | No | Env-gated (`BASALT_EXP_DRAFT_COST=1`) | `unverified-upstream` |
| **`gemma4`** | None (SWA + FA); Linear (assistant drafter) | `.basalt` only | `ExpertTier` + **RLS ON** + `kBusShareMin=0` | `.basalt` `Type-40` (`S=2` FP4) | N/A (`0` recurrent) | No | No | `unverified-upstream` |
| **`deepseek41`** | None (MLA + DSA + Engram); Linear (`DSpark`) | `.basalt` only | `ExpertTier` (**RLS OFF**: `victim_half_life=256`) + `kBusShareMin=0` | STQ / IQ (non-NVFP4) | N/A (`0` recurrent) | No | **Yes** | `unverified-upstream` |
| **`mistral5`** | **DeltaProduct (`GDP`)**; Linear (`MTP`, `gdp_scan`/`gdp_commit`) | `.basalt` only | `ExpertTier` (**RLS OFF**: `admit_uses=2, victim_half_life=256`; TP=2 `TpExpertStore`) | MXFP4 (`0` NVFP4) | N/A (GDP, not GDN) | No | **Yes** | `unverified-upstream` |
| **`ernie55`** | None (HCA + MLA-DSA); Linear (`DSpark`) | `.basalt` only | `ExpertTier` (**RLS OFF**: `admit_uses=2, victim_half_life=256`) | MXFP4 (`0` NVFP4) | N/A (`0` recurrent) | No | No (`max_slots=1`) | `unverified-upstream` |
| **`glm5next`** | **KDA** (vector-decay); Linear (`max_window <= 2`, `kda_first_` rollback) | `.basalt` only | `ExpertTier` (**RLS OFF**: `victim_half_life=256`) | Non-NVFP4 | N/A (vector-decay KDA) | No | No (`max_slots=1`) | `unverified-upstream` |
| **`hy4flash`** | None (Attention + Engram); Linear (`DFly2`) | `.basalt` only | `ExpertTier` (**RLS OFF**: `admit_uses=2, victim_half_life=256`) | `.basalt` `Type-40` (`S=2` FP4) | N/A (`0` recurrent) | No | No | `unverified-upstream` |
| **`inkling2`** | None (Hybrid Attn); Linear (`DFlash 2`/`DSpark`) | `.basalt` only | No (`tiers` only) | `.basalt` `Type-40` (`S=2` FP4) | N/A (`0` recurrent) | No | No | `unverified-upstream` |
| **`museglimmer`** | None (Pure Attn, dense); **Tree (`DraftTree`/`UBTree` + `DFlash 2`)** | `.basalt` only | Dense (N/A) | Dense NVFP4 | N/A (`0` recurrent) | No | Env-gated (`BASALT_EXP_DRAFT_COST=1`) | `unverified-upstream` |

### Notes on Live Adapter Seams

- **Direct HF `.safetensors` scope:** `qwen35` / `qwen35moe` HF `.safetensors` **checkpoint directories** run end-to-end across `bin/basalt serve`, `bin/basalt doctor`, `bin/basalt --serve`, `--gpu-plan`, and `bin/basalt-bench -t conv,struct,prose,grammar` via lazy held `tokenizer/*` synthesis (`src/core/safetensors_tokenizer.cpp`) and `serve/engine/safetensors_dir.py`. Direct serving is **text-only** and **directory-only**: `--vision`, single-shard `.safetensors` file paths (CLI-only), and non-`qwen35`/`qwen35moe` HF families require `.basalt` packs.
- **`qwen35moe` `W6-02b` & Belady caveats:** Solo non-tree non-grammar-mutated `qwen35moe` only (`src/dense/session_decode.cpp` passes `surv_probs = nullptr`; `src/dense/moe_tier.cpp` passes `{g.n_layers, (double) K * 2.0, 0.5}`; batch decode never binds `active_shed`/`active_quarantine`).
- **`qwen35moe` causal `GuReady` trigger:** `src/core/expert_tier_lookup.cpp:run_reading_cpu` overlaps `nvfp4_split_f32_256_gu_swiglu` before DN finishes strictly when `n_reading == 1 && single_nt in [1,8] && kNativeTypeNvfp4Split && AVX2 && nvfp4_256_fits`.
- **`qwen35moe` host `CertifiedQ8LmHead`:** `src/dense/session_draft.cpp` lazily builds the AVX2 host head with fixed `v_hot = 4096`.
- **`Gumbel-FGS` scope:** Enabled in `src/program/serve/request_prefill.cpp` across all `--serve` models strictly when `req_seed_given && !greedy` (unseeded requests use `D_TV = 0` rejection sampling in `sampler_wide.cuh:351`), and in `src/dense/session_decode.cpp` for non-greedy tree verification.
- **`--preload-mode` and `--lossy-cpu-act-quant`:** Scoped to `qwen35moe` in `data/flags.toml` so unsupported adapters fail fast with exit code `2`.
- **`--min-expert-slots` and `--max-itl-ms`:** Both require `batch_running() && !reproducible`; `--max-itl-ms` calibrates `dcost` by default only on `deepseek41` and `mistral5` (`session_engine.cpp` logs a startup warning whenever `--max-itl-ms > 0` cannot activate).
- **Stage E3 Dekker pool & Win11 `HOST_NUMA`:** `src/kernels/cpu/pool.cpp` (`DekkerRing`) applies across all CPU-offload models; `wddm_host_numa_cap` applies on Windows across `ExpertTier` models; `--diag-residency-exact` is `qwen35moe`-only.

## Registry Entries (`src/models/registry_table.cpp`)

The `14` model IDs registered in `docs/models/models.json` map onto the `11` architecture IDs above:

- `qwen4exp`: `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`
- `qwen35moe`: `Qwen3.6-35B-A3B` (plus direct HF `.safetensors` Qwen3.5 MoE checkpoint directories, text-only)
- `qwen35`: `Qwen3.8-27B` (plus direct HF `.safetensors` Qwen3.5 dense checkpoint directories, text-only)
- `deepseek41`: `DeepSeek-V4.1-Flash`
- `hy4flash`: `Hy4-flash`
- `inkling2`: `Inkling-2-Mini`
- `ernie55`: `ERNIE-5.5-Flash`
- `gemma4`: `Gemma-4-26B-A4B`, `Gemma-4-31B`, `Gemma-4-12B`
- `glm5next`: `GLM-5.3-Flash`
- `mistral5`: `Mistral-5-Nano`
- `museglimmer`: `Muse-Glimmer-1.5-30B`

Note: `docs/models/models.json` sets `"pack": null` on every entry and omits upstream third-party download pack lists. See the per-model upstream `.basalt` guides under [Models Index](../models/index.md) for architecture and flag notes inherited from Basalt.

## Explicitly Absent Adapters & Formats

The following model adapters and quantization formats are **not** present in `src/models/`, `cmake/models.cmake`, or `src/artifact/` at `61160e8`:

- **Absent model adapters:** `gpt-oss` (`gpt-oss-120b`), `DeepSeek-V3` / `DeepSeek-R1` (only `deepseek41` / DeepSeek-V4.1-Flash exists), `Kimi-K2`, `Llama`, non-hybrid `Qwen2` / `Qwen3`, and dense `Qwen4` (only `qwen4exp` exists).
- **Direct `.safetensors` layout scope:** `SafetensorsDir::build_mapping` (`src/core/safetensors_reader.cpp:380-405`) specifically maps Qwen3.5 hybrid Hugging Face tensor layouts (`model.language_model.` / `model.`, `linear_attn.*`, `self_attn.*`, `mlp.experts.*`). Non-`qwen35`/`qwen35moe` HF `.safetensors` checkpoints are **not** supported directly.
- **No `src/artifact/` safetensors reader:** `src/artifact/gguf_reader.cpp` and `src/artifact/dequant.cpp` are untouched upstream GGUF/scalar-dequant files; only `include/basalt/artifact/gguf_reader.hpp` exposes `VirtualGguf` synthesis.
- **Absent quantization formats / kernels:** `kTypeMxfp4Split` (`MXFP4_SPLIT`), absorbed-MLA NVFP4 (`mla_nvfp4_absorb.cu`), `S7A NF12`, `D2-3.5b-XM1` (`--lossy-d2-3p5b`), and `ELNC-Row`.
