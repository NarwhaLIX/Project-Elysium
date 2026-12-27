# Adapter & Model Support Matrix

Project Elysium builds on upstream MIT-licensed Basalt's `10` model adapter directories under `src/models/`, registering `11` architecture IDs in `cmake/models.cmake`. **Only `src/models/qwen35/` (`4` files modified) was edited by Project Elysium.** The other `9` model directories are untouched upstream Basalt adapters, and `src/artifact/` (`gguf_reader.cpp`, `dequant.cpp`) is untouched upstream GGUF/dequant code.

Shared infrastructure changes in `src/core/`, `src/platform/`, `src/kernels/cuda/gdn_prompt_fp32.cu`, `src/program/serve/`, `src/program/grammar/`, and `serve/` apply transitively **only** where an adapter links and invokes those subsystems.

## Upfront Summary by Support Tier

- **Full Elysium stack (`1` arch ID):** `qwen35moe` (`src/models/qwen35/`, `moe_=true`).
- **Partial Elysium stack (`1` arch ID):** `qwen35` (dense, `src/models/qwen35/`, `moe_=false`) — direct `.safetensors` dense linears, pure-FP32 GDN default, `TreeWY-SpecLA`, and shared `--serve` features; no MoE offload, `Ozaki-S3` MoE, or `CpuMtpDrafter`.
- **Transitive `.basalt`-only adapter with FP32 GDN + `ExpertTier` (`1` arch ID):** `qwen4exp`.
- **Transitive `.basalt`-only adapters with `ExpertTier` (`6` arch IDs):** `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash`, `mistral5`.
- **Upstream `.basalt`-only adapters without `ExpertTier` (`2` arch IDs):** `inkling2` (links `tiers`, not `expert_tier`), `museglimmer` (dense; links neither).

## Complete Matrix (`main @ d7d6638`)

| Arch ID (`cmake/models.cmake`) | Dir (`src/models/`) | Files | Upstream `--kv` Formats (`data/flags.toml`) | Input Format | Links `core::ExpertTier` | Direct HF `.safetensors` | `NVFP4_SPLIT=47` / `Ozaki-S3` | Pure-FP32 GDN Default | `TreeWY-SpecLA` Commit | `Layer-Outer` / `ComputeBufferAlias` / `moe_tier` | `RLS_ExactC_v05` + `kBusShareMin=0` + Portable Staging | Multi-Shard `open_shards` / Causal `GuReady` | `W6-02b` Shed + `SpecQuarantine` | Zero-VRAM `CpuMtp` + Host `CertifiedQ8` | Shared `--serve` (`Gumbel-FGS`, Purity Badge, Unitary Grammar, `freeze_prompt`, Guard) |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen35moe`** | `qwen35` (`moe_=true`) | 7 | `fp16`, `int8`, `nvfp4`, `k8v5` | `.basalt` **or** direct HF `.safetensors` | Yes (via `dense`) | **Yes** (`st_file_` + `st_exp_`; `NVFP4_SPLIT` experts, `BF16`/`F8`/`NVFP4_SPLIT` linears) | **Yes** (via `dense`) | **Yes** (`--lossy-gdn-tc` opt-out) | **Yes** (via `dense`) | **Yes** | **Yes** | **Yes** (safetensors; narrow single-miss trigger for `GuReady`) | **Yes** (see caveats below) | **Yes** (auto on BF16 MTP or forced offload) | **Yes** |
| **`qwen35`** (dense) | `qwen35` (`moe_=false`) | (shared) | `fp16`, `int8`, `nvfp4`, `k8v5` | `.basalt` **or** direct HF `.safetensors` (`st_file_` dense only) | Links `dense`; no MoE offload | Partial (`st_file_` dense linears only; no `st_exp_`) | Linears only (no MoE experts / no `Ozaki-S3` MoE) | **Yes** (`--lossy-gdn-tc` opt-out) | **Yes** (via `dense`) | No (dense) | N/A (no MoE offload) | No | No | No (`st_exp_` is `moe_` only) | **Yes** |
| **`qwen4exp`** | `qwen4exp` | 339 | `fp16`, `int8`, `nvfp4`, `k8v4`, `k8v5` | `.basalt` only | Yes | No | No | **Yes (transitive)** (`prefill/gdn.cpp:50,58`; no `--lossy-gdn-tc` flag) | No (`v_tilde`/`cum_g` unset) | No | **Yes (transitive)** | No (single `.basalt`) | No | No | **Yes** |
| **`deepseek41`** (DeepSeek-V4.1-Flash) | `deepseek41` | 105 | `fp8`, `fp16` | `.basalt` only | Yes | No | No | No | No | No | **Yes (transitive)** | No | No | No | **Yes** |
| **`ernie55`** (ERNIE-5.5-Flash) | `ernie55` | 55 | `fp8`, `fp16` | `.basalt` only | Yes | No | No | No | No | No | **Yes (transitive)** | No | No | No | **Yes** |
| **`gemma4`** (Gemma 4) | `gemma4` | 29 | `fp16`, `fp8` | `.basalt` only | Yes | No | No | No | No | No | **Yes (transitive)** | No | No | No | **Yes** |
| **`glm5next`** (GLM-5.3-Flash) | `glm5next` | 43 | None listed in `kv.doc` | `.basalt` only | Yes | No | No | No | No | No | **Yes (transitive)** | No | No | No | **Yes** |
| **`hy4flash`** (Hy4-flash) | `hy4flash` | 48 | `fp16`, `fp8`, `f32` | `.basalt` only | Yes | No (`dfly` references `.safetensors` in offline tool/test only) | No | No | No | No | **Yes (transitive)** | No | No | No | **Yes** |
| **`mistral5`** (Mistral 5 Nano) | `mistral5` | 88 | `fp8`, `int8` | `.basalt` only | Yes | No | No | No | No | No | **Yes (transitive)** | No | No | No | **Yes** |
| **`inkling2`** (Inkling 2 Mini) | `inkling2` | 110 | `fp16`, `fp8`, `int8`, `nvfp4` | `.basalt` only | No (links `tiers`, not `expert_tier`) | No (`dspark` comment references `mtp.safetensors` only) | No | No | No | No | No | No | No | No | **Yes** |
| **`museglimmer`** (Muse Glimmer 1.5) | `museglimmer` | 50 | `fp16`, `fp8`, `int8`, `nvfp4` | `.basalt` only | No (dense; links neither) | No | No | No | No | No | No | No | No | No | **Yes** |

### Notes on Live Adapter Seams

- **`qwen35moe` `W6-02b` caveats:** `src/dense/session_decode.cpp` passes `surv_probs = nullptr` to `shed_state_.init_chain(T, nullptr, r.forced_grammar_mask)`, and `src/dense/moe_tier.cpp` passes `{g.n_layers, (double) K * 2.0, 0.5}` to `shed_ssd_leaves`.
- **`qwen35moe` causal `GuReady` trigger:** `src/core/expert_tier_lookup.cpp:run_reading_cpu` overlaps `nvfp4_split_f32_256_gu_swiglu` before DN finishes only when `n_reading == 1 && single_nt in [1,8] && kNativeTypeNvfp4Split && AVX2 && nvfp4_256_fits`.
- **`qwen35moe` host `CertifiedQ8LmHead`:** `src/dense/session_draft.cpp` lazily builds the AVX2 host head with fixed `v_hot = 4096`.
- **`Gumbel-FGS` scope:** Enabled in `src/program/serve/request_prefill.cpp` across all `--serve` models when `req_seed_given && !greedy`, and in `src/dense/session_decode.cpp` for non-greedy tree verification.
- **`qwen4exp` FP32 GDN:** `prefill/gdn.cpp:50,58` calls `gdn_recurrence_bf16` with default `lossy_tc = false`, so it receives pure-FP32 GDN transitively; however `--lossy-gdn-tc` is scoped only to `["qwen35", "qwen35moe"]` in `data/flags.toml`.

## Registry Entries (`src/models/registry_table.cpp`)

The `14` model IDs registered in `docs/models/models.json` map onto the `11` architecture IDs above:

- `qwen4exp`: `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`
- `qwen35moe`: `Qwen3.6-35B-A3B` (plus direct HF `.safetensors` Qwen3.5 MoE checkpoints)
- `qwen35`: `Qwen3.8-27B` (plus direct HF `.safetensors` Qwen3.5 dense checkpoints)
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

The following model adapters and quantization formats are **not** present in `src/models/`, `cmake/models.cmake`, or `src/artifact/` at `d7d6638`:

- **Absent model adapters:** `gpt-oss` (`gpt-oss-120b`), `DeepSeek-V3` / `DeepSeek-R1` (only `deepseek41` / DeepSeek-V4.1-Flash exists), `Kimi-K2`, `Llama`, non-hybrid `Qwen2` / `Qwen3`, and dense `Qwen4` (only `qwen4exp` exists).
- **Direct `.safetensors` layout scope:** `SafetensorsDir::build_mapping` (`src/core/safetensors_reader.cpp:380-405`) specifically maps Qwen3.5 hybrid Hugging Face tensor layouts (`model.language_model.` / `model.`, `linear_attn.*`, `self_attn.*`, `mlp.experts.*`). Non-`qwen35`/`qwen35moe` HF `.safetensors` checkpoints are **not** supported directly.
- **No `src/artifact/` safetensors reader:** `src/artifact/gguf_reader.cpp` and `src/artifact/dequant.cpp` are untouched upstream GGUF/scalar-dequant files; only `include/basalt/artifact/gguf_reader.hpp` exposes `VirtualGguf` synthesis.
- **Absent quantization formats / kernels:** `kTypeMxfp4Split` (`MXFP4_SPLIT`), absorbed-MLA NVFP4 (`mla_nvfp4_absorb.cu`), `S7A NF12`, `D2-3.5b-XM1` (`--lossy-d2-3p5b`), and `ELNC-Row`.
