# Adapter & Model Support Matrix

Project Elysium builds on upstream MIT-licensed Basalt's `10` model adapter directories under `src/models/`, registering `11` architecture IDs in `cmake/models.cmake`. At **code/CI snapshot @ `3db2df4`**, Direct-HF `.safetensors` loading spans **`7` architectures**, `Ozaki-FP4 (S=3)` exact prefill spans **`5` MoE NVFP4 architectures** (with dense `qwen35` defaulting to certified lossless `W4A16` since Track K), and `RLS_ExactC_v05` is active on **`3` architectures**, while `src/artifact/` (`gguf_reader.cpp`, `dequant.cpp`) remains untouched upstream GGUF/dequant code.

Shared infrastructure changes in `src/core/`, `src/platform/`, `src/kernels/cpu/pool.cpp` (E3 C++20 Dekker pool), `src/kernels/cuda/gdn_prompt_fp32.cu`, `src/program/serve/`, `src/program/grammar/`, and `serve/` apply transitively **only** where an adapter instantiates and enables those subsystems.

## Upfront 11-Model Ground Truth (`code/CI snapshot @ 3db2df4`)

- **Direct-HF `.safetensors` families (`7` arch IDs, pre-quantized checkpoint directories, text-only):** `qwen35`, `qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, and `qwen4exp`. All `7` run across `basalt serve`, `basalt doctor`, `basalt --gpu-plan`, `basalt models`, and `basalt-bench` (Project Elysium is text-only across both Direct-HF directories and `.basalt` packs; image/video input and `--vision` are not supported).
- **`.basalt`-only families (`4` arch IDs):** `ernie55`, `glm5next`, `hy4flash`, and `mistral5`.
- **`Ozaki-FP4 (S=3)` MoE NVFP4 architectures (`5` arch IDs) + dense `qwen35` lossless `W4A16` default:** `qwen35moe` (`Type-47` & `Type-40`), `qwen4exp` (`Type-40` uniform `T >= 1` + `TP=2`), `gemma4` (`Type-40` unaligned), `hy4flash` (`Type-40` unaligned), and `inkling2` (`Type-40` unaligned) run `Ozaki-FP4 (S=3)` by default; dense `qwen35` (`Type-45` & `.basalt`) defaults to certified lossless `W4A16` since Track K. **Explicit note:** dense `museglimmer` is a 7th NVFP4 architecture that remains on upstream `prefill::fp4_dense` (not `Ozaki-S3`, and does not take `--lossy-fp4-prefill`).
- **`RLS_ExactC_v05` active architectures (`3` arch IDs):** `qwen35moe` and `gemma4` (via `core::ExpertTier`) plus `qwen4exp` (`RlsCachePolicy` wired into standalone `adapt()`/`SwapRanker` with deferred accepted-only usage and prompt-seed residual separation). The `5` other `ExpertTier` adapters (`deepseek41`, `ernie55`, `glm5next`, `hy4flash`, `mistral5`) keep `victim_half_life > 0` / `admit_uses = 2` with `rls_active() == false` (while inheriting `kBusShareMin = 0.0f` + 1-in-64 re-probe and E3 `HOST_NUMA`/Dekker pool).
- **Flag scoping (`data/flags.toml`):**
  - `--preload-mode auto|on|off` (`6` archs): `qwen35moe`, `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash`.
  - `--lossy-cpu-act-quant f32|q8` (`3` archs, NVFP4 expert layers only): `qwen35moe`, `gemma4`, `hy4flash`.
  - `--tree-wy auto|on|off` & `--diag-w4a16-prefill` (`2` archs): `qwen35`, `qwen35moe`.
  - `--diag-residency-exact` (`2` archs accepted): accepted on `qwen35`/`qwen35moe`; active on `qwen35moe` routed NVFP4 decode experts.
  - `--lossy-fp4-prefill` (`6` archs): `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2`.
- **`INFO purity=` ground truth (`src/program/serve/protocol.cpp:577-583`):** `certified_arch = (o.arch == "qwen35" || o.arch == "qwen35moe")`. Only `qwen35` and `qwen35moe` emit `INFO purity=certified` (on native FP16 KV with zero active lossy flags) or `INFO purity=lossy-kv` (on quantized `--kv`). The other `9` architectures emit `INFO purity=unverified-upstream` by default (or `lossy` when any `o.lossy` flag is active).

## Complete 11-Model Matrix (`code/CI snapshot @ 3db2df4`)

| Arch ID (`cmake/models.cmake`) | Recurrent Mixer & SpecDec/Tree | Input Format & Direct-HF Contract | `ExpertTier` / `RLS_ExactC_v05` / `--preload-mode` | NVFP4 Prefill / `Ozaki-S3` | Pure-FP32 GDN / `--tree-wy` | `Layer-Outer` / `W6-02b` / `CpuMtp` / `--diag-residency-exact` | `--max-itl-ms` `dcost` Default | Default `/health` `INFO purity=` (`protocol.cpp:577-583`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`qwen35moe`** | **GDN** (`gdn_window.cu`); Tree (VRAM-fit) + Linear (offload) | `.basalt` or Direct-HF dir *(text-only; 2D NVFP4 routed experts)* | `ExpertTier` + **RLS ON** + `--preload-mode` + `kBusShareMin=0` | **`Ozaki-S3`** (`Type-47` & `Type-40` + `Type-45` dense) | **FP32 GDN** + **`--tree-wy`** (`TreeWY-SpecLA`) | **All 4** (`W6-02b` w/ host `draft_probs`, gated off on grammar/suffix/`cpu_mtp`) | No | `certified` (`--kv fp16` / unset); `lossy-kv` on quantized `--kv` |
| **`qwen35`** (dense) | **GDN** (`gdn_window.cu`); Tree (`DraftTree`) + Linear | `.basalt` or Direct-HF dir *(text-only; ModelOpt NVFP4 / FP8 / BF16)* | Dense (N/A) | **Lossless `W4A16`** default (dense `Type-45` & `.basalt`; Track K) | **FP32 GDN** + **`--tree-wy`** (`TreeWY-SpecLA`) | `--diag-residency-exact` accepted (no MoE experts) | No | `certified` (`--kv fp16` / unset); `lossy-kv` on quantized `--kv` |
| **`qwen4exp`** | **GDN** (shares `gdn_window.cu`); Linear (`DFlash 2`/`MTP`/`dmtp`) | `.basalt` or Direct-HF dir *(text-only; shipping shapes, NVFP4/CSF/MXFP8, <=1 PLE @ L1)* | **`0` `ExpertTier`** (standalone `adapt()` + **RLS ON** + OS `mmap`) | **`Ozaki-S3`** (`Type-40` uniform `T >= 1` + `TP=2`) | **FP32 GDN (transitive)**; sequential GDN commit | No | Env-gated (`BASALT_EXP_DRAFT_COST=1`) | `unverified-upstream` |
| **`gemma4`** | None (SWA + FA); Linear (assistant drafter) | `.basalt` or Direct-HF dir *(text-only; Option-C FP8 attn/MLP + NVFP4/MXFP8 experts)* | `ExpertTier` + **RLS ON** + `--preload-mode` + `kBusShareMin=0` | **`Ozaki-S3`** (`Type-40` unaligned) | N/A (`0` recurrent) | No | No | `unverified-upstream` |
| **`deepseek41`** | None (MLA + DSA + Engram); Linear (`DSpark`) | `.basalt` or Direct-HF dir *(text-only; official MXFP4+FP8, `sqrtsoftplus`)* | `ExpertTier` (RLS OFF) + `--preload-mode` + `kBusShareMin=0` | STQ / MXFP4+FP8 (non-NVFP4) | N/A (`0` recurrent) | No | **Yes** | `unverified-upstream` |
| **`hy4flash`** | None (Attention + Engram); Linear (`DFly2`) | `.basalt` only | `ExpertTier` (RLS OFF) + `--preload-mode` + `kBusShareMin=0` | **`Ozaki-S3`** (`Type-40` unaligned) | N/A (`0` recurrent) | No | No | `unverified-upstream` |
| **`inkling2`** | None (Hybrid Attn); Linear (`DFlash 2`/`DSpark`) | `.basalt` or Direct-HF dir *(text-only; `hf_quant_config.json` NVFP4/MXFP8)* | No (`tiers` only) | **`Ozaki-S3`** (`Type-40` unaligned) | N/A (`0` recurrent) | No | No | `unverified-upstream` |
| **`ernie55`** | None (HCA + MLA-DSA); Linear (`DSpark`) | `.basalt` only | `ExpertTier` (RLS OFF) + `--preload-mode` + `kBusShareMin=0` | MXFP4 (`0` NVFP4) | N/A (`0` recurrent) | No | No (`max_slots=1`) | `unverified-upstream` |
| **`glm5next`** | **KDA** (vector-decay); Linear (`max_window <= 2`, `kda_first_` rollback) | `.basalt` only | `ExpertTier` (RLS OFF) + `--preload-mode` + `kBusShareMin=0` | Non-NVFP4 | N/A (vector-decay KDA) | No | No (`max_slots=1`) | `unverified-upstream` |
| **`mistral5`** | **DeltaProduct (`GDP`)**; Linear (`MTP`, `gdp_scan`/`gdp_commit`) | `.basalt` only | `ExpertTier` (RLS OFF; TP=2 `TpExpertStore`) + `kBusShareMin=0` | MXFP4 (`0` NVFP4) | N/A (GDP, not GDN) | No | **Yes** | `unverified-upstream` |
| **`museglimmer`** | None (Pure Attn, dense); **Tree (`DraftTree`/`UBTree` + `DFlash 2`)** | `.basalt` or Direct-HF dir *(text-only; ModelOpt `MIXED_PRECISION` NVFP4)* | Dense (N/A) | Dense NVFP4 on upstream **`fp4_dense`** (not `Ozaki-S3`) | N/A (`0` recurrent) | No | Env-gated (`BASALT_EXP_DRAFT_COST=1`) | `unverified-upstream` |

### Notes on Live Adapter Seams

- **Direct-HF `.safetensors` validation (`serve/models/hf_layouts.py`):** Project Elysium is **text-only** (image/video input and `--vision` are not supported); all `7` Direct-HF families require checkpoint **directories** (individual `.safetensors` files are rejected in `serve/`, and `--vision` fails closed early). Per-family contracts:
  - `qwen35moe`: requires 2D NVFP4 routed experts (`U8` + `F8_E4M3` + `weight_scale_2`/`weight_global_scale`; rejects fused 3D `gate_up_proj` and raw BF16).
  - `qwen35`: accepts ModelOpt NVFP4 (tiling eligible dense linears to `Type-45` planes and unpacking GDN gates via single-round `f64_to_bf16_rn`), FP8, and BF16 dense checkpoints.
  - `museglimmer`: requires `quantization_config.quant_method == "modelopt"` and `quant_algo == "MIXED_PRECISION"` NVFP4 tensors.
  - `inkling2`: requires `hf_quant_config.json` with per-layer `nvfp4_nearest` (`amax_denominator`) or `mxfp8_nearest` expert groups.
  - `gemma4`: Option-C pre-quantized FP8 attention/MLP (or NVFP4 dense MLP) plus 3D/2D NVFP4 or MXFP8 MoE experts (`router.per_expert_scale`); rejects raw BF16.
  - `deepseek41`: requires official MXFP4+FP8 release layout (`scoring_func=sqrtsoftplus`, `hidden_act=silu`, BF16 `embed`/`head`, `I8`+`F8_E8M0` experts).
  - `qwen4exp`: enforces shipping geometry/kernel contract, QSA at every 4th layer, at most 1 PLE layer (at layer 1), and pre-quantized NVFP4, NVFP4-CSF, or MXFP8 experts (with `tokenizer.json` or `tiktoken.model`).
- **`qwen35moe` `W6-02b` & Belady caveats:** `G2` (`5dafe3c`) + `g2-fix` (`0304b6a`) wired real host `draft_probs` via `spec::build_chain_surv_probs()` and `shed_accepted` (`src/dense/session_decode.cpp:99-108`) into `W6-02b` SSD-only leaf shedding, with `DraftPolicy` shed feedback and sunk-cost decay. `W6-02b` runs on solo non-tree `qwen35moe` when `file_homes() > 0` and is explicitly gated off whenever active grammar, suffix drafting, or `cpu_mtp` is active.
- **`qwen35moe` causal `GuReady` trigger:** `src/core/expert_tier_lookup.cpp:run_reading_cpu` overlaps `nvfp4_split_f32_256_gu_swiglu` before DN finishes strictly when `n_reading == 1 && single_nt in [1,8] && kNativeTypeNvfp4Split && AVX2 && nvfp4_256_fits`.
- **`qwen35moe` host `CertifiedQ8LmHead`:** `src/dense/session_draft.cpp` lazily builds the AVX2 host head with fixed `v_hot = 4096`.
- **`Gumbel-FGS` scope:** Enabled in `src/program/serve/request_prefill.cpp` across all `--serve` models strictly when `req_seed_given && !greedy` (unseeded requests use exact rejection sampling), and in `src/dense/session_decode.cpp` for non-greedy tree verification.
- **`--min-expert-slots` and `--max-itl-ms`:** Both require `batch_running() && !reproducible`; `--max-itl-ms` calibrates `dcost` by default only on `deepseek41` and `mistral5` (`session_engine.cpp` logs a startup warning whenever `--max-itl-ms > 0` or `--min-expert-slots > 0` cannot activate).
- **Stage E3 Dekker pool & Win11 `HOST_NUMA`:** `src/kernels/cpu/pool.cpp` (`DekkerRing`) applies across all CPU-offload models; `wddm_host_numa_cap` applies on Windows across `ExpertTier` models; `PS-Fix1` fixed `ExpertTier::act_stride()` across offloaded NVFP4 paths (`gemma4`, `hy4flash`, `ernie55`, `mistral5`, `deepseek41`).

## Registry Entries (`src/models/registry_table.cpp`)

The `14` model IDs registered in `docs/models/models.json` map onto the `11` architecture IDs above:

- `qwen4exp`: `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` *(Direct-HF supported, text-only)*
- `qwen35moe`: `Qwen3.6-35B-A3B` *(Direct-HF supported, text-only)*
- `qwen35`: `Qwen3.8-27B` *(Direct-HF supported, text-only)*
- `deepseek41`: `DeepSeek-V4.1-Flash` *(Direct-HF supported, text-only)*
- `hy4flash`: `Hy4-flash` *(`.basalt` only)*
- `inkling2`: `Inkling-2-Mini` *(Direct-HF supported, text-only)*
- `ernie55`: `ERNIE-5.5-Flash` *(`.basalt` only)*
- `gemma4`: `Gemma-4-26B-A4B`, `Gemma-4-31B`, `Gemma-4-12B` *(Direct-HF supported, text-only)*
- `glm5next`: `GLM-5.3-Flash` *(`.basalt` only)*
- `mistral5`: `Mistral-5-Nano` *(`.basalt` only)*
- `museglimmer`: `Muse-Glimmer-1.5-30B` *(Direct-HF supported, text-only)*

Note: `docs/models/models.json` sets `"pack": null` on every entry and omits upstream third-party download pack lists. See the per-model guides under [Models Index](../models/index.md).

## Explicitly Absent Adapters & Formats

The following model adapters and quantization formats are **not** present in `src/models/`, `cmake/models.cmake`, or `src/artifact/` at `code/CI snapshot @ 3db2df4`:

- **Absent model adapters:** dense `qwen4` / `qwen4_text` (only `qwen4exp` MoE exists), `gpt-oss` (`gpt-oss-120b`), `DeepSeek-V3` / `DeepSeek-R1` (only `deepseek41` / DeepSeek-V4.1-Flash exists), `Kimi-K2`, `Llama`, and non-hybrid `Qwen2` / `Qwen3`.
- **Unsupported inputs & modalities:** image/video input (`--vision` is not supported in Project Elysium), raw unquantized BF16 checkpoints on Option-C Direct-HF families (`qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, `qwen4exp`), single-shard `.safetensors` files in `basalt serve`, and Direct-HF loading for the `4` `.basalt`-only families (`ernie55`, `glm5next`, `hy4flash`, `mistral5`) — convert those `4` families to `.basalt` packs with `tools/convert/convert.py`.
- **No `src/artifact/` safetensors reader:** `src/artifact/gguf_reader.cpp` and `src/artifact/dequant.cpp` are untouched upstream GGUF/scalar-dequant files; only `include/basalt/artifact/gguf_reader.hpp` exposes `VirtualGguf` synthesis.
- **Absent quantization formats / kernels:** `kTypeMxfp4Split` (`MXFP4_SPLIT`), absorbed-MLA NVFP4 (`mla_nvfp4_absorb.cu`), `S7A NF12`, `D2-3.5b-XM1` (`--lossy-d2-3p5b`), and `ELNC-Row`.
