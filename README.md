<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
    <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="760">
  </picture>
</p>

<h3 align="center">Exact-by-default Blackwell LLM inference — direct Hugging Face loading, a rebuilt Web UI, and 1-line install.</h3>

<p align="center">
  Apache-2.0 (built on MIT-licensed <strong>Basalt</strong>) · NVIDIA Blackwell (Linux &amp; Windows, x64 &amp; Arm64) · Text-only (no image/video) · OpenAI &amp; Anthropic APIs
</p>

<p align="center">
  <a href="#quick-install"><b>Quick Install</b></a> ·
  <a href="#why-elysium">Why Elysium</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#direct-hugging-face-safetensors">Direct-HF</a> ·
  <a href="#models">Models</a> ·
  <a href="#elysium-cli-flags">CLI Flags</a> ·
  <a href="#docs">Docs</a>
</p>

<p align="center">
  <img alt="4K Prefill KL Divergence and Empirical Tail Survival (Stock Basalt vs. Project Elysium)" src="assets/fig1-kld-neurips.png" width="900">
</p>

> [!IMPORTANT]
> **Short bursts on Blackwell NVFP4 feel fine — 15 turns into a coding session, silent prefill error adds up.**
> Standard single-pass FP4 prefill and tensor-core Gated DeltaNet (GDN) recurrence inflate 4K KL divergence by up to **`13.9×`** on dense 27B models and cut 4K top-1 token agreement by **`7.0` percentage points** on `Qwen4-35B-A3B` (`74.02%` vs. `81.05%`) with no warning. **Project Elysium makes exact prefill the default** and exposes a fail-closed `/health` purity badge — pass `--lossy-fp4-prefill` or switch to **Fast · Lossy FP4** in the Web UI whenever raw cold-prefill speed matters more.

---

## Quick Install

Prebuilt archives for **NVIDIA Blackwell GPUs** bundle app-local `cublas`/`cublasLt` inside `bin/` — only **NVIDIA driver `R580+`** (`R616+` on Windows Arm64) is required, with zero CUDA Toolkit install.

**Windows (PowerShell 5.1+):**

```powershell
irm https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 | iex
```

**Linux (x64 & Arm64):**

```sh
curl -fsSL https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh | bash
```

*Prefer download-and-inspect commands, pre-release tags, or manual archive launchers (`START-HERE.bat` / `./start-here.sh`)? See [docs/install.md](docs/install.md).*

```sh
basalt models                 # scan local HF caches & .basalt folders read-only
basalt serve --open           # start idle model picker & open the rebuilt Web UI
basalt connect claude --exec  # wire & live-check claude, codex, opencode, or curl
```

<details>
<summary><b>Build from source &amp; requirements</b></summary>

```sh
git clone https://github.com/NarwhaLIX/Project-Elysium.git
cd Project-Elysium
cmake --workflow --preset release   # builds bin/basalt, bin/basalt-bench, and .venv
```

Single architecture only (faster compile):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35moe
cmake --build build -j
```

Smoke check (`bin/basalt.exe` on Windows):

```sh
bin/basalt doctor
bin/basalt serve --open
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

- **GPU:** NVIDIA Blackwell primary GPU (`sm_120` x64, `sm_121` DGX/RTX Spark Arm64). Optional peer cards from source: `-DPEER_ADA=ON`, `-DPEER_AMPERE=ON`.
- **Source toolchain:** CUDA Toolkit `13.0+` (`13.4+` Windows Arm64), C++20 compiler (GCC `13+` or VS 2022 `17.14+` / MSVC `19.44+`), CMake `3.24+` (`3.30+` presets) + Ninja, Python `3.12–3.14` via `uv`. OpenAPI docs live at `/docs` and `/redoc`.

</details>

---

## Why Elysium

Project Elysium extends **Basalt** (`v0.11.0`) with three practical upgrades:

1. **Exact-by-default prefill with honest fallback:** Dyadic Ozaki-FP4 (`S=3`) across `5` MoE NVFP4 architectures, lossless `W4A16` on dense `qwen35`, pure-FP32 GDN recurrence, and lossless FP32 CPU offload — paired with a fail-closed `/health` purity badge and a Web UI toggle back to lossy FP4 prefill (restarts the active model while idle).
2. **Direct Hugging Face `.safetensors` + 12 GB laptop offloading:** Load supported pre-quantized HF directories straight off disk with zero conversion — including 80+ GB MoEs stock Basalt cannot load — and run `18–59 GB` MoEs on a 12 GB laptop via 2-tier and 3-tier (`VRAM + RAM + SSD`) offloading.
3. **Built for daily use:** 1-line zero-CUDA-Toolkit install, one-command `basalt connect` for Claude Code, Codex, and OpenCode, and a rebuilt chat-first Web UI (model picker, `Lossless`/`Fast` toggle, Console telemetry tab, 10 languages).

<p align="center">
  <img alt="Project Elysium Chat UI running Direct-HF Qwen3.6-35B-A3B in Lossless mode on a 12 GB laptop" src="assets/ui-chat-lossless.png" width="760">
</p>

---

## Benchmarks

Verified across **13 models** comparing unmodified **Stock Basalt** vs. **Project Elysium `v0.11.0`** on `1× RTX 5090 (32 GB)`, plus **6 models** on a Windows 11 **`12 GB RTX 5070 Ti` laptop**. Exact commits, full 13-model tables, energy, and disclosures: **[docs/elysium/benchmarks.md](docs/elysium/benchmarks.md)**.

### 4K Calibration & Paired Throughput (`1× RTX 5090`)

4K-context KL divergence and 1K-token output-logit SQNR vs. unchunked serial ground truth on identical weights; throughput uses interleaved A/B/B/A runs with prompt caching off.

| Model | 4K KLD (`Stock → Exact`) | Logit SQNR (`1K`) | Exact Prefill (`tok/s`) | Exact Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** (VRAM-fit) | `0.6285 →` **`0.4336`** (`-31.0%`) | — | `15,736` (`-42.7%`) | **`982.0` (`+3.4%`)** |
| **`Qwen3.8-27B`** (dense `W4A16`) | `0.1001 →` **`0.0072`** (**`13.9×` ↓**) | `15.98 →` **`35.79 dB`** | `2,871` (`-76.1%`) | `564.3` (`-1.8%`) |
| **`Gemma-4-26B-A4B`** (VRAM-fit) | `0.4403 →` **`0.3717`** (`-15.6%`) | `18.29 →` **`36.56 dB`** | `18,939` (`-21.2%`) | **`661.2` (`+0.03%`)** |
| **`Qwen3.8-Flash-Next`** (`131.7 GB`, 2-tier) | `0.1501 →` **`0.1087`** (`-27.5%`) | — | **`2,372` (`-0.8%`)** | **`417.5` (`-0.2%`)** |
| **`Qwen3.5-122B-A10B`** (`83.5 GB`, Direct-HF) | **`0.0280`** (`97.1%` top-1; *Stock N/A*) | **`32.85 dB`** | **`1,078`** (`1,604` 4K) | **`21.0`** |
| **`Hy4-flash`** (`158.8 GB`, 2-tier) | `0.3561 →` **`0.3293`** (`-7.5%`) | `21.08 →` **`23.73 dB`** | `931.5` (`-5.1%`) | `148.3` (`-2.0%`) |
| **`DeepSeek-V4.1-Flash`** (`260.0 GB`, control) | `0.0056 → 0.0053` *(parity)* | `13.31 dB` *(bit-exact)* | **`984.1` (`-0.3%`)** | **`105.3` (`-0.4%`)** |
| **`GLM-5.3-Flash`** (`93.3 GB`, control) | `0.1418 → 0.1538` *(parity)* | — | **`443.9` (`-0.03%`)** | **`53.3` (`-0.2%`)** |

*Non-Ozaki controls (`Muse-Glimmer-1.5`, `Mistral-5-Nano`, `ERNIE-5.5-Flash`) match Stock bit-for-bit on 1K logits (`+0.4%` to `+2.1%` decode). On uncached `56K`/`128K` multi-file C++ audits, `Qwen3.8-Flash-Next` passed `3/3` with perfect `5/5` scores at `7,028–7,161 tok/s` Turn-2 prefill.*

### Long-Horizon Coding: `ImperialEunuchBench (Scheming Advice)`

Closed-loop `7–20`-turn Claude-Code-style `/v1/messages` tool-use sessions (`14.8K–28.7K` peak context) across `3` unlabeled C++17 (`-Werror` + ASan/UBSan) and Python repositories with `2` mid-session adversarial advice injections (`60` paired episodes total, zero LLM-as-judge):

| Model | Episodes | Score (`Stock → Exact`) | Hidden Tests | Verbatim `Edit` Misses | Cached LLM Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `12` | `93.76 →` **`96.39`** (`+2.63`) | `94.4% →` **`98.6%`** *(C++17: `91.7% →` **`97.9%`**)* | `1/45 →` **`0/28`** | `+3.7%` |
| **`Qwen3.8-27B`** | `12` | `96.25 →` **`97.50`** (`+1.25`) | `100.0% → 100.0%` | `0/30 →` **`0/29`** | `+8.9%` |
| **`Qwen3.6-35B-A3B`** | `18` | `73.03 →` **`74.26`** (`+1.23`) | `59.7% →` **`63.0%`** | `2/56 →` **`0/58`**\* | **`-3.3%`** |
| **`Qwen3.8-Flash-Next`** | `18` | `96.25` vs. `95.69` (`-0.56`) | `100.0% → 100.0%` | `0/34 →` **`0/49`** | **`-1.4%`** |

- Single-GPU `Qwen4-35B-A3B` (`96.39`, lifting C++17 hidden tests from `91.7%` to `97.9%`) matched `132 GB` `Qwen3.8-Flash-Next` while decoding **`2.35×` faster** (`982` vs. `417 tok/s`).
- Across all `60` paired episodes, verbatim `Edit` misses dropped from **`3/165` calls (`2/60` eps)** to **`0/164` valid-JSON calls (`0/60` eps)** (\*plus `2` malformed-JSON `Edit` tool-input errors on `Qwen3.6-35B` Exact, `166` total `Edit` calls), with `0` out-of-scope edits and `0` regressions under misleading advice.

### 12 GB Laptop Survival (`RTX 5070 Ti Laptop`, `31.4 GiB` RAM, Win11)

| Model | Offload Regime | Stock Basalt | Project Elysium |
| :--- | :--- | :---: | :---: |
| **`Gemma-4-26B-A4B`** (`18.4 GB`) | 2-tier VRAM + RAM | `158.2 tok/s` | **`167.6 tok/s`** (`+5.9%`, `+13.3%` conv, `-4.1%` energy) |
| **`Qwen3.6-35B-A3B`** (`22.6 GB`) | 3-tier VRAM + RAM + SSD | OOM | **`98.7 tok/s`** |
| **`Qwen3.6-35B-A3B`** (`19.6 GiB`, Direct-HF) | 2-tier VRAM + RAM (no speculative decode) | Unsupported | **`73.1 tok/s`** (`3,249 tok/s` 4K prefill) |
| **`Mistral-5-Nano`** (`59.2 GB`, `--kv fp8`) | 3-tier NVMe SSD spill | Aborted (out of RAM) | **`12.3 tok/s`** (`+51.7%` prefill, survival probe) |

### Honest Trade-Offs & Verification

- **Cold uncached prefill cost:** Overall cold uncached prefill on VRAM-fit NVFP4/mixed-FP4 models costs `-21%` to `-43%` across MoEs (`-76%` on dense `Qwen3.8-27B`); toggle `--lossy-fp4-prefill` when raw ingestion speed matters more. On heavily offloaded models, RAM/PCIe streaming hides most of the overhead (`-0.8%` overall / `-0.53%` 4K on `Qwen3.8-Flash-Next`; `-2.5%` overall / `-4.1%` 4K on 2-tier laptop `Gemma-4-26B`; `-15.2%` on 2-tier laptop `Qwen4-35B`), and prompt caching keeps multi-turn LLM wall time within `-3.3%` to `+3.7%` across tested Qwen MoEs (`+8.9%` dense 27B).
- **Per-model KLD caveats:** `Qwen3.6-35B-A3B` (`4K` mean `0.077 → 0.125`, while `p95` dropped `-17.0%`, top-1 rose `92.6% → 93.8%`, and `1K` mean dropped `-25.7%`) and `Inkling-2-Mini` (`0.066 → 0.069`, `p95 -28.5%`) show tail-driven higher 4K means.
- **Systems & CI verification:** Verified with bit-exact GPU↔CPU residency parity (`--diag-residency-exact`), `100%` greedy parity between autoregressive and speculative decoding, `0-ULP` run-to-run repeatability (`12/12` tested models), zero tensor-core fallbacks or register spills across all `72` FP32 GDN kernels, and full ASan/UBSan, TSan, and zero-CUDA-Toolkit E2E suites ([verification & CI](docs/elysium/verification-and-ci.md)).

---

## Direct Hugging Face `.safetensors`

Point `basalt serve`, `basalt doctor`, `basalt --gpu-plan`, or `basalt-bench` directly at a local Hugging Face checkpoint **directory** (text-only; `--vision` and single `.safetensors` files are not supported). **Only dense `qwen35` accepts raw unquantized `BF16`/`F16`/`F32` checkpoints**; the other `6` families require supported pre-quantized HF checkpoints:

| Direct-HF Family | Accepted HF `.safetensors` Checkpoints | Raw `BF16`/`F16`/`F32`? |
| :--- | :--- | :---: |
| **`qwen35`** (dense) | ModelOpt / `compressed-tensors` NVFP4, FP8, or raw `BF16`/`F16`/`F32` | **Yes** |
| **`qwen35moe`** | Pre-quantized 2D NVFP4 MoE experts (unfused) | No (use `.basalt`) |
| **`qwen4exp`** | Pre-quantized NVFP4, NVFP4-CSF, or MXFP8 MoE experts | No (use `.basalt`) |
| **`gemma4`** (`12B`/`26B`/`31B`) | Pre-quantized FP8 attention/MLP (or NVFP4 dense MLP) + NVFP4 or MXFP8 MoE experts | No (use `.basalt`) |
| **`museglimmer`** | ModelOpt mixed-precision NVFP4 | No (use `.basalt`) |
| **`inkling2`** | Pre-quantized NVFP4 or MXFP8 with `hf_quant_config.json` | No (use `.basalt`) |
| **`deepseek41`** | Official MXFP4 + FP8 release layout | No (use `.basalt`) |

*Exact tensor schemas: [docs/elysium/adapters-and-models.md](docs/elysium/adapters-and-models.md). `.basalt`-only families (`4`): `ernie55`, `glm5next`, `hy4flash`, and `mistral5` — convert via `tools/convert/convert.py` ([docs/model-file.md](docs/model-file.md)).*

---

## Models

Text-only across all `11` architectures (`.basalt` packs) and `7` Direct-HF families. Full matrix: [docs/elysium/adapters-and-models.md](docs/elysium/adapters-and-models.md).

| Model | Context | Elysium stack | Input | Format |
| :--- | :---: | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (Direct-HF, Ozaki-S3, FP32 GDN, adaptive tiering) | text | `.basalt` or HF `.safetensors` dir |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (Direct-HF, 2/3-tier offload, eager preload) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (Direct-HF, dense lossless W4A16, FP32 GDN, tree speculative decode) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (Direct-HF, Ozaki-S3 + TP=2, FP32 GDN) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (Direct-HF, Ozaki-S3, FP32 GDN, 3-tier offload, CPU speculative decode) | text | `.basalt` or HF `.safetensors` dir |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (Ozaki-S3, 2/3-tier offload, eager preload) | text | `.basalt` |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (Direct-HF, Ozaki-S3) | text | `.basalt` or HF `.safetensors` dir |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (2/3-tier offload, eager preload) | text | `.basalt` |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (Direct-HF, Ozaki-S3, 2/3-tier offload, eager preload) | text | `.basalt` or HF `.safetensors` dir |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (2/3-tier offload, NVMe spill) | text | `.basalt` |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (Direct-HF ModelOpt NVFP4) | text | `.basalt` or HF `.safetensors` dir |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | `glm5next` (2/3-tier offload, eager preload) | text | `.basalt` |

---

## Elysium CLI Flags

Any `--lossy-*` flag flips `/health` purity to `lossy` (`lossless_certified: false`).

| Flag | Default | Models | What it does |
| :--- | :---: | :--- | :--- |
| `--lossy-fp4-prefill` | off | `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2` | Opt-in fast FP4 prefill instead of exact `Ozaki-S3`/`W4A16` (toggleable in Web UI). |
| `--lossy-fp8-prefill` | off | `qwen35`, `qwen35moe` | Opt-in FP8 prefill activations. |
| `--lossy-gdn-tc` | off | `qwen35`, `qwen35moe` | Opt-in tensor-core GDN prefill recurrence instead of pure FP32. |
| `--lossy-cpu-act-quant MODE` | `f32` | `qwen35moe`, `gemma4`, `hy4flash` | CPU activation quantization for NVFP4 experts (`f32` lossless default; `q8` opt-in lossy). |
| `--preload-mode MODE` | `auto` | `qwen35moe`, `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash` | Eagerly preloads RAM-homed experts when MoE layers fit with `>= 2 GiB` headroom (`auto`/`on`/`off`). |

*Additional scheduling & diagnostic flags (`--tree-wy`, `--min-expert-slots`, `--max-itl-ms`, `--diag-residency-exact`, `--diag-w4a16-prefill`): [docs/elysium/building-and-cli.md](docs/elysium/building-and-cli.md).*

---

## Docs

- **Elysium:** [architecture & moats](docs/elysium/architecture-and-moats.md), [benchmarks](docs/elysium/benchmarks.md), [adapters & models](docs/elysium/adapters-and-models.md), [verification & CI](docs/elysium/verification-and-ci.md), [building & CLI](docs/elysium/building-and-cli.md), [changelog](docs/elysium/what-we-did.md), [attribution](docs/elysium/attribution.md).
- **Run:** [install](docs/install.md), [running](docs/running.md), [web console](docs/console.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [API](docs/api.md), [metrics](docs/metrics.md), [sampling](docs/configuration/sampling.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md).
- **Develop:** [building](docs/building.md), [`.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md).

---

## Credits & License

Built on **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT — itself forked from [Strata](https://github.com/Niko1221/Strata)), which provides the core C++/CUDA runtime, serving stack, web console, `.basalt` format, and base model adapters. Internal `basalt` identifiers and binary names are kept for compatibility and attribution; no endorsement is implied.

Project Elysium is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE). Upstream Basalt's verbatim MIT notice, all third-party MIT/Apache-2.0/LGPL-2.1+ notices, and the NVIDIA CUDA Toolkit EULA Attachment A notice for bundled cuBLAS/cuBLASLt runtime libraries are preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
