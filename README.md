<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
    <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="720">
  </picture>
</p>

<h3 align="center">Exact-by-default Blackwell LLM inference — direct Hugging Face loading, a rebuilt Web UI, and 1-line install.</h3>

<p align="center">
  Apache-2.0 (built on MIT-licensed <strong>Basalt</strong>) · NVIDIA Blackwell (Linux &amp; Windows, x64 &amp; Arm64) · Text-only · OpenAI &amp; Anthropic APIs
</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#usage">Usage</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#models">Models</a> ·
  <a href="#docs">Docs</a>
</p>

<p align="center">
  <img alt="4K Prefill KL Divergence and Empirical Tail Survival (Stock Basalt vs. Project Elysium)" src="assets/fig1-kld-neurips.png" width="900">
</p>

Standard single-pass FP4 prefill and tensor-core Gated DeltaNet (GDN) recurrence look fine on short prompts, yet silently corrupt probabilities on longer context — inflating 4K KL divergence up to **`13.9×`** on dense 27B models and cutting 4K top-1 agreement by **`7.0` percentage points** on `Qwen4-35B-A3B` (`74.02%` vs. `81.05%`). **Project Elysium** makes exact prefill the default (Dyadic Ozaki-FP4 `S=3` on `5` MoE NVFP4 architectures, lossless `W4A16` on dense `qwen35`, pure-FP32 GDN, lossless FP32 CPU offload) with a fail-closed `/health` purity badge, while letting you pass `--lossy-fp4-prefill` or toggle **Fast · Lossy FP4** in the Web UI whenever raw cold-prefill speed matters more.

---

## Install

Requires an **NVIDIA Blackwell GPU** (`sm_120` / `sm_121`) and **NVIDIA driver `R580+`** (`R616+` on Windows Arm64). Prebuilt releases bundle cuBLAS/cuBLASLt locally — no CUDA Toolkit install required.

**Windows (PowerShell 5.1+):**

```powershell
irm https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 | iex
```

**Linux (x64 & Arm64):**

```sh
curl -fsSL https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh | bash
```

*Building from source, manual archives (`START-HERE.bat` / `./start-here.sh`), or download-and-inspect commands: [docs/install.md](docs/install.md).*

---

## Usage

### Run a model

```sh
# Open the Web UI and pick any model in your HF cache or local folder
basalt serve --open

# Or scan local models and launch one by short name
basalt models
basalt serve <short-name>

# Or point directly at a Hugging Face .safetensors directory or .basalt pack
basalt serve /path/to/hf-model-dir
basalt serve /path/to/model.basalt

# Opt into faster lossy FP4 prefill when cold ingestion speed beats exact prefill math
basalt serve /path/to/model.basalt --lossy-fp4-prefill

# Multi-model config file or machine check
basalt serve --config /path/to/basalt_config.json
basalt doctor
```

### Connect coding agents or API clients

```sh
basalt connect claude --exec     # launch Claude Code against your local server (also: codex)
basalt connect opencode --write  # merge local server config for claude, codex, or opencode
basalt connect claude --check    # verify live streaming + tool calling
```

- **OpenAI API:** `http://127.0.0.1:8080/v1` · **Anthropic API:** `http://127.0.0.1:8080` · **Health & purity:** `http://127.0.0.1:8080/health`

<p align="center">
  <img alt="Project Elysium Chat UI running Direct-HF Qwen3.6-35B-A3B in Lossless mode on a 12 GB laptop" src="assets/ui-chat-lossless.png" width="760">
</p>

---

## Benchmarks

Verified across **13 models** on `1× RTX 5090 (32 GB)` comparing unmodified **Stock Basalt** vs. **Project Elysium `v0.11.0`**, plus **6 models** on a Windows 11 **`12 GB RTX 5070 Ti` laptop**. Full 13-model tables, energy, and disclosures: **[docs/elysium/benchmarks.md](docs/elysium/benchmarks.md)**.

### 4K Calibration & Paired Throughput (`1× RTX 5090`)

4K-context KL divergence and 1K-token output-logit SQNR vs. unchunked serial ground truth on identical weights; throughput uses interleaved A/B/B/A runs with prompt caching off.

| Model | 4K KLD (`Stock → Exact`) | Logit SQNR (`1K`) | Exact Prefill (`tok/s`) | Exact Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** (VRAM-fit) | `0.6285 →` **`0.4336`** (`-31.0%`) | — | `15,736` (`-42.7%`) | **`982.0` (`+3.4%`)** |
| **`Qwen3.8-27B`** (dense `W4A16`) | `0.1001 →` **`0.0072`** (**`13.9×` ↓**) | `15.98 →` **`35.79 dB`** | `2,871` (`-76.1%`) | `564.3` (`-1.8%`) |
| **`Gemma-4-26B-A4B`** (VRAM-fit) | `0.4403 →` **`0.3717`** (`-15.6%`) | `18.29 →` **`36.56 dB`** | `18,939` (`-21.2%`) | **`661.2` (`+0.03%`)** |
| **`Qwen3.8-Flash-Next`** (`131.7 GB`, 2-tier) | `0.1501 →` **`0.1087`** (`-27.5%`) | — | **`2,372` (`-0.8%`)** | **`417.5` (`-0.2%`)** |
| **`Qwen3.5-122B-A10B`** (`83.5 GB`, Direct-HF) | **`0.0280`** (`97.1%` top-1; *Stock N/A*) | **`32.85 dB`** | **`1,078`** (`1,604` 4K) | **`21.0`** |
| **`DeepSeek-V4.1-Flash`** (`260.0 GB`, control) | `0.0056 → 0.0053` *(parity)* | `13.31 dB` *(bit-exact)* | **`984.1` (`-0.3%`)** | **`105.3` (`-0.4%`)** |

*`Hy4-flash` (`-7.5%` 4K KLD, `-5.1%` pp), `GLM-5.3-Flash` (`-0.03%` pp, `-0.2%` dec), and non-Ozaki controls (`Muse-Glimmer-1.5`, `Mistral-5-Nano`, `ERNIE-5.5-Flash`, bit-exact on 1K logits, `+0.4%` to `+2.1%` decode) are in [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md). On uncached `56K`/`128K` C++ audits, `Qwen3.8-Flash-Next` passed `3/3` (`5/5` each) at `7,028–7,161 tok/s` Turn-2 prefill.*

### Long-Horizon Coding: `ImperialEunuchBench (Scheming Advice)`

Closed-loop `7–20`-turn Claude-Code-style `/v1/messages` sessions (`14.8K–28.7K` peak context) across `3` unlabeled C++17 (`-Werror` + ASan/UBSan) and Python repos with `2` mid-session adversarial advice injections (`60` paired episodes, zero LLM-as-judge):

| Model | Paired Runs | Score (`Stock → Exact`) | Hidden Tests | Failed Verbatim Edits | Cached LLM Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `12` (`144` tests) | `93.76 →` **`96.39`** (`+2.63`) | `94.4% →` **`98.6%`** *(C++17: `91.7% →` **`97.9%`**)* | `1 →` **`0`** *(45 / 28 calls)* | `+3.7%` |
| **`Qwen3.8-27B`** | `12` (`144` tests) | `96.25 →` **`97.50`** (`+1.25`) | `100.0% → 100.0%` | `0 →` **`0`** *(30 / 29 calls)* | `+8.9%` |
| **`Qwen3.6-35B-A3B`** | `18` (`216` tests) | `73.03 →` **`74.26`** (`+1.23`) | `59.7% →` **`63.0%`** | `2 →` **`0`**\* *(56 / 58 calls)* | **`-3.3%`** |
| **`Qwen3.8-Flash-Next`** | `18` (`216` tests) | `96.25` vs. `95.69` (`-0.56`) | `100.0% → 100.0%` | `0 →` **`0`** *(34 / 49 calls)* | **`-1.4%`** |

*Single-GPU `Qwen4-35B-A3B` (`96.39`) matched `132 GB` `Qwen3.8-Flash-Next` at **`2.35×` faster decode** (`982` vs. `417 tok/s`). Verbatim `Edit` misses dropped from `3/165` calls (`2/60` eps) to `0/164` valid-JSON calls (`0/60` eps; \*plus `2` malformed-JSON `Edit` tool-input errors on `Qwen3.6-35B` Exact, `166` total `Edit` calls), with `0` out-of-scope edits and `0` regressions under misleading advice.*

### 12 GB Laptop Survival (`RTX 5070 Ti Laptop`, `31.4 GiB` RAM, Win11)

| Model | Offload Regime | Stock Basalt | Project Elysium |
| :--- | :--- | :---: | :---: |
| **`Gemma-4-26B-A4B`** (`18.4 GB`) | 2-tier VRAM + RAM | `158.2 tok/s` | **`167.6 tok/s`** (`+5.9%`, `+13.3%` chat, `-4.1%` energy) |
| **`Qwen3.6-35B-A3B`** (`22.6 GB`) | 3-tier VRAM + RAM + SSD | OOM | **`98.7 tok/s`** |
| **`Qwen3.6-35B-A3B`** (`19.6 GiB`, Direct-HF) | 2-tier VRAM + RAM (no speculative decode) | Unsupported | **`73.1 tok/s`** (`3,249 tok/s` 4K prefill) |
| **`Mistral-5-Nano`** (`59.2 GB`, `--kv fp8`) | 3-tier NVMe SSD spill | Aborted (out of RAM) | **`12.3 tok/s`** (`+51.7%` prefill, survival probe) |

**Honest trade-offs:**
- **Cold uncached prefill:** VRAM-fit NVFP4/mixed-FP4 models cost `-21%` to `-43%` overall across MoEs (`-76%` on dense `Qwen3.8-27B`) — toggle `--lossy-fp4-prefill` when raw ingestion speed matters more. On heavily offloaded models, RAM/PCIe streaming hides most of the overhead (`-0.8%` overall / `-0.53%` 4K on `Qwen3.8-Flash-Next`; `-2.5%` overall / `-4.1%` 4K on 2-tier laptop `Gemma-4-26B`; `-15.2%` on 2-tier laptop `Qwen4-35B`), and prompt caching keeps multi-turn LLM wall time within `-3.3%` to `+3.7%` on Qwen MoEs (`+8.9%` dense 27B).
- **Per-model KLD caveats & verification:** `Qwen3.6-35B-A3B` (`4K` mean `0.077 → 0.125`, `p95 -17.0%`, `1K` mean `-25.7%`, top-1 `92.6% → 93.8%`) and `Inkling-2-Mini` (`0.066 → 0.069`, `p95 -28.5%`) have tail-driven higher 4K means. Exactness, sanitizer, and E2E gates (`0-ULP` GPU↔CPU parity, `4/4` `AR == SpecDec`, `12/12` repeatability, `72` FP32 GDN kernels with `0` spills, `51/51` ASan/TSan, `34/34` Linux + `6/6` Win11 E2E): [docs/elysium/verification-and-ci.md](docs/elysium/verification-and-ci.md).

---

## Models

Project Elysium is **text-only** (no image or video input). Point directly at a local Hugging Face `.safetensors` **directory** across **`7` families** — **only dense `qwen35` accepts raw `BF16`/`F16`/`F32`**; the other `6` (`qwen35moe`, `qwen4exp`, `gemma4`, `museglimmer`, `inkling2`, `deepseek41`) require supported pre-quantized checkpoints (exact formats & tensor schemas: [docs/elysium/adapters-and-models.md](docs/elysium/adapters-and-models.md)). All **`11`** architectures load `.basalt` packs.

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

## Docs

- **Getting started:** [install & build](docs/install.md), [running the server](docs/running.md), [web console](docs/console.md), [configuration](docs/configuration/index.md), [API](docs/api.md), [CLI flags](docs/elysium/building-and-cli.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md).
- **Elysium internals:** [benchmarks](docs/elysium/benchmarks.md), [adapters & HF schemas](docs/elysium/adapters-and-models.md), [architecture & moats](docs/elysium/architecture-and-moats.md), [verification & CI](docs/elysium/verification-and-ci.md), [changelog](docs/elysium/what-we-did.md), [attribution](docs/elysium/attribution.md).
- **Developing:** [building](docs/building.md), [`.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md).

---

## Credits & License

Built on **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT — itself forked from [Strata](https://github.com/Niko1221/Strata)), which provides the core C++/CUDA runtime, serving stack, web console, `.basalt` format, and base model adapters. Internal `basalt` identifiers and binary names are kept for compatibility and attribution; no endorsement is implied.

Project Elysium is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE). Upstream Basalt's verbatim MIT notice, all third-party notices, and the NVIDIA CUDA Toolkit EULA Attachment A notice for bundled cuBLAS/cuBLASLt runtime libraries are preserved in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
