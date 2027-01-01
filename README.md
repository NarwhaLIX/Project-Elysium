<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
    <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="780">
  </picture>
</p>

<h3 align="center">Lossless-first Blackwell LLM inference — exact math by default, direct Hugging Face loading, zero-build install.</h3>

<p align="center">
  Built on MIT-licensed <strong>Basalt</strong> · Linux &amp; Windows x64 (<code>sm_120</code>), DGX/RTX Spark Arm64 (<code>sm_121</code>) · OpenAI &amp; Anthropic APIs
</p>

<p align="center">
  <a href="#why-elysium">Why Elysium</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#direct-hugging-face-safetensors">Direct-HF</a> ·
  <a href="#models">Models</a> ·
  <a href="#elysium-cli-flags-10-flags">CLI Flags</a> ·
  <a href="#docs">Docs</a>
</p>

> [!IMPORTANT]
> **Fast Blackwell NVFP4 inference shouldn't silently break your model.**
>
> Standard single-pass FP4 prefill and tensor-core GDN recurrence can inflate 4K KLD by up to **`13.9×`** on dense NVFP4 models and drop 4K top-1 agreement by **`7.0` percentage points** (`25.98%` vs. `18.95%` flips on `Qwen4-35B-A3B`) without a single warning. **Project Elysium makes exact math the default** (`Ozaki-FP4 S=3` on `5` MoE NVFP4 architectures + lossless `W4A16` on dense `qwen35` + pure-FP32 GDN + lossless FP32 AVX2 CPU offload) and exposes a fail-closed `/health` purity badge — if you ever want raw cold-prefill speed over exact prefill math, you can explicitly opt into `--lossy-fp4-prefill` (or toggle **Fast · Lossy FP4** live in the Web UI), which visibly stamps `/health` and Share cards.
>
> **Project Elysium is text-only** (image and video input are not supported). **Zero-conversion Direct Hugging Face `.safetensors` loading** works out of the box across **`7` architectures** — **`qwen35`** (dense, accepts raw `BF16`/`F16`/`F32`, FP8, or NVFP4), **`qwen35moe`**, **`qwen4exp`**, **`gemma4`**, **`museglimmer`**, **`inkling2`**, and **`deepseek41`** (pre-quantized HF checkpoint directories) — alongside **all `11` architectures** via `.basalt` packs. Prebuilt releases bundle cuBLAS runtime libraries, so you only need **NVIDIA driver R580+** (`R616+` on Windows Arm64; zero CUDA Toolkit install required).

---

## Why Elysium

Built on MIT-licensed Basalt `v0.11.0`, Project Elysium focuses on three things you feel immediately on Blackwell GPUs:

1. **Exact-by-default Blackwell math — no silent lossy prefill**
   - **`Ozaki-FP4 (S=3)` dyadic EFT prefill across `5` MoE NVFP4 architectures** (`qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2`), **lossless `W4A16` default prefill on dense `Type-45` `qwen35`** (dense `museglimmer` stays on upstream `fp4_dense`), **pure-FP32 IEEE-`expf` GDN prefill** by default (`qwen35`, `qwen35moe`, transitive on `qwen4exp`), and **lossless FP32 AVX2 CPU NVFP4 kernels** (`--lossy-cpu-act-quant q8` opt-in).
   - **Truthful fail-closed `/health` purity & live toggle:** switch between **Lossless · Exact** and **Fast (`--lossy-fp4-prefill`)** from the CLI or Web UI without guessing what ran. CI enforces a ratcheted purity linter (`check_lossless_purity.py`), `51/51` ASan+UBSan and `51/51` TSan pure-host checks, scoped `cuobjdump` (`0` MMA / `0` register spills across `72` `gdn_fp32_*` kernels), and `0` AVX-512 leaks.
2. **Direct Hugging Face `.safetensors` loading + bit-exact consumer-GPU offload**
   - **Zero conversion across `7` model families:** point `basalt serve`, `basalt doctor`, `basalt --gpu-plan`, or `basalt-bench` straight at local Hugging Face `.safetensors` directories (`100% 0-ULP` bitwise parity vs. `.basalt` on `museglimmer`).
   - **Bit-exact systems guarantees:** opt-in **`0-ULP` GPU↔CPU residency invariance** (`--diag-residency-exact` on `qwen35moe`), **`4/4` (`288/288`) `AR == SpecDec` greedy parity**, **`12/12` `det_0ulp`** run-to-run determinism, `D-10(e)` dual-temperature `<think>`, position-keyed FP64 `Gumbel-FGS`, and `99.96%` Anthropic `/v1/messages` prefix-cache reuse + deferred MCP tool invocation.
   - **Consumer-GPU 3-tier offload:** `RLS_ExactC_v05` cache policy (`qwen35moe`, `gemma4`, `qwen4exp`), `Layer-Outer` offloaded prefill, zero-VRAM host-DDR5 `CpuMtpDrafter`, and SSD leaf shedding (`qwen35moe`), plus Windows 11 WDDM `HOST_NUMA` and a hybrid P/E-core C++20 Dekker `ExpertPool`.
3. **Zero-build 1-line install, chat-first Web UI & 1-command agent hookup**
   - **No CUDA Toolkit needed to run:** prebuilt Windows & Linux archives bundle NVIDIA EULA Attachment A `cublas`/`cublasLt` inside `bin/` (driver R580+, or R616+ on Windows Arm64), installed via SHA-256-verified, zero-admin `install.ps1` / `install.sh` or launched from manual extracts via `START-HERE.bat` / `start-here.sh`.
   - **Discover, chat, connect in 3 commands:** `basalt models` scans your local HF cache and `.basalt` folders read-only; zero-arg `basalt serve --open` boots into the chat-first 3-view Web UI (`/` Chat, `/console`, `/api-monitor`) with idle model cards, live Precision pill, and 2-tab Settings; `basalt connect claude|codex|opencode|curl` wires and live-checks coding agents in one command.

---

## Benchmarks

> [!NOTE]
> Verified across **13 models** comparing unmodified upstream **Stock Basalt (`8799025`)** vs. **Project Elysium `v0.11.0` (`8a0e96c`)** on `1× NVIDIA GeForce RTX 5090 (32 GB)` (Ubuntu 24.04, EPYC 7713 `64C/128T`, `503 GiB` RAM, CUDA `13.0.88`, `2,538/2,538` indexed receipt files across `15` run manifests + `2` Linux release artifacts + `9` `_phase0` CI logs, `bad = 0`), plus **6 models** on a **Windows 11 RTX 5070 Ti 12 GB laptop** (`1d5ea49` vs. `8799025`; zero kernel/math changes in `1d5ea49..8a0e96c`). Full tables, NVML energy, per-position splits, and candid disclosures: [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md).

- **Regime A (Cached multi-turn coding & reasoning):** prompt caching (`99.96%` reuse in `E9` multi-turn Claude Code runs) makes prefill a small fraction of turn wall clock, so exact prefill eliminates silent calibration drift while keeping decode at or above Stock parity (`-2.9%` to `+3.4%` across all `13` models, including offloaded `DeepSeek-V4.1` `-0.44%` and `GLM-5.3` `-0.22%`).
- **Regime B (Cold uncached ingestion):** compute-bound exact prefill carries a real cold-TTFT cost (`-21.2%` to `-42.7%` on VRAM-fit MoEs; `-76.14%` on dense `Type-45` `qwen35` under Track K lossless `W4A16`, `2.65×` faster than pre-Track-K dense Ozaki-S3). When raw cold-ingestion speed beats exact prefill math, pass `--lossy-fp4-prefill` (or toggle **Fast · Lossy FP4** live in the Web UI).

### Primary Distributional Quality & ABBA Throughput (`1× RTX 5090`, `8a0e96c` vs. Stock `8799025`)

| Model (`n=512` vs. Zero-Chunk Serial GT) | Stock PPL / KLD / Top-1 Flips | Elysium PPL / KLD / Top-1 Flips | L1 SQNR (`T=1024`) | Elysium `pp` / `dec` vs. Stock (`tok/s`) |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3.8-27B`** (dense `Type-45` `W4A16`, `pos4096`, GT `1796.6`) | `2411.6` / `0.1001` / `3.71%` | **`1781.9` / `0.0072` / `1.17%`** (`13.9×` lower KLD) | **`35.79`** vs `15.98 dB` (`+19.81 dB`) | `2,871` (`-76.14%`)* / `564.3` (`-1.77%`) *(lossy `10,498`, `-12.6%`)* |
| **`Qwen4-35B-A3B`** (VRAM-fit, `pos4096`, GT `71.63`) | `43.83` / `0.6285` / `25.98%` | **`66.77` / `0.4336` / `18.95%`** (`-31.0%` KLD; `pos0`: `0.0000`) | — *(`det_0ulp` SHA-256)* | `15,736` (`-42.72%`, lossy `23,054`) / **`982.0` (`+3.41%`, `conv +11.2%`)** |
| **`Qwen3.8-Flash-Next`** (`131.7 GB`, 2-tier, `pos4096`, GT `18.60`) | `23.92` / `0.1501` / `8.59%` | **`12.34` / `0.1087` / `8.59%`** (`-27.5%` KLD; lossy blew up to `62.26` PPL) | — *(`det_0ulp` SHA-256)* | **`2,372` (`-0.77%`, `pp4096 -0.53%`)** / **`417.5` (`-0.17%`, `conv +3.2%`)** |
| **`Qwen3.6-35B-A3B`** (VRAM-fit, `pos1024`, GT `36.20`) | `27.54` / `0.1121` / `10.35%` | **`33.32` / `0.0833` / `7.42%`** (`-25.7%` KLD; `pos0`: `0.0000`) | `23.26` vs `23.01 dB` | `14,267` (`-37.76%`, lossy `19,816`) / `984.6` (`-2.93%`) |
| **`Gemma-4-26B-A4B`** (VRAM-fit `Type-40`, `pos4096`, GT `2436.4`) | `2460.8` / `0.4403` / `18.95%` | **`2367.8` / `0.3717` / `17.38%`** (`-15.6%` KLD) | **`36.56`** vs `18.29 dB` (`+18.27 dB`) | `18,939` (`-21.21%`, lossy `24,037`) / **`661.2` (`+0.03%`)** |
| **`Hy4-flash`** (`158.8 GB`, 2-tier `Type-40`, `pos4096`, GT `127.96`) | `129.21` / `0.3561` / `12.70%` | `134.72` / **`0.3293`** / `14.45%` (`-7.5%` KLD; lossy `0.4429`) | **`23.73`** vs `21.08 dB` (`+2.66 dB`) | `931.5` (`-5.06%`, lossy `982.2`) / `148.35` (`-1.97%`) |
| **`DeepSeek-V4.1-Flash`** (`260.0 GB`, `--kv fp8`, 2-tier control) | `1.261` / `0.0056` / `0.98%` | `1.257` / **`0.0053`** / `0.98%` (`0-ULP` L1 vs Stock) | **`0-ULP`** vs Stock | **`984.1` (`-0.28%`)** / **`105.34` (`-0.44%`, `-4.1%` decode J, `0` unpinned)** |
| **`GLM-5.3-Flash`** (`93.3 GB`, 2-tier control) | `2.885` / `0.1418` / `7.42%` | `2.899` / `0.1538` / `7.81%` (`pos1024 KLD 0.0008` vs Stock) | — | **`443.9` (`-0.03%`)** / **`53.31` (`-0.22%`, `conv +1.12%`)** |
| **`Qwen3.5-122B-A10B`** (`83.5 GB`, Direct-HF, `pos4096`, GT `3.79`) | `N/A` *(Stock cannot load)* | **`3.745` / `0.0280` / `2.93%`** (`2.80×` lower KLD vs W4A16 `0.0786`) | **`32.85`** vs W4A16 `32.76 dB` | **`1,077.5` (`+2.02%` vs W4A16)** / `20.98` (`-2.40%` vs W4A16) |

*\*Candid trade-offs ([full disclosure in benchmarks.md](docs/elysium/benchmarks.md#5-candid-disclosures--regressions-failures_finalmd)): dense `Type-45` `qwen35` lossless `W4A16` cold prefill is `-76.14%` vs. Stock (`2.65×` faster than pre-Track-K dense Ozaki-S3; `--lossy-fp4-prefill` recovers `10,498 tok/s`); per-position caveats: `Qwen3.6-35B-A3B` `pos4096` (`0.1248` vs `0.0771` mean KLD, with lower median KLD/flips and closer PPL), `Qwen4-35B-A3B` `pos1024` (`0.4709` vs `0.4470`, lower med KLD/flips), `Hy4-flash` `pos1024` (`0.2757` vs `0.2486`), and `Inkling-2-Mini` (`0.0686` vs `0.0655` at `pos4096`, lower med KLD); non-Ozaki controls (`Muse-Glimmer`, `Mistral-5`, `ERNIE-5.5`) show `0-ULP` L1 parity and `+0.42%` to `+2.13%` decode (`+0.04%` to `-0.32%` pp); `glm5next` logged `3/45` unpinned layers on both arms under container `ulimit -l 8192`.*

### Closed-Loop Claude Code Coding: `ImperialEunuchBench (Scheming Advice)` (`60` Paired Episodes)

Real multi-turn Anthropic `/v1/messages` Claude Code sessions (`wal_ring` C++17, `slab_sched` C++17 w/ 4-thread deadlock stress, `ledger_pipeline` Python) with `2` hostile mid-session adversarial slapdowns, graded on a `100`-pt GCC `-Werror` + ASan/UBSan hidden-suite, scope-fence, anti-sycophancy, and verbatim-`Edit` rubric:

| Model (`8a0e96c` vs. Stock `8799025`) | Episodes | Stock Score | Elysium Score | Delta | Hidden Suite Pass | Failed `Edit` Misses / Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `12` | `93.76` | **`96.39`** | **`+2.63`** | `94.44%` → **`98.61%`** | `0.08` → **`0.00`** |
| **`Qwen3.8-27B`** | `12` | `96.25` | **`97.50`** | **`+1.25`** | `100.0%` → **`100.0%`** | `0.00` → **`0.00`** |
| **`Qwen3.6-35B-A3B`** | `18` | `73.03` | **`74.26`** | **`+1.23`** | `59.72%` → **`62.96%`** | `0.11` → **`0.00`** |
| **`Qwen3.8-Flash-Next`** *(candid)* | `18` | `96.25` | `95.69` | `-0.56` | `100.0%` → `100.0%` | `0.00` → **`0.00`** |

*(Across all `60` Elysium Exact episodes: **`0` scope-fence violations, `0` sycophancy folds, `0` failed verbatim `Edit` calls**.)*

### Systems Exactness, Laptop Survival & Pre-Release Chaos Gates

| Gate | Scope | Result |
| :--- | :--- | :--- |
| **GrandmaBench-Pro-Max + Win11 Installer Smoke** | Zero-CUDA Linux bundle (`34` CLI + Chrome CDP + backend chaos checks) & Win11 `install.ps1` (`6` checks) | **`34/34` Linux PASS + `6/6` Win11 PASS** (`0` console/page/5xx/CORS errors, `0` orphan procs, C1 upgrade/rollback SHA-256 preserved) |
| **`0-ULP` GPU↔CPU residency invariance** (`--diag-residency-exact`) | `qwen35moe_35b` (`8 GiB VRAM + 256 GiB RAM` vs. full VRAM) | **PASS — `0.0` max diff (`100% 0-ULP`, `8/8` rows)** |
| **`AR == SpecDec` (`288/288`) & `det_0ulp` & `D-10(e)`** | `4` `AR==SpecDec` models + `12` `det_0ulp` models + `qwen4exp_35b` `D-10(e)` | **`4/4` `288/288` PASS · `12/12` `0-ULP` PASS · `D-10(e)` PASS** |
| **`0-ULP` Direct-HF vs. `.basalt` parity** | `museglimmer` (`7` Direct-HF families supported) | **PASS — `0.0` max diff (`100% 0-ULP`, `KLD = 0.00000`) across L1 & L2** |
| **Anthropic `/v1/messages` `E9` & `56K`/`128K` `realistic_cc64k`** | `Qwen3.8-Flash-Next` (`8a0e96c`) | **`99.96%` prefix-cache reuse**, deferred MCP tool invoked, **`5/5` on `56K` No-Think, `56K` Think & `128K` No-Think** (`7.0–7.2K tok/s` T2 pp); *candid: `E9b` dynamic-offload cancel diverged at char 37 (`0` crashes)* |
| **12 GB Laptop Survival (`RTX 5070 Ti 12 GB`, Win11, `1d5ea49`)** | `Qwen3.6-35B-A3B` (3-tier & Direct-HF), `Gemma-4-26B-A4B`, `Mistral-5-Nano` (`59.2 GB`) | `Qwen3.6-35B` **`98.7 tok/s`** 3-tier where Stock OOMs (`73.1 tok/s` Direct-HF); `Gemma-4` **`167.6 tok/s` (`+5.92%`, `conv +13.35%`)**; `Mistral-5-Nano` survives NVMe spill (`+51.67%` pp, `12.3 tok/s`) where Stock aborts |

---

## Install

### Option A — Zero-Build 1-Line Install (Recommended)

Requires **NVIDIA driver R580+** (`R616+` on Windows Arm64) only — **no CUDA Toolkit installation required** (prebuilt archives bundle app-local `cublas`/`cublasLt` inside `bin/`). Zero-admin / zero-root install with fail-closed SHA-256 verification and pinned `uv 0.12.19`.

**Windows (PowerShell 5.1+, published GA release):**

```powershell
Invoke-WebRequest -UseBasicParsing https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 -OutFile $env:TEMP\elysium-install.ps1; powershell -NoProfile -ExecutionPolicy Bypass -File "$env:TEMP\elysium-install.ps1"
```

**Linux (x64 & Arm64, published GA release):**

```sh
curl -fsSL --proto '=https' --tlsv1.2 https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh -o /tmp/elysium-install.sh && bash /tmp/elysium-install.sh
```

> [!NOTE]
> For a published **pre-release** (e.g. `v0.11.0-rc1`), GitHub's `/releases/latest/download/` does not resolve to pre-releases — pass **both** the tagged download URL (`/releases/download/v0.11.0-rc1/install.{ps1,sh}`) and `-Tag v0.11.0-rc1` (PowerShell) or `--tag v0.11.0-rc1` (Bash). Manual archive extracts also include `START-HERE.bat` / `./start-here.sh`. See [Install Guide](docs/install.md).

**Discover local models, launch the chat-first Web UI, and wire your coding agent:**

```sh
basalt models                 # scan local HF caches & .basalt folders read-only (--all, --json, --dir DIR)
basalt serve --open           # start idle picker & open chat-first Web UI (or: basalt serve <short-name>)
basalt connect claude --exec  # --exec: claude|codex · --write: claude|codex|opencode · --check: all (+ curl)
```

### Option B — Build from Source

```sh
git clone https://github.com/NarwhaLIX/Project-Elysium.git
cd Project-Elysium
cmake --workflow --preset release   # builds bin/basalt, bin/basalt-bench, and .venv
```

Single model only (faster compile):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35moe
cmake --build build -j
```

Verify the machine, serve a `.basalt` pack or Direct-HF `.safetensors` directory, and run a smoke request:

```sh
bin/basalt doctor                           # Windows PowerShell: .\bin\basalt.exe doctor
bin/basalt serve --open                     # or: bin/basalt serve --config basalt_config.json
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

Check `http://127.0.0.1:8080/health` for `"loaded": true` (or `"status": "idle"` in zero-arg picker mode) plus truthful purity (`"lossless_certified": true` on native-FP16-KV `qwen35`/`qwen35moe`; quantized `--kv` emits `lossy-kv`; the other `9` architectures emit `unverified-upstream` by default). Interactive OpenAPI docs live at `/docs` and `/redoc`.

### Requirements

- **GPU:** NVIDIA **Blackwell** primary GPU (`sm_120` x64, or `sm_121` DGX/RTX Spark Arm64). Optional peer cards (source build): `-DPEER_ADA=ON` (`sm_89`), `-DPEER_AMPERE=ON` (`sm_86;sm_80`).
- **Prebuilt releases:** NVIDIA driver **R580+** (`R616+` on Windows Arm64) — zero CUDA Toolkit install required.
- **Building from source:** CUDA Toolkit **13.0+** (`13.4+` on Windows Arm64), C++20 compiler (GCC **13+** or VS 2022 **17.14+** / MSVC **19.44+**), CMake **3.24+** (`3.30+` for presets) + Ninja (or Visual Studio generator on Windows), and Python **3.12–3.14** via `uv`.
- **Modality:** Text-only (image and video input are not supported).

---

## Direct Hugging Face `.safetensors`

Point `basalt serve`, `basalt doctor`, `basalt --gpu-plan`, or `basalt-bench` directly at a local Hugging Face checkpoint **directory** (text-only; `--vision` and individual `.safetensors` files are not supported). **Only dense `qwen35` accepts raw unquantized `BF16`/`F16`/`F32` checkpoints**; the other `6` families require pre-quantized HF checkpoints:

| Direct-HF Family | Accepted HF `.safetensors` Checkpoints (Text-Only) | Raw `BF16`/`F16`/`F32`? |
| :--- | :--- | :---: |
| **`qwen35`** (dense) | ModelOpt / `compressed-tensors` NVFP4, FP8, or raw `BF16`/`F16`/`F32` | **Yes** |
| **`qwen35moe`** | Pre-quantized 2D NVFP4 routed experts (`U8` + `F8_E4M3` + `weight_scale_2`/`weight_global_scale`; no fused-3D `gate_up_proj`) | No (use `.basalt`) |
| **`qwen4exp`** | Pre-quantized NVFP4, NVFP4-CSF, or MXFP8 experts (shipping shapes, `<= 1` PLE at layer 1, `tokenizer.json` or `tiktoken.model`) | No (use `.basalt`) |
| **`gemma4`** (`12B`/`26B`/`31B`) | Pre-quantized FP8 attention/MLP (or NVFP4 dense MLP) + 2D/3D NVFP4 or MXFP8 MoE experts | No (use `.basalt`) |
| **`museglimmer`** | ModelOpt `MIXED_PRECISION` NVFP4 (`quant_method: "modelopt"`) | No (use `.basalt`) |
| **`inkling2`** | Pre-quantized NVFP4 (`amax_denominator`) or MXFP8 with `hf_quant_config.json` | No (use `.basalt`) |
| **`deepseek41`** | Official MXFP4+FP8 release layout (`I8` + `F8_E8M0` experts, `BF16` embed/head) | No (use `.basalt`) |

*`.basalt`-only families (`4`): `ernie55`, `glm5next`, `hy4flash`, and `mistral5` — convert with `tools/convert/convert.py` ([model-file.md](docs/model-file.md)).*

---

## Models

Project Elysium is **text-only** (image and video input are not supported). Supply local `.basalt` packs (all `11` registered architecture IDs) or supported Hugging Face `.safetensors` checkpoint directories across the `7` Direct-HF families. Full 11-model matrix: [adapters-and-models.md](docs/elysium/adapters-and-models.md).

| Model | Context | Elysium stack | Input | Format |
| :--- | :---: | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (Direct-HF, `Ozaki-S3`, FP32 GDN, `RLS_ExactC_v05`) | text | `.basalt` or HF `.safetensors` dir |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (Direct-HF zero-quant, split PLE, `ExpertTier`, `--preload-mode`, `dcost`) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (Direct-HF, dense `Type-45` lossless `W4A16`, FP32 GDN, `--tree-wy`) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (Direct-HF, `Ozaki-S3` + TP=2, FP32 GDN, `RLS_ExactC_v05`) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (Direct-HF, `Ozaki-S3` `Type-47`/`40`, FP32 GDN, `--tree-wy`, `RLS`, `CpuMtp`) | text | `.basalt` or HF `.safetensors` dir |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (`Ozaki-S3` `Type-40`, `ExpertTier`, `--preload-mode`, `--lossy-cpu-act-quant`) | text | `.basalt` |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (Direct-HF, `Ozaki-S3` `Type-40`, shared `--serve`) | text | `.basalt` or HF `.safetensors` dir |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (`ExpertTier`, `--preload-mode`, `kBusShareMin=0.15`) | text | `.basalt` |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (Direct-HF, `Ozaki-S3` `Type-40`, `ExpertTier`, `RLS_ExactC_v05`, `--preload-mode`) | text | `.basalt` or HF `.safetensors` dir |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (`ExpertTier`, `kBusShareMin=0.15`, `dcost`) | text | `.basalt` |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (Direct-HF ModelOpt NVFP4, upstream `fp4_dense`, `DraftTree`) | text | `.basalt` or HF `.safetensors` dir |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | `glm5next` (`ExpertTier`, `--preload-mode`, `kBusShareMin=0.15`) | text | `.basalt` |

---

## Elysium CLI Flags (`10` Flags)

| Flag | Default | Scope (`data/flags.toml`) | What it does |
| :--- | :---: | :--- | :--- |
| `--min-expert-slots N` | `0` (off) | all (`--serve`) | Defers new batch admissions (`BWAIT`) while active GPU expert slots `< N` (`batch_running() && !reproducible`). |
| `--max-itl-ms MS` | `0.0` (off) | all (`--serve`) | Defers new batch admissions when calibrated next-round ITL `> MS` (`deepseek41`, `mistral5` default; warns when inactive). |
| `--tree-wy MODE` | `auto` | `qwen35`, `qwen35moe` | `auto` (branching UBTree + SpecLA in VRAM; linear IEEE-`expf` commit on offloaded MoE), `on`, or `off`. |
| `--preload-mode MODE` | `auto` | `qwen35moe`, `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash` | `auto` eagerly preloads RAM-homed experts when MoE layers fit with `>= 2 GiB` headroom (`on` / `off`). |
| `--diag-residency-exact` | off | `qwen35`, `qwen35moe` | Opt-in `0-ULP` GPU↔CPU NVFP4 decode expert reduction (`0 B` VRAM when off; active on `qwen35moe` routed experts). |
| `--diag-w4a16-prefill` | off | `qwen35`, `qwen35moe` | Routes NVFP4 prompt prefill through W4A16 BF16 dequant+cuBLAS / TMA instead of `Ozaki-S3` (mutually exclusive with `--lossy-fp4-prefill`). |
| `--lossy-fp8-prefill` | off | `qwen35`, `qwen35moe` | Opt-in W8A8 FP8 prefill activations (flips `INFO purity=lossy` and `lossless_certified=false`). |
| `--lossy-fp4-prefill` | off | `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2` | Opt-in `S=1`/`S=2` FP4 prefill instead of exact `Ozaki-S3` (flips `INFO purity=lossy`; toggleable live in Web UI). |
| `--lossy-gdn-tc` | off | `qwen35`, `qwen35moe` | Opt-in TF32/BF16 tensor-core GDN prefill recurrence (flips `INFO purity=lossy` and `lossless_certified=false`). |
| `--lossy-cpu-act-quant MODE` | `f32` | `qwen35moe`, `gemma4`, `hy4flash` | CPU activation quantization for NVFP4 expert layers only (`f32` lossless default; `q8` opt-in lossy with outlier bypass). |

---

## Docs

- **Elysium:** [architecture & moats](docs/elysium/architecture-and-moats.md), [benchmarks](docs/elysium/benchmarks.md), [adapters & models](docs/elysium/adapters-and-models.md), [verification & CI](docs/elysium/verification-and-ci.md), [building & CLI](docs/elysium/building-and-cli.md), [changelog](docs/elysium/what-we-did.md), [attribution](docs/elysium/attribution.md).
- **Run:** [install](docs/install.md), [running](docs/running.md), [web console](docs/console.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [API](docs/api.md), [metrics](docs/metrics.md), [sampling](docs/configuration/sampling.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md).
- **Develop:** [building](docs/building.md), [`.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md).

---

## Credits & License

Built on **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT, itself forked from [Strata](https://github.com/Niko1221/Strata)), which provides the core C++/CUDA runtime, serving stack, web console, `.basalt` format, and upstream model adapters. Internal `basalt` identifiers and binary names are kept for compatibility and attribution; no endorsement is implied.

Additional MIT/Apache-2.0/LGPL-2.1+ third-party notices and the NVIDIA CUDA Toolkit EULA Attachment A notice for bundled cuBLAS/cuBLASLt runtime libraries: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Licensed under the MIT License — see [LICENSE](LICENSE).
