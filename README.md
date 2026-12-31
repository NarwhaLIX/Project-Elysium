<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
    <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="780">
  </picture>
</p>

<p align="center">
  <strong>Lossless-first Blackwell LLM inference engine</strong> built on MIT-licensed <strong>Basalt</strong>.<br>
  Linux &amp; Windows x64 (<code>sm_120</code>), DGX/RTX Spark Arm64 (<code>sm_121</code>). OpenAI &amp; Anthropic APIs.
</p>

---

## What We Changed

Built on top of MIT-licensed Basalt `v0.11.0` (`8799025`). Synced to **code/CI snapshot @ `3db2df4`** (Core E0–E3 + Epilogue PR-1/PR-2 + Gauntlet G1–G7 + Direct-HF S1a–S3b + PrePod `00ec654` + UX-1..UX-4 + CI-1 complete).

> [!IMPORTANT]
> **Zero-build prebuilt install & direct Hugging Face `.safetensors` loading across `7` architectures (zero conversion, text-only).**
>
> Install prebuilt binaries with app-local bundled cuBLAS (no CUDA Toolkit install required to run — NVIDIA driver R580+ only), discover local Hugging Face caches and `.basalt` packs with `basalt models`, launch into the chat-first web console with zero-arg `basalt serve --open`, and wire Claude Code, Codex CLI, OpenCode, or `curl` in one command with `basalt connect`.
>
> Point `basalt serve`, `basalt doctor`, `basalt --gpu-plan`, or `basalt-bench` directly at pre-quantized Hugging Face `.safetensors` checkpoint directories across **`7` architectures**: `qwen35`, `qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, and `qwen4exp`. Direct `.safetensors` loading is directory-only and text-only (`--vision` and the `4` `.basalt`-only families `ernie55`, `glm5next`, `hy4flash`, `mistral5` use `.basalt` packs).

- **Zero-build prebuilt releases & 1-line installers**
  - **Windows (`tools/install.ps1`) & Linux (`tools/install.sh`) zero-admin/zero-root installers:** fail-closed SHA-256 verification against `release.json`, safe archive extraction, app-local NVIDIA CUDA Toolkit EULA Attachment A `cublas`/`cublasLt` runtime libraries bundled inside `bin/` (no display driver or `cudart` DLLs; zero CUDA Toolkit installation needed to run), pinned SHA-256-verified `uv 0.12.19` bootstrap, and `START-HERE.bat` / `start-here.sh` launchers.
- **Zero-arg picker, local model discovery & 1-command agent hookup**
  - **Read-only local discovery (`basalt models`):** scans standard Hugging Face caches (`HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `HF_HOME` / `~/.cache/huggingface/hub`) and local model directories (`--all`, `--json`, `--dir DIR`), classifies readiness and memory fit (`VRAM`, `VRAM+RAM`, `3-Tier NVMe`), supports short-name launch (`basalt serve <short-name>`), and serves host-path-redacted entries at `GET /api/discovered`.
  - **Zero-arg `basalt serve --open`:** starts in idle picker mode (`GET /health` returns `200 idle`) so you can browse and load discovered local models directly from the browser.
  - **1-command agent hookup (`basalt connect claude|codex|opencode|curl`):** probes the live server, prints PowerShell/Bash snippets, writes atomic symlink-safe `0o600` configs with timestamped backups (`--write` / `--dry-run`), launches `claude` or `codex` directly (`--exec`), or runs a 2-call live wire check (streaming `pong` + `get_weather` tool call via `--check`).
- **Chat-first 3-view web console**
  - Promotes **Chat** (`/`) as the default full-view landing experience alongside **Console** (`/console`) and **Requests** (`/api-monitor`), with `308` trailing-slash redirects.
  - Topbar **`Connect` popover** (4 client tabs, reverse-proxy/subpath safe, zero raw API-key leakage, live protocol-native streaming `Verify`), interactive **Precision & Purity pill** (live Lossless `Ozaki-S3` ↔ Fast `--lossy-fp4-prefill` switching via local-only `POST /api/precision` on supported architectures), `"Discovered on This PC"` idle cards with `Load & Chat`, 2-tab Settings (**Quick Controls** + **Raw Config**), and purity-stamped PNG Share cards.
- **Exact-by-default Blackwell math**
  - **`Ozaki-FP4 (S=3)` dyadic EFT prefill across `6` NVFP4 architectures:** 3-slice dyadic EFT quantization (exact IEEE `expf`, zero `__expf`, zero fast-math, `gridDim.y` chunking past `65,535`, `g4c` 1-pass quant and register-pressure tuning) wired across dense `qwen35` (`Type-45` & `.basalt`), `qwen35moe` (`Type-47` & `Type-40`), `qwen4exp` (uniform `T >= 1` `Type-40` + `TP=2`), `gemma4`, `hy4flash`, and `inkling2`. (Dense `museglimmer` is a 7th NVFP4 architecture remaining on upstream `prefill::fp4_dense`.)
  - **Pure-FP32 GDN prefill default** (`qwen35`, `qwen35moe`; transitive on `qwen4exp`): exact IEEE-`expf` FP32 `L^-1` WY-64 kernels by default (`--lossy-gdn-tc` opt-in).
  - **Lossless FP32 AVX2 NVFP4 CPU kernels** (`qwen35moe`, `gemma4`, `hy4flash`, and shared NVFP4 CPU paths): constexpr LUTs, zero EVEX, FP32 activations by default (`--lossy-cpu-act-quant q8` opt-in on `qwen35moe`, `gemma4`, `hy4flash`).
  - **Diagnostic exactness switches:** opt-in `0-ULP` GPU↔CPU residency invariance (`--diag-residency-exact`, accepted on `qwen35`/`qwen35moe`, active on `qwen35moe` routed NVFP4 decode experts via matched IEEE-`fmaf` FP32 reduction + FP64-exact CPU SwiGLU, `0 B` VRAM when off) and `--diag-w4a16-prefill` (`qwen35`/`qwen35moe`, mutually exclusive with `--lossy-fp4-prefill`).
- **Lossless speculative decoding, exact sampling & 3-tier offload**
  - **`--tree-wy auto|on|off` & `TreeWY-SpecLA`** (`qwen35`, `qwen35moe`): single-pass CUDA-graph-capturable GDN tree commit (`auto` runs branching UBTree + SpecLA when VRAM-resident and forces linear sequential IEEE-`expf` commit on offloaded MoE, skipping SpecLA scratch).
  - **Position-keyed FP64 `Gumbel-FGS`**, unitary grammar `forced_mask`, and `DualFormSAM` prompt pinning (`freeze_prompt()`) across `--serve` models (unseeded runs use exact rejection sampling).
  - **3-tier MoE offload & Stage E3 runtime:** `Layer-Outer` prefill (`kLayerOuterTau = 256`, `g4c` dynamic `sat_tau` up to `1024`) + zero-remap `ComputeBufferAlias` (`qwen35moe`), `RLS_ExactC_v05` (`0.80`/`0.995` decay, `1.10×` admission hysteresis, `O(K)` lazy decay) live on **`qwen35moe`, `gemma4`, and `qwen4exp`** (wired into standalone `adapt()`/`SwapRanker`), `kBusShareMin = 0.0f` + 1-in-64 re-probe across `ExpertTier` models, `--preload-mode auto|on|off` across `6` MoE architectures, Stage E3 Win11 WDDM `HOST_NUMA` + whole-L2 `8P+k×4E` C++20 Dekker ring `ExpertPool`, multi-shard `DirectFile`/`io_uring` + causal `GuReady`, `W6-02b` SSD leaf shedding (with host `draft_probs` via `spec::build_chain_surv_probs()`, gated off on active grammar/suffix/`cpu_mtp`), and zero-VRAM host-DDR5 `CpuMtpDrafter`.
- **Mechanical purity ratchet & truthful `/health` purity**
  - `tools/lossless_purity.allow` ratchets over upstream `8799025` (`2` `--use_fast_math` CMake files, `44` `__expf` files; `2` frozen upstream scalar transcendental sites on `qwen35`/`qwen35moe`: `moe_ffn.cu:48,159` and `gqa_prompt_common.cuh:35`), blocking new fast-math, `__expf`, `ELYSIUM_*` env vars, non-`lossy-` precision flags, and `18` graveyard symbols.
  - Engines emit `INFO lossy=...` and `INFO purity=certified|lossy-kv|unverified-upstream|lossy` (`protocol.cpp:577-583`): only `qwen35`/`qwen35moe` on native FP16 KV with zero active lossy flags certifies (`certified`); quantized `--kv` emits `lossy-kv`; the other `9` architectures emit `unverified-upstream` by default (or `lossy` when a `--lossy-*` flag is active). `/health` and the Web Console aggregate co-resident purity fail-closed across all loaded, swapping, and pooled models.

*Exact 11-model ground truth, `10` unwired helpers, and CI matrix: [architecture-and-moats.md](docs/elysium/architecture-and-moats.md) and [adapters-and-models.md](docs/elysium/adapters-and-models.md).*

---

## Benchmarks (`Stock 8799025` vs. `Elysium 00ec654`, 1× RTX 5090 32 GB)

> [!NOTE]
> Verified on **13 models** (`Stock 8799025312` vs. `Elysium 00ec654986`, 1× RTX 5090 32 GB, Ubuntu 24.04 / CUDA `13.0.88`, `3,418/3,418` SHA-256 verified receipt & log files plus `4/4` `_phase_b` CI files; commits `00ec654..3db2df4` carried zero kernel or math changes). Paired Windows 11 RTX 5070 Ti `3db2df4` ABBA runs remain pending. Full 13-model receipts, energy, per-workload splits, hardware headers, and candid regressions: [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md).

Project Elysium separates prefill evaluation into two distinct regimes:

- **Regime A (Cached multi-turn coding & long-horizon reasoning):** prompt caching reuses most prior context, so prefill accounts for a small share of end-to-end turn wall clock (`1.49%` of total wall clock in multi-turn `Qwen3.8-Flash-Next` chains). Exact `Ozaki-S3` prefill eliminates up to `6.0×` perplexity blowup (`31.45%` top-1 flips) while keeping decode throughput at parity.
- **Regime B (Cold uncached single-shot ingestion):** prefill dominates wall clock (`51–93%` of uncached `56K–128K` turn time). Users who explicitly prefer cold-prefill speed over exact prefill probabilities can opt into `--lossy-fp4-prefill` (or toggle **Fast · Lossy FP4** in the Web Console), which visibly flags `/health` and Share cards.

### Exactness & Distribution Calibration (vs. Zero-Chunk Pure Serial GT)

| Model | Arch / Format | Context (`n=512`) | Stock KLD / PPL / Top-1 Flip % | Elysium KLD / PPL / Top-1 Flip % | L1 SQNR (dB) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Qwen3.8-Flash-Next` (131.7 GB) | `qwen4exp` (`.basalt`) | `pos1024` (GT `8.46`) | `0.7313` / `50.67` / `31.45%` | **`0.0818` / `8.28` / `4.69%`** (`8.94×` lower KLD) | `0-ULP` det. (`SCORE`) |
| `Qwen3.8-27B` (NVFP4) | `qwen35` (`.basalt`) | `pos4096` (GT `1796.6`) | `0.1001` / `2411.6` / `3.71%` | **`0.0038` / `1754.2` / `0.78%`** (`26.1×` lower KLD) | **`36.38`** vs `15.98` (`T=1024`) |
| `Qwen4-35B-A3B` (NVFP4) | `qwen4exp` (`.basalt`) | `pos4096` (GT `71.63`) | `0.6285` / `43.83` / `25.98%` | **`0.4652` / `65.09` / `20.90%`** (`pos0`: `0.0000`) | `SCORE`+`lse` verified |
| `Qwen3.6-35B-A3B` (NVFP4) | `qwen35moe` (`.basalt`) | `pos1024` (GT `36.20`) | `0.1121` / `27.54` / `10.35%` | **`0.0645` / `32.79` / `8.20%`** (`pos0`: `0.0000`) | **`29.77`** vs `23.01` (`T=1024`) |
| `Qwen3.5-122B-A10B` (NVFP4) | `qwen35moe` (Direct-HF) | `pos1024` (GT `2.55`) | `N/A` (Stock cannot load) | **`0.0226` / `2.47` / `2.54%`** (vs W4A16 `0.0363`) | `30.22` vs W4A16 `36.78` (`T=1024`) |
| `Gemma-4-26B-A4B` (NVFP4-F8) | `gemma4` (`.basalt`) | `pos4096` (GT `2436.3`) | `0.4403` / `2460.8` / `18.95%` | **`0.3717` / `2367.8` / `17.38%`** (`-15.6%` KLD) | **`36.56`** vs `18.29` (`T=1024`) |
| `Hy4-flash` (158.8 GB NVFP4) | `hy4flash` (`.basalt`) | `pos4096` (GT `127.42`) | `0.3464` / `140.69` / `12.11%` | **`0.2494` / `131.09` / `11.33%`** (`-28.0%` KLD) | **`18.05`** vs `15.59` (`T=64`, fixes argmax) |
| `Inkling-2-Mini` (NVFP4-MX8) | `inkling2` (`.basalt`) | `pos4096` (GT `6.26`) | `0.0655` / `6.18` / `3.52%` | `0.0686` / `6.11` / `5.08%` *(slightly higher)* | **`13.68`** vs `6.27` (`T=64`); `21.91` vs `23.33` (`T=1024`) |
| `Muse-Glimmer` / `Mistral-5` / `ERNIE-5.5` | non-Ozaki controls | `pos0`–`pos4096` | identical to Elysium | **`0.0` max diff (`100%` 0-ULP)** (`Mistral-5`/`ERNIE-5.5` vs Stock; `Muse-Glimmer` Direct-HF vs `.basalt` + identical `*_vs_serial` vs Stock) | `0-ULP` parity |

*Candid single-point exceptions (full 3-position breakdown in [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md)): `Qwen3.6-35B pos4096` mean KLD `0.1178` vs `0.0771` (lower median KLD, lower flip `6.45%` vs `7.42%`, closer PPL `95.48` vs `77.13`), `Hy4-flash pos1024` `0.4350` vs `0.3708`, `Gemma-4 T=64` `22.65` vs `25.69 dB`, and `Inkling-2-Mini pos1024` `0.0177` vs `0.0159`.*

### Controlled ABBA Throughput & Energy (1× RTX 5090 32 GB)

| Model | Arch / Regime | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Notes / Trade-Offs |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Qwen3.8-Flash-Next` (131.7 GB) | `qwen4exp` (2-tier VRAM+RAM) | `2,182.1` / `269.9` | `2,150.0` (`-1.47%`) / `267.2` (`-1.01%`) | `2,169.5` | RAM/PCIe hides `Ozaki-S3` cost at `pp1024–4096` |
| `Hy4-flash` (158.8 GB) | `hy4flash` (2-tier VRAM+RAM) | `925.1` / `64.63` | `881.6` (`-4.70%`) / **`66.06` (`+2.22%`)** | `924.7` | Faster decode, `-3.7%` decode energy (`28.1` vs `29.1 kJ`) |
| `Qwen3.5-122B-A10B` (83.5 GB) | `qwen35moe` (Direct-HF, 2-tier) | `N/A` (Direct-HF only) | **`1,033.2`** / `13.36` *(solo)* | `N/A` | `+0.33%` vs `--diag-w4a16-prefill` (`1,029.8`) |
| `Gemma-4-26B-A4B` | `gemma4` (VRAM-fit) | `25,644` / `677.8` | `20,261` (`-20.99%`) / `670.6` (`-1.06%`) | `25,614` | Compute-bound `S=3` prefill cost |
| `Inkling-2-Mini` | `inkling2` (VRAM-fit) | `22,000` / `651.5` | `10,971` (`-50.13%`) / `652.9` (`+0.22%`) | `21,988` | Decode parity; Direct-HF `pp +0.24%`, `--spec 0` dec `-14.03%` |
| `Qwen3.6-35B-A3B` | `qwen35moe` (VRAM-fit) | `26,982` / `1,015.2` | `10,112` (`-62.52%`) / `997.7` (`-1.72%`) | `12,529` | `+6.61%` faster than W4A16 (`9,484`); FP32 GDN is larger share |
| `Qwen4-35B-A3B` | `qwen4exp` (VRAM-fit) | `36,929` / `1,041.7` | `11,059` (`-70.05%`) / `1,017.3` (`-2.35%`) | — *(see `56K/128K`)* | Pure-FP32 GDN + `Ozaki-S3` cold-prefill cost |
| `Qwen3.8-27B` (dense `Type-45`) | `qwen35` (VRAM-fit) | `13,996` / `589.8` | **`1,083` (`-92.26%`)** / `575.0` (`-2.50%`) | `6,632` | Candid dense `Type-45` bottleneck; `--diag-w4a16-prefill` hits `2,615` (`2.41×`) at `35.08 dB`; Direct-HF `--spec 0` dec `-7.51%` |
| `Mistral-5` / `ERNIE-5.5` / `Muse-Glimmer` | non-Ozaki controls | `2,613`/`382`/`14,123` `pp` | **`-0.03%` / `+0.03%` / `-0.03%`** `pp`; `+0.95%`/`-1.28%`/`-0.06%` `dec` | `N/A` | Zero regression; `Muse-Glimmer` Direct-HF `pp +5.38%` vs `.basalt` |
| `DeepSeek-V4.1` / `GLM-5.3` (`UD-IQ1`) | non-Ozaki offloaded controls | `65.27` / `38.00` `dec` | **`62.79` (`-3.80%`) / `34.22` (`-9.94%`)** `dec`; `+0.32%`/`+0.61%` `pp` | `N/A` | Candid `UD-IQ1` offloaded decode regression (`kBusShareMin=0.0f` follow-up) |

### Systems Exactness, Direct-HF & Agentic Reliability

| Check | Scope / Models | Stock | Elysium |
| :--- | :--- | :---: | :---: |
| `0-ULP` GPU↔CPU residency invariance (`--diag-residency-exact`) | `qwen35moe` (`97.6%` CPU lookups vs `100%` VRAM) | `N/A` | **`0.0` max diff (`100%` 0-ULP across `8/8` aligned rows, identical `gen_sha256`)** |
| `0-ULP` Direct-HF vs. `.basalt` parity | `museglimmer` (`7` Direct-HF families verified) | `N/A` | **`0.0` max diff (`100%` 0-ULP)**; `qwen35_27b` `KLD=0.00039` (`37.18 dB`) |
| `AR == SpecDec` greedy parity | `4` models (`gemma4`, `qwen35_27b`, `qwen35moe_35b`, `qwen4exp_35b`) | — | **`4/4` PASS (`288/288` exact tokens each)** |
| `128K` / `56K` Uncached Cross-File Audit (`realistic_cc64k`) | `Qwen3.8-Flash-Next` (`--prompt-cache 0`) | No-Think: `1/5` (`56K`), `1/5` (`128K`); Think: `5/5`, `5/5` | **No-Think: `4/5` (`56K`), `5/5` (`128K`)**; Think: `1/5` (`56K`), **`5/5` (`128K`, `-13.7%` decode s)** |
| `E9` Claude Code `/v1/messages` (`12K` prompt + `20` tools) | `Qwen3.8-Flash-Next` (`5` models tested) | `6/6` checks, **dropped T4 deferred MCP (`tools=[]`)** | **`6/6` checks + T4 invoked `mcp__perf__profile_kernel`** |
| `E9b` Post-cancel golden exactness (`3` overlapped SSE cancels) | `Qwen3.8-Flash-Next` (`5` models tested) | **`golden_after == before: False`** (`victim=[0,0,4]`) | **`golden_after == before: True`** (`victim=[4,4,4]`); *(`122B` dynamic offload `False`)* |

---

## Requirements

- NVIDIA **Blackwell** primary GPU (`sm_120` discrete x64, or `sm_121` DGX/RTX Spark Arm64). Optional peer cards (source build): `-DPEER_ADA=ON` (`sm_89`), `-DPEER_AMPERE=ON` (`sm_86;sm_80`).
- **Prebuilt releases (zero-build):** NVIDIA driver **R580+** (`R616+` on Windows Arm64). **No CUDA Toolkit installation required** — prebuilt archives bundle EULA Attachment A `cublas`/`cublasLt` runtime libraries in `bin/` and link `cudart` statically.
- **Building from source:** CUDA Toolkit **13.0+** (`13.4+` on Windows Arm64), C++20 compiler (GCC **13+** on Linux or Visual Studio 2022 **17.14+** / MSVC **19.44+** on Windows), CMake **3.30+** (presets) + Ninja, and Python **3.12–3.14** managed by `uv`.
- Optional FFmpeg runtime libraries for video input.

---

## Quick Start

### Option A — Zero-Build Prebuilt Install (Recommended)

No CUDA Toolkit installation required — NVIDIA driver R580+ only. Installs to a user-owned folder with SHA-256 verification, app-local cuBLAS runtime libraries in `bin/`, and pinned `uv 0.12.19`.

**Windows (PowerShell 5.1+, published GA release):**

```powershell
Invoke-WebRequest -UseBasicParsing https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 -OutFile $env:TEMP\elysium-install.ps1; & $env:TEMP\elysium-install.ps1
```

**Linux (x64 & Arm64, published GA release):**

```sh
curl -fsSL --proto '=https' --tlsv1.2 https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh -o /tmp/elysium-install.sh && bash /tmp/elysium-install.sh
```

> [!NOTE]
> Prebuilt 1-line installs require a **published** release on a **public** repository. For a published **pre-release** (for example `v0.11.0-rc1`), GitHub's `/releases/latest/download/` does not resolve to pre-releases — pass **both** the tagged download URL (`/releases/download/v0.11.0-rc1/install.{ps1,sh}`) **and** `-Tag v0.11.0-rc1` (PowerShell) or `--tag v0.11.0-rc1` (Bash). See [Install Guide](docs/install.md).

**Discover models, launch the chat-first web UI, and connect an agent:**

```sh
basalt models                 # discover local HF cache & .basalt models (--all, --json, --dir DIR)
basalt serve --open           # start idle picker & open chat-first web UI (or: basalt serve <short-name>)
basalt connect claude --exec  # or: codex | opencode | curl (add --check for 2-call live verification)
```

Unpacked archives also include a double-click / terminal launcher at the archive root (`START-HERE.bat` on Windows, `./start-here.sh` on Linux).

### Option B — Build from Source

```sh
git clone https://github.com/NarwhaLIX/Project-Elysium.git
cd Project-Elysium
cmake --workflow --preset release   # builds bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Single model only (faster compile):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35moe
cmake --build build -j
```

Check hardware & drivers, then serve either a `.basalt` pack or a pre-quantized Direct-HF `.safetensors` directory (any of the `7` supported families; text-only):

```sh
bin/basalt doctor                   # Windows PowerShell: .\bin\basalt.exe doctor
bin/basalt serve --config basalt_config.json
# Or launch without a config file:
bin/basalt serve --open
```

Example `basalt_config.json`:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "default",
      "gpu": 0,
      "kv": "int8",
      "max-context": 8192
    }
  ],
  "server": { "port": 8080 }
}
```

Check `http://127.0.0.1:8080/health` for `"loaded": true` (and `"lossless_certified": true` on native-FP16-KV `qwen35`/`qwen35moe` runs; quantized `--kv` reports `INFO purity=lossy-kv`, and the other `9` architectures report `INFO purity=unverified-upstream`). API docs live at `/docs` and `/redoc`.

Send a quick request:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

```powershell
$body = '{"model":"default","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

Verify purity linters & run built-in diagnostics:

```sh
python3 tools/check_lossless_purity.py
python3 tools/check_graveyard_blocklist.py
bin/basalt-bench --hardware
bin/basalt-bench --model <MODEL.basalt_or_HF_SAFETENSORS_DIR> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json
bin/basalt --gpu-plan --model <HF_SAFETENSORS_DIR>
```

---

## Elysium CLI Flags (`10` Flags)

| Flag | Default | Scope (`data/flags.toml`) | What it does |
| :--- | :---: | :--- | :--- |
| `--min-expert-slots N` | `0` (off) | all (`--serve`) | Defers new batch admissions (`BWAIT`) while active GPU expert slots `< N` (`batch_running() && !reproducible`). |
| `--max-itl-ms MS` | `0.0` (off) | all (`--serve`) | Defers new batch admissions when calibrated next-round ITL `> MS` (`batch_running() && !reproducible`; calibrates by default on `deepseek41`, `mistral5`; warns when inactive). |
| `--tree-wy MODE` | `auto` | `qwen35`, `qwen35moe` | `auto` (branching UBTree + SpecLA when VRAM-resident; linear sequential IEEE-`expf` commit on offloaded MoE), `on`, or `off`. |
| `--preload-mode MODE` | `auto` | `qwen35moe`, `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash` | `auto` eagerly preloads RAM-homed experts when MoE layers fit with `>= 2 GiB` headroom (`on` / `off`). |
| `--diag-residency-exact` | off | `qwen35`, `qwen35moe` | Opt-in `0-ULP` GPU↔CPU NVFP4 decode expert reduction (`by_hand = true`, `0 B` VRAM when off; active on `qwen35moe` routed NVFP4 experts). |
| `--diag-w4a16-prefill` | off | `qwen35`, `qwen35moe` | Diagnostic switch routing NVFP4 prompt prefill through W4A16 BF16 dequant+cuBLAS / TMA instead of `Ozaki-S3` (`by_hand = true`; mutually exclusive with `--lossy-fp4-prefill`). |
| `--lossy-fp8-prefill` | off | `qwen35`, `qwen35moe` | Opt-in W8A8 FP8 prefill activations (flips `INFO purity=lossy` and `lossless_certified` to `false`). |
| `--lossy-fp4-prefill` | off | `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2` | Opt-in `S=1`/`S=2` FP4 prefill activations instead of exact `Ozaki-S3` (flips `INFO purity=lossy` and `lossless_certified` to `false`; toggleable live via Console Precision pill). |
| `--lossy-gdn-tc` | off | `qwen35`, `qwen35moe` | Opt-in TF32/BF16 tensor-core GDN prefill recurrence (flips `INFO purity=lossy` and `lossless_certified` to `false`). |
| `--lossy-cpu-act-quant MODE` | `f32` | `qwen35moe`, `gemma4`, `hy4flash` | CPU activation quantization for NVFP4 expert layers only (`f32` lossless default; `q8` opt-in lossy with per-token outlier bypass). |

---

## Models

Supply local `.basalt` packs (all `11` registered architecture IDs) or pre-quantized Hugging Face `.safetensors` checkpoint directories across the `7` Direct-HF families (text-only). Full 11-model matrix: [adapters-and-models.md](docs/elysium/adapters-and-models.md).

| Model | Context | Elysium stack | Input | Format |
| :--- | :---: | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (Direct-HF, `Ozaki-S3` + TP=2, FP32 GDN, `RLS_ExactC_v05` in `adapt()`) | text, image, video | `.basalt` or HF `.safetensors` dir (text-only) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (Direct-HF zero-quant, split PLE, `ExpertTier`, `--preload-mode`, `dcost`) | text, image | `.basalt` or HF `.safetensors` dir (text-only) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (Direct-HF, dense `Type-45` `Ozaki-S3`, FP32 GDN, `--tree-wy`) | text, image, video | `.basalt` or HF `.safetensors` dir (text-only) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (Direct-HF, `Ozaki-S3` + TP=2, FP32 GDN, `RLS_ExactC_v05` in `adapt()`) | text, image, video | `.basalt` or HF `.safetensors` dir (text-only) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (Direct-HF, `Ozaki-S3` `Type-47`/`40`, FP32 GDN, `--tree-wy`, `RLS`, `CpuMtp`, E3 exact) | text, image, video | `.basalt` or HF `.safetensors` dir (text-only) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (`Ozaki-S3` `Type-40`, `ExpertTier`, `--preload-mode`, `--lossy-cpu-act-quant`) | text, image | `.basalt` |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (Direct-HF, `Ozaki-S3` `Type-40`, shared `--serve`) | text, image | `.basalt` or HF `.safetensors` dir (text-only) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (`ExpertTier`, `--preload-mode`, `kBusShareMin=0`) | text | `.basalt` |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (Direct-HF, `Ozaki-S3` `Type-40`, `ExpertTier`, `RLS_ExactC_v05`, `--preload-mode`) | text, image (26B/31B) | `.basalt` or HF `.safetensors` dir (text-only) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (`ExpertTier`, `kBusShareMin=0`, `dcost`) | text, image | `.basalt` |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (Direct-HF ModelOpt NVFP4, upstream `fp4_dense`, `DraftTree`) | text, image, video | `.basalt` or HF `.safetensors` dir (text-only) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | `glm5next` (`ExpertTier`, `--preload-mode`, `kBusShareMin=0`) | text | `.basalt` |

---

## Docs

- **Elysium:** [architecture & moats](docs/elysium/architecture-and-moats.md), [commit log (E0 -> CI-1)](docs/elysium/what-we-did.md), [adapters & models](docs/elysium/adapters-and-models.md), [benchmarks](docs/elysium/benchmarks.md), [verification & CI](docs/elysium/verification-and-ci.md), [building & CLI](docs/elysium/building-and-cli.md), [attribution](docs/elysium/attribution.md).
- **Run:** [install](docs/install.md), [running](docs/running.md), [web console](docs/console.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [API](docs/api.md), [metrics](docs/metrics.md), [sampling](docs/configuration/sampling.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md).
- **Develop:** [building](docs/building.md), [`.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md).

---

## Credits & License

Built on **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT), which provides the core C++/CUDA runtime, serving stack, web console, `.basalt` format, and upstream model adapters. Internal `basalt` identifiers and binary names are kept for compatibility and attribution; no endorsement is implied.

Additional MIT/Apache-2.0/LGPL-2.1+ third-party notices and the NVIDIA CUDA Toolkit EULA Attachment A notice for bundled cuBLAS/cuBLASLt runtime libraries: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Licensed under the MIT License — see [LICENSE](LICENSE).
