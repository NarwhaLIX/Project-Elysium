<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
    <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="780">
  </picture>
</p>

<p align="center">
  <strong>Lossless-first Blackwell LLM inference engine</strong> built on MIT-licensed <strong>Basalt</strong>.<br>
  Direct HF <code>.safetensors</code> loading, exact-by-default math, 3-tier VRAM/RAM/NVMe MoE offloading, and zero-VRAM CPU MTP.<br>
  Linux &amp; Windows x64 (<code>sm_120</code>), DGX/RTX Spark Arm64 (<code>sm_121</code>). OpenAI &amp; Anthropic APIs.
</p>

---

## What We Changed

Built on top of MIT-licensed Basalt `v0.11.0` (`8799025`). Snapshot: `main @ d7d6638` (Stages E0–E2b).

> **Load Hugging Face `.safetensors` directly — zero conversion.**  
> Point `Project Elysium` straight at a sharded HF checkpoint folder (`qwen35moe` / `qwen35`) and serve. No offline `.basalt` repack, no waiting, no second copy on disk. Synthesizes a `VirtualGguf` view (`no_mmap=true`), indexes raw multi-shard experts in place as `SliceSpec[2..6]` with variable per-layer expert counts `E_l`, and parses ModelOpt / compressed-tensors manifests for `NVFP4_SPLIT=47`, `BF16`, and `F8_E4M3`.

- **Exact-by-default Blackwell math**
  - **Ozaki-FP4 (`S=3`)** (`qwen35moe`): 3-slice dyadic EFT quantization feeding split-plane FP4 Blackwell GEMM / MoE SwiGLU kernels with exact IEEE `expf` (zero `__expf`, zero fast-math), `0-ULP` row independence, and `gridDim.y` chunking past `65,535`.
  - **Pure-FP32 GDN prefill** (`qwen35*`, transitive `qwen4exp`): replaces BF16/TF32 tensor-core GDN recurrence with exact IEEE-`expf` FP32 `L^-1` WY-64 kernels.
  - **Lossless FP32 AVX2 NVFP4 CPU kernels** (`ExpertTier` NVFP4 paths): constexpr LUTs, zero EVEX, FP32 activations by default (`--lossy-cpu-act-quant q8` opt-in).
- **Lossless speculative decoding & exact sampling**
  - **Single-pass `TreeWY-SpecLA` GDN commit** (`qwen35*`): reads and writes the recurrent GDN state `S` **once** along any accepted tree path (up to 32 tokens) using IEEE `expf` only — CUDA-graph capturable.
  - **Position-keyed FP64 `Gumbel-FGS`** (all `--serve` models): cancellation-safe `-log(-log1p(-om_u))` Gumbel-Max keyed on `(seed, seq_pos, vocab_id)` so non-greedy tokens match across AR, draft window length, and batch size.
  - **Unitary grammar `forced_mask` & `DualFormSAM` pinning** (all `--serve` models): flags popcount-1 non-EOS grammar-forced draft tokens and freezes prompt suffix indexes (`freeze_prompt()`) so multi-turn agent loops keep context unevictable.
- **3-tier MoE offloading (VRAM + RAM + NVMe)**
  - **`Layer-Outer` prefill** (`qwen35moe`): flips prefill to stream each layer once over a canonical `τ=256` chunk grid (VRAM ping-pong tape, spilling to pinned RAM past `512 MiB`).
  - **Zero-remap `ComputeBufferAlias`**: lends idle `ExpertTier` cache tail memory (including `homes_.main > 0` via D2H/H2D backup) as temporary scratch without VMM unmap/remap.
  - **`RLS_ExactC_v05` + Belady Shield** (all 8 `ExpertTier` models): replaces static LRU with per-layer multi-decay online RLS scoring (`0.80` / `0.995`, Joseph-form PSD), `1.10×` admission hysteresis, and a token-clock Belady Shield (`ttl=8`).
  - **`kBusShareMin=0.0f` AllCPU gate** (all 8 `ExpertTier` models): removes the forced 15% PCIe bus-share floor so bandwidth-starved hosts can route cold misses straight to CPU.
  - **Coalesced `Loader` & serve guards**: merges spans within `256 KiB` gaps up to `32 MiB`, eagerly preloads RAM with `≥ 2 GiB` headroom (`--preload-mode auto`), and defers admissions (`BWAIT`) under `--min-expert-slots` / `--max-itl-ms`.
- **Causal NVMe / `io_uring` & SSD leaf shedding**
  - **Multi-shard `DirectFile` + `io_uring` fixed buffers**: one shared completion ring across safetensors shards, Linux fixed staging buffers, MDTS read sizing (`1 MiB` on Windows), and portable CUDA host registration.
  - **Causal `FileReads` (`GuReady -> Ready`)** (`qwen35moe` NVFP4): overlaps `GU` + SwiGLU AVX2 compute while `DN` finishes streaming from NVMe on single-miss reads.
  - **`W6-02b` SSD leaf shedding + `SpecQuarantineRing`** (`qwen35moe`): peels draft leaves hitting only the SSD tier (never root, forced-grammar ancestors, or VRAM/RAM/peer) and quarantines dropped `tok1+` experts into the Belady Shield (`64`-entry ring).
- **Zero-VRAM host-DDR5 `CpuMtpDrafter`** (`qwen35moe` native BF16 MTP)
  Runs 1-layer MTP entirely on host DDR5 via `ExpertPool` (**0 B VRAM**), keeps a 3-way K/V-only cache across prefill/grafts, and pairs with a lazy AVX2 host `CertifiedQ8LmHead` (`v_hot = 4096`).
- **Mechanical purity guardrails**
  Ratcheted CI linters block new `--use_fast_math`, `__expf`, `ELYSIUM_*` env vars, non-`lossy-` flags, and 18 dead-end symbols. Every `--lossy-*` flag defaults **off** and flips `/health` `lossless_certified` to `false` when enabled.

*Scope note: only `src/models/qwen35/` was modified among the 10 model directories; the other 9 remain upstream `.basalt` adapters inheriting shared `ExpertTier`, FP32 GDN (`qwen4exp`), and `--serve` improvements. Exact symbol status, unwired helpers, and planned Stage E3 Windows items: [architecture-and-moats.md](docs/elysium/architecture-and-moats.md).*

---

## Benchmarks vs. Stock Basalt (`8799025`)

All slots are intentionally empty (`—`) pending cold, reproducible 1v1 runs against unmodified Stock Basalt (`8799025`) on identical `.basalt` packs and pinned flags (`/health` `lossless_certified == true`). Full protocol and fairness gates: [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md).

### Class A — VRAM + RAM (no SSD spill)

`4K / 16K / 32K -> 256` tokens (`N=3`, `--prompt-cache 0`), 50 OpenCode JSON calls (`--grammar on`), greedy + seeded Gumbel-FGS `AR == SpecDec`, and 4K Top-20 logprob KLD vs. Stock.

| ID | Model / Pack | Host | Stock `dec` (4K / 16K / 32K) | Elysium `dec` (4K / 16K / 32K) | `itl_p95` | 50 JSON | `AR == Spec` | KLD |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | `Qwen4-35B-A3B-NVFP4` | 1× RTX 5090 (64–96R) | — | — | — | — | — | — |
| **A2** | `Qwen3.8-27B-QUASAR-NVFP4` | 1× RTX 5090 (32–64R) | — | — | — | — | — | — |
| **A3** | `Qwen3.8-FN-UD-IQ3_XXS` | 1× RTX 5090 (96–128R) | — | — | — | — | — | — |
| **A3b** | `Qwen3.8-FN-NVFP4-DQ6_K` | 1× RTX 5090 (160–192R) | — | — | — | — | — | — |
| **A4** | `Mistral-5-Nano-MXFP4` | 1× RTX 5090 (96R) | — | — | — | — | — | — |
| **A5** | `Gemma-4-26B-A4B-NVFP4-F8` | 1× RTX 5090 / 16V | — | — | — | — | — | — |
| **A6** | `Hy4-flash-NVFP4` | 1× RTX 5090 (128R) | — | — | — | — | — | — |
| **A7** | `DeepSeek-V4.1-Flash-STQ-1.75bpw` | 1× RTX 5090 (160–192R) | — | — | — | — | — | — |
| **A8** | `Inkling-2-Mini` / `Muse-Glimmer-1.5` | 1× RTX 5090 | — | — | — | — | — | — |

### Class B — Fat Models (3-tier VRAM + RAM + NVMe spill)

Aged-shard packs run under tight RAM so `placed file > 0` stresses NVMe reads, `RLS_ExactC_v05`, `FileReads`, and admission guards.

| ID | Model / Pack | RAM Cap | Stock `dec` | Elysium `dec` | `VRAM / CPU / file %` | NVMe MB/s | Promoted / Dropped |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **B1a** | `Qwen3.8-FN-UD-IQ1_S` | 32 GB | — | — | — | — | — |
| **B1b** | `Qwen3.8-FN-NVFP4-DQ6_K` | 64–96 GB | — | — | — | — | — |
| **B2** | `Mistral-5-Nano-MXFP4` | 32 GB | — | — | — | — | — |
| **B3** | `ERNIE-5.5-Flash-MXFP4` | 64–96 GB | — | — | — | — | — |
| **B4** | `DeepSeek-V4.1-Flash-UD-IQ1_M` | 96–128 GB | — | — | — | — | — |
| **B5** | `GLM-5.3-Flash-UD-IQ1_S` | 64 GB | — | — | — | — | — |

### Class C — Windows 11 Laptop (`RTX 5070 Ti 12 GB + Ultra 9 275HX + 31.44 GB RAM`)

Same protocol run twice sequentially: **C-pre** (post-E2b vs. Stock `8799025`) and **C-post** (post-E3 Windows WDDM/Dekker/IRP fixes).

| ID | Model / Pack | Regime | Stock `dec` | C-pre `dec` | C-post `dec` | `itl_p95` | Exactness / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **W1** | `Qwen4-35B-A3B-NVFP4` | 0 expert spill + PLE (`direct` vs. `ram`) | — | — | — | — | — |
| **W2** | `Qwen4-35B-A3B-STQ-2.75bpw` | Integer `q15` AVX2 trellis | — | — | — | — | — |
| **W3** | `Gemma-4-26B-A4B-NVFP4-F8` | Non-Qwen + `--vram-reserve-mib` | — | — | — | — | — |
| **W4** | `Mistral-5-Nano-MXFP4` | Medium NVMe spill (sequential) | — | — | — | — | — |
| **W5** | `Qwen3.8-FN-UD-IQ1_S` | Fat NVMe spill + TDR (sequential) | — | — | — | — | — |
| **W6** | Reuses `W1`, `W3`, `W4` | KLD, 500-tok soak, `nsys` `cuEventSynchronize == 0` | — | — | — | — | — |

### Long-Horizon Core (`LH-1` – `LH-5`)

`~40–60 min/engine` proving exactness, stability, and zero leaks well past `4K–32K -> 256` sweeps.

| ID | Test | Models | Pass Gate | Stock | Elysium |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **LH-1** | 128K 3-hop needle + 1K–2K gen | `A1`, `A2`, `A3`, `W1` | `3/3` hops exact, `0` OOM/TDR | — | — |
| **LH-2** | 12-turn coding agent (`--grammar on`, `<think>` stripped) | `A1`, `A2`, `A3`, `W1`, `W4` | valid JSON `/N`, patch compiles/passes | — | — |
| **LH-3** | 20-turn domain-shift spill (`C++ -> CJK -> JSON -> C++`) | `B1a`, `W4`, `W5` | `0` stalls `> 60 s`, warm recovery | — | — |
| **LH-4** | `2,048`-tok greedy + `1,024`-tok Gumbel `AR == SpecDec` @ 16K | `A1`/`A2`, `B1a`/`W4` | `first_diff == -1` | — | — |
| **LH-5** | 10-min mixed-load, aborts / 24T bursts & leak check | `A1`/`A3`/`B1a`, `W1`/`W4`/`W5` | `<= +64 MiB` drift, `0` FD/handle growth | — | — |

### Direct-HF Side-Table (no `.basalt` conversion — vs. `llama.cpp` / `Magnitude`, never Stock Basalt)

| ID | Checkpoint (HF `.safetensors`) | Shards | `llama.cpp` | `Magnitude` | Elysium | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **S1** | `nvidia/Qwen3.5-122B-A10B-NVFP4` | 9 | — | — | — | `0×` conversion, `Layer-Outer`, `CpuMtpDrafter` (`0 B` VRAM) |

*`S2` (`Qwen3-235B-A22B`) and `S3` (`Qwen3-Coder-480B-A35B`) are deferred until `qwen3moe` adapters land.*

---

## Requirements

- NVIDIA **Blackwell** primary GPU (`sm_120` discrete x64, or `sm_121` DGX/RTX Spark Arm64). Optional peer cards: `-DPEER_ADA=ON` (`sm_89`), `-DPEER_AMPERE=ON` (`sm_86;sm_80`).
- NVIDIA driver **R580+** and **CUDA 13+** (cuBLAS loaded dynamically; `cudart` static).
- C++20, CMake **3.30+** (presets), Ninja + GCC **13+** on Linux, or Visual Studio 2022 (**17.14+**) on Windows.
- Python **3.12–3.14** managed by `uv` (fetched automatically by the preset build if missing).
- Optional FFmpeg runtime libraries for video input.

---

## Quick Start

### 1. Build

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

### 2. Check the machine

```sh
bin/basalt doctor                   # Windows PowerShell: .\bin\basalt.exe doctor
```

### 3. Configure and serve

Create `basalt_config.json` pointing to either a `.basalt` pack or (for `qwen35`/`qwen35moe`) a Hugging Face `.safetensors` directory:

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

```sh
bin/basalt serve --config basalt_config.json
# Windows: .\bin\basalt.exe serve --config basalt_config.json
```

Check `http://127.0.0.1:8080/health` for `"loaded": true` and `"lossless_certified": true`. API docs live at `/docs` and `/redoc`.

### 4. Send a request

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

```powershell
$body = '{"model":"default","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

### 5. Verify & benchmark

```sh
python3 tools/check_lossless_purity.py
python3 tools/check_graveyard_blocklist.py
bin/basalt-bench --hardware
bin/basalt-bench --model <MODEL_OR_SAFETENSORS_DIR> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json
```

---

## Elysium CLI Flags

| Flag | Default | Scope | What it does |
| :--- | :---: | :--- | :--- |
| `--min-expert-slots N` | `0` (off) | all (`--serve`) | Defers new batch admissions while active GPU expert slots `< N`. |
| `--max-itl-ms MS` | `0.0` (off) | all (`--serve`) | Defers new batch admissions when predicted next-round ITL `> MS`. |
| `--preload-mode MODE` | `auto` | all | `auto` eagerly preloads RAM when MoE layers fit with `>= 2 GiB` headroom (`on` / `off`). |
| `--lossy-fp8-prefill` | off | `qwen35*` | Opt-in W8A8 FP8 prefill activations (flips `lossless_certified` to `false`). |
| `--lossy-fp4-prefill` | off | `qwen35*` | Opt-in `S=1`/`S=2` FP4 prefill activations (flips `lossless_certified` to `false`). |
| `--lossy-gdn-tc` | off | `qwen35*` | Opt-in TF32/BF16 tensor-core GDN prefill (flips `lossless_certified` to `false`). |
| `--lossy-cpu-act-quant MODE` | `f32` | all | NVFP4 CPU expert activations (`f32` lossless default; `q8` opt-in lossy). |

---

## Models

Supply `.basalt` packs or HF `.safetensors` directories locally. Full per-arch matrix: [adapters-and-models.md](docs/elysium/adapters-and-models.md).

| Model | Context | Elysium stack | Input | Format |
| :--- | :---: | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (FP32 GDN + `ExpertTier`) | text, image, video | `.basalt` |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (`ExpertTier`) | text, image | `.basalt` |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (safetensors, FP32 GDN, `TreeWY`) | text, image, video | `.basalt` or HF `.safetensors` |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (FP32 GDN + `ExpertTier`) | text, image, video | `.basalt` |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (full Elysium stack) | text, image, video | `.basalt` or HF `.safetensors` |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (`ExpertTier`) | text, image | `.basalt` |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (`--serve` only) | text, image | `.basalt` |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (`ExpertTier`) | text | `.basalt` |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (`ExpertTier`) | text, image (26B/31B) | `.basalt` |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (`ExpertTier`) | text, image | `.basalt` |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (`--serve` only) | text, image, video | `.basalt` |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | `glm5next` (`ExpertTier`) | text | `.basalt` |

---

## Docs

- **Elysium:** [architecture & moats](docs/elysium/architecture-and-moats.md), [commit log (E0 -> E2b)](docs/elysium/what-we-did.md), [adapters & models](docs/elysium/adapters-and-models.md), [benchmarks](docs/elysium/benchmarks.md), [verification & CI](docs/elysium/verification-and-ci.md), [building & CLI](docs/elysium/building-and-cli.md), [attribution](docs/elysium/attribution.md).
- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [API](docs/api.md), [metrics](docs/metrics.md), [sampling](docs/configuration/sampling.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md).
- **Develop:** [building](docs/building.md), [`.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md).

---

## Credits & License

Built on **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT), which provides the core C++/CUDA runtime, serving stack, web console, `.basalt` format, and upstream model adapters. Internal `basalt` identifiers and binary names are kept for compatibility and attribution; no endorsement is implied.

Additional MIT/Apache-2.0/LGPL-2.1+ third-party notices: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Licensed under the MIT License — see [LICENSE](LICENSE).
