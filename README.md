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

Built on top of MIT-licensed Basalt `v0.11.0` (`8799025`). Core snapshot: `main @ 61160e8` (Stages E0–E3 Core complete).

> [!IMPORTANT]
> **Load Hugging Face `.safetensors` directly — zero conversion (CLI & `--gpu-plan` today; `basalt serve` lands in PR-2).**
>
> **Point `bin/basalt` directly at a sharded HF checkpoint folder (`qwen35moe` / `qwen35`) with zero offline `.basalt` repack.** Synthesizes a `VirtualGguf` view (`no_mmap=true`), indexes raw multi-shard experts in place as `SliceSpec[2..6]` with variable per-layer expert counts `E_l`, and parses ModelOpt / compressed-tensors manifests for `NVFP4_SPLIT=47`, `BF16`, and `F8_E4M3`. Direct `.safetensors` is currently CLI/dry-run-only (`bin/basalt --model <DIR> --tokens ...`, `bin/basalt --gpu-plan --model <DIR>`, or `bin/basalt-bench --model <DIR> --eos-ids <IDS>` without `grammar`); `bin/basalt serve` and `bin/basalt doctor` use `.basalt` packs until PR-2 lands.

- **Exact-by-default Blackwell math**
  - **Ozaki-FP4 (`S=3`)** (`qwen35moe` HF `.safetensors` `Type-47` only): 3-slice dyadic EFT quantization feeding split-plane FP4 Blackwell GEMM / MoE SwiGLU kernels with exact IEEE `expf` (zero `__expf`, zero fast-math), `0-ULP` row independence, and `gridDim.y` chunking past `65,535`. (`.basalt` `qwen35moe` `Type-40` uses W4A16 prefill.)
  - **Pure-FP32 GDN prefill** (`qwen35`, `qwen35moe`; transitive on `qwen4exp`): replaces BF16/TF32 tensor-core GDN recurrence with exact IEEE-`expf` FP32 `L^-1` WY-64 kernels.
  - **Lossless FP32 AVX2 NVFP4 CPU kernels** (`qwen35moe` & shared NVFP4 CPU expert paths): constexpr LUTs, zero EVEX, FP32 activations by default (`--lossy-cpu-act-quant q8` opt-in on `qwen35moe`).
  - **Opt-in `0-ULP` GPU↔CPU residency invariance** (`qwen35moe`, `--diag-residency-exact`): routes GPU NVFP4 decode experts through matched Block-16/32 IEEE-`fmaf` FP32 reduction (`expert_f32_repro.cu`, `0 B` VRAM when OFF) paired with FP64-exact CPU SwiGLU.
- **Lossless speculative decoding & exact sampling**
  - **Single-pass `TreeWY-SpecLA` GDN commit** (`qwen35` & `qwen35moe` only): reads and writes the recurrent GDN state `S` **once** along any accepted tree path (up to 32 tokens) using IEEE `expf` only — CUDA-graph capturable. (`qwen4exp` uses sequential GDN commit; `mistral5` uses DeltaProduct; `glm5next` uses KDA `max_window <= 2`; `museglimmer` is pure-attention `DraftTree`.)
  - **Position-keyed FP64 `Gumbel-FGS`** (`--serve` models, opt-in by explicit `seed` on non-greedy requests): cancellation-safe `-log(-log1p(-om_u))` Gumbel-Max keyed on `(seed, seq_pos, vocab_id)` so non-greedy tokens match across AR, draft window length, and batch size (unseeded runs use `D_TV = 0` rejection sampling).
  - **Unitary grammar `forced_mask` & `DualFormSAM` pinning** (all `--serve` models): flags popcount-1 non-EOS grammar-forced draft tokens and freezes prompt suffix indexes (`freeze_prompt()`) so multi-turn agent loops keep context unevictable.
- **3-tier MoE offloading (VRAM + RAM + NVMe) & Stage E3 Windows runtime**
  - **`Layer-Outer` prefill** (`qwen35moe`): flips prefill to stream each layer once over a canonical `τ=256` chunk grid (VRAM ping-pong tape, spilling to pinned RAM past `512 MiB`).
  - **Zero-remap `ComputeBufferAlias`** (`qwen35moe`): lends idle `ExpertTier` cache tail memory (including `homes_.main > 0` via D2H/H2D backup) as temporary scratch without VMM unmap/remap.
  - **`RLS_ExactC_v05` + Belady Shield**: per-layer multi-decay online RLS scoring (`0.80` / `0.995`, Joseph-form PSD) and `1.10×` admission hysteresis are live on **`qwen35moe` + `gemma4`** (`5` other `ExpertTier` adapters keep `victim_half_life > 0` / `admit_uses = 2` with `rls_active() == false` pending A/B; `qwen4exp` has `0` `ExpertTier` instances and spills via OS `mmap`). Belady Shield (`ttl=8`) runs on solo non-tree non-grammar-mutated `qwen35moe`.
  - **`kBusShareMin=0.0f` AllCPU gate** (all `7` `ExpertTier` models: `qwen35moe`, `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash`, `mistral5`): removes the forced 15% PCIe bus-share floor with a symmetric 1-in-64 lower-bound re-probe so transient contention never permanently latches PCIe off.
  - **Stage E3 Windows 11 & unified Dekker CPU pool** (all CPU-offload models): Win11 WDDM `HOST_NUMA` 2-gap fix (`total_phys / 2` clamp + pre-`open_base` RAM span pre-allocation), whole-L2 `8P+k×4E` soft CPU-set pinning, unified preemption-immune C++20 Dekker ring `ExpertPool` (`dekker_ring.hpp`), and Win32 prefill-only `2 MiB` balanced IRP split + NTFS `mapped_elsewhere` guard.
  - **Coalesced `Loader` & serve guards**: merges spans within `256 KiB` gaps up to `32 MiB` (10/10 adapters), eagerly preloads RAM with `≥ 2 GiB` headroom (`--preload-mode auto` on `qwen35moe`), and defers batch admissions (`BWAIT`) under `--min-expert-slots` / `--max-itl-ms` (requires `batch_running() && !reproducible`; `--max-itl-ms` calibrates `dcost` by default on `2/11` archs: `deepseek41`, `mistral5`).
- **Causal NVMe / `io_uring` & SSD leaf shedding**
  - **Multi-shard `DirectFile` + `io_uring` fixed buffers**: one shared completion ring across safetensors shards, Linux fixed staging buffers, MDTS read sizing (`1 MiB` decode / `2 MiB` prefill balanced IRP on Windows), and portable CUDA host registration.
  - **Causal `FileReads` (`GuReady -> Ready`)** (`qwen35moe` `NVFP4_SPLIT` single-miss only): overlaps `GU` + SwiGLU AVX2 compute while `DN` finishes streaming from NVMe.
  - **`W6-02b` SSD leaf shedding + `SpecQuarantineRing`** (solo non-tree non-grammar-mutated `qwen35moe` only, `surv_probs = nullptr`): peels draft leaves hitting only the SSD tier (never root, forced-grammar ancestors, or VRAM/RAM/peer) and quarantines dropped `tok1+` experts into the Belady Shield (`64`-entry ring).
- **Zero-VRAM host-DDR5 `CpuMtpDrafter`** (`qwen35moe` native BF16 MTP)
  Runs 1-layer MTP entirely on host DDR5 via `ExpertPool` (**0 B VRAM**), keeps a 3-way K/V-only cache across prefill/grafts, and pairs with a lazy AVX2 host `CertifiedQ8LmHead` (`v_hot = 4096`).
- **Mechanical purity guardrails & truthful `/health` purity**
  `tools/lossless_purity.allow` ratchets over upstream `8799025` (`2` `--use_fast_math` CMake files, `51` `__expf` files), blocking new fast-math, `__expf`, `ELYSIUM_*` env vars, non-`lossy-` flags, and 18 dead-end symbols. Every `--lossy-*` flag defaults **off**. Engines emit `INFO lossy=...` and a separate `INFO purity=certified|lossy-kv|unverified-upstream|lossy`: `certified` denotes Elysium's zero-lossy-quantization native-FP16-KV default path on `qwen35`/`qwen35moe` (disclosing `3` frozen upstream `8799025` scalar transcendental sites in `moe_ffn.cu:48,159`, `dense_ops_rows.cuh:483-484`, and `gqa_prompt_common.cuh:32-36`), quantized `--kv` emits `lossy-kv`, and untouched upstream `8799025` archs emit `unverified-upstream`. `/health` aggregates across all loaded/swapping/pooled models (while the web console topbar badge reflects the active shown model).

*Scope note: only `src/models/qwen35/` (plus a 2-line RNG counter fix in `src/models/glm5next/session.cpp` and `lossy` flag reporting in `src/models/qwen4exp/flags.cpp`) has Elysium edits among the 10 model directories; the other adapters remain upstream `.basalt` paths inheriting shared runtime upgrades only where linked. Exact 11-model ground truth, 11 unwired helpers, and verification matrix: [architecture-and-moats.md](docs/elysium/architecture-and-moats.md).*

---

## Benchmarks vs. Stock Basalt (`8799025`)

All slots are intentionally empty (`—`) pending cold, reproducible 1v1 runs against unmodified Stock Basalt (`8799025`) on identical `.basalt` packs and pinned flags (confirming `/health` `active_lossy_flags == []`, and `lossless_certified == true` on certified native-FP16-KV `qwen35`/`qwen35moe` runs). Full protocol and fairness gates: [docs/elysium/benchmarks.md](docs/elysium/benchmarks.md).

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

Aged-shard packs run under tight RAM so `placed file > 0` stresses NVMe reads (`FileReads` on `ExpertTier` adapters; OS `mmap` spillover on `qwen4exp`) and admission guards.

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
| **W6** | Reuses `W1`, `W3`, `W4` (+ `qwen35moe` for `--diag-residency-exact`) | KLD, 500-tok soak, `nsys` `cuEventSynchronize == 0` | — | — | — | — | — |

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

Create `basalt_config.json` pointing to a `.basalt` pack (direct HF `.safetensors` for `qwen35`/`qwen35moe` is currently CLI/dry-run-only via `bin/basalt --model <DIR> --tokens ...` or `bin/basalt --gpu-plan --model <DIR>`, with `basalt serve` support landing in PR-2):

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

Check `http://127.0.0.1:8080/health` for `"loaded": true` (and `"lossless_certified": true` on certified `qwen35`/`qwen35moe` native-FP16-KV runs; quantized `--kv` reports `INFO purity=lossy-kv` and upstream `8799025` archs report `INFO purity=unverified-upstream`). API docs live at `/docs` and `/redoc`.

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
bin/basalt-bench --model <MODEL.basalt> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json
# Direct HF .safetensors CLI / dry-run (pass --eos-ids and omit grammar in basalt-bench until PR-2):
bin/basalt --gpu-plan --model <HF_SAFETENSORS_DIR>
bin/basalt-bench --model <HF_SAFETENSORS_DIR> --eos-ids 248044,248046 -t conv,struct,prose -r 3 --seed 1 -o json
```

---

## Elysium CLI Flags (`8` Flags)

| Flag | Default | Scope | What it does |
| :--- | :---: | :--- | :--- |
| `--min-expert-slots N` | `0` (off) | all (`--serve`) | Defers new batch admissions (`BWAIT`) while active GPU expert slots `< N` (`batch_running() && !reproducible`). |
| `--max-itl-ms MS` | `0.0` (off) | all (`--serve`) | Defers new batch admissions when calibrated next-round ITL `> MS` (`batch_running() && !reproducible`; calibrates by default on `deepseek41`, `mistral5`; warns when inactive). |
| `--preload-mode MODE` | `auto` | `qwen35moe` | `auto` eagerly preloads RAM when MoE layers fit with `>= 2 GiB` headroom (`on` / `off`). |
| `--diag-residency-exact` | off | `qwen35moe` | Opt-in `0-ULP` GPU↔CPU NVFP4 decode expert reduction (`0 B` VRAM when off). |
| `--lossy-fp8-prefill` | off | `qwen35*` | Opt-in W8A8 FP8 prefill activations (flips `lossless_certified` to `false`). |
| `--lossy-fp4-prefill` | off | `qwen35*` | Opt-in `S=1`/`S=2` FP4 prefill activations on `.basalt` resident `Type-40` (warns and no-ops on `Type-47` / offloaded prefill; flips `lossless_certified` to `false`). |
| `--lossy-gdn-tc` | off | `qwen35*` | Opt-in TF32/BF16 tensor-core GDN prefill (flips `lossless_certified` to `false`). |
| `--lossy-cpu-act-quant MODE` | `f32` | `qwen35moe` | NVFP4 CPU expert activations (`f32` lossless default; `q8` opt-in lossy). |

---

## Models

Supply `.basalt` packs (or HF `.safetensors` directories for `qwen35`/`qwen35moe` CLI/dry-run). Full 11-model matrix: [adapters-and-models.md](docs/elysium/adapters-and-models.md).

| Model | Context | Elysium stack | Input | Format |
| :--- | :---: | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (FP32 GDN, standalone `adapt()` + OS `mmap`) | text, image, video | `.basalt` |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (`ExpertTier`, `kBusShareMin=0`, `dcost`) | text, image | `.basalt` |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (safetensors CLI, FP32 GDN, `TreeWY`) | text, image, video | `.basalt` or HF `.safetensors` (CLI) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (FP32 GDN, standalone `adapt()` + OS `mmap`) | text, image, video | `.basalt` |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (full Elysium stack + RLS + E3 exact) | text, image, video | `.basalt` or HF `.safetensors` (CLI) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (`ExpertTier`, `kBusShareMin=0`) | text, image | `.basalt` |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (`--serve` only) | text, image | `.basalt` |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (`ExpertTier`, `kBusShareMin=0`) | text | `.basalt` |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (`ExpertTier`, `RLS_ExactC_v05`, `kBusShareMin=0`) | text, image (26B/31B) | `.basalt` |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (`ExpertTier`, `kBusShareMin=0`, `dcost`) | text, image | `.basalt` |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (`--serve` only, `DraftTree`) | text, image, video | `.basalt` |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | `glm5next` (`ExpertTier`, `kBusShareMin=0`) | text | `.basalt` |

---

## Docs

- **Elysium:** [architecture & moats](docs/elysium/architecture-and-moats.md), [commit log (E0 -> E3)](docs/elysium/what-we-did.md), [adapters & models](docs/elysium/adapters-and-models.md), [benchmarks](docs/elysium/benchmarks.md), [verification & CI](docs/elysium/verification-and-ci.md), [building & CLI](docs/elysium/building-and-cli.md), [attribution](docs/elysium/attribution.md).
- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [examples](docs/configuration/examples.md), [API](docs/api.md), [metrics](docs/metrics.md), [sampling](docs/configuration/sampling.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md).
- **Develop:** [building](docs/building.md), [`.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md).

---

## Credits & License

Built on **Basalt** (`Copyright (c) 2026 Jesús Gulfo`, MIT), which provides the core C++/CUDA runtime, serving stack, web console, `.basalt` format, and upstream model adapters. Internal `basalt` identifiers and binary names are kept for compatibility and attribution; no endorsement is implied.

Additional MIT/Apache-2.0/LGPL-2.1+ third-party notices: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Licensed under the MIT License — see [LICENSE](LICENSE).
