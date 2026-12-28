# Benchmarks (Execution Pipeline & Blank Templates)

> [!IMPORTANT]
> **All measurement cells below are intentionally blank (`—` / `TBD`).** Project Elysium publishes zero performance, bandwidth, latency, speedup, memory-saving, compression, perplexity, or KLD numbers until captured directly from verified, reproducible runs on clean commits.

This document defines Project Elysium's 1v1 benchmark suite against unmodified upstream **Stock Basalt** (`main @ 8799025`) plus a separate Direct-HF side-table (for checkpoints Stock Basalt cannot load directly) and the **Long-Horizon Verification Core (`LH-1` – `LH-5`)**.

---

## 1. Shared Protocol, Metadata & Fairness Controls

Every 1v1 cell follows identical fairness rules so results compare cleanly across waves and hardware:

- **Identical builds & pack:** Build Stock Basalt (`8799025`) and Project Elysium in separate build trees with matching `-DBASALT_MODELS=all` (Release), compiler, and CUDA toolkit. Mount or share the exact same `.basalt` pack across both engines (never mix quants or re-convert).
- **Matched-flags arm first:** Always run a matched-flags arm using flags accepted by both engines. Any Elysium-only knob (`--min-expert-slots`, `--max-itl-ms`, `--lossy-cpu-act-quant q8`, or `qwen35`/`qwen35moe` `--lossy-fp4-prefill --lossy-gdn-tc` matched-precision prefill control) runs as a separate, explicitly tagged arm.
- **Aged-shard NVMe discipline (Class B & C):** Never measure storage spillover on a fresh scratch file; use real packs and drop OS page cache (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` on Linux) before cold runs. Record cold load time and `placed` VRAM/RAM/file counts verbatim.
- **Pinned runtime & purity:** Pin identical `--kv`, `--max-context`, `--max-running 1`, `--vram-reserve-mib`, `--ram-reserve-mib`, `--spec` (`--spec 0` Plain-AR vs. default `--spec` MTP/DFlash/DSpark), and GPU power limits. Confirm `/health` reports `"active_lossy_flags": []` on every default arm (and `"lossless_certified": true` on certified native-FP16-KV `qwen35`/`qwen35moe` runs; quantized `--kv` reports `INFO purity=lossy-kv` and upstream `8799025` archs report `INFO purity=unverified-upstream`).
- **Workloads & repeat floor:**
  - Depth sweep (`4K / 16K / 32K` → `256` tokens, `--prompt-cache 0`, 1 untimed 16-tok warmup + `N = 3` repeats per depth)
  - 3-turn Code/Diff (default `--prompt-cache` ON)
  - 50 OpenCode strict JSON schema calls (`--grammar on`)
  - Paired 4K Top-20 logprob KLD (`n = 64`, `T = 0.0`)
  - End-to-end exactness: greedy `AR == SpecDec` (`256/256` at `4K` & `16K`) and seeded Gumbel-FGS `AR == SpecDec` (`T=0.7, top_p=0.9, top_k=40, seed=424242`, `96/96`)
  - Selected flagship soak (`500` mixed tokens, `0` NaN/Inf) + `nsys` SQLite assertion (`cuEventSynchronize == 0` in the decode loop)
- **Formulas & hard sanity gate:**
  - `prefill_tok_s = prompt_tokens / (ttft_ms / 1000)` and `decode_tok_s = (completion_tokens - 1) / (t_last - t_first)`
  - Report `decode_tok_s` alongside `itl_p95_ms` and `itl_p99_ms` (never rely solely on bimodal median ITL under multi-token verify windows).
  - Every 256-token trial must pass `check_output_sanity()` (`n_tokens >= 180`, `len(stripped) >= 200`, `uniq_3gram_ratio >= 0.25`); any failed trial invalidates the cell.
- **Windows RAM-constrained rule (W4 / W5):** Execute Stock Basalt and Project Elysium sequentially, never simultaneously, so neither process competes for RAM or Windows commit charge.

### Required Run Metadata Header

Record every cell alongside `bin/basalt-bench --hardware`, `-o json`, and `nvidia-smi` hardware fingerprints:

| Field | Value |
| :--- | :--- |
| Commit Pair (`Stock 8799025` vs. `Elysium SHA`) & Build Flags | — |
| GPU Model(s), VRAM, Enforced Power Limit, Max SM/Mem Clocks | — |
| NVIDIA Driver & CUDA Toolkit | — |
| CPU, System RAM (channels/speed), Storage / NVMe | — |
| OS & Compiler | — |
| Pack / Model Path, Format & Quantization | — |
| Engine Args, `placed` Tiers (VRAM/RAM/file), `/health` `lossless_certified` | — |

---

## 2. Class A — VRAM + RAM (No SSD Spill, 1v1 vs. Stock Basalt)

Models fit in VRAM or VRAM + host RAM with zero expert spillover to SSD:

| ID | Priority | Model / Pack (Local) | Arch & Path Exercised | Mode (`AR` / `Spec`) | `pp 4K / 16K / 32K` | `dec 4K / 16K / 32K` | `itl_p95` | 50 JSON | `AR == Spec` | KLD vs. Stock |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | P0 | `Qwen4-35B-A3B` (NVFP4 `.basalt`) | `qwen4exp`, DFlash 2, FP32 GDN, standalone `adapt()` (`0` `ExpertTier`) | — | — | — | — | — | — | — |
| **A2** | P0 | `Qwen3.8-27B` (NVFP4 `.basalt`) | `qwen35`, dense 48 GDN + 16 attn, DFlash 2, `TreeWY-SpecLA`, `DualFormSAM`, matched lossy-prefill control | — | — | — | — | — | — | — |
| **A3** | P0 | `Qwen3.8-Flash-Next` (IQ3_XXS `.basalt`) | `qwen4exp` 512E/L, MTP, standalone `adapt()` + E3 Dekker pool | — | — | — | — | — | — | — |
| **A3b** | P1 | `Qwen3.8-Flash-Next` (NVFP4 `.basalt`) | `qwen4exp` NVFP4 512E/L, `nvfp4_f32_avx2`, standalone `adapt()` | — | — | — | — | — | — | — |
| **A4** | P1 | `Mistral-5-Nano` (MXFP4 `.basalt`) | `mistral5`, DeltaProduct + sparse attn + MXFP4 + MTP + `ExpertTier` | — | — | — | — | — | — | — |
| **A5** | P1 | `Gemma-4-26B-A4B` (NVFP4-F8 `.basalt`) | `gemma4`, SWA + NVFP4 + `ExpertTier` + `RLS_ExactC_v05` | — | — | — | — | — | — | — |
| **A6** | P1 | `Hy4-flash` (NVFP4 `.basalt`) | `hy4flash`, DFly2, `--ple-io direct`, `ExpertTier` (`kBusShareMin=0`) | — | — | — | — | — | — | — |
| **A7** | P1 | `DeepSeek-V4.1-Flash` (STQ `.basalt`) | `deepseek41`, STQ `PAIR1`, DSpark, `--ple-io direct`, `ExpertTier` (`dcost`) | — | — | — | — | — | — | — |
| **A8** | P2 | `Inkling-2-Mini` / `Muse-Glimmer` (`.basalt`) | Non-`ExpertTier` regression control | — | — | — | — | — | — | — |

---

## 3. Class B — Fat Models (3-Tier VRAM + RAM + NVMe Spillover, 1v1 vs. Stock Basalt)

Run under deliberately tight RAM so `placed file > 0` stresses NVMe reads (`FileReads` on `ExpertTier` adapters; OS `mmap` spillover on `qwen4exp`), eviction policy, and serving guards:

| ID | Priority | Model / Pack (Local) | Spillover Regime | What It Isolates | Stock `dec` | Elysium `dec` | `VRAM / CPU / file %` | Avg NVMe MB/s | Promotions / Dropped |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **B1a** | P0 | `Qwen3.8-Flash-Next` (IQ1_S `.basalt`) | 32 GB RAM cap | `qwen4exp` OS `mmap` spill + standalone `adapt()` + E3 Dekker pool | — | — | — | — | — |
| **B1b** | P0 | `Qwen3.8-Flash-Next` (NVFP4 `.basalt`) | 64–96 GB RAM | Native NVFP4 OS `mmap` spill + `nvfp4_f32_avx2` + E3 Dekker pool | — | — | — | — | — |
| **B2** | P1 | `Mistral-5-Nano` (MXFP4 `.basalt`) | 32 GB RAM | Non-Qwen MXFP4 `ExpertTier` / `FileReads` spillover (`dcost` ON) | — | — | — | — | — |
| **B3** | P1 | `ERNIE-5.5-Flash` (MXFP4 `.basalt`) | 64–96 GB RAM | Heavy MXFP4 `ExpertTier` spill + HCA/MLA-DSA + DSpark | — | — | — | — | — |
| **B4** | P1 | `DeepSeek-V4.1-Flash` (IQ1_M `.basalt`) | 96–128 GB RAM | Engram + `ExpertTier` NVMe contention + `--min-expert-slots` / `--max-itl-ms` (`dcost` ON) | — | — | — | — | — |
| **B5** | P2 | `GLM-5.3-Flash` (IQ1_S local `.basalt`) | 64 GB RAM | KDA + sparse-MLA `ExpertTier` spill | — | — | — | — | — |

---

## 4. Class C — Windows 11 Local Laptop Suite (`W1` – `W6`)

Executed twice under identical protocol on display-attached Windows 11 (`12 GB` VRAM + hybrid CPU + `32 GB` RAM): **Run C-pre** (post-E2b `d7d6638` vs. Stock `8799025`) and **Run C-post** (post-E3 `61160e8` isolating Win11 `HOST_NUMA` gaps, `8P+k×4E` Dekker ring, Win32 `2 MiB` prefill IRP split, NTFS `mapped_elsewhere`, and `qwen35moe`-only `--diag-residency-exact`):

| ID | Priority | Model / Pack (Local) | Regime & Mechanism Isolated | Run C-pre (Post-E2b) | Run C-post (Post-E3) | Notes |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **W1** | P0 | `Qwen4-35B-A3B` (NVFP4 `.basalt`) | 0 expert spill + PLE (`--ple-io direct` vs. `ram`), E3 `8P+k×4E` Dekker pool, Win11 commit charge | — | — | — |
| **W2** | P1 | `Qwen4-35B-A3B` (STQ 12 GB `.basalt`) | Integer `q15` AVX2 trellis CPU decode under hybrid cores | — | — | — |
| **W3** | P0 | `Gemma-4-26B-A4B` (NVFP4-F8 `.basalt`) | Non-Qwen Win11 1v1 + `RLS_ExactC_v05` + display-GPU `--vram-reserve-mib` repeatability | — | — | — |
| **W4** | P0 | `Mistral-5-Nano` (MXFP4 `.basalt`) | Medium `ExpertTier` NVMe spill, `kBusShareMin=0`, E3 `HOST_NUMA` + Dekker pool on laptop NVMe | — | — | Sequential only |
| **W5** | P0 | `Qwen3.8-Flash-Next` (IQ1_S `.basalt`) | Fat OS `mmap` spill, commit charge / `ram_floor` guard, long-TTFT TDR stability | — | — | Sequential only |
| **W6** | P0 | Reuses `W1`, `W3`, `W4` (+ `qwen35moe` for `--diag-residency-exact`) | Determinism, KLD, 500-tok soak, `nsys` `cuEventSynchronize == 0`; `--diag-residency-exact` (`qwen35moe` only) | — | — | — |

---

## 5. Separate Direct-HF Side-Table (Asymmetric — Never Conflated with Stock Basalt 1v1s)

Stock Basalt (`8799025`) cannot load raw multi-shard HF `.safetensors` checkpoints directly. Direct-HF `0×`-conversion checkpoints (`qwen35`/`qwen35moe` text-only directories across `basalt serve`, `basalt doctor`, and `basalt-bench -t conv,struct,prose,grammar`) are tracked separately for comparison against external engines such as `llama.cpp` or `Magnitude`, never merged into Stock Basalt 1v1 tables:

| ID | Checkpoint (HF `.safetensors`) | Arch & Status | Capabilities Exercised | Result |
| :---: | :--- | :--- | :--- | :---: |
| **S1** | `Qwen3.5-122B-A10B` NVFP4 (`9` shards) | `qwen35moe` (**supported, text-only dir**) | Direct-HF `0×` conversion, multi-shard `io_uring`, Layer-Outer prefill, `CpuMtpDrafter` (`0 B` VRAM), `W6-02b` SSD leaf shedding | — |
| **S2** | `Qwen3-235B-A22B` NVFP4 | Absent (`qwen3moe` not in `61160e8`) | Deferred pending adapter support | `N/A` |
| **S3** | `Qwen3-Coder-480B-A35B` NVFP4 | Absent (`qwen3moe` not in `61160e8`) | Deferred pending adapter support | `N/A` |

---

## 6. Long-Horizon Verification Core (`LH-1` – `LH-5`)

Compact `~40–60 min/engine` suite proving stability, exactness, and zero memory/handle leaks well past short `4K–32K → 256` runs:

| ID | Test | Target Cells | Hard Pass Gate | Result |
| :---: | :--- | :--- | :--- | :---: |
| **LH-1** | **Deep-Context 3-Hop Needle + Long Gen:** `128K` prompt (`64K`/`128K` on `W1`) with hops at `10%` / `50%` (override) / `90%` (query both) + `1,024–2,048` generated tokens | `A1`, `A2`, `A3`, `W1` | `3/3` hops exact, `check_output_sanity()` PASS, `0` OOM/TDR | `TBD` |
| **LH-2** | **12-Turn Coding Agent Loop (`~16K–40K`, `--grammar on`):** Repo reads + JSON tool calls → unified diff/refactor → compiler-error fix → `<think>` stripping (Turns 9–10) → strict JSON manifest → compile/`pytest` | `A1`, `A2`, `A3`, `W1`, `W4` | Valid JSON `/N`, patch compiles & passes tests, no runaway loop | `TBD` |
| **LH-3** | **20-Turn Domain-Shift Spillover (`4 × 5` turns, `tg = 512`):** Abrupt shifts `C++ → CJK/prose → JSON/math → C++` on aged-shard NVMe | `B1a` (`B1b`), `W4`, `W5` | `0` stalls `> 60 s`, clean warm-return recovery | `TBD` |
| **LH-4** | **`2,048`-Token Exactness Marathon (`AR == SpecDec` @ `16K`):** Greedy `2,048` tok (`T=0.0`) + seeded Gumbel-FGS `1,024` tok (`T=0.7, p=0.9, k=40`) on VRAM-fit & spillover (crosses `64`-entry `SpecQuarantineRing` wrap) | `A1`/`A2`, `B1a`/`W4` | `exact_marathon_first_diff == -1` | `TBD` |
| **LH-5** | **10-Min Mixed-Load & Leak Check:** Linux `max-running 4` + mid-SSE client disconnects; Windows sequential mixed loop + `2× 15 s` 24T CPU bursts; 5 s sampling of RSS/VRAM/CommitTotal/FDs + Turn-0 golden replay (`512` tok) at min 10 | `A1`/`A3`/`B1a` (Linux); `W1`/`W4`/`W5` (Win) | `leak_delta_mib <= +64 MiB` (min 2 → 10), `handle_or_fd_delta == 0`, golden prompt exact | `TBD` |

Additional release-gate anchors:
- **Optional `--with-quality` (~10 min):** 4 executable coding tasks (`max_tokens = 4,096`) + 4 proved math problems (`max_tokens = 8,192`, thinking ON).
- **Host CPU MTP-1L micro-harness (`build/cpu_mtp_drafter_test --bench-mtp`):** Native BF16 cold chain, warm step, `score_draft_logits_1d`, and `0 B` GPU VRAM delta.

---

## 7. Built-In Harnesses & Reproduction Commands

Available harnesses verified in `main @ 61160e8`:

- **`bin/basalt-bench`** (`src/program/bench_{main,options,report,sessions}.cpp`, `data/bench/`): decode fixtures `-t conv,struct,prose[,grammar]`, prefill depths `-p LIST`, repetitions `-r N`, `--spec N` (`--spec 0` plain AR), `--seed N`, `-o md|json`, `--hardware`, `--quality FILE [--smoke]`, and `--kld [N] --kld-base FILE [--kld-t T]`.
- **Verification scripts in `tools/`:** `serve_soak.py`, `ppl_gate.py`, `greedy_identity.py`, `batch_identity.py`, `chunk_window_agreement.py`, `distribution_agreement.py`, `forced_score_agreement.py`, `qwen4_golden.py`, `mistral5_{long,vision}_gate.py`, and `check_benchmarks.py`.

```bash
# Hardware probe (no model required)
bin/basalt-bench --hardware

# Companion basalt-bench sweep on .basalt packs (default lossless vs --spec 0 baseline)
bin/basalt-bench --model <PATH_TO_MODEL.basalt> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json
bin/basalt-bench --model <PATH_TO_MODEL.basalt> --spec 0 -t conv,struct,prose -r 3 --seed 1 -o json

# Direct HF .safetensors basalt-bench sweep (qwen35/qwen35moe directories; no manual --eos-ids needed)
bin/basalt-bench --model <PATH_TO_HF_SAFETENSORS_DIR> -t conv,struct,prose,grammar -r 3 --seed 1 -o json

# Paired 1v1 server startup (.basalt packs; run Stock 8799025 and Elysium separately; verify /health purity)
bin/basalt serve <PACK.basalt> --port 18082 --kv <fp16|int8|fp8> --max-context 36864 --max-running 1 --spec 0 --prompt-cache 0 --grammar on --reproducible
curl -sS http://127.0.0.1:18082/health

# Paired BF16 quality suite, wikitext-2 KLD gate & concurrent serving soak
bin/basalt-bench --model <PATH_TO_MODEL> --quality <REF_BF16_FILE> --smoke
python3 tools/ppl_gate.py --model <PATH_TO_MODEL> --architecture other --base <BASE.kld> --out <DIR> --chunks 20 --t 3
python3 tools/serve_soak.py http://127.0.0.1:8080 topics --secs 300 --streams 4

# Host CPU MTP-1L micro-harness (requires BUILD_TESTING=ON and qwen35/qwen35moe)
build/cpu_mtp_drafter_test --bench-mtp
```
