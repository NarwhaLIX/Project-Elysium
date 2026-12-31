# Benchmarks (Methodology & Blank Templates)

> [!IMPORTANT]
> **All measurement cells below are intentionally blank (`—` / `TBD`).** Project Elysium publishes zero runtime throughput, bandwidth, latency, energy, speedup, memory-saving, perplexity, KLD, or SQNR numbers until verified cloud Blackwell pod and Windows 11 receipts land in the separate Post-Pod Receipt-Fill Docs Commit.

This document defines Project Elysium's evaluation methodology and blank result tables comparing unmodified upstream **Stock Basalt** (`8799025`) against Project Elysium's frozen engine (`00ec654`; commits `00ec654..3db2df4` carried zero kernel or math semantic changes — only UX/discovery/connect, release packaging, and Linux `-DWERROR=ON` compiler warning fixes).

---

## Regime A vs. Regime B Framing

Evaluating `Ozaki-FP4 (S=3)` exact prefill honestly requires separating two distinct workload regimes:

- **Regime A (Cached multi-turn coding & long-horizon reasoning):** prompt caching reuses most prior conversation context across turns, so prefill accounts for a small fraction of end-to-end turn wall clock. Exact `Ozaki-S3` prefill avoids silent distribution corruption while keeping decode throughput at parity.
- **Regime B (Cold uncached single-shot ingestion):** prefill dominates wall clock. Users who explicitly prefer cold-prefill throughput over exact prefill probabilities can opt into `--lossy-fp4-prefill` (or toggle **Fast · Lossy FP4** in the Web Console), which visibly flags `/health` (`INFO purity=lossy`) and Share cards.

---

## 1. Shared Protocol, Metadata & Fairness Controls

- **Frozen pair & identical inputs:** Build Stock Basalt (`8799025`) and Project Elysium (`00ec654` / `3db2df4`) in separate Release trees with matching compiler, CUDA toolkit, and `-DBASALT_MODELS=all`. Run both engines against the exact same `.basalt` packs (and separately verify Direct-HF `.safetensors` directories against paired `.basalt` packs).
- **Matched-flags baseline & explicit opt-in arms:** Always run a matched-flags default arm first. Opt-in precision or diagnostic arms (`--lossy-fp4-prefill`, `--diag-w4a16-prefill`, `--diag-residency-exact`, `--lossy-cpu-act-quant q8`, `--tree-wy off`) are reported in separate, explicitly tagged columns.
- **Paired ABBA alternation:** Alternate Stock and Elysium (`A-B-B-A`) in the same session to cancel thermal and host-cache drift. On Windows 11 RAM-constrained runs, execute engines strictly sequentially so neither competes for RAM or Windows commit charge.
- **Power-limit, thermal & purity discipline:** Lock GPU power limit and record clocks/temperatures alongside `bin/basalt-bench --hardware`. Confirm `/health` reports `"active_lossy_flags": []` on every default arm (`"lossless_certified": true` on native-FP16-KV `qwen35`/`qwen35moe`; `unverified-upstream` on the other `9` architectures; `lossy` only on explicit `--lossy-*` arms).
- **Cold-cache & output sanity gates:** Drop OS page cache before cold NVMe spillover runs. Every generated trial must pass output sanity checks (non-degenerate token count, non-trivial text length, and n-gram diversity); failed trials invalidate the cell.

### Required Run Metadata Header

| Field | Value |
| :--- | :--- |
| Commit Pair (`Stock 8799025` vs. `Elysium 00ec654 / 3db2df4`) & Build Flags | — |
| GPU Model(s), VRAM, Enforced Power Limit, Max SM/Mem Clocks | — |
| NVIDIA Driver & CUDA Toolkit | — |
| CPU, System RAM (channels/speed), Storage / NVMe | — |
| OS & Compiler | — |
| Model / Pack Path, Format & Quantization | — |
| Engine Args, `placed` Tiers (VRAM/RAM/file), `/health` `purity` & `lossless_certified` | — |

---

## 2. Exactness & Distribution Calibration (Blank Template)

Evaluated against multi-position zero-chunk pure serial ground truth (`--diag-serial-prompt`) and paired BF16 quality references across NVFP4 and non-NVFP4 models:

| Model | Arch / Format | Context Regime | Reference | Stock Mean/Median KLD | Elysium Mean/Median KLD | Stock / Elysium PPL | Stock / Elysium Top-1 Flip % | Elysium SQNR (dB) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.8-27B` (NVFP4) | `qwen35` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Qwen3.6-35B-A3B` (NVFP4) | `qwen35moe` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Qwen4-35B-A3B` (NVFP4) | `qwen4exp` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Qwen3.8-Flash-Next` (NVFP4 / IQ) | `qwen4exp` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Gemma-4-26B-A4B` (NVFP4-F8) | `gemma4` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Hy4-flash` (NVFP4) | `hy4flash` (`.basalt`) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Inkling-2-Mini` (NVFP4) | `inkling2` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `DeepSeek-V4.1-Flash` (MXFP4+FP8 / STQ) | `deepseek41` (`.basalt` / Direct-HF) | — | Serial GT / Paired BF16 | — | — | — | — | — |
| `Mistral-5-Nano` / `ERNIE-5.5-Flash` | `mistral5` / `ernie55` (`.basalt`) | — | Serial GT / Paired BF16 | — | — | — | — | — |

---

## 3. Controlled ABBA Throughput & Energy (Blank Templates)

### Cloud RTX 5090 (Linux x64)

Reports paired ABBA Stock vs. Elysium Prefill (`tok/s`), Decode (`tok/s`), Energy (`J`), and explicit `--lossy-fp4-prefill` Regime B cold-prefill arm (including candid regression tracking on non-Ozaki architectures):

| Model | Arch / Format | Workload Regime | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Stock / Elysium Energy (`J`) | Notes / Regression Check |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.8-27B` (NVFP4) | `qwen35` | Regime A / Regime B | — | — | — | — | — |
| `Qwen3.6-35B-A3B` (NVFP4) | `qwen35moe` | Regime A / Regime B | — | — | — | — | — |
| `Qwen4-35B-A3B` (NVFP4) | `qwen4exp` | Regime A / Regime B | — | — | — | — | — |
| `Qwen3.8-Flash-Next` (NVFP4 / IQ) | `qwen4exp` | Regime A / 3-Tier Spill | — | — | — | — | — |
| `Gemma-4-26B-A4B` (NVFP4-F8) | `gemma4` | Regime A / Regime B | — | — | — | — | — |
| `Hy4-flash` (NVFP4) | `hy4flash` | Regime A / Regime B | — | — | — | — | — |
| `Inkling-2-Mini` (NVFP4) | `inkling2` | Regime A / Regime B | — | — | — | — | — |
| `DeepSeek-V4.1-Flash` | `deepseek41` | Non-Ozaki regression control | — | — | `N/A` | — | — |
| `Mistral-5-Nano` / `ERNIE-5.5-Flash` / `GLM-5.3-Flash` | `mistral5` / `ernie55` / `glm5next` | Non-Ozaki regression control | — | — | `N/A` | — | — |
| `Muse-Glimmer-1.5-30B` | `museglimmer` | Upstream `fp4_dense` control | — | — | `N/A` | — | — |

### Windows 11 Laptop (`RTX 5070 Ti 12 GB`)

Sequential ABBA execution on display-attached Windows 11 isolating Win11 WDDM `HOST_NUMA`, whole-L2 Dekker `ExpertPool`, Win32 balanced IRP split, and Direct-HF loading:

| Model | Arch / Format | Tier Regime | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Stock / Elysium Energy (`J`) | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.6-35B-A3B` (NVFP4) | `qwen35moe` (Direct-HF / `.basalt`) | VRAM + RAM / 3-Tier | — | — | — | — | — |
| `Qwen4-35B-A3B` (NVFP4 / STQ) | `qwen4exp` (Direct-HF / `.basalt`) | VRAM + RAM + PLE | — | — | — | — | — |
| `Gemma-4-26B-A4B` (NVFP4-F8) | `gemma4` (Direct-HF / `.basalt`) | VRAM + RAM + RLS | — | — | — | — | — |
| `Mistral-5-Nano` (MXFP4) | `mistral5` (`.basalt`) | Medium NVMe spill | — | — | `N/A` | — | Sequential only |
| `Qwen3.8-Flash-Next` (IQ1_S) | `qwen4exp` (`.basalt`) | Fat NVMe spill + TDR | — | — | `N/A` | — | Sequential only |

---

## 4. Systems Exactness, Direct-HF Parity & Agentic Reliability (Blank Template)

| Check | Scope / Models | Pass Gate | Stock | Elysium |
| :--- | :--- | :--- | :---: | :---: |
| `0-ULP` GPU↔CPU residency invariance (`--diag-residency-exact`) | `qwen35moe` routed NVFP4 experts | Zero FP32 logit diffs across VRAM vs. CPU residency | `N/A` | `TBD` |
| `0-ULP` Direct-HF vs. `.basalt` parity | All `7` Direct-HF families (`qwen35`, `qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, `qwen4exp`) | Exact greedy token match & byte/ULP parity on shared quantizations | `N/A` | `TBD` |
| `AR == SpecDec` parity | VRAM-fit & offloaded dense/MoE | Exact greedy and seeded `Gumbel-FGS` token match (`first_diff == -1`) | `TBD` | `TBD` |
| `128K` No-Think & Think context checks | Flagship dense & MoE | Exact retrieval, sane completion, zero OOM/TDR/hangs | `TBD` | `TBD` |
| `E9` Claude Code `/v1/messages` deferred MCP tool calling | Served coding models (`basalt connect claude`) | Valid deferred tool schema resolution & live streaming tool use | `TBD` | `TBD` |
| `E9b` Mid-stream concurrent cancellation post-cancel golden exactness | Multi-slot `--serve` under SSE abort | Zero state corruption; surviving slot matches golden output bitwise | `TBD` | `TBD` |

*(Optional supplementary checks such as AIME or Codeforces problems may be included strictly as a non-lobotomization sanity check, never as a headline benchmark table.)*

---

## 5. Built-In Harnesses & Reproduction Commands

Available harnesses verified at `code/CI snapshot @ 3db2df4`:

- **`bin/basalt-bench`** (`src/program/bench_{main,options,report,sessions}.cpp`, `data/bench/`): decode fixtures `-t conv,struct,prose[,grammar]`, prefill depths `-p LIST`, repetitions `-r N`, `--spec N` (`--spec 0` plain AR), `--seed N`, `-o md|json`, `--hardware`, `--quality FILE [--smoke]`, and `--kld [N] --kld-base FILE [--kld-t T]`.
- **`tools/gauntlet_ab_bench.py`**: stdlib-only paired ABBA server harness with process-tree cleanup, KLD collection, and fail-closed `--ar-specdec-check`.
- **Verification & soak scripts:** `tools/ppl_gate.py`, `tools/serve_soak.py`, `tools/greedy_identity.py`, `tools/batch_identity.py`, `tools/chunk_window_agreement.py`, `tools/distribution_agreement.py`, `tools/forced_score_agreement.py`, `tools/qwen4_golden.py`, and `basalt connect <target> --check`.

```bash
# Hardware probe (no model required)
bin/basalt-bench --hardware

# Default lossless Ozaki-S3 prefill sweep (.basalt pack or any of the 7 Direct-HF directories)
bin/basalt-bench --model <MODEL.basalt_or_HF_DIR> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json

# Regime B opt-in lossy FP4 prefill arm (6 Ozaki-S3 architectures; visibly flags INFO purity=lossy)
bin/basalt-bench --model <MODEL.basalt_or_HF_DIR> --lossy-fp4-prefill -t conv,struct,prose -p 16384,32768,65536 -r 3 --seed 1 -o json

# Diagnostic W4A16 prefill control (qwen35 / qwen35moe; mutually exclusive with --lossy-fp4-prefill)
bin/basalt-bench --model <QWEN35_MODEL> --diag-w4a16-prefill -t conv,struct,prose -p 16384,32768 -r 3 --seed 1 -o json

# Paired ABBA harness (Stock vs. Elysium)
python3 tools/gauntlet_ab_bench.py --help

# Paired BF16 quality suite, wikitext-2 KLD gate & concurrent serving soak
bin/basalt-bench --model <MODEL> --quality <REF_BF16_FILE> --smoke
python3 tools/ppl_gate.py --model <MODEL> --architecture other --base <BASE.kld> --out <DIR> --chunks 20 --t 3
python3 tools/serve_soak.py http://127.0.0.1:8080 topics --secs 300 --streams 4

# Live 2-call wire verification (streaming pong + get_weather tool call)
bin/basalt connect claude --check
bin/basalt connect codex --check
bin/basalt connect opencode --check

# Host CPU MTP-1L micro-harness (requires BUILD_TESTING=ON and qwen35/qwen35moe)
build/cpu_mtp_drafter_test --bench-mtp
```
