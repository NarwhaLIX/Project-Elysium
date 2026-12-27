# Benchmarks (Blank — Awaiting Verified Runs)

> [!IMPORTANT]
> **All measurement cells below are intentionally blank (`—` / `TBD`).** Project Elysium publishes zero performance, bandwidth, latency, speedup, memory-saving, compression, perplexity, or KLD numbers until captured directly from verified, reproducible runs on clean commits.

## Required Run Metadata Header

Record every row alongside the JSON output of `bin/basalt-bench --hardware` and `-o json`:

| Field | Value |
| :--- | :--- |
| Commit SHA & Branch | — |
| Build Flags (`CMAKE_BUILD_TYPE`, `BASALT_MODELS`, `PEER_*`) | — |
| GPU Model(s), VRAM, Enforced Power Limit, Clocks | — |
| NVIDIA Driver & CUDA Toolkit | — |
| CPU, System RAM (channels/speed), Storage / NVMe | — |
| OS & Compiler | — |
| Model Path & Format (`.basalt` vs HF `.safetensors` + quant) | — |
| Engine Args & Active Lossy Flags (`lossy=none` expected) | — |
| `/health` `lossless_certified` | — |

## 1. Decode & Speculative Decoding (`bin/basalt-bench`)

| Hardware | Model & Format | Mode (`--spec 0` vs Default Lossless vs Opt-In Lossy) | Context Depth | `conv` (`tok/s`) | `struct` (`tok/s`) | `prose` (`tok/s`) | `grammar` (`tok/s`) | Weighted `decode_tps` | `accept %` | Avg `draft len` | `ms/window` | Lossy Flags |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| — | `qwen35moe` (HF `.safetensors`) | `--spec 0` (baseline) | — | — | — | — | — | — | — | — | — | `none` |
| — | `qwen35moe` (HF `.safetensors`) | default lossless SpecDec | — | — | — | — | — | — | — | — | — | `none` |
| — | `qwen35` (HF `.safetensors`) | default lossless SpecDec | — | — | — | — | — | — | — | — | — | `none` |
| — | `qwen4exp` (`.basalt`) | default lossless SpecDec | — | — | — | — | — | — | — | — | — | `none` |

## 2. Prefill & Offload Tiering (`bin/basalt-bench`)

| Hardware | Model & Offload Tier (GPU-only / VRAM+RAM / VRAM+RAM+SSD) | `prefill_4k_tps` | `prefill_16k_tps` | `prefill_32k_tps` | `prefill_64k_tps` | `prefill_128k_tps` | Peak VRAM | Peak Host RAM | Lossy Flags |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| — | `qwen35moe` (—) | — | — | — | — | — | — | — | `none` |
| — | `qwen35` (—) | — | — | — | — | — | — | — | `none` |
| — | `qwen4exp` (—) | — | — | — | — | — | — | — | `none` |

## 3. Quality, Identity & Lossless Purity (`--quality`, `ppl_gate.py`)

| Model & Quant | Reference | `KLD` | `Top-1 %` | `PPL` | `AR == SpecDec` Identity | `lossless_certified` (`/health`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| — | — | — | — | — | — | — |

## 4. Concurrent Serving Soak (`tools/serve_soak.py`)

| Hardware | Model & `--max-running` | `--min-expert-slots` / `--max-itl-ms` | Duration | Streams | Throughput | Errors / Timeouts |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| — | — | — | — | — | — | — |

## 5. Host CPU MTP-1L Micro-Harness (`cpu_mtp_drafter_test --bench-mtp`)

| CPU & RAM | MTP Weight Format | Cold Chain | Warm Step | `score_draft_logits_1d` | VRAM Delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| — | Native BF16 | — | — | — | — |

## Harnesses & Reproduction Commands

Available harnesses verified in `main @ d7d6638`:

- **`bin/basalt-bench`** (`src/program/bench_{main,options,report,sessions}.cpp`, `data/bench/`): decode fixtures `-t conv,struct,prose[,grammar]` (run in order; `grammar` is opt-in under a JSON-object schema with `--grammar on`), prefill depths `-p LIST`, repetitions `-r N` (`N > 1` reports mean ± stddev with cold first rep), `--spec N` (`--spec 0` plain baseline), `--seed N`, `-o md|json`, `--hardware`, `--quality FILE [--smoke] [--quality-top K] [--quality-role assistant|other|all] [--quality-max-context N] [--quality-boot B]`, and `--kld [N] --kld-base FILE [--kld-t T]`.
- **Per-model fixture subdirs** under `data/bench/` exist for `deepseek41`, `ernie55`, `gemma4`, `glm5-next`, `hy4flash`, `inkling2`, `mistral5`, and `museglimmer`.
- **Additional verification scripts in `tools/`:** `serve_soak.py`, `greedy_identity.py`, `batch_identity.py`, `chunk_window_agreement.py`, `distribution_agreement.py`, `forced_score_agreement.py`, `qwen4_golden.py`, `mistral5_{long,vision}_gate.py`, and `check_benchmarks.py`.

```bash
# Hardware probe (no model required)
bin/basalt-bench --hardware

# Standard decode + prefill sweep (default lossless SpecDec vs --spec 0 baseline)
bin/basalt-bench --model <PATH_TO_BASALT_OR_HF_SAFETENSORS_DIR> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json
bin/basalt-bench --model <PATH_TO_MODEL> --spec 0 -t conv,struct,prose -r 3 --seed 1 -o json

# Paired BF16 quality suite & wikitext-2 KLD gate
bin/basalt-bench --model <PATH_TO_MODEL> --quality <REF_BF16_FILE> --smoke
python3 tools/ppl_gate.py --model <PATH_TO_MODEL> --architecture other --base <BASE.kld> --out <DIR> --chunks 20 --t 3

# Concurrent serving soak
python3 tools/serve_soak.py http://127.0.0.1:8080 topics --secs 300 --streams 4

# Host CPU MTP-1L micro-harness (requires BUILD_TESTING=ON and qwen35/qwen35moe)
build/cpu_mtp_drafter_test --bench-mtp
```
