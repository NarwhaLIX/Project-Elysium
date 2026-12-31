# Project Elysium Documentation

Project Elysium is a Blackwell-focused, lossless-first local LLM inference engine built on top of MIT-licensed **Basalt** (`v0.11.0`, commit `8799025`). Basalt provides the foundational C++/CUDA/Python engine pipework (`namespace basalt::*`, `include/basalt/`, `bin/basalt*`, `.basalt` packs, serving stack, web console framework, and upstream model adapters); Project Elysium adds zero-build release installers with EULA Attachment A bundled cuBLAS, local model discovery and 1-command agent hookup (`basalt models`, `basalt connect`), a chat-first 3-view web console with live precision switching, ratcheted lossless-purity CI, direct multi-shard Hugging Face `.safetensors` loading across `7` architectures, `Ozaki-FP4 (S=3)` exact prefill across `6` NVFP4 architectures, pure-FP32 GDN prefill, speculative-decoding and sampling upgrades, hybrid VRAM/RAM/SSD MoE offloading, and a zero-VRAM host-DDR5 MTP-1L drafter.

> [!NOTE]
> **Status (`code/CI snapshot @ 3db2df4`):** Core Waves E0–E3, Epilogue PR-1/PR-2, Gauntlet G1–G7 (`g2-fix`/`g3-fix`/`g4c`/`g4d`/`E1`), Direct-HF S1a–S3b (`PS-Fix1`/`PS-Fix2`), PrePod (`00ec654`), UX-1..UX-4, and CI-1 (`3db2df4`) are complete. Verified 13-model RTX 5090 benchmark receipts (`Stock 8799025` vs. `Elysium 00ec654`) are published in [Benchmarks](benchmarks.md); paired Windows 11 RTX 5070 Ti `3db2df4` ABBA runs remain pending.

## Documentation Map

| Guide | What It Covers |
| :--- | :--- |
| [Adapters & Model Support Matrix](adapters-and-models.md) | Honest upfront 11-model ground truth across all `11` registered architecture IDs (`10` `src/models/` directories): `7` Direct-HF families, `6` `Ozaki-S3` NVFP4 archs, `3` RLS-active archs, `.basalt`-only paths, and explicitly absent adapters/formats. |
| [Architecture & Shipped Moats](architecture-and-moats.md) | Deep technical reference for every E0–E3, Gauntlet, Direct-HF, UX, and packaging/CI addition with exact file paths, symbols, kernels, constants, and flags — plus separate sections for all `10` unwired helpers, removals, Phase-2 backlog, and the killed graveyard. |
| [What We Did (Commit Log)](what-we-did.md) | Commit-by-commit history of all `44` commits in `8799025..3db2df4` from root import `8799025` through `E0–E3 → PR-1/PR-2 → G1–G7 → S1a–S3b → PS-Fix1/2 → PrePod → UX-1..UX-4 → CI-1` and dead-ends/removals. |
| [Benchmarks](benchmarks.md) | Verified 13-model RTX 5090 receipts (`Stock 8799025` vs. `Elysium 00ec654`) across exactness (L1/L2), controlled ABBA throughput & energy (L4), systems exactness & agentic reliability (L3/L5), candid regression disclosures, hardware headers, and reproduction commands for `bin/basalt-bench`, `tools/gauntlet_ab_bench.py`, `tools/ppl_gate.py`, `tools/serve_soak.py`, and `basalt connect --check`. |
| [Verification & CI](verification-and-ci.md) | All `35` Elysium CTest targets (`21` `cpu` + `14` `gpu`) in `cmake/tests_elysium.cmake`, `check_lossless_purity.py` ratchet (`44` `expf` files, `2` frozen scalar transcendental sites), `check_graveyard_blocklist.py`, Python tests, all `9` Node web UI suites, `tools/run_sanitizer.sh`, Linux ASan/UBSan/TSan CI (`51` pure-host CPU targets), and truthful fail-closed `/health` purity (`INFO purity=`). |
| [Building & CLI](building-and-cli.md) | Zero-build prebuilt release packaging (`package_release.py --bundle-cublas-dir`, `install.ps1`/`install.sh`, `START-HERE.bat`/`start-here.sh`), Blackwell `sm_120`/`sm_121` source builds, `basalt models`/`basalt connect`/zero-arg `basalt serve --open`, all `10` Elysium CLI flags, the zero `ELYSIUM_*` env-var rule, and `7` Direct-HF vs `.basalt` loading paths. |
| [Upstream Attribution & Licensing](attribution.md) | Clean credit to MIT-licensed Basalt (`Copyright (c) 2026 Jesús Gulfo`) for the main C++/CUDA pipework, retained internal seams, modified adapter scope, removed upstream branding/assets, and third-party license summary (`LICENSE`, `18` notices in `THIRD_PARTY_LICENSES` including NVIDIA CUDA Toolkit EULA Attachment A). |

## Core Principles

1. **Lossless by default & truthful purity:** New precision-trading flags must carry the `lossy-` prefix, default OFF (`f32` for `--lossy-cpu-act-quant`), emit a startup warning, populate `INFO lossy=...`, and flip `/health`'s `lossless_certified` to `false`. Separate `INFO purity=certified|lossy-kv|unverified-upstream|lossy` (`protocol.cpp:577-583`) ensures only `qwen35`/`qwen35moe` on native FP16 KV with zero active lossy flags certifies (candidly disclosing `2` frozen upstream `8799025` scalar transcendental sites: `moe_ffn.cu:48,159` and `gqa_prompt_common.cuh:35`), while quantized `--kv` emits `lossy-kv` and the other `9` architectures emit `unverified-upstream` by default.
2. **Mechanical verification:** Purity rules (`44` `expf` allowlist files, `2` `fast_math` CMake files) and `18` killed dead-end identifiers are enforced by CI linters (`tools/check_lossless_purity.py`, `tools/check_graveyard_blocklist.py`), `35` Elysium CTests (`21` `cpu` + `14` `gpu`), `51` pure-host Linux sanitizer targets (`45` unconditional + `6` gated), `9` Node web UI suites, and the 4-tool GPU `compute-sanitizer` guard-band script.
3. **Upfront honesty on scope:** `7` architectures support direct text-only pre-quantized HF `.safetensors` loading, `6` NVFP4 architectures run `Ozaki-FP4 (S=3)` exact prefill (dense `museglimmer` remains on upstream `fp4_dense`), `3` architectures run `RLS_ExactC_v05` (`qwen35moe`, `gemma4`, `qwen4exp`), and `10` built/tested helpers remain explicitly documented as unwired.
4. **Receipt-backed performance claims only:** Every published throughput, energy, latency, KLD, SQNR, and perplexity figure in [Benchmarks](benchmarks.md) is backed directly by SHA-256-verified raw JSON receipts, with regressions and compute-bound trade-offs disclosed alongside wins; unmeasured hardware suites (such as paired Windows 11 RTX 5070 Ti `3db2df4` ABBA) remain explicitly blank (`—`).

## Related Engine Reference

The retained technical reference documents inherited from upstream Basalt cover shared runtime subsystems:

- Engine overview: [About](../about.md)
- Installing, building & platforms: [Install](../install.md), [Building](../building.md), [Platforms](../platforms.md), [Arm64 / GB10](../arm64.md)
- Serving & APIs: [Running](../running.md), [API](../api.md), [Web Console](../console.md), [Metrics](../metrics.md)
- Configuration: [Configuration Index](../configuration/index.md), [GPUs](../configuration/gpus.md), [Diagnostics & Env Vars](../configuration/diagnostics.md), [Sampling](../configuration/sampling.md)
- Formats & upstream model guides: [`.basalt` Model File](../model-file.md), [Models Index](../models/index.md), [Legacy Precision Notes](../precision/index.md)
- Internals: [Adding a Model](../architecture/adding-a-model.md), [Batching](../architecture/batching.md), [Serving Architecture](../architecture/serving.md), [Multi-GPU](../architecture/multi-gpu.md)
