# Project Elysium Documentation

Project Elysium is a Blackwell-focused, lossless-first local LLM inference engine built on top of MIT-licensed **Basalt** (`v0.11.0`, commit `8799025`). Basalt provides the foundational C++/CUDA/Python engine pipework (`namespace basalt::*`, `include/basalt/`, `bin/basalt*`, `.basalt` packs, serving stack, web console framework, and upstream model adapters); Project Elysium adds ratcheted lossless-purity CI, direct multi-shard Hugging Face `.safetensors` loading, exact arithmetic kernels, speculative-decoding and sampling upgrades, hybrid VRAM/RAM/SSD MoE offloading, and a zero-VRAM host-DDR5 MTP-1L drafter.

> [!NOTE]
> **Status (`main @ d7d6638`):** Stage 2 ("3-Layer", Wave E2b) is complete on `main @ d7d6638` (including the Linux GCC 13 CI fix `6f9e967`). All benchmark tables are intentionally blank until verified runs are captured and published.

## Documentation Map

| Guide | What It Covers |
| :--- | :--- |
| [Adapters & Model Support Matrix](adapters-and-models.md) | Honest upfront coverage across all `11` registered architecture IDs (`10` `src/models/` directories), upstream `.basalt`-only vs Elysium-accelerated paths, and explicitly absent adapters/formats. |
| [Architecture & Shipped Moats](architecture-and-moats.md) | Deep technical reference for every E0–E2b moat with exact file paths, symbols, kernels, constants, and flags — plus separate sections for unwired helpers, the ABBA-loser removal, Stage E3, Phase-2 backlog, and the killed graveyard. |
| [What We Did (Commit Log)](what-we-did.md) | Commit-by-commit history from root import `8799025` through `E0 → E1a → E1b → E2a → E2a-Hardening → 6f9e967 → E2b (d7d6638)` and dead-ends/removals. |
| [Benchmarks (Blank Templates)](benchmarks.md) | Blank/TBD benchmark tables, required hardware/software metadata headers, harness axes, metrics, and exact reproduction commands for `bin/basalt-bench`, `tools/ppl_gate.py`, and `tools/serve_soak.py`. |
| [Verification & CI](verification-and-ci.md) | The `16` CTest targets (`6` `cpu` + `10` `gpu`) in `cmake/tests_elysium.cmake`, `check_lossless_purity.py` + baseline allowlist counts, `check_graveyard_blocklist.py`, Python tests, `tools/run_sanitizer.sh`, Linux ASan/UBSan/TSan CI, and the fail-closed `/health` purity badge. |
| [Building & CLI](building-and-cli.md) | Blackwell `sm_120`/`sm_121` primary target, CUDA `>= 13.0`, driver `>= 580`, Ada/Ampere peer-only caveat, CMake/Ninja/MSVC/Docker builds, all `7` new Elysium CLI flags, the zero `ELYSIUM_*` env-var rule, upstream `BASALT_*` env allowlist, and `.safetensors` vs `.basalt` loading. |
| [Upstream Attribution & Licensing](attribution.md) | Clean credit to MIT-licensed Basalt (`Copyright (c) 2026 Jesús Gulfo`) for the main C++/CUDA pipework, retained internal seams, removed upstream branding/assets, and third-party license summary (`LICENSE`, `THIRD_PARTY_LICENSES`). |

## Core Principles

1. **Lossless by default:** New precision-trading flags must carry the `lossy-` prefix, default OFF (`f32` for `--lossy-cpu-act-quant`), emit a startup warning, populate `INFO lossy=...`, and flip the `/health` purity badge off certified lossless state.
2. **Mechanical verification:** Purity rules and killed dead-end identifiers are enforced by CI linters (`tools/check_lossless_purity.py`, `tools/check_graveyard_blocklist.py`), pure-host Linux sanitizers, and a 4-tool GPU `compute-sanitizer` guard-band script.
3. **Upfront honesty on scope:** Only `src/models/qwen35/` (`qwen35moe` and dense `qwen35`) has Elysium-specific adapter code today. The other `9` model directories remain untouched upstream Basalt `.basalt` adapters, inheriting shared infrastructure only where they link it.
4. **Zero unverified performance claims:** No tok/s, GB/s, latency/ms, speedup multipliers, compression ratios, or unbenchmarked accuracy/PPL numbers appear in Project Elysium documentation until produced by a reproducible harness run.

## Related Engine Reference

The retained technical reference documents inherited from upstream Basalt cover shared runtime subsystems:

- Engine overview: [About](../about.md)
- Building & platforms: [Building](../building.md), [Platforms](../platforms.md), [Arm64 / GB10](../arm64.md), [Install from Source](../install.md)
- Serving & APIs: [Running](../running.md), [API](../api.md), [Web Console](../console.md), [Metrics](../metrics.md)
- Configuration: [Configuration Index](../configuration/index.md), [GPUs](../configuration/gpus.md), [Diagnostics & Env Vars](../configuration/diagnostics.md), [Sampling](../configuration/sampling.md)
- Formats & upstream model guides: [`.basalt` Model File](../model-file.md), [Models Index](../models/index.md), [Legacy Precision Notes](../precision/index.md)
- Internals: [Adding a Model](../architecture/adding-a-model.md), [Batching](../architecture/batching.md), [Serving Architecture](../architecture/serving.md), [Multi-GPU](../architecture/multi-gpu.md)
