# Project Elysium Documentation

Project Elysium is a Blackwell-focused, lossless-first local LLM inference engine built on top of MIT-licensed **Basalt** (`v0.11.0`, commit `8799025`). Basalt provides the foundational C++/CUDA/Python engine pipework (`namespace basalt::*`, `include/basalt/`, `bin/basalt*`, `.basalt` packs, serving stack, web console framework, and upstream model adapters); Project Elysium adds ratcheted lossless-purity CI, direct multi-shard Hugging Face `.safetensors` loading, exact arithmetic kernels, speculative-decoding and sampling upgrades, hybrid VRAM/RAM/SSD MoE offloading, and a zero-VRAM host-DDR5 MTP-1L drafter.

> [!NOTE]
> **Status (`main @ 61160e8`):** Stage 3 ("Windows WDDM / Dekker / Exact Core", Wave E3) is complete on `main @ 61160e8`. All 1v1 benchmark tables are intentionally blank until verified runs are captured and published.

## Documentation Map

| Guide | What It Covers |
| :--- | :--- |
| [Adapters & Model Support Matrix](adapters-and-models.md) | Honest upfront 11-model ground truth across all `11` registered architecture IDs (`10` `src/models/` directories), upstream `.basalt`-only vs Elysium-accelerated paths, and explicitly absent adapters/formats. |
| [Architecture & Shipped Moats](architecture-and-moats.md) | Deep technical reference for every E0–E3 moat with exact file paths, symbols, kernels, constants, and flags — plus separate sections for all `11` unwired helpers, the ABBA-loser removal, Phase-2 backlog, and the killed graveyard. |
| [What We Did (Commit Log)](what-we-did.md) | Commit-by-commit history from root import `8799025` through `E0 → E1a → E1b → E2a → E2a-Hardening → 6f9e967 → E2b (d7d6638) → Docs/Assets → E3 (61160e8)` and dead-ends/removals. |
| [Benchmarks (Blank Templates)](benchmarks.md) | Blank/TBD 1v1 benchmark tables, required hardware/software metadata headers, harness axes, metrics, and exact reproduction commands for `bin/basalt-bench`, `tools/ppl_gate.py`, and `tools/serve_soak.py`. |
| [Verification & CI](verification-and-ci.md) | The `19` CTest targets (`8` `cpu` + `11` `gpu`) in `cmake/tests_elysium.cmake`, `check_lossless_purity.py` ratchet (`8799025` baseline + `3` frozen scalar transcendental sites), `check_graveyard_blocklist.py`, Python tests, `tools/run_sanitizer.sh`, Linux ASan/UBSan/TSan CI (`38` pure-host CPU targets), and truthful fail-closed `/health` purity (`INFO purity=`). |
| [Building & CLI](building-and-cli.md) | Blackwell `sm_120`/`sm_121` primary target, CUDA `>= 13.0`, driver `>= 580`, Ada/Ampere peer-only caveat, CMake/Ninja/MSVC/Docker builds, all `8` Elysium CLI flags (with honest model scoping), the zero `ELYSIUM_*` env-var rule, upstream `BASALT_*` env allowlist, and `.safetensors` (CLI/dry-run until PR-2) vs `.basalt` loading. |
| [Upstream Attribution & Licensing](attribution.md) | Clean credit to MIT-licensed Basalt (`Copyright (c) 2026 Jesús Gulfo`) for the main C++/CUDA pipework, retained internal seams, removed upstream branding/assets, and third-party license summary (`LICENSE`, `THIRD_PARTY_LICENSES`). |

## Core Principles

1. **Lossless by default & truthful purity:** New precision-trading flags must carry the `lossy-` prefix, default OFF (`f32` for `--lossy-cpu-act-quant`), emit a startup warning, populate `INFO lossy=...`, and flip `/health`'s `lossless_certified` to `false`. Separate `INFO purity=certified|lossy-kv|unverified-upstream|lossy` ensures only `qwen35`/`qwen35moe` on native FP16 KV with zero active lossy flags certifies (candidly disclosing `3` frozen upstream `8799025` scalar transcendental sites), while quantized `--kv` emits `lossy-kv` and untouched upstream `8799025` archs emit `unverified-upstream`.
2. **Mechanical verification:** Purity rules and killed dead-end identifiers are enforced by CI linters (`tools/check_lossless_purity.py`, `tools/check_graveyard_blocklist.py`), pure-host Linux sanitizers (`38` CPU targets), and a 4-tool GPU `compute-sanitizer` guard-band script.
3. **Upfront honesty on scope:** Only `src/models/qwen35/` (`qwen35moe` and dense `qwen35`) carries the full Elysium adapter stack today (plus surgical PR-1 fixes in `glm5next/session.cpp` and `qwen4exp/flags.cpp`). Other adapters inherit shared runtime subsystems (`ExpertTier`, `DekkerRing` `ExpertPool`, `Loader`, `--serve`) only where linked and enabled.
4. **Zero unverified performance claims:** No tok/s, GB/s, latency/ms, speedup multipliers, compression ratios, or unbenchmarked accuracy/PPL numbers appear in Project Elysium documentation until produced by a reproducible harness run.

## Related Engine Reference

The retained technical reference documents inherited from upstream Basalt cover shared runtime subsystems:

- Engine overview: [About](../about.md)
- Building & platforms: [Building](../building.md), [Platforms](../platforms.md), [Arm64 / GB10](../arm64.md), [Install from Source](../install.md)
- Serving & APIs: [Running](../running.md), [API](../api.md), [Web Console](../console.md), [Metrics](../metrics.md)
- Configuration: [Configuration Index](../configuration/index.md), [GPUs](../configuration/gpus.md), [Diagnostics & Env Vars](../configuration/diagnostics.md), [Sampling](../configuration/sampling.md)
- Formats & upstream model guides: [`.basalt` Model File](../model-file.md), [Models Index](../models/index.md), [Legacy Precision Notes](../precision/index.md)
- Internals: [Adding a Model](../architecture/adding-a-model.md), [Batching](../architecture/batching.md), [Serving Architecture](../architecture/serving.md), [Multi-GPU](../architecture/multi-gpu.md)
