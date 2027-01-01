# Contributing to Project Elysium

Project Elysium is a lossless-first local inference engine built on MIT-licensed **Basalt**'s C++/CUDA pipework for NVIDIA Blackwell GPUs. The rules below keep the engine exact, verifiable, and maintainable.

## Scope & Platform Boundaries

- **CUDA on Blackwell only (`sm_120`, and `sm_121` on integrated Arm64 Blackwell).** No ROCm/HIP, AMD, Intel/SYCL/oneAPI, Apple/Metal, or CPU-only main backend. Older NVIDIA cards (Ada, Ampere) are accepted solely as optional peer expert-tier cards behind default-OFF build options (`-DPEER_ADA=ON`, `-DPEER_AMPERE=ON`).
- **Linux and Windows, x64 and Arm64, are all supported.** Keep engine code outside `src/platform/` and `include/basalt/platform/` free of raw OS calls and platform macros (`tools/check_platform_boundary.sh`). See [platforms](docs/platforms.md).
- **Structured stderr logging.** Engine stderr lines go through `include/basalt/log.hpp` (`basalt::log::info`, `warn`, `error`); `tools/check_stderr_logging.sh` enforces this.
- **No run wrappers shipped.** Execution, serving, benchmarking, and conversion run through the compiled binaries (`bin/basalt*`). Repository checks under `tools/` may be scripts.
- **No slow `.cu` translation units.** Keep each `.cu` focused and do not include one `.cu` from another (`tools/check_cu_includes.sh` / `tools/cu_includes.allow`).
- **Model layering.** Shared engine code interacts with models through adapter interfaces; model-specific code stays under `src/models/<model>` (`tools/check_model_layering.sh`). See [adding a model](docs/architecture/adding-a-model.md).
- **Internal upstream seam preserved.** Do not rename `namespace basalt`, `include/basalt/`, `bin/basalt*`, `.basalt`, or allowlisted `BASALT_*` symbols without a coordinated migration plan.

## Lossless Purity & Graveyard Rules (CI-Enforced)

- **Zero new precision debt.** `tools/check_lossless_purity.py` ratchets `tools/lossless_purity.allow` strictly downward:
  - Zero new `--use_fast_math` flags (baseline frozen at 2 CMake files / 3 hits).
  - Zero new CUDA `__expf` calls (baseline frozen at 44 CUDA files).
  - **Zero `ELYSIUM_*` environment variables** (forbidden anywhere in production code).
  - Zero new `BASALT_*` or unallowlisted env-var reads (baseline frozen at 7 `BASALT_*` reads).
  - Every new precision-trading CLI flag must carry the `lossy-` prefix, default to OFF (or `f32`), emit a warning, and populate `INFO lossy=...` so `/health` fails closed (`serve/purity.py`).
- **Graveyard blocklist.** `tools/check_graveyard_blocklist.py` blocks resurrection of 18 permanently killed symbol directions across `src/`, `include/`, and `tools/`.
- **Sanitizers.** Pure-host changes must pass the Linux `ASan` + `UBSan` + `TSan` CI job (`linux-sanitizers` in `.github/workflows/ci.yml`). New or modified GPU kernels should be run through `tools/run_sanitizer.sh --all-tools` (guard-band `memcheck`, `racecheck`, `initcheck`, `synccheck`) when Blackwell hardware is available.

## Evidence & Honesty Requirements

Every non-trivial change should include verifiable evidence matching what it touches:

1. **Parity test:** Compare new/changed kernels against both the replaced kernel and a double-precision CPU reference, including batch/window-width and token-position invariance. Note explicitly whether GPU parity tests ran or exited with `SKIP_RETURN_CODE 77`.
2. **Quality check:** For changed numerics, run the paired BF16 quality suite (`bin/basalt-bench --quality`) or `tools/ppl_gate.py` against a baseline revision, attaching exact commands, revisions, reference checksums, and raw output.
3. **Benchmark hygiene:**
   - **Never commit non-benchmarked numbers.** Do not invent or carry over unverified `tok/s`, `GB/s`, latency, speedup, compression, or accuracy figures in docs, READMEs, or PRs.
   - Measure A/B changes via same-session ABBA runs with pinned expert tiers and explicit GPU power limits.
   - Report cold first runs and attach raw JSON output (`bin/basalt-bench -o json`).
4. **Honest status labeling:** Clearly distinguish `SHIPPED & WIRED` runtime paths from `UNWIRED HELPER` code, `REMOVED` experiments, and unimplemented plans.

## Commits, Pull Requests & Docs

- Use small, logical commits with `area: what it does` titles. Each commit must build. Never amend or force-push shared branches.
- Keep adapted third-party license headers intact, and credit ported/adapted work with `Co-Authored-By` trailers.
- Fill out `.github/PULL_REQUEST_TEMPLATE.md` in full (write `n/a` and the reason for untouched sections).
- Pull request automation (`tools/pr_policy.py`) caps open non-exempt PRs at **5 per author** and closes PRs carrying `rebase-needed` or `needs-evidence` for **72 hours** without a new commit.
- Run local linters before opening a PR:
  - `python3 tools/check_lossless_purity.py`
  - `python3 tools/check_graveyard_blocklist.py`
  - `python3 tools/check_file_lines.py`
  - `python3 -m pytest tools/test_elysium_linters.py serve/tests/test_purity.py -q`
  - `bash tools/check_platform_boundary.sh && bash tools/check_stderr_logging.sh && bash tools/check_cu_includes.sh && bash tools/check_model_layering.sh`
- Keep source files within `tools/check_file_lines.py` limits and keep documentation concise, stateless, and free of dead links.

## License & Attribution

Project Elysium is licensed under the Apache License, Version 2.0, and built on **Basalt** (MIT, `Copyright (c) 2026 Jesús Gulfo`), which includes code from **Strata** (MIT, `Copyright (c) 2026 Niko1221 and the Strata contributors`) and other third-party projects. By contributing, you agree your contribution is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE), [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES), and [docs/elysium/attribution.md](docs/elysium/attribution.md).
