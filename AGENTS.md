# AGENTS.md

Project Elysium is a lossless-first local inference engine built on MIT-licensed **Basalt**'s C++/CUDA pipework for NVIDIA Blackwell (`sm_120`, and `sm_121` on integrated Arm64 Blackwell) on Linux and Windows. Engine code lives in `src/` and `include/`, model adapters in `src/models/<model>/`, Python serving and web console in `serve/`, and Elysium documentation in `docs/elysium/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) applies to coding agents in full. The rules below highlight the critical constraints for automated work:

- **Preserve the credited upstream seam.** Do not rename `namespace basalt`, `include/basalt/`, `bin/basalt*`, `.basalt`, `basalt_config.json`, or allowlisted `BASALT_*` identifiers.
- **Zero `ELYSIUM_*` env vars & ratcheted purity.** Never introduce `ELYSIUM_*` environment variables, new `--use_fast_math` flags, new `__expf` calls, or non-`lossy-` precision-trading flags. New `lossy-*` flags must default OFF and propagate to `/health` (`serve/purity.py`).
- **Run mechanical gates before reporting done.** Run `tools/check_lossless_purity.py`, `tools/check_graveyard_blocklist.py`, `tools/check_file_lines.py`, `tools/check_platform_boundary.sh`, `tools/check_stderr_logging.sh`, `tools/check_cu_includes.sh`, `tools/check_model_layering.sh`, and relevant pytest/CTest suites (`tools/test_elysium_linters.py`, `serve/tests/test_purity.py`). Never resurrect symbols blocked by `tools/check_graveyard_blocklist.py`.
- **Read source before stating facts.** Verify paths, symbols, flags, and adapter coverage directly in code. Distinguish clearly between `SHIPPED & WIRED`, `PARTIAL` / `UNWIRED HELPER`, `REMOVED`, and `NOT IN REPO`.
- **Zero non-benchmarked numbers.** Never write `tok/s`, `GB/s`, latency, speedup, compression, or accuracy numbers unless backed by reproducible run artifacts tied to exact candidate and baseline revisions. Leave benchmark tables blank (`—` / `TBD`).
- **Honest `main @ d7d6638` caveats.** Lazy NVFP4 CPU MTP caching was removed as an ABBA loser before committing `d7d6638`; GPU `CertifiedQ8LmHead`, `SuffixDrafter::{index_workspace_file, propose_copy_field_pinned}`, `DICE`/pre-draw helpers, `Guard::is_unitary_mask64`, `select_root_lookahead_rows`, and `coupled_imc_bus_cap` have no live `src/` callers; Stage E3 and Phase-2 items are absent.
- **Design end state first & stay minimal.** Reuse existing shared logic before adding new seams, and do not write unsolicited helper tools.
- **Git safety.** Never amend or force-push shared branches, and never commit, push, or publish to any remote without explicit user approval. Fill `.github/PULL_REQUEST_TEMPLATE.md` in full when writing PR descriptions.
