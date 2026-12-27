<!--
One topic per pull request. State what changed and the evidence for it.
Read CONTRIBUTING.md first.
Write "n/a" and the reason for a section this change does not touch.
-->

## What this changes

<!-- Describe the behaviour before and after. Name the model or subsystem. -->

## Why

<!-- The bug, failure, correctness issue, or engineering goal. Link the issue if there is one. -->

## Change type

- [ ] Kernel or CUDA (needs parity test and relevant sanitizer verification)
- [ ] Engine / runtime code (needs unit/CTest verification and adapter impact noted)
- [ ] Changed numerics (must preserve lossless-first purity or justify explicit opt-out flag)
- [ ] Python server, web UI, tools, or CI (needs tests)
- [ ] Docs only

## Verification and evidence

Fill the rows this change needs. For the rest write "n/a" and why. Do not include unbenchmarked performance claims.

| Check | Result |
| --- | --- |
| Lossless purity (`python tools/check_lossless_purity.py`) | |
| Graveyard blocklist (`python tools/check_graveyard_blocklist.py`) | |
| Parity / golden oracle test | |
| Sanitizers (ASan/UBSan/TSan or GPU sanitizer script) | |
| Benchmark harness (measured on stated hardware, or `n/a`) | |
| Docs updated (`docs/elysium/` or relevant reference page) | |

## Hardware / test conditions (if reporting measurements)

- Revision:
- Hardware (GPU, CPU, RAM, driver, CUDA):
- Command and flags:
- Notes:

## Tests run

<!-- Exact commands and results. If a test could not be run locally, state why. -->

## Not in this PR

<!-- Follow-ups split out of this change. -->

## Checklist

- [ ] Commits are scoped as `area: what it does`, and each commit builds cleanly.
- [ ] Zero new `ELYSIUM_*` environment variables introduced.
- [ ] Shared code stays model-agnostic; adapter scope is stated accurately (`qwen35moe` vs `qwen35` vs upstream `.basalt` adapters).
- [ ] `tools/check_lossless_purity.py` and `tools/check_graveyard_blocklist.py` pass without widening allowlists silently.
- [ ] No unbenchmarked performance numbers added to code comments, README, or docs.
- [ ] Upstream Basalt attribution and third-party license notices are preserved.
