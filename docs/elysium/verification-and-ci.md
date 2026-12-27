# Verification & CI

Project Elysium pairs unit/parity CTest targets with ratcheted static linters, pure-host Linux sanitizers, a 4-tool GPU `compute-sanitizer` guard-band harness, and a fail-closed runtime `/health` purity badge.

## 1. Elysium CTest Targets (`cmake/tests_elysium.cmake` — `16` Total)

### `cpu` Label (`6` Targets)

| Target | Source File | Timeout | What It Covers |
| :--- | :--- | :---: | :--- |
| `safetensors_reader_test` | `tests/core/safetensors_reader_test.cpp` | `120s` | Multi-shard `SafetensorsDir`, `QuantManifest`, FP64-matching FP8/BF16/GDN transforms, `SafetensorsExpertSource`. |
| `unitary_grammar_dualsam_test` | `tests/spec/unitary_grammar_dualsam_test.cpp` | `120s` | Unitary grammar `forced_mask` (`unitary_in`, `is_unitary_mask64`), `DualFormSAM` suffix drafter APIs, `DICE` / pre-draw `q_max` helpers. |
| `nvfp4_f32_avx2_test` | `tests/kernels/cpu/nvfp4_f32_avx2_test.cpp` | `120s` | Lossless FP32 AVX2 `NVFP4_SPLIT` (type `47`) and GGML `NVFP4` (type `40`) kernels plus opt-in `q8` outlier bypass. |
| `leaf_shedding_mc_test` | `tests/spec/leaf_shedding_mc_test.cpp` | `120s` | `W6-02b` SSD-only leaf shedding, `parent_preserved_accept`, `sort_ssd_misses`, `SpecQuarantineRing`, `select_root_lookahead_rows`. |
| `elysium_tier_policy_test` | `tests/core/elysium_tier_policy_test.cpp` | `60s` | `kBusShareMin = 0.0f`, `coupled_imc_*` helpers, `ServeAdmissionGuard` (`--min-expert-slots`, `--max-itl-ms`). |
| `rls_cache_policy_test` | `tests/core/rls_cache_policy_test.cpp` | `60s` | `RLS_ExactC_v05` multi-decay Joseph-form PSD covariance, admission hysteresis, and Belady Shield. |

### `gpu` Label (`10` Targets, `SKIP_RETURN_CODE 77`)

| Target | Source File | Build Gate | Timeout |
| :--- | :--- | :--- | :---: |
| `nvfp4_split_ozaki_parity` | `tests/kernels/nvfp4_split_ozaki_parity.cu` | `BASALT_CUDA_ARCH_A` | `300s` |
| `gdn_prompt_fp32_parity` | `tests/kernels/gdn_prompt_fp32_parity.cu` | — | `300s` |
| `gumbel_specla_parity` | `tests/kernels/gumbel_specla_parity.cu` | — | `300s` |
| `certified_q8_vhead_parity` | `tests/kernels/certified_q8_vhead_parity.cu` | — | `300s` |
| `expert_tier_alias_test` | `tests/core/expert_tier_alias_test.cpp` | — | `180s` |
| `expert_tier_direct_staging_test` | `tests/core/expert_tier_direct_staging_test.cpp` | — | `180s` |
| `loader_coalesce_preload_test` | `tests/core/loader_coalesce_preload_test.cpp` | — | `300s` |
| `layer_outer_prefill_parity` | `tests/dense/layer_outer_prefill_parity.cpp` | `qwen35` or `qwen35moe` | `300s` |
| `cublas_dec_capture_test` | `tests/dense/cublas_dec_capture_test.cpp` | `qwen35` or `qwen35moe` (`CUDA_MODULE_LOADING=LAZY`) | `300s` |
| `cpu_mtp_drafter_test` | `tests/dense/cpu_mtp_drafter_test.cpp` | `qwen35` or `qwen35moe` | `300s` |

Run CPU tests locally:

```bash
ctest --test-dir build -L cpu -LE avx512 --output-on-failure
```

## 2. Ratcheted Lossless-Purity Linter (`tools/check_lossless_purity.py`)

Runs in the CI `lint` job against the frozen baseline allowlist `tools/lossless_purity.allow` (captured at upstream import `8799025`). Counts may **only decrease**; adding any violation fails CI:

| Category | Frozen Baseline Count (`tools/lossless_purity.allow`) | Rule |
| :--- | :---: | :--- |
| `fast_math` | `2` CMake files (`3` hits: `cmake/core_libs.cmake` ×1, `cmake/cpu_prefill_libs.cmake` ×2) | Zero new `--use_fast_math` flags allowed. |
| `expf` | `51` upstream CUDA files | Zero new `__expf` sites allowed in comment-stripped CUDA/headers. |
| `env_read` | `7` upstream `BASALT_*` reads | Zero `ELYSIUM_*` env vars permitted; zero new `BASALT_*` env reads. |
| `env_std` | `17` standard system/CUDA/terminal vars | Allowlisted OS/CUDA variables only. |
| `env_passthrough` | `2` files (`serve/engine/lifeline.py`, `serve/engine/vision.py`) | Child-process env pass-through. |
| `env_platform_dyn` | `1` file (`src/platform/dynlib.cpp`) | `ProgramFiles` / `ProgramFiles(x86)` lookup. |
| `upstream_flag` | `25` upstream Basalt flags | Exempt from the new-Elysium `lossy-` prefix rule. All new precision-trading flags must start with `lossy-` and default OFF. |

## 3. Graveyard Blocklist Linter (`tools/check_graveyard_blocklist.py`)

Scans comment-stripped `src/`, `include/`, and `tools/` in CI `lint` and fails if any of the `18` permanently killed symbols reappear (`scl4_lut`, `e8p_2bit`, `d4_3p0b`, `qtip_3b`, `huff_fp8`, `slab8_lru`, `elnc_perm`, `direct_storage_moe`, `fsctl_duplicate_extents`, `cuDeviceGraphMemTrim`, `grammar_fast_forward`, `laplace_che`, `hawkes_core`, `unimodal_phi`, `online_lp_polytope`, `sarathi_128_offload`, `page0_touch_probe`, `cache_biased_coupling`).

## 4. Python Tests & Additional CI Checks

- `serve/tests/test_purity.py` — tests fail-closed `/health` and `/api/health` purity fields (`lossless_certified`, `active_lossy_flags`).
- `tools/test_elysium_linters.py` — tests `check_lossless_purity.py` and `check_graveyard_blocklist.py` enforcement.
- `tests/program/flag_table_test.py` — validates `data/flags.toml` invariants (alongside `tools/flags/gen.py --check`).
- Retained upstream CI gates in `.github/workflows/ci.yml`: `actionlint`, `check_platform_boundary.sh`, `check_stderr_logging.sh`, `check_cu_includes.sh`, `check_model_layering.sh`, `check_file_lines.py`, `check_isa_isolation.py build`, `pytest -n auto --dist worksteal -q`, and Node web UI tests (`test_web_{logs,monitor,config}.cjs`).

## 5. Sanitizers

### Pure-Host Linux CI (`linux-sanitizers`)
Runs in `.github/workflows/ci.yml` strictly via C/CXX flags across `34` pure-host CPU targets (`-DBASALT_MODELS=qwen35moe`):
- AddressSanitizer + UndefinedBehaviorSanitizer (with leak detection)
- ThreadSanitizer (executed under `setarch -R`)

### Manual 4-Tool GPU Sanitizer (`tools/run_sanitizer.sh`)
Not executed on hosted CI runners. On a Blackwell GPU host:
1. Runs `red_control` (`--red-control`, `--band-control`, and clean control) to prove sanitizer attachment and the `64 KiB` `--padding` byte-granular guard band.
2. Runs `memcheck`, `racecheck`, `initcheck`, and `synccheck` (`--all-tools` default; `--memcheck-only` narrows to `memcheck`).

## 6. Runtime Fail-Closed `/health` Purity Badge

- `src/program/serve/protocol.cpp` and `src/program/engine_session.cpp` always emit `INFO lossy=...` (`lossy=none` when no lossy flag is active).
- `serve/purity.py` (`purity_fields`, `health_payload`) exposes `lossless_certified` (strictly fail-closed: missing or unparseable `INFO lossy=` stays uncertified) and `active_lossy_flags` on `/health` and `/api/health`.
- `serve/web/topbar.js` + `serve/web/config.css` render an amber `UNVERIFIED PURITY` badge or red `LOSSY: ...` badge whenever `lossless_certified` is false.

## 7. Build Status (`main @ d7d6638`)

The Linux GCC 13 `-Werror` and `moe_tile.cu` reverse-link CI fixes (`6f9e967`) are merged on `main` ahead of Wave E2b (`d7d6638`).
