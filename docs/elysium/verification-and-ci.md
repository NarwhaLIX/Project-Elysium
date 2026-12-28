# Verification & CI

Project Elysium pairs unit/parity CTest targets with ratcheted static linters, pure-host Linux sanitizers, a 4-tool GPU `compute-sanitizer` guard-band harness, and truthful fail-closed runtime `/health` purity (`INFO purity=`).

## 1. Elysium CTest Targets (`cmake/tests_elysium.cmake` — `19` Total)

### `cpu` Label (`8` Targets; `4` Pure-Host Run in `linux-sanitizers`)

| Target | Source File | Pure-Host (`linux-sanitizers`) | Timeout | What It Covers |
| :--- | :--- | :---: | :---: | :--- |
| `safetensors_reader_test` | `tests/core/safetensors_reader_test.cpp` | No (links CUDA runtime) | `120s` | Multi-shard `SafetensorsDir` (incl. `u64`/`shard_size` bounds), `QuantManifest`, FP64-matching transforms, `SafetensorsExpertSource` slice bounds. |
| `unitary_grammar_dualsam_test` | `tests/spec/unitary_grammar_dualsam_test.cpp` | **Yes** | `120s` | Unitary grammar `forced_mask` (`unitary_in`, `is_unitary_mask64`), `DualFormSAM` suffix drafter APIs, `DICE` / pre-draw `q_max` helpers. |
| `nvfp4_f32_avx2_test` | `tests/kernels/cpu/nvfp4_f32_avx2_test.cpp` | **Yes** | `120s` | Lossless FP32 AVX2 `NVFP4_SPLIT` (type `47`) and GGML `NVFP4` (type `40`) kernels plus opt-in `q8` outlier bypass. |
| `leaf_shedding_mc_test` | `tests/spec/leaf_shedding_mc_test.cpp` | **Yes** | `120s` | `W6-02b` SSD-only leaf shedding, `parent_preserved_accept`, `sort_ssd_misses`, `SpecQuarantineRing`, `select_root_lookahead_rows`. |
| `elysium_tier_policy_test` | `tests/core/elysium_tier_policy_test.cpp` | No (links CUDA runtime) | `60s` | `kBusShareMin = 0.0f`, `adaptive_bus_reprobe` 1-in-64 liveness, `coupled_imc_*` helpers, `ServeAdmissionGuard`, `--script-filter` `o.lossy` tracking. |
| `rls_cache_policy_test` | `tests/core/rls_cache_policy_test.cpp` | No (links CUDA runtime) | `60s` | `RLS_ExactC_v05` multi-decay Joseph-form PSD covariance, admission hysteresis, and Belady Shield. |
| `win11_wddm_irp_ntfs_test` | `tests/core/win11_wddm_irp_ntfs_test.cpp` | No (links CUDA runtime) | `120s` | E3 Win11 `wddm_host_numa_cap`, prefill-only `2 MiB` balanced IRP split, NTFS `mapped_elsewhere` guard. |
| `dekker_ring_test` | `tests/kernels/cpu/dekker_ring_test.cpp` | **Yes** | `120s` | E3 `DekkerRing` 2560-dispatch wrap stress, preemption immunity (TSan/ASan-scaled margin), early abort, `ExpertPool` teardown, `8P+k×4E` L2 pinning. |

### `gpu` Label (`11` Targets, `SKIP_RETURN_CODE 77`)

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
| `expert_f32_repro_parity` | `tests/kernels/expert_f32_repro_parity.cu` | — | `300s` |

Run CPU tests locally:

```bash
ctest --test-dir build -L cpu -LE avx512 --output-on-failure
```

## 2. Ratcheted Lossless-Purity Linter (`tools/check_lossless_purity.py`)

Runs in the CI `lint` job against the frozen baseline allowlist `tools/lossless_purity.allow` (ratchet over upstream import `8799025`). Counts may **only decrease**; adding any violation fails CI:

| Category | Frozen Baseline Count (`tools/lossless_purity.allow`) | Rule |
| :--- | :---: | :--- |
| `fast_math` | `2` CMake files (`3` hits: `cmake/core_libs.cmake` ×1, `cmake/cpu_prefill_libs.cmake` ×2) | Zero new `--use_fast_math` flags allowed. |
| `expf` | `51` upstream CUDA files | Zero new `__expf` sites allowed in comment-stripped CUDA/headers. |
| `env_read` | `7` upstream `BASALT_*` reads | Zero `ELYSIUM_*` env vars permitted; zero new `BASALT_*` env reads. |
| `env_std` | `17` standard system/CUDA/terminal vars | Allowlisted OS/CUDA variables only. |
| `env_passthrough` | `2` files (`serve/engine/lifeline.py`, `serve/engine/vision.py`) | Child-process env pass-through. |
| `env_platform_dyn` | `1` file (`src/platform/dynlib.cpp`) | `ProgramFiles` / `ProgramFiles(x86)` lookup. |
| `upstream_flag` | `25` upstream Basalt flags | Exempt from the new-Elysium `lossy-` prefix rule. All new precision-trading flags must start with `lossy-` and default OFF. |

**Candid `qwen35`/`qwen35moe` purity boundary:** Zero `--use_fast_math` TUs and zero lossy activation/weight/routing quantization execute on Elysium's default `qwen35`/`qwen35moe` native-FP16-KV path (`INFO purity=certified`), while **`3` frozen upstream `8799025` scalar transcendental sites** remain active under `tools/lossless_purity.allow`: `src/kernels/cuda/moe_ffn.cu:48,159` (`__expf`), `src/kernels/cuda/dense_ops_rows.cuh:483-484` (`__expf`), and `src/kernels/cuda/gqa_prompt_common.cuh:32-36` (`ex2.approx.ftz.f32`).

## 3. Graveyard Blocklist Linter (`tools/check_graveyard_blocklist.py`)

Scans comment-stripped `src/`, `include/`, and `tools/` in CI `lint` and fails if any of the `18` permanently killed symbols reappear (`scl4_lut`, `e8p_2bit`, `d4_3p0b`, `qtip_3b`, `huff_fp8`, `slab8_lru`, `elnc_perm`, `direct_storage_moe`, `fsctl_duplicate_extents`, `cuDeviceGraphMemTrim`, `grammar_fast_forward`, `laplace_che`, `hawkes_core`, `unimodal_phi`, `online_lp_polytope`, `sarathi_128_offload`, `page0_touch_probe`, `cache_biased_coupling`).

## 4. Python Tests & Additional CI Checks

- `serve/tests/test_purity.py` — tests fail-closed `/health` and `/api/health` purity fields (`lossless_certified`, `active_lossy_flags`), `INFO purity=` tiers (`certified`, `lossy-kv`, `unverified-upstream`, `lossy`), multi-model/swap/pooled-replica aggregation, and `topbar.js` badge coverage.
- `tools/test_elysium_linters.py` — tests `check_lossless_purity.py` and `check_graveyard_blocklist.py` enforcement.
- `tests/program/flag_table_test.py` — validates `data/flags.toml` invariants including `qwen35moe`-scoped `--preload-mode` and `--lossy-cpu-act-quant` (alongside `tools/flags/gen.py --check`).
- Retained upstream CI gates in `.github/workflows/ci.yml`: `actionlint`, `check_platform_boundary.sh`, `check_stderr_logging.sh`, `check_cu_includes.sh`, `check_model_layering.sh`, `check_file_lines.py`, `check_isa_isolation.py build`, `pytest -n auto --dist worksteal -q`, and Node web UI tests (`test_web_{logs,monitor,config}.cjs`).

## 5. Sanitizers

### Pure-Host Linux CI (`linux-sanitizers`)
Runs in `.github/workflows/ci.yml` strictly via C/CXX flags across `38` pure-host CPU targets (`34` upstream + `4` pure-host Elysium CPU targets with zero CUDA runtime link: `unitary_grammar_dualsam_test`, `nvfp4_f32_avx2_test`, `leaf_shedding_mc_test`, `dekker_ring_test`; `-DBASALT_MODELS=qwen35moe`):
- AddressSanitizer + UndefinedBehaviorSanitizer (with leak detection)
- ThreadSanitizer (executed under `setarch -R`)

### Manual 4-Tool GPU Sanitizer (`tools/run_sanitizer.sh`)
Not executed on hosted CI runners. On a Blackwell GPU host:
1. Runs `red_control` (`--red-control`, `--band-control`, and clean control) to prove sanitizer attachment and the `64 KiB` `--padding` byte-granular guard band.
2. Runs `memcheck`, `racecheck`, `initcheck`, and `synccheck` (`--all-tools` default; `--memcheck-only` narrows to `memcheck`).

## 6. Runtime Truthful Fail-Closed `/health` Purity (`INFO purity=`)

- `src/program/serve/protocol.cpp` always emits `INFO lossy=...` (user CLI output-altering flags only, preserving `basalt-bench --community --kv int8`) plus a separate `INFO purity=certified|lossy-kv|unverified-upstream|lossy` line (read by `serve/engine/process_lines.py` and `src/program/engine_session.cpp`).
- `serve/purity.py` (`purity_fields`, `aggregate_purity`, `health_payload`) strictly fails closed (`lossless_certified == True` ONLY when loaded, not loading, no swap in progress, `INFO lossy=none`, AND `INFO purity=certified`) and aggregates across `shown`, all `router.loaded_models()`, and all pooled `router.replicas_for()` replicas.
- `serve/web/topbar.js` + `serve/web/config.css` display the active `shown` model's badge: hidden only when `INFO lossy=none` and `INFO purity=certified`, red `LOSSY: ...` for active lossy flags, amber `LOSSY KV` for `lossy-kv`, and amber `UNVERIFIED PURITY` otherwise.

## 7. Build Status (`main @ 61160e8`)

Stage E3 Core (`61160e8`, including Win11 `HOST_NUMA`, `8P+k×4E` Dekker pool, Win32 IRP/NTFS, `--diag-residency-exact`, and earlier Linux GCC 13 fixes `6f9e967`) is merged on `main`.
