# Verification & CI

Project Elysium pairs unit/parity CTest targets with ratcheted static linters, pure-host Linux sanitizers, a 4-tool GPU `compute-sanitizer` guard-band harness, full Node web UI suites, and truthful fail-closed runtime `/health` purity (`INFO purity=`). All counts below are verified directly against **code/CI snapshot @ `3db2df4`**.

## 1. Elysium CTest Targets (`cmake/tests_elysium.cmake` — `35` Total)

### `cpu` Label (`21` Targets; `17` Pure-Host Run in `linux-sanitizers`)

| Target | Source File | Pure-Host (`linux-sanitizers`) | Timeout | What It Covers |
| :--- | :--- | :---: | :---: | :--- |
| `safetensors_reader_test` | `tests/core/safetensors_reader_test.cpp` | No (links CUDA runtime) | `120s` | Multi-shard `SafetensorsDir` bounds, `QuantManifest`, FP64-matching transforms, `SafetensorsExpertSource` slice bounds, `Type-45` assertion. |
| `safetensors_tokenizer_test` | `tests/core/safetensors_tokenizer_test.cpp` | **Yes** (`TARGETS`) | `120s` | Lazy held `tokenizer/*` synthesis across BPE, SentencePiece respelling, and `tiktoken.model`. |
| `safetensors_type45_test` | `tests/core/safetensors_type45_test.cpp` | **Yes** (`MODEL_ST_TESTS`) | `120s` | `qwen35`/`qwen35moe` `Type-45` scale tiling, `f64_to_bf16_rn` single-round NVFP4/FP8 unpack, `ShardFdCache`. |
| `safetensors_repack_test` | `tests/core/safetensors_repack_test.cpp` | **Yes** (`TARGETS`) | `120s` | Portable C++20 repack engine (`Type-39`/`40`/`46`, `NVFP4-CSF`, RNE scale quant). |
| `ple_reader_split_test` | `tests/ngram/ple_reader_split_test.cpp` | **Yes** (`TARGETS`) | `120s` | Pure-host split-plane `ple_reader` Direct + RAM multi-shard loading and `RowCache`. |
| `safetensors_museglimmer_test` | `tests/models/museglimmer/safetensors_test.cpp` | **Yes** (`MODEL_ST_TESTS`) | `120s` | `museglimmer` ModelOpt NVFP4 Direct-HF layout, `Type-45` concat/tiling, strict BF16 rejection. |
| `safetensors_inkling2_test` | `tests/models/inkling2/safetensors_test.cpp` | **Yes** (`MODEL_ST_TESTS`) | `120s` | `inkling2` `hf_quant_config.json` Direct-HF layout, `U8`/`F8_E8M0` repack, `unpadded_vocab_size`. |
| `safetensors_gemma4_test` | `tests/models/gemma4/safetensors_test.cpp` | **Yes** (`MODEL_ST_TESTS`) | `120s` | `gemma4` Option-C Direct-HF layout, FP8/NVFP4/MXFP8 checks, deterministic FP64 tied head. |
| `safetensors_deepseek41_test` | `tests/models/deepseek41/safetensors_test.cpp` | **Yes** (`MODEL_ST_TESTS`) | `120s` | `deepseek41` zero-quant MXFP4+FP8 Direct-HF layout, Engram Unicode/PCG64 synthesis. |
| `safetensors_qwen4exp_test` | `tests/models/qwen4exp/safetensors_test.cpp` | **Yes** (`MODEL_ST_TESTS`) | `120s` | `qwen4exp` Direct-HF layout, kernel-contract checks, `NVFP4-CSF`, `tiktoken.model`, split PLE. |
| `unitary_grammar_dualsam_test` | `tests/spec/unitary_grammar_dualsam_test.cpp` | **Yes** (`TARGETS`) | `120s` | Unitary grammar `forced_mask` (`unitary_in`, `is_unitary_mask64`), `DualFormSAM` suffix drafter APIs, `DICE` / pre-draw `q_max` helpers. |
| `nvfp4_f32_avx2_test` | `tests/kernels/cpu/nvfp4_f32_avx2_test.cpp` | **Yes** (`TARGETS`) | `120s` | Lossless FP32 AVX2 `NVFP4_SPLIT` (type `47`) and GGML `NVFP4` (type `40`) kernels plus opt-in `q8` outlier bypass. |
| `leaf_shedding_mc_test` | `tests/spec/leaf_shedding_mc_test.cpp` | **Yes** (`TARGETS`) | `120s` | `W6-02b` SSD-only leaf shedding, `parent_preserved_accept`, `sort_ssd_misses`, `SpecQuarantineRing`, `select_root_lookahead_rows`. |
| `shed_request_wiring_test` | `tests/spec/shed_request_wiring_test.cpp` | **Yes** (`TARGETS`) | `60s` | `G2`/`g2-fix` `spec::build_chain_surv_probs`, `DecodeRequest::shed_accepted`, grammar/suffix/`cpu_mtp` gating, `DraftPolicy` feedback. |
| `tree_wy_policy_test` | `tests/dense/tree_wy_policy_test.cpp` | **Yes** (`TARGETS`) | `60s` | `G6` `--tree-wy auto\|on\|off` policy, `tree_wy_force_linear`, and offload-aware SpecLA scratch skipping. |
| `elysium_tier_policy_test` | `tests/core/elysium_tier_policy_test.cpp` | No (links CUDA runtime) | `60s` | `kBusShareMin = 0.0f`, `adaptive_bus_reprobe` 1-in-64 liveness, `ServeAdmissionGuard`, CLI option / `o.lossy` tracking. |
| `rls_cache_policy_test` | `tests/core/rls_cache_policy_test.cpp` | **Yes** (`TARGETS`) | `60s` | `RLS_ExactC_v05` multi-decay Joseph-form PSD covariance, `O(K)` lazy decay, `1.10×` admission hysteresis, Belady Shield. |
| `qwen4exp_tier_rank_test` | `tests/models/qwen4exp/serve/tier_rank_test.cpp` | **Yes** (`TARGETS`) | `60s` | `qwen4exp` `SwapRanker` + `RlsCachePolicy` prompt-seed residual separation and 1-hit swap churn gating. |
| `win11_wddm_irp_ntfs_test` | `tests/core/win11_wddm_irp_ntfs_test.cpp` | No (links CUDA runtime) | `120s` | E3 Win11 `wddm_host_numa_cap`, prefill-only `2 MiB` balanced IRP split, NTFS `mapped_elsewhere` guard. |
| `dekker_ring_test` | `tests/kernels/cpu/dekker_ring_test.cpp` | **Yes** (`TARGETS`) | `120s` | E3 `DekkerRing` wrap stress, preemption immunity (TSan/ASan-scaled margin), early abort, `ExpertPool` teardown, `8P+k×4E` L2 pinning. |
| `e1_seed_and_direct_hf_test` | `tests/program/e1_seed_and_direct_hf_test.cpp` | No (links CUDA runtime) | `60s` | `E1` `--seed`/`--greedy` order invariance across CLI/serve/bench, `qwen35moe` `gpu_modes()`, suffix-only draft guards. |

### `gpu` Label (`14` Targets, `SKIP_RETURN_CODE 77`)

| Target | Source File | Build Gate | Timeout |
| :--- | :--- | :--- | :---: |
| `nvfp4_planes_ozaki_parity` | `tests/kernels/nvfp4_planes_ozaki_parity.cu` | `BASALT_CUDA_ARCH_A` | `300s` |
| `nvfp4_split_ozaki_parity` | `tests/kernels/nvfp4_split_ozaki_parity.cu` | `BASALT_CUDA_ARCH_A` | `300s` |
| `nvfp4_type40_ozaki_parity` | `tests/kernels/nvfp4_type40_ozaki_parity.cu` | `BASALT_CUDA_ARCH_A` | `300s` |
| `gdn_prompt_fp32_parity` | `tests/kernels/gdn_prompt_fp32_parity.cu` | — | `300s` |
| `gumbel_specla_parity` | `tests/kernels/gumbel_specla_parity.cu` | — | `300s` |
| `certified_q8_vhead_parity` | `tests/kernels/certified_q8_vhead_parity.cu` | — | `300s` |
| `expert_tier_alias_test` | `tests/core/expert_tier_alias_test.cpp` | — | `180s` |
| `expert_tier_direct_staging_test` | `tests/core/expert_tier_direct_staging_test.cpp` | — | `180s` |
| `loader_coalesce_preload_test` | `tests/core/loader_coalesce_preload_test.cpp` | — | `300s` |
| `layer_outer_prefill_parity` | `tests/dense/layer_outer_prefill_parity.cpp` | `qwen35` or `qwen35moe` | `300s` |
| `cublas_dec_capture_test` | `tests/dense/cublas_dec_capture_test.cpp` | `qwen35` or `qwen35moe` (`CUDA_MODULE_LOADING=LAZY`) | `300s` |
| `cpu_mtp_drafter_test` | `tests/dense/cpu_mtp_drafter_test.cpp` | `qwen35` or `qwen35moe` | `300s` |
| `moe_tier_unwind_test` | `tests/dense/moe_tier_unwind_test.cpp` | `qwen35` or `qwen35moe` | `180s` |
| `expert_f32_repro_parity` | `tests/kernels/expert_f32_repro_parity.cu` | — | `300s` |

Run CPU tests locally:

```bash
ctest --test-dir build -L cpu -LE avx512 --output-on-failure
```

## 2. Ratcheted Lossless-Purity Linter (`tools/check_lossless_purity.py`)

Runs in the CI `lint` job against the frozen baseline allowlist `tools/lossless_purity.allow` (ratchet over upstream import `8799025`). Counts may **only decrease**; adding any violation fails CI:

| Category | Verified Count (`tools/lossless_purity.allow`) | Rule |
| :--- | :---: | :--- |
| `fast_math` | `2` CMake files (`3` hits: `cmake/core_libs.cmake` ×1, `cmake/cpu_prefill_libs.cmake` ×2) | Zero new `--use_fast_math` flags allowed. |
| `expf` | `44` upstream CUDA files | Zero new `__expf` sites allowed in comment-stripped CUDA/headers (ratcheted down from `51` via `E1b`, `g4d`, and `E1`). |
| `env_read` | `7` upstream `BASALT_*` reads | Zero `ELYSIUM_*` env vars permitted; zero new `BASALT_*` env reads. |
| `env_std` | `19` standard system/CUDA/HF/terminal vars | Allowlisted OS/CUDA/Hugging Face cache variables only (includes `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`). |
| `env_passthrough` | `3` files (`serve/engine/lifeline.py`, `serve/engine/vision.py`, `serve/connect.py`) | Child-process env pass-through. |
| `env_platform_dyn` | `1` file (`src/platform/dynlib.cpp`) | `ProgramFiles` / `ProgramFiles(x86)` lookup. |
| `upstream_flag` | `25` upstream Basalt flags | Exempt from the new-Elysium `lossy-` prefix rule. All new precision-trading flags must start with `lossy-` and default OFF. |

**Candid `qwen35`/`qwen35moe` purity boundary:** Zero `--use_fast_math` TUs and zero lossy activation/weight/routing quantization execute on Elysium's default `qwen35`/`qwen35moe` native-FP16-KV path (`INFO purity=certified`), while **`2` frozen upstream `8799025` scalar transcendental sites** remain active under `tools/lossless_purity.allow`: `src/kernels/cuda/moe_ffn.cu:48,159` (`__expf`) and `src/kernels/cuda/gqa_prompt_common.cuh:35` (`ex2.approx.ftz.f32`). (`src/kernels/cuda/dense_ops_rows.cuh` has `0` `__expf` hits after `E1`.)

## 3. Graveyard Blocklist Linter (`tools/check_graveyard_blocklist.py`)

Scans comment-stripped `src/`, `include/`, and `tools/` in CI `lint` and fails if any of the `18` permanently killed symbols reappear (`scl4_lut`, `e8p_2bit`, `d4_3p0b`, `qtip_3b`, `huff_fp8`, `slab8_lru`, `elnc_perm`, `direct_storage_moe`, `fsctl_duplicate_extents`, `cuDeviceGraphMemTrim`, `grammar_fast_forward`, `laplace_che`, `hawkes_core`, `unimodal_phi`, `online_lp_polytope`, `sarathi_128_offload`, `page0_touch_probe`, `cache_biased_coupling`).

## 4. Python Tests, Node Web UI Suites & Additional CI Checks

- **Elysium `serve/tests/` suites:**
  - `serve/tests/test_purity.py` — fail-closed `/health` and `/api/health` purity fields, `INFO purity=` tiers, multi-model/swap/pooled-replica aggregation, CMake/fast-math certification guards, and `topbar.js` badge coverage.
  - `serve/tests/test_gauntlet_lifecycle_races.py` — multi-thread `/health` fail-closed race tests across cold-load and park/wake swaps plus 2-slot mid-SSE cancel exactness.
  - `serve/tests/test_discovery.py` — read-only HF cache & `.basalt` discovery, path redaction, fit tags, short-name resolution, and `GET /api/discovered`.
  - `serve/tests/test_connect.py` — `basalt connect` URL validation, PowerShell/Bash quoting, atomic `0o600` config merge (`claude`/`codex`/`opencode`), `--exec`, and 2-call `--check`.
  - `serve/tests/test_precision_api.py` — local-only `POST /api/precision`, `--diag-w4a16-prefill` mutual exclusion, 2-phase idempotency, busy `409` handling, and rollback safety.
  - `serve/tests/test_safetensors_serve.py` — Direct-HF serving and tokenizer validation across all `7` families.
- **Elysium `tools/` test suites:**
  - `tools/test_elysium_linters.py`, `tools/test_gauntlet_ab_bench.py`, `tools/test_package_release.py`, `tools/test_release_manifest.py`, `tools/test_installers.py`, `tools/test_serve_launcher.py`, `tools/test_model_metadata.py`.
- **Flag table validation:** `tests/program/flag_table_test.py` (with `--static-only` mode) alongside `tools/flags/gen.py --check`.
- **All `9` Node web UI test suites (run in CI `tests` via `serve/tests/test_web_*.cjs`):**
  - `serve/tests/test_web_bench.cjs`
  - `serve/tests/test_web_chat.cjs`
  - `serve/tests/test_web_config.cjs`
  - `serve/tests/test_web_i18n.cjs`
  - `serve/tests/test_web_logs.cjs`
  - `serve/tests/test_web_monitor.cjs`
  - `serve/tests/test_web_reqpane.cjs`
  - `serve/tests/test_web_shell.cjs`
  - `serve/tests/test_web_ux.cjs`
- **Retained upstream CI gates in `.github/workflows/ci.yml`:** `actionlint`, `check_platform_boundary.sh`, `check_stderr_logging.sh`, `check_cu_includes.sh`, `check_model_layering.sh`, `check_file_lines.py`, `gen_engram_unicode.py --check`, `check_isa_isolation.py build`, and `pytest -n auto --dist worksteal -q`.

## 5. Sanitizers

### Pure-Host Linux CI (`linux-sanitizers`)
Runs in `.github/workflows/ci.yml` strictly via C/CXX flags across **`51` pure-host CPU targets** with zero CUDA runtime links:
- **Block 1 (`45` unconditional `TARGETS`):** `34` upstream pure-host tests + `11` Elysium pure-host targets (`unitary_grammar_dualsam_test`, `nvfp4_f32_avx2_test`, `leaf_shedding_mc_test`, `dekker_ring_test`, `safetensors_repack_test`, `ple_reader_split_test`, `safetensors_tokenizer_test`, `rls_cache_policy_test`, `shed_request_wiring_test`, `qwen4exp_tier_rank_test`, `tree_wy_policy_test`; built with `-DBASALT_MODELS=qwen35moe`).
- **Block 2 (`6` gated `MODEL_ST_TESTS`):** `safetensors_type45_test`, `safetensors_museglimmer_test`, `safetensors_inkling2_test`, `safetensors_gemma4_test`, `safetensors_deepseek41_test`, `safetensors_qwen4exp_test` (built with `-DBASALT_MODELS="qwen35moe;museglimmer;inkling2;gemma4;deepseek41;qwen4exp"`).
- Both blocks run AddressSanitizer + UndefinedBehaviorSanitizer (`detect_leaks=1:halt_on_error=1`) and ThreadSanitizer (under `setarch -R`).

### Manual 4-Tool GPU Sanitizer (`tools/run_sanitizer.sh`)
Not executed on hosted CI runners. On a Blackwell GPU host:
1. Runs `red_control` (`--red-control`, `--band-control`, and clean control) to prove sanitizer attachment and the `64 KiB` `--padding` byte-granular guard band.
2. Runs `memcheck`, `racecheck`, `initcheck`, and `synccheck` (`--all-tools` default; `--memcheck-only` narrows to `memcheck`).

## 6. Runtime Truthful Fail-Closed `/health` Purity (`INFO purity=`)

- `src/program/serve/protocol.cpp:577-583` always emits `INFO lossy=...` (user CLI output-altering flags only, preserving `basalt-bench --community --kv int8`) plus a separate `INFO purity=certified|lossy-kv|unverified-upstream|lossy` line (read by `serve/engine/process_lines.py` and `src/program/engine_session.cpp`).
- `serve/purity.py` (`purity_fields`, `aggregate_purity`, `health_payload`) and `serve/router_status.py` strictly fail closed (`lossless_certified == True` ONLY when loaded, not loading, no swap in progress, `INFO lossy=none`, AND `INFO purity=certified`), aggregating across `shown`, all `router.loaded_models()`, and all pooled `router.replicas_for()` replicas while preserving `loading` during swaps or pool transitions.
- Live precision toggles (`POST /api/precision` in `serve/router_ux.py`) purge stale `info["lossy"]`/`info["purity"]` before respawning replicas, remain idempotent with zero KV wipe when already in the requested mode, return `409` while requests are active, and fail closed to `loading` until the respawned engine reports fresh `INFO` facts.
- `serve/web/topbar.js` renders the co-resident `purity_summary` pill (`Lossless · Ozaki-S3`, `Fast · Lossy FP4`, `LOSSY: <flags>`, `Exact Defaults · Unverified Arch`, `LOSSY KV`, `Loading`, or `UNVERIFIED PURITY`), and `serve/web/share.js` stamps the same fail-closed purity state onto generated PNG Share cards.

## 7. Build & CI Status (`code/CI snapshot @ 3db2df4`)

All `8` Linux GCC 13.3 / `nvcc 13.0` `-DWERROR=ON` warnings are resolved and all `9/9` Node web UI suites run in GitHub Actions CI (`3db2df4`).
