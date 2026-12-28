# Building, CLI Flags & Model Loading

Project Elysium preserves upstream Basalt's CMake targets (`basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`), `CMakePresets.json`, and `Dockerfile` pipework.

## Hardware & Toolchain Requirements

Verified from `CMakeLists.txt`, `cmake/target_arch.cmake`, `cmake/requirements.cmake`, `data/min-driver.txt`, `pyproject.toml`, `Dockerfile`, and `.github/workflows/release.yml`:

| Requirement | Value | Notes |
| :--- | :--- | :--- |
| Primary GPU | NVIDIA **Blackwell** (`sm_120` or `sm_121`) | `cmake/target_arch.cmake` rejects any `CMAKE_CUDA_ARCHITECTURES` other than `120` (discrete Blackwell, x86-64 default) or `121` (integrated Blackwell GB10, Arm64 default). |
| Optional Peer GPUs | `-DPEER_ADA=ON` (`sm_89`) or `-DPEER_AMPERE=ON` (`sm_86;sm_80`) | Peer-tier expert offload **only** — main card must still be Blackwell (`sm_120`/`sm_121`). |
| Minimum NVIDIA Driver | `580` branch | `data/min-driver.txt` = `580` (R580+). |
| CUDA Toolkit | `>= 13.0` | Read from `.github/workflows/release.yml` (`13.0.2`; `windows-11-arm` uses `13.5.0`; `Dockerfile` defaults `CUDA_TAG=13.4.3`). `cudart` linked statically; cuBLAS loaded dynamically (`cmake/cublas.cmake`). |
| Compilers (C++20) | GCC `>= 13` (Linux), MSVC `>= 19.44` (VS 2022 `17.14+`, Windows) | MSVC uses `/Zc:__cplusplus` and `/Zc:preprocessor`. Clang accepted untested. |
| CMake / Generators | CMake `>= 3.24` (`>= 3.30` for presets) | Ninja (Linux & Windows Developer prompt), Visual Studio 2022+ (Windows default preset), Unix Makefiles. |
| Python Environment | Python `>= 3.12, < 3.15` managed by `uv` | `pyproject.toml` (`package = false`) + `uv.lock`; test group adds `safetensors`, `pytest`, `pytest-xdist`, `pytest-timeout`. |
| Optional Video Input | FFmpeg runtime libraries | `libavcodec60`, `libavformat60`, `libavutil58`, `libswscale7` (see `Dockerfile`). |

Target platforms: `ubuntu-24.04` (x86-64), `ubuntu-24.04-arm` (Arm64 / GB10), `windows-2022` (x86-64), `windows-11-arm` (Arm64).

## Build Commands

```bash
# Preset workflow (Ninja on Linux, Visual Studio on Windows — builds bin/ and .venv/)
cmake --workflow --preset release

# Explicit Ninja configure + build + CPU tests
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=all
cmake --build build -j
ctest --test-dir build -L cpu -LE avx512 --output-on-failure

# Single-model subset (valid IDs from cmake/models.cmake):
# qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;ernie55;gemma4;glm5next;mistral5;museglimmer
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35moe

# Docker (image tag/entrypoint retain internal basalt naming)
docker build -t project-elysium --build-arg BASALT_MODELS=all .
```

Key CMake options: `BASALT_MODELS` (`all`), `BUILD_TESTING` (`OFF`), `BASALT_BUILD_BENCH` (`OFF`), `WERROR` (`OFF`), `PEER_ADA` (`OFF`), `PEER_AMPERE` (`OFF`), `BASALT_NVTX` (`ON`), `BASALT_PYTHON_ENV`, `BASALT_BOLT`.

The Stage E3 Windows WDDM/Dekker/IRP/exact changes and Linux GCC 13 fixes (`6f9e967`, `61160e8`) are included on `main @ 61160e8`; see [What We Did](what-we-did.md).

## Executables (`cmake/programs.cmake`)

- `bin/basalt` — main engine CLI (`--model FILE`, `--serve`, `--version`, `--list-flags`, `--gpu-plan`, `basalt doctor`, `basalt serve --config ...`). `basalt serve` invokes `.venv/bin/python` from `<install_root>/.venv` and reads `data/profiles`.
- `bin/basalt-bench` — standard benchmark, quality suite, and KLD harness.
- `bin/basalt-vision` — optional image/video encoder sidecar (`tools/vision/`).
- `bin/basalt-device` — device utility (dependency of `basalt-bench`).

## Elysium-Added CLI Flags (`8` Flags in `data/flags.toml`)

| Flag | Values / Default | Models | Behavior |
| :--- | :--- | :--- | :--- |
| `--min-expert-slots N` | integer `>= 0`, default `0` (off) | all | `--serve`: defer new batch admissions (`BWAIT`) while active GPU expert slots across cards `< N` (requires `batch_running() && !reproducible`). |
| `--max-itl-ms MS` | `f64 >= 0`, default `0.0` (off) | all | `--serve`: defer new batch admissions (`BWAIT`) when calibrated next-round decode latency prediction `> MS` (requires `batch_running() && !reproducible`; calibrates `dcost` by default on `deepseek41` and `mistral5`; warns on startup when inactive). |
| `--preload-mode MODE` | `auto\|on\|off`, default `auto` | `qwen35moe` | RAM expert tier preload policy (`auto` eagerly preloads RAM-homed experts when all MoE layers fit in VRAM+RAM with `>= 2 GiB` headroom; `on` always preloads while preserving 100%-VRAM fit; `off` defers to demand reads). |
| `--diag-residency-exact` | switch, default off (`by_hand = true`) | `qwen35moe` | Opt-in `0-ULP` GPU↔CPU NVFP4 decode expert reduction (`expert_f32_repro.cu` + FP64-exact CPU SwiGLU; `0 B` VRAM when off, leaves `INFO lossy=none`). |
| `--lossy-fp8-prefill` | switch, default off | `qwen35`, `qwen35moe` | Opt-in lossy W8A8 FP8 activation quantization during prompt prefill (changes output; emits warning + `INFO lossy=` + `INFO purity=lossy`). |
| `--lossy-fp4-prefill` | switch, default off | `qwen35`, `qwen35moe` | Opt-in lossy `S=1`/`S=2` FP4 activation quantization during prompt prefill on `.basalt` resident `Type-40` (emits one-time no-op warning on `Type-47` / offloaded prefill; sets `INFO lossy=` + `INFO purity=lossy`). |
| `--lossy-gdn-tc` | switch, default off | `qwen35`, `qwen35moe` | Opt-in lossy TF32/BF16 tensor-core GDN prefill recurrence (changes output; emits warning + `INFO lossy=` + `INFO purity=lossy`). |
| `--lossy-cpu-act-quant MODE` | `f32\|q8`, default `f32` | `qwen35moe` | CPU activation quantization for NVFP4 experts (`f32` lossless default; `q8` opt-in lossy Q8 with per-token outlier bypass). |

All `lossy-*` flags default OFF (and output-altering flags including `--script-filter`, `--control-vector*`, and `--force-zero-doorbell` also populate `INFO lossy=`), flipping `/health`'s `lossless_certified` to `false` when enabled. For all inherited upstream flags, see [Configuration Index](../configuration/index.md).

## Environment Variables Policy

Enforced mechanically by `tools/check_lossless_purity.py` + `tools/lossless_purity.allow`:

- **Zero `ELYSIUM_*` environment variables** are permitted anywhere in the repository.
- **Frozen upstream `BASALT_*` allowlist (`7` reads):**
  - `BASALT_LOG_COLORS` (`serve/server.py`)
  - `BASALT_RAM_TABLE_SHARE` (`src/core/shared_ram.cpp`)
  - `BASALT_QSA_UNION_CAP` (`src/models/qwen4exp/kernels/qsa_prompt_union.cu`)
  - `BASALT_QSA_DUMP` (`src/models/qwen4exp/prefill/qsa.cpp`)
  - `BASALT_PREFILL_CHECKPOINT` (`src/models/qwen4exp/prefill/run.cpp`)
  - `BASALT_I8_RASTER` (`src/prefill/i8_gemm.cu`)
  - `BASALT_EXP_DRAFT_COST` (`src/program/serve/batch_round.cpp`)
- **Standard system/CUDA variables:** `CUDA_VISIBLE_DEVICES`, `CUDA_MODULE_LOADING`, `CUBLAS_WORKSPACE_CONFIG`, `TMPDIR` (plus standard OS/terminal vars allowlisted in `tools/lossless_purity.allow`).

## Model Loading Paths: `.safetensors` vs `.basalt`

1. **Direct Hugging Face `.safetensors` (`ModelSourceKind::Safetensors`, Elysium — `qwen35` / `qwen35moe` text-only):** Detected by `is_safetensors_path(path)` in `src/core/model_file.cpp`; backed by `SafetensorsDir` + `SafetensorsExpertSource` + lazy held `tokenizer/*` synthesis (`safetensors_tokenizer.cpp`) with zero offline conversion and `VirtualGguf` (`no_mmap=true`). Supported end-to-end for **`qwen35` and `qwen35moe` checkpoint directories** across `bin/basalt serve`, `bin/basalt doctor`, `bin/basalt --serve`, `bin/basalt --gpu-plan`, and `bin/basalt-bench -t conv,struct,prose,grammar` (`NVFP4_SPLIT` routed experts + `BF16` / `F8_E4M3` / `NVFP4_SPLIT` linears + `Bf16Split3`/`Bf16Fused2` zero-VRAM CPU MTP-1L). Direct `basalt serve` / `basalt doctor` paths must be checkpoint directories and are text-only: `--vision`, single-shard `.safetensors` file paths (CLI-only), and non-`qwen35`/`qwen35moe` HF families require `.basalt` packs.
2. **`.basalt` packed model files (`ModelSourceKind::Basalt`, upstream):** Native format across all `11` registered architecture IDs for both CLI and `basalt serve` / `basalt doctor`; supports multi-part packs, embedded GGUF metadata, expert profiles (`data/profiles/*.prof`), and `tools/convert/`. See [`.basalt` Model File](../model-file.md).
