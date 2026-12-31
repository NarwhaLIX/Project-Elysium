# Building, Release Packaging, CLI Flags & Model Loading

Project Elysium ships zero-build prebuilt release archives (with app-local bundled NVIDIA cuBLAS runtime libraries) and preserves upstream Basalt's CMake targets (`basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`), `CMakePresets.json`, and `Dockerfile` pipework for building from source. All facts below are verified against **code/CI snapshot @ `3db2df4`**.

## Zero-Build Prebuilt Releases

Prebuilt archives are built and packaged by `.github/workflows/release.yml` using `tools/package_release.py --bundle-cublas-dir` and `tools/release_manifest.py`:

- **Runtime requirement (prebuilt archives):** NVIDIA Blackwell GPU (`sm_120` or `sm_121`) + **NVIDIA driver `>= 580`** (`R616+` on Windows Arm64). **No CUDA Toolkit installation is needed to run prebuilt releases** — `tools/package_release.py --bundle-cublas-dir` bundles strictly `1` `cublas` and `1` `cublasLt` matching-major runtime library inside app-local `bin/` under NVIDIA CUDA Toolkit EULA Attachment A (verified against `THIRD_PARTY_LICENSES` with a two-layer driver/`cudart` blocklist; `cudart` is statically linked).
- **1-line installers & root launchers:**
  - Windows (`tools/install.ps1`, PowerShell 5.1+, zero admin) and Linux (`tools/install.sh`, Bash, zero root) verify `release.json` SHA-256 digests fail-closed, guard against Zip/Tar-Slip and forbidden binaries, bootstrap pinned SHA-256-verified **`uv 0.12.19`** if absent, run `uv sync --locked --inexact --no-dev`, wire user `PATH` (or `~/.local/bin` wrappers setting `LD_LIBRARY_PATH` on Linux), and run `basalt doctor`.
  - Unpacked archives include `START-HERE.bat` (Windows) and `start-here.sh` (packed from `tools/start-here.sh`, Linux) at the archive root to sync `.venv` on first launch and start `bin/basalt serve --open`.
  - For GA vs. pre-release download URLs (`-Tag` / `--tag`), see [Install Guide](../install.md).

## Hardware & Toolchain Requirements (Building from Source)

Verified from `CMakeLists.txt`, `cmake/target_arch.cmake`, `cmake/requirements.cmake`, `data/min-driver.txt`, `pyproject.toml`, `Dockerfile`, and `.github/workflows/release.yml`:

| Requirement | Value | Notes |
| :--- | :--- | :--- |
| Primary GPU | NVIDIA **Blackwell** (`sm_120` or `sm_121`) | `cmake/target_arch.cmake` rejects any `CMAKE_CUDA_ARCHITECTURES` other than `120` (discrete Blackwell, x86-64 default) or `121` (integrated Blackwell GB10, Arm64 default). |
| Optional Peer GPUs | `-DPEER_ADA=ON` (`sm_89`) or `-DPEER_AMPERE=ON` (`sm_86;sm_80`) | Peer-tier expert offload **only** — main card must still be Blackwell (`sm_120`/`sm_121`). |
| Minimum NVIDIA Driver | `580` branch (`R616+` Windows Arm64) | `data/min-driver.txt` = `580` (R580+). Required for both prebuilt releases and source builds. |
| CUDA Toolkit (source builds only) | `>= 13.0` (`>= 13.4` Windows Arm64) | `.github/workflows/release.yml` uses `13.0.2` (`windows-11-arm` uses `13.5.0`; `Dockerfile` defaults `CUDA_TAG=13.4.3`). `cudart` linked statically; cuBLAS loaded dynamically (`cmake/cublas.cmake`). |
| Compilers (C++20) | GCC `>= 13` (Linux), MSVC `>= 19.44` (VS 2022 `17.14+`, Windows) | MSVC uses `/Zc:__cplusplus` and `/Zc:preprocessor`. Clang accepted untested. |
| CMake / Generators | CMake `>= 3.24` (`>= 3.30` for presets) | Ninja (Linux & Windows Developer prompt), Visual Studio 2022+ (Windows default preset), Unix Makefiles. |
| Python Environment | Python `>= 3.12, < 3.15` managed by `uv` | `pyproject.toml` (`package = false`) + `uv.lock`; CI and installers pin `uv 0.12.19`. |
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

# Package a built tree with EULA Attachment A cuBLAS runtime libraries
python3 tools/package_release.py --tag v0.11.0 --platform linux-x64 --bundle-cublas-dir /usr/local/cuda/lib64 --out dist

# Docker (image tag/entrypoint retain internal basalt naming)
docker build -t project-elysium --build-arg BASALT_MODELS=all .
```

Key CMake options: `BASALT_MODELS` (`all`), `BUILD_TESTING` (`OFF`), `BASALT_BUILD_BENCH` (`OFF`), `WERROR` (`OFF`), `PEER_ADA` (`OFF`), `PEER_AMPERE` (`OFF`), `BASALT_NVTX` (`ON`), `BASALT_PYTHON_ENV`, `BASALT_BOLT`.

## Executables & CLI Subcommands (`cmake/programs.cmake`, `src/program/cli/`)

- `bin/basalt` — main engine & launcher CLI:
  - `basalt serve --open` — zero-arg launch into idle picker mode (`GET /health` returns `200 idle`), opening the chat-first web UI to load local discovered models on demand.
  - `basalt serve <short-name>` / `basalt serve --config basalt_config.json` — starts the OpenAI/Anthropic server using a discovered short name, direct model path, or v2 JSONC config (invokes `<install_root>/.venv` Python and reads `data/profiles`).
  - `basalt models [--all] [--json] [--dir DIR]` — read-only discovery across Hugging Face caches and local `.basalt`/Direct-HF folders with architecture, size, and hardware fit tags (`VRAM`, `VRAM+RAM`, `3-Tier NVMe`).
  - `basalt connect [claude|codex|opencode|curl]` — probes the server and prints shell snippets (`--shell pwsh|bash`), performs atomic `0o600` config merges (`--write`, `--dry-run`), launches `claude`/`codex` directly (`--exec -- <args>`), or runs a live 2-call streaming + tool-call wire check (`--check`, `--url`, `--port`, `--model`, `--api-key`, `--json`).
  - `basalt doctor`, `--model FILE`, `--serve`, `--version`, `--list-flags`, `--gpu-plan`.
- `bin/basalt-bench` — standard benchmark, quality suite, and KLD harness.
- `bin/basalt-vision` — optional image/video encoder sidecar (`tools/vision/`).
- `bin/basalt-device` — device utility (dependency of `basalt-bench`).

## Elysium-Added CLI Flags (`10` Flags in `data/flags.toml`)

| Flag | Values / Default | Models (`data/flags.toml`) | Behavior |
| :--- | :--- | :--- | :--- |
| `--min-expert-slots N` | integer `>= 0`, default `0` (off) | all | `--serve`: defer new batch admissions (`BWAIT`) while active GPU expert slots across cards `< N` (requires `batch_running() && !reproducible`; warns post-`prepare()` when inactive). |
| `--max-itl-ms MS` | `f64 >= 0`, default `0.0` (off) | all | `--serve`: defer new batch admissions (`BWAIT`) when calibrated next-round decode latency prediction `> MS` (requires `batch_running() && !reproducible`; calibrates `dcost` by default on `deepseek41` and `mistral5`; warns on startup when inactive). |
| `--tree-wy MODE` | `auto\|on\|off`, default `auto` | `qwen35`, `qwen35moe` | Hybrid GDN draft-tree geometry & SpecLA commit mode (`auto`: branching UBTree + SpecLA when VRAM-resident, linear sequential IEEE-`expf` commit skipping SpecLA scratch on offloaded MoE; `on` / `off` override). Never alters math or `INFO lossy=`. |
| `--preload-mode MODE` | `auto\|on\|off`, default `auto` | `qwen35moe`, `deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash` | RAM expert tier preload policy (`auto` eagerly preloads RAM-homed experts when all MoE layers fit in VRAM+RAM with `>= 2 GiB` headroom; `on` always preloads; `off` defers to demand reads). |
| `--diag-residency-exact` | switch, default off (`by_hand = true`) | `qwen35`, `qwen35moe` | Opt-in `0-ULP` GPU↔CPU NVFP4 decode expert reduction (`expert_f32_repro.cu` + FP64-exact CPU SwiGLU; accepted on `qwen35`/`qwen35moe`, active on `qwen35moe` routed NVFP4 decode experts; `0 B` VRAM when off, leaves `INFO lossy=none`). |
| `--diag-w4a16-prefill` | switch, default off (`by_hand = true`) | `qwen35`, `qwen35moe` | Diagnostic switch routing NVFP4 prompt prefill through W4A16 BF16 dequant+cuBLAS / TMA instead of `Ozaki-S3` (mutually exclusive with `--lossy-fp4-prefill`, exit code `2`; leaves `INFO lossy=none`). |
| `--lossy-fp8-prefill` | switch, default off | `qwen35`, `qwen35moe` | Opt-in lossy W8A8 FP8 activation quantization during prompt prefill (changes output; emits warning + `INFO lossy=` + `INFO purity=lossy`). |
| `--lossy-fp4-prefill` | switch, default off | `qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2` | Opt-in lossy `S=1`/`S=2` FP4 activation quantization during prompt prefill instead of exact `Ozaki-S3` (sets `INFO lossy=` + `INFO purity=lossy`; toggleable live via Console Precision pill / `POST /api/precision`). |
| `--lossy-gdn-tc` | switch, default off | `qwen35`, `qwen35moe` | Opt-in lossy TF32/BF16 tensor-core GDN prefill recurrence (changes output; emits warning + `INFO lossy=` + `INFO purity=lossy`). |
| `--lossy-cpu-act-quant MODE` | `f32\|q8`, default `f32` | `qwen35moe`, `gemma4`, `hy4flash` | CPU activation quantization for NVFP4 expert layers only (`f32` lossless default; `q8` opt-in lossy Q8 with per-token outlier bypass; non-NVFP4 layers unaffected). |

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
- **Allowlisted standard system/CUDA/HF variables (`19` `env_std` entries):** `CUDA_VISIBLE_DEVICES`, `CUDA_MODULE_LOADING`, `CUBLAS_WORKSPACE_CONFIG`, `PATH`, `HOME`, `TEMP`, `TMP`, `TMPDIR`, `LD_LIBRARY_PATH`, `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `VSLANG`, `COMPUTE_SANITIZER`, `COLORTERM`, `NO_COLOR`, `TERM`, `WINDIR`, `LC_CTYPE`.
- **Full-env child-process pass-throughs (`3` `env_passthrough` files):** `serve/engine/lifeline.py`, `serve/engine/vision.py`, and `serve/connect.py`.
- **Platform dynamic lookup (`1` `env_platform_dyn` entry):** `src/platform/dynlib.cpp`.

## Model Loading Paths: Direct-HF `.safetensors` vs `.basalt`

1. **Direct Hugging Face `.safetensors` (`ModelSourceKind::Safetensors`, Elysium — `7` architectures, text-only):** Detected by `is_safetensors_path(path)` in `src/core/model_file.cpp` and resolved through the `SafetensorsLayoutProvider` registry + `serve/models/hf_{layouts,tokenizer}.py` with zero offline conversion and `VirtualGguf` (`no_mmap=true`). Supported end-to-end across `bin/basalt serve`, `bin/basalt models`, `bin/basalt doctor`, `bin/basalt --serve`, `bin/basalt --gpu-plan`, and `bin/basalt-bench` for pre-quantized checkpoint **directories** of all **`7` families**: `qwen35`, `qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, and `qwen4exp`. Direct `basalt serve` / `basalt doctor` paths must be checkpoint directories and are text-only: `--vision`, individual `.safetensors` files, raw unquantized BF16 checkpoints on Option-C families, and the `4` `.basalt`-only families (`ernie55`, `glm5next`, `hy4flash`, `mistral5`) require `.basalt` packs.
2. **`.basalt` packed model files (`ModelSourceKind::Basalt`, upstream):** Native format across all `11` registered architecture IDs for both CLI and `basalt serve` / `basalt doctor`; supports multimodal `--vision`, multi-part packs, embedded GGUF metadata, expert profiles (`data/profiles/*.prof`), and `tools/convert/`. See [`.basalt` Model File](../model-file.md).
