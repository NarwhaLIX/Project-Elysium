# Install and Run Project Elysium

Project Elysium ships **zero-build prebuilt release archives** (with app-local bundled cuBLAS runtime libraries — no CUDA Toolkit installation needed to run) and also builds cleanly from source. This walkthrough covers NVIDIA Blackwell GPUs (`sm_120` on Linux/Windows x64, `sm_121` integrated Blackwell on DGX Spark / RTX Spark Arm64; see the [Arm64 guide](arm64.md)). For full toolchain options and all `10` Elysium CLI flags, see [Building & CLI](elysium/building-and-cli.md).

---

## Option 1: Prebuilt Zero-Build Release (Recommended)

Prebuilt archives bundle NVIDIA CUDA Toolkit EULA Attachment A `cublas`/`cublasLt` runtime libraries inside `bin/` (no display driver or `cudart` DLLs; `cudart` is statically linked), so you only need an **NVIDIA driver `>= 580`** (`R616+` on Windows Arm64) — **zero CUDA Toolkit installation required**.

### 1. Run the 1-line installer (zero admin / zero root)

The installers fetch `release.json`, verify archive SHA-256 hashes fail-closed, unpack into a user-owned folder (`%LOCALAPPDATA%\ProjectElysium` on Windows, `~/.local/share/project-elysium` on Linux), bootstrap pinned SHA-256-verified **`uv 0.12.19`** if `uv` is absent, run `uv sync --locked --inexact --no-dev`, wire `basalt` onto your user `PATH`, and run `basalt doctor`.

**Windows (PowerShell 5.1+, published GA release):**

```powershell
Invoke-WebRequest -UseBasicParsing https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 -OutFile $env:TEMP\elysium-install.ps1; powershell -NoProfile -ExecutionPolicy Bypass -File "$env:TEMP\elysium-install.ps1"
```

**Linux (x64 & Arm64, published GA release):**

```sh
curl -fsSL --proto '=https' --tlsv1.2 https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh -o /tmp/elysium-install.sh && bash /tmp/elysium-install.sh
```

> [!NOTE]
> **Pre-release & repository visibility rule:** Prebuilt 1-line installs require a **published** release on a **public** repository. GitHub's `/releases/latest/download/` does not resolve to pre-releases — to install a published pre-release (for example `v0.11.0-rc1`), pass **both** the tagged download URL and the explicit tag flag:
>
> - **Windows PowerShell:** `Invoke-WebRequest -UseBasicParsing https://github.com/NarwhaLIX/Project-Elysium/releases/download/v0.11.0-rc1/install.ps1 -OutFile $env:TEMP\elysium-install.ps1; powershell -NoProfile -ExecutionPolicy Bypass -File "$env:TEMP\elysium-install.ps1" -Tag v0.11.0-rc1`
> - **Linux Bash:** `curl -fsSL --proto '=https' --tlsv1.2 https://github.com/NarwhaLIX/Project-Elysium/releases/download/v0.11.0-rc1/install.sh -o /tmp/elysium-install.sh && bash /tmp/elysium-install.sh --tag v0.11.0-rc1`

### 2. Or unpack a release archive manually (`START-HERE.bat` / `start-here.sh`)

Every release archive includes a root launcher (`START-HERE.bat` on Windows, `start-here.sh` on Linux) that syncs `.venv` on first launch and runs `bin/basalt serve --open`:

- If you unpack an archive offline/manually without `uv` already installed on `PATH`, install `uv` from <https://docs.astral.sh/uv/getting-started/installation/> (or run the 1-line installer above — using the tagged URL for pre-releases) and re-run `START-HERE.bat` or `./start-here.sh`.

### 3. Discover models, launch, and connect agents

```sh
basalt models                                          # read-only scan of HF cache & local .basalt dirs (--all, --json, --dir DIR)
basalt serve --open                                    # start in zero-arg idle picker mode (scans ./models, ~/models, ~/.cache/basalt/models, HF cache)
basalt serve <short-name> --max-context 65536 --open   # launch a discovered model directly with custom context (default is 8192)
basalt serve --config /path/to/basalt_config.json --open  # reuse an existing Basalt config & unlock Web UI Quick Controls
basalt connect claude --exec                           # launch Claude Code against the local server (also: codex)
basalt connect opencode --write                        # merge local server config for claude, codex, or opencode (--dry-run previews)
basalt connect claude --check                          # verify live streaming + tool calling (also: codex, opencode, curl)
```

> [!TIP]
> **Migrating from Basalt:** Pass `-NoPath` (Windows) or `--no-path` (Linux) to install side-by-side without shadowing your existing `basalt` on `PATH`. Your `.basalt` packs and `basalt_config.json` carry straight over (only drop `--vision` / `"vision"`, since Elysium is text-only). If you run zero-arg `basalt serve --open` from inside your existing Basalt folder, `./models/*.basalt` is discovered automatically.

---

## Option 2: Build from Source

### 1. Check prerequisites

- Run `nvidia-smi` and verify a Blackwell GPU (`sm_120` or `sm_121`) with driver branch **`580`** or newer (`data/min-driver.txt`).
- Install **CUDA Toolkit `>= 13.0`** (`>= 13.4` on Windows Arm64), including cuBLAS runtime libraries.
- Install a C++20 compiler: **GCC `>= 13`** (Linux) or **MSVC `>= 19.44`** / Visual Studio 2022 `17.14+` (Windows).
- Install **CMake `>= 3.24`** (`>= 3.30` for presets) and **Ninja** (or Visual Studio generator on Windows).
- Install **[uv](https://docs.astral.sh/uv/getting-started/installation/)** for Python `>= 3.12, < 3.15` (`pyproject.toml` / `uv.lock`).

Platform details are in [Platforms](platforms.md).

### 2. Configure and build

From the repository root:

```sh
# Option A: preset workflow (builds bin/ and .venv/)
cmake --workflow --preset release

# Option B: explicit Ninja build with tests enabled
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=all
cmake --build build -j
```

To build only a subset of model adapters, pass `-DBASALT_MODELS=qwen35moe` (or a semicolon-separated list from `cmake/models.cmake`). Sync the Python runtime environment if not created by the preset and verify the machine with `doctor`:

```sh
uv sync
```

| System | Command |
| :--- | :--- |
| Windows | `.\bin\basalt.exe doctor` |
| Linux | `./bin/basalt doctor` |

Resolve any failed check before loading a model (for source builds on Windows, ensure the CUDA 13 `bin` directory is on `PATH`).

---

## 3. Load a local model

Project Elysium accepts two model sources depending on the architecture (see [Adapters & Model Support Matrix](elysium/adapters-and-models.md)):

1. **Direct Hugging Face `.safetensors` directory (zero conversion, text-only)** — supported across **`7` architectures**: `qwen35`, `qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, and `qwen4exp` (pre-quantized checkpoints; see `serve/models/hf_layouts.py` and [Adapters & Model Support Matrix](elysium/adapters-and-models.md) for per-family format checks).
2. **Local `.basalt` pack** — all **`11` registered architecture IDs** (required for the `4` `.basalt`-only families `ernie55`, `glm5next`, `hy4flash`, `mistral5`; build locally from a source checkout with `tools/convert/convert.py` — see [`.basalt` Model File](model-file.md)).

You can launch in three ways:

- **Zero-arg picker:** run `basalt serve --open` (or `START-HERE.bat` / `./start-here.sh`) and pick any local model discovered from `./models` (current working directory), `~/models`, `~/.cache/basalt/models`, or your Hugging Face cache. Note: engine flags such as `--max-context` and `--kv` require naming a model or using `--config`.
- **Short-name launch:** run `basalt models` to list discovered ready models, then launch with `basalt serve <short-name> --max-context 65536 --open` (omitting `--max-context` defaults to `8192`).
- **Explicit config file (persists settings & unlocks Web UI Quick Controls / Raw Config):** create `basalt_config.json` (or reuse your existing Basalt one) and pass `--config /path/to/basalt_config.json` (relative `--config` paths resolve from the current working directory):

```json
{
  "version": 2,
  "engine": {"max-context": 65536},
  "models": [{"model": "<PATH_TO_MODEL_DIR_OR_BASALT_FILE>", "alias": "local-model", "gpu": 0}],
  "server": {"port": 8080}
}
```

| System | Start the server |
| :--- | :--- |
| Windows | `.\bin\basalt.exe serve --config basalt_config.json --open` |
| Linux | `./bin/basalt serve --config basalt_config.json --open` |

---

## 4. Verify health, purity & agent connectivity

Open <http://127.0.0.1:8080/health> in a browser and confirm `"loaded": true` (or `"status": "idle"` in zero-arg picker mode before selecting a model). Inspect the fail-closed purity fields (`purity`, `lossless_certified`, and `active_lossy_flags`); see [Verification & CI](elysium/verification-and-ci.md#6-runtime-truthful-fail-closed-health-purity-info-purity).

Connect Claude Code, Codex CLI, OpenCode, or `curl` from the terminal or via the Web Console's topbar **Connect** popover:

```sh
basalt connect claude --check   # 2-call live wire check (streaming pong + get_weather tool call)
basalt connect claude --exec    # launch Claude Code pointed at the local server
```

Point any OpenAI-compatible client to `http://127.0.0.1:8080/v1` (or Anthropic-compatible client to `http://127.0.0.1:8080`), or stop the server with `Ctrl+C`.
