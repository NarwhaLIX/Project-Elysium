# Build and Run Project Elysium from Source

Project Elysium currently builds from source; prebuilt upstream Basalt release downloads and third-party Hugging Face `.basalt` pack links have been removed. This walkthrough covers a single NVIDIA Blackwell GPU on Linux or Windows x64. For Arm64 (`sm_121`, DGX Spark / RTX Spark), see the [Arm64 guide](arm64.md). For full requirements and all Elysium flags, see [Building & CLI](elysium/building-and-cli.md).

## 1. Check prerequisites

- Run `nvidia-smi` and verify a Blackwell GPU (`sm_120` or `sm_121`) with driver branch **`580`** or newer (`data/min-driver.txt`).
- Install **CUDA Toolkit `>= 13.0`** (including cuBLAS runtime libraries).
- Install a C++20 compiler: **GCC `>= 13`** (Linux) or **MSVC `>= 19.44`** / Visual Studio 2022 `17.14+` (Windows).
- Install **CMake `>= 3.24`** (`>= 3.30` for presets) and **Ninja** (or Visual Studio generator on Windows).
- Install **[uv](https://docs.astral.sh/uv/getting-started/installation/)** for Python `>= 3.12, < 3.15` (`pyproject.toml` / `uv.lock`).

Platform details are in [Platforms](platforms.md).

## 2. Configure and build

From the repository root:

```sh
# Option A: preset workflow (builds bin/ and .venv/)
cmake --workflow --preset release

# Option B: explicit Ninja build with tests enabled
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=all
cmake --build build -j
```

To build only a subset of model adapters, pass `-DBASALT_MODELS=qwen35moe` (or a semicolon-separated list from `cmake/models.cmake`).

> [!NOTE]
> On `int/e2b @ 18d0aee`, unmerged Linux CI fix `6f9e967` sits on `main` — avoid `-DWERROR=ON` on Linux GCC 13 until `6f9e967` is merged (see [What We Did](elysium/what-we-did.md#unmerged-ci-fix-on-main-6f9e967)).

Sync the Python runtime environment (if not created by the preset) and run `doctor`:

```sh
uv sync
```

| System | Command |
| :--- | :--- |
| Windows | `.\bin\basalt.exe doctor` |
| Linux | `./bin/basalt doctor` |

Resolve any failed check before loading a model (on Windows, ensure the CUDA 13 library directory is on `PATH`).

## 3. Load a local model

Project Elysium accepts two model sources depending on the architecture (see [Adapters & Model Support Matrix](elysium/adapters-and-models.md)):

1. **Direct Hugging Face `.safetensors` directory** (`qwen35` / `qwen35moe` only — zero offline conversion).
2. **Local `.basalt` pack** (all `11` registered architecture IDs; build locally with `tools/convert/convert.py` — see [`.basalt` Model File](model-file.md)).

Create `basalt_config.json` next to `pyproject.toml`:

```json
{
  "version": 2,
  "models": [{"model": "<PATH_TO_MODEL_DIR_OR_BASALT_FILE>", "alias": "local-model", "gpu": 0, "kv": "int8", "max-context": 8192}],
  "server": {"port": 8080}
}
```

| System | Start the server |
| :--- | :--- |
| Windows | `.\bin\basalt.exe serve --config basalt_config.json` |
| Linux | `./bin/basalt serve --config basalt_config.json` |

## 4. Verify health and purity

Open <http://127.0.0.1:8080/health> in a browser and wait until `loaded` is `true`. Check the purity fields (`lossless_certified` and `active_lossy_flags`); see [Verification & CI](elysium/verification-and-ci.md#6-runtime-fail-closed-health-purity-badge).

Point any OpenAI-compatible client to `http://127.0.0.1:8080/v1` with model `local-model`, or stop the server with `Ctrl+C`.
