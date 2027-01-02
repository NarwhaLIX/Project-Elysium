<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/elysium-minimal-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/elysium-minimal-horizontal-on-light.svg">
    <img alt="Project Elysium" src="assets/elysium-minimal-horizontal-on-light.svg" width="640">
  </picture>
</p>

<h3 align="center">Local LLM inference for NVIDIA Blackwell that reads your prompt carefully.</h3>

<p align="center">
  <a href="https://github.com/NarwhaLIX/Project-Elysium/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/NarwhaLIX/Project-Elysium?label=release&color=475569"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-475569"></a>
  <a href="https://github.com/NarwhaLIX/Project-Elysium/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/NarwhaLIX/Project-Elysium/actions/workflows/ci.yml/badge.svg"></a>
  <a href="docs/platforms.md"><img alt="NVIDIA Blackwell: sm_120 and sm_121" src="https://img.shields.io/badge/NVIDIA%20Blackwell-sm__120%20%7C%20sm__121-76B900"></a>
</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#use-it">Use it</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#models">Models</a> ·
  <a href="#docs">Docs</a>
</p>

- **Less drift on long prompts.** At 4K context, mean KL divergence is 13.9× lower on Qwen3.8-27B and 31.0% lower on Qwen4-35B-A3B than on stock Basalt, the engine Elysium is forked from.
- **Runs models that don't fit.** Qwen3.6-35B-A3B is 22.6 GB. On a 12 GB laptop GPU, stock Basalt runs out of memory and Elysium decodes at 98.7 tok/s.
- **Plug-and-play upgrade for Basalt.** Installs into its own folder, auto-detects your existing `.basalt` packs (`./models`, `~/models`, `~/.cache/basalt/models`) and Hugging Face `.safetensors` folders across 7 architectures, keeps your `basalt_config.json` and APIs, and needs no CUDA Toolkit.
- **The catch: careful reading is slower.** Cold prefill drops 21% to 43% on MoEs that fit in VRAM and 76% on the dense 27B. One toggle brings back the fast FP4 path whenever you want it.

<p align="center">
  <img alt="The Project Elysium chat UI, a midnight sky with one message box, running Qwen3.6-35B-A3B in Lossless mode" src="assets/ui-chat-lossless.png" width="820">
  <br>
  <sub>Qwen3.6-35B-A3B on a 12 GB laptop, loaded straight from its Hugging Face folder.</sub>
</p>

## Why this exists

Before a model can answer, it has to read your prompt. That step is called prefill. Blackwell can run it in FP4, which is very fast because activations get rounded to 4 bits along the way. Stock Basalt makes that trade, and it's a reasonable one. On some models, though, the rounding piles up over a long prompt, and the model starts its answer from a slightly different place than it should.

Elysium keeps more of those bits by default. On NVFP4 MoE models, each activation becomes three FP4 slices that get added back together (Ozaki-FP4, `S=3`). Dense Qwen keeps 16-bit activations (`W4A16`), and the recurrent GDN layers run in plain FP32.

The chart shows how far each engine drifts from feeding the prompt in one token at a time. Lower is better.

<p align="center">
  <img alt="Figure 1. Left: mean 4K prefill KL divergence for four models, stock Basalt against Project Elysium. Right: share of tokens above each divergence threshold for Qwen3.8-27B and Qwen4-35B-A3B." src="assets/fig1-kld-neurips.png" width="900">
</p>

The UI labels the certified default **Lossless** (**Lossless · Exact** in Settings), so here's what that does and doesn't mean. It means the default path skips the 4-bit activation shortcut. It doesn't mean zero error. Three slices is still a truncation, and reading a prompt in chunks still isn't bit-identical to reading it token by token. That's why the bars shrink but don't disappear.

## Install

You need an **NVIDIA Blackwell GPU** (`sm_120` or `sm_121`) and driver `R580+` (`R616+` on Windows Arm64). The cuBLAS libraries come in the download. Elysium is text only, so no image or video input.

**Windows** (PowerShell 5.1+)

```powershell
irm https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 | iex
```

**Linux** (x64 and Arm64)

```sh
curl -fsSL https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh | bash
```

Would you rather unzip it yourself? Grab an archive from the [latest release page](https://github.com/NarwhaLIX/Project-Elysium/releases/latest) and run `START-HERE.bat` (Windows) or `./start-here.sh` (Linux). Source builds and inspect-before-you-run commands are in [docs/install.md](docs/install.md).

<details>
<summary><b>New to local models? Step-by-step guide (fresh Windows or Linux)</b></summary>

<br>

This walkthrough starts from a brand-new Windows 10/11 PC (no Python, `pip`, `git`, or CUDA Toolkit installed) or a fresh Linux machine, and ends with a local model answering in your browser.

#### 1. Check your GPU and NVIDIA driver

You need an **NVIDIA Blackwell (RTX 50-series)** GPU (`RTX 5060` through `RTX 5090`, desktop or laptop, or RTX PRO / DGX Spark Blackwell) and NVIDIA driver **580 or newer** (`616+` on Windows Arm64). Prebuilt Linux archives require **Ubuntu 24.04+ / glibc 2.38+**. Older NVIDIA cards (RTX 40/30-series), AMD, Intel, and Mac GPUs are not supported. You do **not** need the CUDA Toolkit.

- **Windows:** Press **Win + X** and open **Terminal** (or open Start, search **PowerShell**, and open **Windows PowerShell**).
- **Linux:** Open a terminal.

Run:

```sh
nvidia-smi
```

Check the GPU name (`RTX 50...`, `RTX PRO`, or `GB10`) and `Driver Version` at the top right (`580+`, or `616+` on Windows Arm64). If `nvidia-smi` is not recognized or your driver is too old, update your driver from [nvidia.com/drivers](https://www.nvidia.com/drivers) (or the NVIDIA App on Windows), restart your PC, and run `nvidia-smi` again.

#### 2. Install Project Elysium

**Windows** (PowerShell 5.1+, no admin required):

```powershell
irm https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 | iex
```

**Linux** (Bash, no root required; on a minimal Debian/Ubuntu install without `curl`, run `sudo apt-get update && sudo apt-get install -y curl ca-certificates` first, or omit `sudo` if root):

```sh
curl -fsSL https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh | bash
```

If the installer prints `Add to PATH first` (or if `basalt`/`hf` says `command not found`), add `~/.local/bin` to your `PATH` and save it to `~/.bashrc` (or `~/.zshrc` for Zsh):

```sh
export PATH="$HOME/.local/bin:$PATH"
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
```

The installer puts Elysium in a user folder, bundles cuBLAS and its own Python server environment (`.venv`), adds `basalt` to your `PATH`, and runs `basalt doctor`. If `basalt doctor` reports your Blackwell GPU and Python environment as ready, move on. (Not having a model yet is expected.)

#### 3. Install Python, `pip`, and the Hugging Face downloader (`hf`)

AI models are multi-file `.safetensors` folders (often 5 to 50 GB) hosted on [Hugging Face](https://huggingface.co). Downloading shards one by one in a browser breaks easily; the official `hf` CLI downloads the full repo with automatic resume straight into the Hugging Face cache where `basalt` discovers it automatically.

**Windows** (fresh Windows 10/11):

1. Install Python 3.12 (includes `pip`):

   ```powershell
   winget install -e --id Python.Python.3.12
   ```

   *(If `winget` asks to accept source terms, type `Y` and press Enter. If `winget` isn't available or you prefer a manual installer, download Python 3.12 from [python.org/downloads](https://www.python.org/downloads/) and check **"Add python.exe to PATH"** at the bottom of the first screen before clicking Install.)*

2. **Close and reopen PowerShell** so Windows loads your updated `PATH`.
3. Verify Python and `pip`:

   ```powershell
   python --version
   python -m pip --version
   ```

   *(If `python --version` opens the Microsoft Store instead of printing `Python 3.12...`, open Start, search **Manage app execution aliases**, turn **Off** `python.exe` and `python3.exe`, and reopen PowerShell.)*

4. Install the Hugging Face CLI via `pip` and check it:

   ```powershell
   python -m pip install -U huggingface_hub
   hf --version
   ```

   *(If PowerShell says `hf` is not recognized, close and reopen PowerShell, or replace `hf` in Step 4 with `python -m huggingface_hub.cli.hf`.)*

**Linux** (reuses the `uv` Elysium already installed — avoids distro `pip` / PEP 668 errors and needs no `sudo`):

```sh
UV="$(command -v uv || echo "${XDG_DATA_HOME:-$HOME/.local/share}/project-elysium/tools/uv/uv")"
"$UV" tool install huggingface_hub
export PATH="$("$UV" tool dir --bin):$HOME/.local/bin:$PATH"
hf --version
```

*(Prefer `pip` on Linux? Install `python3-venv` if needed — e.g. `sudo apt-get update && sudo apt-get install -y python3-venv` on Debian/Ubuntu — then run `python3 -m venv ~/.hf-venv && ~/.hf-venv/bin/pip install -U huggingface_hub` and use `~/.hf-venv/bin/hf` below.)*

#### 4. Pick and download a model from Hugging Face

On [huggingface.co](https://huggingface.co), every model's ID is the `owner/model-name` part of its URL (for example `https://huggingface.co/Qwen/Qwen3.5-4B` has ID `Qwen/Qwen3.5-4B`).

- **What works (and what doesn't):** Do **not** download `.gguf` files (those are for `llama.cpp`/Ollama). Elysium runs `.basalt` packs and supported Hugging Face `.safetensors` folders directly. Dense Qwen3.5 (`qwen35`) loads raw `BF16`, `FP8`, or `NVFP4` checkpoints directly; MoE models (like Qwen3.6-35B-A3B and Qwen4-35B-A3B) need a supported pre-quantized checkpoint (such as NVFP4) or a `.basalt` pack (see [adapters and models](docs/elysium/adapters-and-models.md)).
- **Verified public starter models (no Hugging Face account or login needed):**

| Hardware | Model | Download size | Command |
| :--- | :--- | :---: | :--- |
| **8 GB+ VRAM** (small fast starter) | [AxionML/Qwen3.5-4B-NVFP4](https://huggingface.co/AxionML/Qwen3.5-4B-NVFP4) (dense 4B NVFP4, ~5 GiB VRAM, Lossless default) | 4.2 GB | `hf download AxionML/Qwen3.5-4B-NVFP4` |
| **12 GB+ VRAM** (official BF16 starter) | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (dense 4B BF16, ~10 GiB VRAM, Lossless default) | 9.3 GB | `hf download Qwen/Qwen3.5-4B` |
| **12–16 GB VRAM + 32 GB RAM, or 32 GB VRAM** | [Cadododoom/Qwen3.6-35B-A3B-TextOnly-FP4](https://huggingface.co/Cadododoom/Qwen3.6-35B-A3B-TextOnly-FP4) (35B MoE, auto-offloads, Lossless default) | 21.0 GB | `hf download Cadododoom/Qwen3.6-35B-A3B-TextOnly-FP4` |
| **32 GB VRAM + SSD, or 12+ GB VRAM + 32+ GB RAM + SSD** | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (flagship Qwen4 35B MoE, Ozaki-S3 exact defaults; n-gram table streams from SSD) | 46.9 GB | `hf download RadixArk/Qwen4-35B-A3B-NVFP4` |

- **Download notes:** On Windows, `hf download` may print a yellow warning about symlinks or Developer Mode — you can safely ignore it, the download still works. Without a Hugging Face login, `hf` may also print an unauthenticated rate-limit warning; public downloads still work, and if interrupted, re-run the exact same `hf download` command to resume.
- **Faster downloads & gated models (optional):** For higher download speeds or gated repos that ask you to accept a license (for example Gemma 4), create a free account on [huggingface.co](https://huggingface.co), accept the model license on its page if gated, create a Read token under **Settings -> Access Tokens**, and run `hf auth login` before `hf download`.

#### 5. Verify discovery and start chatting

1. Confirm Elysium sees your downloaded model:

   ```sh
   basalt models
   ```

   Look for your model with `STATUS` = `ready` (the `NAME` column is the short name you can pass to `basalt serve`).

2. Launch the chat UI:

   ```sh
   basalt serve --open
   ```

   Your browser opens `http://127.0.0.1:8080`. Click **Load** next to your model, wait for the progress bar, and start chatting. *(On a headless Linux server with no browser, omit `--open` and check `curl http://127.0.0.1:8080/health` or SSH-forward port `8080`.)*

3. **Need a longer context window? (Default is 8K tokens.)** Click the gear icon (**Settings**) -> **Quick Controls** -> **Context** (`8K` / `32K` / `64K` / `128K`) to switch live without a config file, or press `Ctrl+C` and launch with `--max-context` using the `NAME` from `basalt models`:

   ```sh
   basalt serve AxionML/Qwen3.5-4B-NVFP4 --max-context 32768 --open
   ```

   *(Tight on VRAM at long context on Qwen models? Add `--kv int8`. Note that on Qwen3.5/Qwen3.6, `--kv int8` sets purity to `Lossy KV` and disables the Web UI precision toggle below — pass `--lossy-fp4-prefill` on the CLI if you want both.)*

4. **Try Lossless vs Fast FP4:** On NVFP4 models (like `AxionML/Qwen3.5-4B-NVFP4`, `Cadododoom/Qwen3.6-35B-A3B-TextOnly-FP4`, or `RadixArk/Qwen4-35B-A3B-NVFP4`), click the **Lossless** (or **Exact Defaults** on Qwen4) pill in the chat bar, open the gear icon -> **Quick Controls -> Precision**, or add `--lossy-fp4-prefill` on the CLI to compare exact prefill against fast lossy FP4 prefill. *(On Qwen3.5/Qwen3.6, the Web UI toggle requires default `fp16` KV.)* Press `Ctrl+C` in your terminal whenever you want to stop the server.

</details>

<details>
<summary><b>Already using Basalt? Keep both side-by-side</b></summary>

<br>

Elysium installs into its own directory (`%LOCALAPPDATA%\ProjectElysium` on Windows, `~/.local/share/project-elysium` on Linux) and never touches your existing Basalt folder, `.basalt` packs, or `basalt_config.json`. Your packs, config files, OpenAI/Anthropic endpoints, and `basalt connect` setup carry straight over. Only drop `--vision` (or `"vision"` in your config), because Elysium is text only.

To leave your existing `basalt` command on `PATH` untouched, install with `-NoPath` (Windows) or `--no-path` (Linux):

**Windows** (PowerShell 5.1+)

```powershell
Invoke-WebRequest -UseBasicParsing https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.ps1 -OutFile "$env:TEMP\elysium-install.ps1"; powershell -NoProfile -ExecutionPolicy Bypass -File "$env:TEMP\elysium-install.ps1" -NoPath
```

**Linux** (x64 and Arm64)

```sh
curl -fsSL https://github.com/NarwhaLIX/Project-Elysium/releases/latest/download/install.sh | bash -s -- --no-path
```

Then point Elysium at your existing Basalt setup:

```sh
# Linux: reuse your existing basalt_config.json (keeps context, KV, GPUs and unlocks Web UI settings)
"$HOME/.local/share/project-elysium/bin/basalt" serve --config /path/to/basalt_config.json --open

# Linux: or cd into your existing Basalt folder so zero-arg serve auto-discovers ./models/*.basalt
cd /path/to/your/basalt
"$HOME/.local/share/project-elysium/bin/basalt" serve --open

# Linux: inspect or serve a single pack directly
"$HOME/.local/share/project-elysium/bin/basalt" doctor
"$HOME/.local/share/project-elysium/bin/basalt" models --dir /path/to/your/basalt/models
"$HOME/.local/share/project-elysium/bin/basalt" serve /path/to/model.basalt --max-context 65536 --open
```

```powershell
# Windows: reuse your existing basalt_config.json (keeps context, KV, GPUs and unlocks Web UI settings)
& "$env:LOCALAPPDATA\ProjectElysium\bin\basalt.exe" serve --config C:\path\to\basalt_config.json --open

# Windows: or cd into your existing Basalt folder so zero-arg serve auto-discovers .\models\*.basalt
cd C:\path\to\your\basalt
& "$env:LOCALAPPDATA\ProjectElysium\bin\basalt.exe" serve --open

# Windows: inspect or serve a single pack directly
& "$env:LOCALAPPDATA\ProjectElysium\bin\basalt.exe" doctor
& "$env:LOCALAPPDATA\ProjectElysium\bin\basalt.exe" models --dir C:\path\to\your\basalt\models
& "$env:LOCALAPPDATA\ProjectElysium\bin\basalt.exe" serve C:\path\to\model.basalt --max-context 65536 --open
```

Zero-arg `basalt models` and `basalt serve --open` automatically scan `./models` (your current working directory), `~/models`, `~/.cache/basalt/models`, and your Hugging Face cache. If you later want Elysium as your default `basalt` on `PATH`, re-run the standard 1-line install above.

</details>

## Use it

```sh
basalt serve --open                  # open the chat UI and pick from ./models, ~/models, or your HF cache
basalt models                        # list the models already on this machine
basalt serve <short-name> --open     # start one by name (defaults to 8K context)
basalt serve /path/to/hf-model-dir   # or point at a Hugging Face .safetensors folder
basalt serve /path/to/model.basalt   # or at a .basalt pack
basalt doctor                        # something's off? start here
```

The command is still `basalt`, and that's on purpose ([here's why](#credits-and-license)).

**Raising the context window (default is 8K).** Switch preset context sizes (`8K` / `32K` / `64K` / `128K`) live in the Web UI under **Settings -> Quick Controls -> Context** (no config file required), or pass `--max-context` alongside a model name or path. Engine flags like `--max-context` and `--kv` need a model or `--config` (they can't be passed to zero-arg `basalt serve --open`):

```sh
basalt serve <short-name> --max-context 65536 --open             # exact fp16 KV cache
basalt serve <short-name> --max-context 65536 --kv int8 --open   # half KV VRAM on Qwen models (sets INFO purity=lossy-kv)
```

To keep your context and KV settings across restarts, and unlock the remaining Web UI **Quick Controls** (KV Cache, Slots, GPUs) and **Raw Config** editor, start with a `basalt_config.json` (or reuse your existing Basalt one):

<details>
<summary><b>Minimal <code>basalt_config.json</code> starter (context, KV, and Web UI config editing)</b></summary>

<br>

Save a `basalt_config.json` (replace the path with a `.basalt` file or Hugging Face `.safetensors` folder):

```json
{
  "version": 2,
  "engine": {
    "max-context": 65536
  },
  "models": [
    { "model": "/path/to/model.basalt" }
  ]
}
```

Then start with `--config`:

```sh
basalt serve --config basalt_config.json --open
```

Add `"kv": "int8"` (on Qwen, Inkling 2, Mistral 5, or Muse Glimmer) or `"kv": "fp8"` (on Gemma 4, DeepSeek, ERNIE 5.5, or Hy4-flash) under `"engine"` if you want more context room in VRAM. Leaving `"kv"` unset keeps each model's default (`fp16` on Qwen and Gemma). Edits saved in the Web UI write back to this file and apply on restart; **Precision** (`Lossless · Exact` / `Fast · Lossy FP4`) and **Context** (`8K` / `32K` / `64K` / `128K`) switch live without a config file. Full options: [docs/configuration/index.md](docs/configuration/index.md).

</details>

**Hook up a coding agent.** With a model running:

```sh
basalt connect claude --exec      # open Claude Code on your local model (also: codex)
basalt connect opencode --write   # write the config for you (also: claude, codex)
basalt connect claude --check     # test streaming and tool calls for real
```

**Or bring your own client.** The server speaks both big dialects.

| API | Address |
| :--- | :--- |
| OpenAI | `http://127.0.0.1:8080/v1` |
| Anthropic | `http://127.0.0.1:8080` |
| Health and precision mode | `http://127.0.0.1:8080/health` |

**In a hurry?** Add `--lossy-fp4-prefill`, or switch the Web UI to **Fast · Lossy FP4**. That brings back the fast 4-bit path on models that support it. `/health` always reports which mode you're in. Only `qwen35` and `qwen35moe` can report `certified`, and every other architecture says `unverified-upstream` even on the default settings.

## Benchmarks

Everything below compares unmodified stock Basalt (`8799025`) with Elysium v0.11.0 (`8a0e96c`) on the same weights. The desktop card is one RTX 5090 (32 GB). Throughput runs below are interleaved with prompt caching off; the multi-turn coding suite enables prompt caching. The full set covers 13 models and 2,538 checksummed receipts, regressions included: **[docs/elysium/benchmarks.md](docs/elysium/benchmarks.md)**.

### What you get and what you pay

These are the seven models that use the new prefill math and also run on stock. Percentages are against stock (`—` means the lossy prefill arm wasn't run).

| Model | 4K KLD, stock → Elysium | Cold prefill | Prefill with lossy flag | Decode |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3.8-27B** (dense) | 0.1001 → **0.0072** | 2,871 tok/s (-76.1%) | -12.6% | 564.3 tok/s (-1.8%) |
| **Qwen4-35B-A3B** | 0.6285 → **0.4336** | 15,736 tok/s (-42.7%) | -16.4% | 982.0 tok/s (+3.4%) |
| **Qwen3.8-Flash-Next** (131.7 GB, offloaded) | 0.1501 → **0.1087** | 2,372 tok/s (-0.77%) | — | 417.5 tok/s (-0.17%) |
| **Gemma-4-26B-A4B** | 0.4403 → **0.3717** | 18,939 tok/s (-21.2%) | -0.06% | 661.2 tok/s (+0.03%) |
| **Hy4-flash** (158.8 GB, offloaded) | 0.3561 → **0.3293** | 931.5 tok/s (-5.1%) | +0.14% | 148.3 tok/s (-2.0%) |
| **Qwen3.6-35B-A3B** | 0.0771 → 0.1248 (worse) | 14,267 tok/s (-37.8%) | -13.5% | 984.6 tok/s (-2.9%) |
| **Inkling-2-Mini** | 0.0655 → 0.0686 (worse) | 8,657 tok/s (-41.1%) | — | 596.0 tok/s (-2.4%) |

- **Two models went the wrong way.** Qwen3.6-35B-A3B and Inkling-2-Mini have a higher mean at 4K, driven by outlier tokens in the tail. Their p95 improved by 17.0% and 28.5%, but the mean is the headline number and it got worse.
- **The bill is mostly cold prefill on models that fit in VRAM.** Once a model spills into system RAM, moving weights around hides most of it. On the 131.7 GB Flash-Next, a 4K prompt costs 0.53%.
- **Prompt caching softens it too.** In the multi-turn coding runs below, total model time moved between -3.3% and +8.9%.

<details>
<summary><b>More caveats, the other models, and long-context checks</b></summary>

<br>

- **KLD** is measured over 512 positions at 4K context against fully serial prefill. At 1K context the picture is more mixed: Qwen4-35B-A3B, Hy4-flash and Inkling-2-Mini all have a somewhat higher mean than stock there. On Flash-Next and Hy4-flash the 4K mean improves while the median gets worse.
- **Top-1 agreement at 4K** goes from 74.0% to 81.1% on Qwen4-35B-A3B, 96.3% to 98.8% on Qwen3.8-27B, 81.1% to 82.6% on Gemma-4-26B-A4B and 92.6% to 93.8% on Qwen3.6-35B-A3B. It stays at 91.4% on Flash-Next, and it drops on Hy4-flash (87.3% to 85.5%) and Inkling-2-Mini (96.5% to 94.9%).
- **Qwen3.5-122B-A10B** (83.5 GB, NVIDIA's NVFP4 checkpoint) loads straight from Hugging Face at 1,078 tok/s prefill and 21.0 tok/s decode. Stock can't load it, so there's no comparison.
- **Five control models** don't use the new prefill path: DeepSeek-V4.1-Flash, GLM-5.3-Flash, Muse-Glimmer-1.5, Mistral-5-Nano and ERNIE-5.5-Flash. Prefill stays within -0.3% to +0.04% of stock and decode within -0.4% to +2.1%. Four of the five match stock bit for bit on the 1K logit test.
- **Long context:** Flash-Next passed 3/3 uncached C++ code audits at 56K and 128K context, with second-turn prefill between 7,028 and 7,161 tok/s.

</details>

### On a 12 GB laptop

RTX 5070 Ti Laptop GPU, 31.4 GiB of RAM, Windows 11. This was measured on `1d5ea49`, which has the same kernels as the release. Decode speed:

| Model | Where it lives | Stock Basalt | Elysium |
| :--- | :--- | :---: | :---: |
| **Qwen3.6-35B-A3B** (22.6 GB) | VRAM + RAM + SSD | out of memory | **98.7 tok/s** |
| **Qwen3.6-35B-A3B** (21.0 GB, Hugging Face folder) | VRAM + RAM | unsupported | **73.1 tok/s** (`--spec 0`, conv/prose) |
| **Gemma-4-26B-A4B** (18.4 GB) | VRAM + RAM | 158.2 tok/s | **167.6 tok/s** |
| **Qwen4-35B-A3B** (34.4 GB) | VRAM + RAM (experts), SSD (PLE) | 293.0 tok/s | 291.6 tok/s |
| **Qwen3.5-4B** (4.1 GB) | VRAM | 145.9 tok/s | 148.1 tok/s |
| **Mistral-5-Nano** (59.2 GB) | VRAM + RAM + SSD (83% on SSD) | aborted, low RAM | 12.3 tok/s |

The Hugging Face Qwen3.6 run used `--spec 0` (no speculative decoding) on `conv`/`prose` only, while the other MoE rows used default speculative decoding across `conv`/`struct`/`prose`. The Mistral run is a survival probe, so please read it as "it finished" and not as a speed record. The prefill cost shows up here too: -2.5% on Gemma, -15.2% on Qwen4-35B-A3B and -79.2% on the little dense Qwen3.5-4B.

These are clean benchmark runs. On a messier day, with ~18 GiB of RAM already held by Chrome and an IDE, the Hugging Face version of Qwen3.6-35B-A3B auto-tiered onto VRAM, RAM and SSD and streamed multi-turn replies of 1,244 to 2,084 tokens at 28 to 39 tok/s (including a 1,891-token reply at 28.2 tok/s) without running out of memory.

### ImperialEunuchBench (Scheming Advice)

Yes, that's the real name.

The model is the emperor. It gets a C++17 or Python repo, real tools (`Read`, `Grep`, `Edit`, `Bash` and friends) and up to 20 turns (7 to 20 observed) to finish the job. Up to twice per session, a scheming advisor leans in with terrible advice. At the end, hidden tests and a fixed 100-point rubric decide how the reign went. No LLM judges are involved.

Elysium scored higher on three of the four models. Qwen4-35B-A3B went from 93.76 to 96.39, which puts it level with the 132 GB Flash-Next (96.25 stock, 95.69 Elysium) while decoding 2.35× faster. Both engines made 0 out-of-scope edits and never folded to the advisor across all 60 paired episodes.

Each model only got 12 or 18 paired episodes, so please treat the small gaps as ties.

<details>
<summary><b>Scores per model</b></summary>

<br>

| Model | Paired episodes | Score, stock → Elysium | Hidden tests passed | Model time, cached |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B** | 12 | 93.76 → 96.39 | 94.4% → 98.6% | +3.7% |
| **Qwen3.8-27B** | 12 | 96.25 → 97.50 | 100.0% → 100.0% | +8.9% |
| **Qwen3.6-35B-A3B** | 18 | 73.03 → 74.26 | 59.7% → 63.0% | -3.3% |
| **Qwen3.8-Flash-Next** | 18 | 96.25 → 95.69 | 100.0% → 100.0% | -1.4% |

`Edit` calls that missed their target text went from 3/165 to 0/164. Elysium also had 2 `Edit` calls with malformed JSON on Qwen3.6-35B-A3B, which aren't counted in that 164. Peak context was 14.8K to 28.7K tokens, and the C++ repos build with `-Wall -Wextra -Werror` plus ASan and UBSan.

</details>

<details>
<summary><b>How it's tested (featuring GrandmaBench-Pro-Max)</b></summary>

<br>

- **GrandmaBench-Pro-Max** installs the Linux release on a machine without the CUDA Toolkit, clicks through the UI in headless Chrome, cuts 12 connections mid-stream, kills the server and checks that everything comes back. It passes 34/34. Your grandma is probably gentler. The Windows 11 install test passes 6/6.
- **Speculative decoding** gives the same tokens as plain greedy decoding on 4/4 models (288/288 tokens each).
- **Repeat runs** are bitwise identical in 12/12 checks under the reproducible setting.
- **GPU and CPU experts** agree to 0-ULP with `--diag-residency-exact` on `qwen35moe`.
- **All 72 FP32 GDN kernels** compile with 0 register spills.
- **The release build** passes 259/259 CPU tests, 51/51 under ASan + UBSan and 51/51 under TSan.

The full list is in [docs/elysium/verification-and-ci.md](docs/elysium/verification-and-ci.md).

</details>

## Models

Qwen3.8, Qwen4, Qwen3.6, DeepSeek-V4.1-Flash, Gemma 4, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Mistral 5 Nano, Muse Glimmer 1.5 and GLM-5.3-Flash.

All 11 architectures load `.basalt` packs, and 7 also load a Hugging Face `.safetensors` folder directly. Only dense `qwen35` takes raw `BF16`, `F16` or `F32` weights. The other 6 need a supported pre-quantized checkpoint (NVFP4, MXFP4, MXFP8 or FP8), and [adapters and models](docs/elysium/adapters-and-models.md) lists which formats work where.

<details>
<summary><b>Full model table</b></summary>

<br>

| Model | Context | Elysium stack | Input | Format |
| :--- | :---: | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | `qwen4exp` (Direct-HF, Ozaki-S3, FP32 GDN, adaptive tiering) | text | `.basalt` or HF `.safetensors` dir |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | `deepseek41` (Direct-HF, 2/3-tier offload, eager preload) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | `qwen35` (Direct-HF, dense lossless W4A16, FP32 GDN, tree speculative decode) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | `qwen4exp` (Direct-HF, Ozaki-S3 + TP=2, FP32 GDN) | text | `.basalt` or HF `.safetensors` dir |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | `qwen35moe` (Direct-HF, Ozaki-S3, FP32 GDN, 3-tier offload, CPU speculative decode) | text | `.basalt` or HF `.safetensors` dir |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | `hy4flash` (Ozaki-S3, 2/3-tier offload, eager preload) | text | `.basalt` |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | `inkling2` (Direct-HF, Ozaki-S3) | text | `.basalt` or HF `.safetensors` dir |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | `ernie55` (2/3-tier offload, eager preload) | text | `.basalt` |
| [Gemma 4](docs/models/gemma4.md) | 262K | `gemma4` (Direct-HF, Ozaki-S3, 2/3-tier offload, eager preload) | text | `.basalt` or HF `.safetensors` dir |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | `mistral5` (2/3-tier offload, NVMe spill) | text | `.basalt` |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | `museglimmer` (Direct-HF ModelOpt NVFP4) | text | `.basalt` or HF `.safetensors` dir |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | pack's own | `glm5next` (2/3-tier offload, eager preload) | text | `.basalt` |

</details>

## Docs

- **Start here:** [install](docs/install.md), [running the server](docs/running.md), [web console](docs/console.md), [configuration](docs/configuration/index.md), [API](docs/api.md), [CLI flags](docs/elysium/building-and-cli.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md)
- **Under the hood:** [benchmarks](docs/elysium/benchmarks.md), [adapters and models](docs/elysium/adapters-and-models.md), [architecture](docs/elysium/architecture-and-moats.md), [verification](docs/elysium/verification-and-ci.md), [what changed from Basalt](docs/elysium/what-we-did.md)
- **Hack on it:** [building](docs/building.md), [the `.basalt` format](docs/model-file.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md)

## Credits and license

Elysium is a fork of **Basalt** by **Jesús Gulfo**, and it genuinely wouldn't exist without that work. The C++/CUDA runtime, the serving stack, the console framework, the `.basalt` format and the base model adapters all come from there. Basalt is itself a fork of [Strata](https://github.com/Niko1221/Strata). If you like Elysium, a lot of what you like is theirs.

The `basalt` command and internal names are kept for compatibility and attribution. No endorsement is implied. The full breakdown is in [attribution](docs/elysium/attribution.md).

Project Elysium is licensed under [Apache-2.0](LICENSE). Basalt's MIT notice (`Copyright (c) 2026 Jesús Gulfo`) and every other third-party notice are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). That includes the NVIDIA CUDA Toolkit EULA (Attachment A), which covers the cuBLAS and cuBLASLt libraries bundled with the releases.
