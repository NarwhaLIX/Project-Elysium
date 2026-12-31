# About Project Elysium

Project Elysium is a Blackwell-focused, lossless-first local inference engine for large language models. It targets single NVIDIA Blackwell GPUs (`sm_120` on Linux and Windows x64, `sm_121` integrated Blackwell on Arm64) with optional Ada/Ampere peer cards for MoE experts, ships zero-build prebuilt installers with app-local EULA Attachment A cuBLAS runtime libraries, speaks the OpenAI and Anthropic APIs, and provides a chat-first 3-view [web console](console.md) with a fail-closed runtime purity pill (`/health`) and 1-click agent hookup (`basalt models`, `basalt connect`).

Key Project Elysium additions include ratcheted lossless-purity and graveyard CI linters, direct zero-conversion multi-shard text-only pre-quantized Hugging Face `.safetensors` loading across all `7` direct-HF families (`qwen35`, `qwen35moe`, `museglimmer`, `inkling2`, `gemma4`, `deepseek41`, `qwen4exp`), `Ozaki-FP4 (S=3)` dyadic EFT prefill across `6` NVFP4 architectures (`qwen35`, `qwen35moe`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2`), pure-FP32 GDN prefill, `--tree-wy` single-pass `TreeWY-SpecLA` and position-keyed FP64 `Gumbel-FGS`, 3-tier VRAM/RAM/NVMe `ExpertTier` offloading with `RLS_ExactC_v05` (active on `qwen35moe`, `gemma4`, and `qwen4exp`) and Belady Shield, multi-shard `DirectFile`/`io_uring` staging, Win11 WDDM/Dekker hybrid worker dispatch, `W6-02b` SSD-only leaf shedding, and a zero-VRAM host-DDR5 MTP-1L drafter.

See [Project Elysium Documentation](elysium/index.md), [Adapters & Model Support Matrix](elysium/adapters-and-models.md), and [Verification & CI](elysium/verification-and-ci.md) for full scope and current status.

## What is Basalt

Project Elysium is built on MIT-licensed **Basalt** (`v0.11.0`, imported at `8799025`), an inference engine founded by Jesús Gulfo (`Copyright (c) 2026 Jesús Gulfo`; see [`LICENSE`](../LICENSE)). Basalt supplies the core C++/CUDA/Python pipework (`namespace basalt::*`, `include/basalt/`, `bin/basalt*`, `.basalt` pack format, serving stack, web console framework, and the upstream model adapters). No endorsement by Basalt is implied.

Third-party notices (including Strata, Project Maya, ggml/llama.cpp, ExLlamaV3, Infernix, ninfer, ingine-batch, NVIDIA CUDA Toolkit EULA Attachment A cuBLAS runtime redistributables, and others) are preserved in [`THIRD_PARTY_LICENSES`](../THIRD_PARTY_LICENSES). Full attribution details are in [Upstream Attribution & Licensing](elysium/attribution.md).
