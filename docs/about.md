# About Project Elysium

Project Elysium is a Blackwell-focused, lossless-first local inference engine for large language models. It targets single NVIDIA Blackwell GPUs (`sm_120` on Linux and Windows x64, `sm_121` integrated Blackwell on Arm64) with optional Ada/Ampere peer cards for MoE experts, speaks the OpenAI and Anthropic APIs, and ships a [web console](console.md) with a fail-closed runtime purity badge (`/health`).

Key Project Elysium additions on `int/e2b @ 18d0aee` include ratcheted lossless-purity and graveyard CI linters, direct zero-conversion multi-shard Hugging Face `.safetensors` loading for `qwen35`/`qwen35moe`, `Ozaki-FP4 (S=3)` and pure-FP32 GDN prefill kernels, single-pass `TreeWY-SpecLA` and position-keyed FP64 `Gumbel-FGS`, `qwen35moe` hybrid VRAM/RAM/SSD `ExpertTier` offloading with `RLS_ExactC_v05` and Belady Shield, multi-shard `DirectFile`/`io_uring` staging, `W6-02b` SSD-only leaf shedding, and a zero-VRAM host-DDR5 MTP-1L drafter.

See [Project Elysium Documentation](elysium/index.md), [Adapters & Model Support Matrix](elysium/adapters-and-models.md), and [Verification & CI](elysium/verification-and-ci.md) for full scope and current status.

## What is Basalt

Project Elysium is built on MIT-licensed **Basalt** (`v0.11.0`, imported at `8799025`), an inference engine founded by Jesús Gulfo (`Copyright (c) 2026 Jesús Gulfo`; see [`LICENSE`](../LICENSE)). Basalt supplies the core C++/CUDA/Python pipework (`namespace basalt::*`, `include/basalt/`, `bin/basalt*`, `.basalt` pack format, serving stack, web console framework, and the upstream model adapters). No endorsement by Basalt is implied.

Third-party notices (including Strata, Project Maya, ggml/llama.cpp, ExLlamaV3, Infernix, ninfer, ingine-batch, and others) are preserved verbatim in [`THIRD_PARTY_LICENSES`](../THIRD_PARTY_LICENSES). Full attribution details are in [Upstream Attribution & Licensing](elysium/attribution.md).
