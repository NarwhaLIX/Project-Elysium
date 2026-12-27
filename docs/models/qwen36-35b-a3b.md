# Qwen3.6-35B-A3B

> [!NOTE]
> **Elysium Support (`qwen35moe` — Full Stack):** `qwen35moe` is the only adapter with the full Project Elysium stack (direct HF `.safetensors` + `.basalt`, `NVFP4_SPLIT=47`/`Ozaki-S3`, pure-FP32 GDN default, `TreeWY-SpecLA`, `ExpertTier` offload + `Layer-Outer` + `RLS_ExactC_v05`, multi-shard `DirectFile`/`io_uring`, `W6-02b` SSD leaf shedding, and zero-VRAM host `CpuMtpDrafter`). Legacy upstream Basalt pack links and benchmark figures have been removed/blanked; see [Adapters & Model Support Matrix](../elysium/adapters-and-models.md) and [Benchmarks](../elysium/benchmarks.md).

A mixture-of-experts model built on the Qwen3.5/3.6 hybrid stack (`qwen35moe`). Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality: [precision](../precision/qwen36-35b-a3b.md).

## Pack

One `.basalt` file (21.1 GiB) converted from the official BF16 checkpoint ([Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0), with routed experts rounded to 4-bit NVFP4 on the GPU and the MTP drafter included:

- Build from a BF16 checkpoint or load a direct HF `.safetensors` directory: [model file](../model-file/qwen36-35b-a3b.md).

## Architecture

The `qwen35moe` architecture: 40 layers (30 gated delta-net, 10 gated attention), hidden size 2,048, 32 value heads, and 256 routed experts per layer (top-8 active) plus one shared expert. It shares the GDN, attention, tokenizer, chat dialect, and vision stack with `qwen35`, adding NVFP4 routed-expert FFN kernels for decode and prefill (resident on GPU when experts fit, or offloaded via `ExpertTier` under Project Elysium).

## Memory and cards

- **Single card only:** Weights and routed experts run on one Blackwell GPU (21.1 GiB `.basalt` pack) when they fit in VRAM, or offload routed experts across VRAM/RAM/SSD via `ExpertTier` under Project Elysium; multi-GPU (`peer` and `split`) is refused.
- **Context:** `--max-context`, default 8,192, up to 262,144 (past it with `--rope-scaling yarn --rope-scale F`). Supports `--kv fp16` (default), `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5` (9.1 KiB per position over the 10 attention layers against int8's 10.3; one card, not with `--kv-resident`).
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state from the
  KV pool while it holds a conversation ([running](../running.md#concurrent-requests)).

## Drafting

On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off). Draft steps run as CUDA graphs, and the draft head scores a reduced candidate vocabulary. Output is bitwise identical to plain decoding.

## Speed

No verified Project Elysium measurements are published yet for this model. Use `bin/basalt-bench` and record results in [Benchmarks](../elysium/benchmarks.md):

| Metric | Result |
| --- | :---: |
| Prompt read (`16K` / `32K` / `64K`) | — |
| Decode (`conv` / `struct` / `prose`) | — |
| Draft acceptance / avg draft length | — |
| Active lossy flags (`lossy=none` expected) | — |

