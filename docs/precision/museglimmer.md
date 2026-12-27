# Muse Glimmer 1.5 precision

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

Where Muse Glimmer 1.5 rounds and how its output compares. Guide: [Muse Glimmer 1.5](../models/museglimmer.md). Pack:
[model file](../model-file/museglimmer.md).

## Summary

- **The weights are Meta's NVFP4 release, bit for bit.** The converter's verify step rebuilds every release tensor from
  the pack and compares bytes ([model file](../model-file/museglimmer.md#metas-bits-unchanged)).
- **Decode is A16:** every product takes the release's NVFP4 weights against bf16 activations. Teacher-forced on eight chat
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
  *(agreement percentage omitted pending verified runs);* the misses are near-ties).
- **The prompt path runs W4A4:** the MLP's activations rounded to NVFP4 with the release's static input scales (the
  release's recipe), the attention projections' with per-token scales; the embedding stays A16 and the prompt path runs no
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
- Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- **Greedy tokens do not depend on batching or drafting:** alone, in any slot and beside other slots, drafted or not, a
  request gives the same tokens; a split over several cards gives one card's.

## Weights

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Attention projections (q, gate, k, v stacked; o), MLP, embedding, head | NVFP4 planes (E2M1, an E4M3 scale per 16 values, the FP32 tensor scale) | the release's bytes, re-laid out losslessly |
| Norms | BF16 | as stored |
| The MLP's input scales | FP32 | as stored |

## Activations

The release trains the MLP's activations to NVFP4 (quantization-aware distillation) and serves the attention projections and
the head in BF16; it also allows W4A16 on hardware without NVFP4 activations. Both are measured here against the BF16 base
model ([meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)), fp32 on the CPU,
on eight chat-templated prompts (chat, code, a C bug fix, Spanish, Chinese, arithmetic, verse; 1,409 positions):

| NVFP4 weights with | mean KLD vs BF16 | median | p99 | top-1 vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| bf16 activations (A16) | — | — | — | — |
| MLP activations NVFP4, per-token scale (the training recipe) | — | — | — | — |
| MLP activations NVFP4, the release's static input scales (as ModelOpt runtimes serve it) | — | — | — | — |

A16 is closer to the base on every prompt. Decode runs A16; a prompt chunk runs the MLP with static-scale NVFP4 activations,
which reads long prompts at several times the A16 rate.

## The prompt path

Eight prompts: the first 101 tokens through the prompt path, then the next 601 rows scored by A16 decode (teacher-forced):

| Prompt path | vs A16: KLD / top-1 | vs MLP-NVFP4 static: KLD / top-1 | vs BF16: KLD / top-1 |
| --- | --- | --- | --- |
| MLP W4A4 (static scales), attention A16 | — | — | — |
| MLP and attention W4A4 (per-token scales) | — | — | — |

Rounding the attention's projections too moves the rows after the prompt three to four times as far.

## KV cache

`--kv fp16` (the default) keeps the keys and values in fp16; `int8` keeps signed 8-bit codes with an fp16 scale per 64
channels (272 bytes per position and layer against 512); `fp8` unit-scale E4M3; `nvfp4` stores the 13 global layers as Meta
publishes the cache (E2M1 codes, an E4M3 scale per 16 channels, 144 bytes) and keeps the window layers' rings fp16.
Eight prompts as above, against A16:

| `--kv` | mean KLD | top-1 |
| --- | ---: | ---: |
| fp16 | — | — |
| int8 | — | — |
| fp8 | — | — |

## Quality suite

[Quality suite v2](quality-suite.md) against Meta's BF16 model (meta-models/Muse-Glimmer-1.5-30B; the BF16 model wrote the
conversations' assistant turns and its own reference), 417 conversations, 322,164 assistant rows, `--kv int8`, `--spec 0`,
each row scored through decode. Error bars are the conversation bootstrap's.

| | rows | mean KLD | top-1 |
| --- | ---: | ---: | ---: |
| chat | 176,421 | — | — |
| code | 57,777 | — | — |
| long | 7,007 | — | — |
| multi | 55,328 | — | — |
| reason | 17,720 | — | — |
| tools | 7,911 | — | — |
| all | 322,164 | — | — |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*(per-domain KLD, top-1, and PPL ratio omitted pending verified Project Elysium runs).* The reference is in the
quality dataset.

## STQ packs

Community dense STQ-Trellis (`PAIR1`) packs
quantize all 260 attention and MLP projections across the 52 layers directly from `meta-models/Muse-Glimmer-1.5-30B` BF16
between 1.50 and 4.00 bpw (`rate_n = 24..64`, type IDs `192..212` in the `stq` section, allocating `0.50 bpw` more to
attention than MLP on average) while keeping the token embedding, output head, norms, vision tower and DFlash 2 drafter
unchanged:

- **Decode (`T = 1..64`):** trellis weights are decoded on the fly against Hadamard-128 rotated FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding. Outputs preserve exact 32-bit row identity across
  batch and window widths (`T = 1..64`), CUDA graph capture/replay, `--spec 16` verification, and `--gpu-mode split`.
- **Prompt (`M = 1..kChunk`):** attention and MLP projections default to block-scaled MXFP8 (`mxf8f6f4`, FP32
  accumulation) with row-invariant chunk splits (independent of chunk boundaries or split card cuts).

Measured over the full [quality suite v2](quality-suite.md) (`417` conversations, `322,164` assistant rows, same BF16
reference in the legacy upstream quality-v2 corpus,
`--quality-max-context 36864 --kv fp16 --spec 0`, `2000` paired bootstrap resamples):

| Pack | Avg bpw | Text weights | KLD mean | KLD median | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| Published `NVFP4` pack (`--kv fp16`) | ~4.5 | 14.59 GiB | — | — | — | — |
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 | 11.93 GiB | — | — | — | — |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 | 10.47 GiB | — | — | — | — |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 | 9.00 GiB | — | — | — | — |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 | 7.54 GiB | — | — | — | — |

Per-domain mean KLD / top-1 across the six domains:

| Domain | `STQ 3.50-Attn4.00` | Published `NVFP4` | `STQ 3.00-Attn3.50` | `STQ 2.50-Attn3.00` | `STQ 2.00-Attn2.50` |
|---|---:|---:|---:|---:|---:|
| `chat` (176,421) | — | — | — | — | — |
| `code` (57,777) | — | — | — | — | — |
| `long` (7,007) | — | — | — | — | — |
| `multi` (55,328) | — | — | — | — | — |
| `reason` (17,720) | — | — | — | — | — |
| `tools` (7,911) | — | — | — | — | — |

*(Paired bootstrap KLD, top-1, PPL ratio, and KV-switch deltas omitted pending verified Project Elysium runs; `--kv fp16` isolates weight error while `--kv int8` is recommended for serving.)*

Reproduce any row against `ref_glimmer15_bf16_assistant.safetensors` with:

```sh
basalt-bench --model Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --kv fp16 --spec 0 --quality --quality-ref ref_glimmer15_bf16_assistant.safetensors --quality-max-context 36864 --quality-boot 2000
```

## 8-bit packs

An 8-bit pack rounds the BF16 checkpoint's embedding, head and projections to MXFP8: per 32 values the smallest power of
two that brings the largest magnitude within E4M3's 448, each value divided by it and rounded to the nearest E4M3 code
(nearest even). The norms, the vision tower, the drafter and the KV cache are as in the NVFP4 pack.

- **Embedding:** a token's row is its codes times their scales, exact in fp32, then the norm.
- **Decode:** a product's input rows are rounded to Q8_1 (int8 with an fp16 scale per 32 values) and multiplied with the
  MXFP8 weights on the tensor cores, each block's dot exact, the sums in fp32 in one fixed order (W8A8): a row's bits do
  not depend on the window's other rows. The MLP's SwiGLU is taken in fp32 and rounded to Q8_1 for the down projection.
- **Prompt:** a product's input rows are rounded to MXFP8 (E4M3 codes, a power-of-two scale per 32 values) and multiplied
  on the block-scaled FP8 tensor cores with FP32 accumulation. The SwiGLU is fused into the gate and up product, written
  as fp16 and rounded to MXFP8 for the down projection.
- **Quality suite:** Meta's BF16 checkpoint as an 8-bit pack, over the [suite above](#quality-suite) (417 conversations,
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
  *(PPL ratio and NVFP4 KLD/top-1 measurements omitted pending verified Project Elysium runs).*
