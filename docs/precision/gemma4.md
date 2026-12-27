# Gemma 4 precision

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

Where Gemma 4 rounds and how its output compares. Method: the [quality suite](quality-suite.md). Guide:
[Gemma 4](../models/gemma4.md).

## Summary

- **Against the BF16 model:** Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- **Experts in RAM do not cost quality:** the 26B A4B on a 16 GB card, with a fifth of its experts on the CPU, scores as on
  a 32 GB card that holds them all.
- **Greedy tokens (26B A4B):** on four prompts, greedy tokens follow HF transformers' BF16 model on the CPU until a
  near-tie: two run to the end of the reference, one parts at token 18 of 40, one at token 3, where HF's two best tokens
  are tied. Wikitext KLD is not used for this model: the instruction model after BOS on raw text is ill-conditioned (two
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
- **The dense models, same prompts:** *(token-agreement counts and nat gaps omitted pending verified Project Elysium runs; weight rounding rather than engine arithmetic shifts near-tie picks).*
- **Drafting does not change output.** Greedy drafted decoding gives plain decoding's tokens.
- **Batch windows do not change output.** A row's arithmetic does not depend on the rows beside it.

## Weights

| Tensors | Stored as | From the BF16 checkpoint |
| --- | --- | --- |
| Routed experts | NVFP4 (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | rounded once; the router's per-expert scale folded into the down scale |
| Routed experts of the `--experts-mxfp8` layers | MXFP8 (E4M3, a power-of-two scale per 32 values), the down rows zero-padded to whole 128-value blocks | rounded once, the router's per-expert scale folded into the down weights first |
| Attention and MLP projections | FP8 E4M3, an FP32 scale per matrix | rounded once; the MLP's inner width zero-padded to a multiple of 128 |
| MLP projections with `--mlp-nvfp4` (the 31B) | NVFP4 planes (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | rounded once, as the experts |
| Output head (tied embedding) | FP8 E4M3 rows, an FP32 scale per row | rounded once |
| Token embedding | BF16, in page-locked RAM | as stored |
| Router | F32, its input scale folded in | as stored |
| Norms, layer scalars | F32 | as stored |
| Assistant drafter's projections and head | FP8 E4M3 as above | drafting only: cannot change output |

## Where each stage rounds

| Stage | Format | Arithmetic |
| --- | --- | --- |
| Projections, MLP, head | FP8 E4M3 weights | decode: bf16 activations, fp32 sums; prompt chunks: activations rounded to E4M3 per row (scale amax / 448) on the FP8 tensor cores, fp32 accumulation |
| MLP with `--mlp-nvfp4` | NVFP4 planes | decode: bf16 activations, fp32 sums; prompt chunks: activations rounded to FP4 per row (one term, an E4M3 scale per 16 values, an FP32 scale per row) on the FP4 block-scaled tensor cores, fp32 accumulation |
| Routed experts | NVFP4 | decode: q8_1 activations, fp32 sums, the tail-scaled GELU gate in fp32; prompt chunks: two FP4 terms per activation row on the FP4 block-scaled tensor cores, the GELU gate in fp32, H rounded to two FP4 terms |
| Routed experts | MXFP8 | decode: q8_1 activations, fp32 sums, the GELU gate in fp32; prompt chunks: activations rounded to E4M3 per 32 values (a power-of-two scale) on the MXFP8 block-scaled tensor cores, the GELU gate in fp32, H rounded to fp16, then to E4M3 per 32 values |
| Routed experts in RAM | NVFP4, MXFP8 | on the CPU: Q8_0 activations, fp32 sums, the GELU gate in fp32; against the card's q8_1 path within about 1e-7 relative (`native_expert_parity --gemma4`) |
| Router | F32 | fp32 logits, softmax over the top 8 |
| Attention | fp16 or E4M3 caches | fp16 tensor cores with fp32 scores, softmax and sums; decode: the query as two fp16 terms (fp32-precise scores), probabilities fp16; prompt chunks: queries and probabilities fp16; a full layer's keys rotated from its stored values in fp32, then rounded to fp16 |
| Norms, residual, softcap | F32 | fp32 |

Prompt chunks round differently from decoded rows; a read of up to 16 tokens runs as decode windows and rounds as decoded rows.

## Attention caches

- **`--kv fp16` (default):** keys and values as fp16; a full layer whose keys are its values stores the normed values once.
- **`--kv fp8`:** E4M3 codes with a unit scale (keys and values are normed, so they fit without a scale).

## Against the reference

`basalt-bench --quality` against each model's vLLM BF16 reference ([quality suite](quality-suite.md)): the full set, assistant
rows, conversation-bootstrap error bars, one RTX 5090 at 400 W, drafting off, the prompt before a conversation's first scored
row read as prompt chunks and the rest in verify windows of 16. Conversations longer than 5,120 tokens (7 of 417) are skipped
at the default `--quality-max-context`.

| Pack | Conversations, rows | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| 12B, FP8 | 410, 208,899 | — | — | — |
| 26B A4B, NVFP4 experts, FP8 attention and MLP | 410, 216,477 | — | — | — |
| 31B, NVFP4 MLP, FP8 attention | 410, 203,794 | — | — | — |

*(Legacy third-party comparison scores omitted pending verified Project Elysium runs.)*
conversations (220,423 rows): it includes the 7 long ones, so it is not the same row set.

*(Smoke-slice KLD/top-1 measurements omitted pending verified Project Elysium runs.)*
