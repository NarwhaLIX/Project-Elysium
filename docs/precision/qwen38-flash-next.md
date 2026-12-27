# Qwen3.8-Flash-Next precision

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

Where Flash-Next rounds and what each rounding costs. Guide: [Flash-Next](../models/qwen38-flash-next.md).
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

Test setup: RTX 5090 at 400 W with an RTX 5060 Ti at 180 W as the peer expert tier, 128 GB of system RAM. Each number names its
build. Geometry: 2560 hidden, 4 hyper-connection streams, 48 layers (36 GDN, 12 QSA), 512 experts, top-10.

## Summary

- **Drafting does not change output** unless `--relaxed-drafting` is set. With the tiers pinned, 275 of 275 greedy prompts gave
  identical tokens on both packs tested (IQ3_XXS and IQ3_S), and every full-vocabulary logit row matched bit for bit.
- **Lossy flags are opt-in:** `--relaxed-drafting`, `--route-prior`, `--route-tail-skip`. Each is named in one start warning,
  which `basalt-bench` shows too; it marks such a run LOSSY, and a community run refuses them.
- Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- **Quantized once.** GGUF packs keep their blocks. The NVIDIA NVFP4 pack keeps NVIDIA's expert codes and scales bit for bit and
  quantizes each dense tensor once from BF16. A pack from an FP4-Local checkpoint keeps its expert codes and scales the same way
  (the CSF scale streams decode bit for bit), quantizes each MXFP8 projection once after an exact widening to f32, and stores the
  NVFP4 n-gram table as Q8_0.
- **Only one rounding costs measurable quality by default:** Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).

## Where each stage rounds

| Stage | Format | Arithmetic |
|---|---|---|
| Routed experts (GGUF packs) | GGUF blocks, byte for byte; mixed types across layers, and within one (UD-IQ1_S: IQ2_S gate, IQ2_XXS up) | q8_1 activations, dp4a or int8 mma, fp32 scales |
| Routed experts (NVFP4) | NVIDIA's E2M1 codes and UE4M3 scales, 4.5 bits/weight; FP32 tail `{s_gate, s_up, s_down}` | q8_1 activations, exact int32 per 16-value sub-block, fp32 scales; tails applied in fp32 |
| Routed experts ([EXL3 packs](exl3.md)) | Checkpoint mul1 trellises and fp16 sign-and-scale vectors | fp32 Hadamard transforms per expert and matrix. The GPU uses fp16 hi/lo activations and fp32 MMA sums. The CPU uses int16 activations and int32 block sums. |
| Dense projections (attention, GDN qkv/z/out, QSA) | Q8_0 (or Q6_K in the NVFP4 pack; Q4_K/Q5_K/Q6_K in others) | q8_1 activations, int8 tensor-core dot, exact int32 per 32 block |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored | fp32 activations and sums |
| Hyper-connections | int8 copy, one fp16 scale per 32 inputs (`hc8`); the hc read takes fp32 activations | fp32 sums; the up product uses fp16 hi/lo mma |
| Token embedding | GGUF type; one row dequantized to fp32 per token | fp32 |
| Output head | Q8_0 (NVFP4 pack) or Q6_K (IQ3_S pack) | two-stage in verify, see [head](#two-stage-verify-head) |
| Drafter | Q8_0 and BF16 dense; Q2_0 experts in VRAM | proposes only; verify decides |
| KV cache | fp16 (default), int8 (fp16 scale per 64), nvfp4, k8v4, k8v5 (experimental) | K/V dequantized to fp32; scores and softmax fp32 |
| GDN state and conv history | fp32 | fp32 |

Decode activations are int8 (q8_1) into every quantized matmul. The hc read stays fp32 (llama.cpp quantizes it to Q8_0).

### Expert tiers

GPU experts run the same kernels on every tier, so an expert gives the same bits on either card. CPU experts quantize activations with
ggml's `vec_dot_type` (Q8_K per 256 for i-quant gate/up, Q8_0 for down). They round a layer's routed output slightly differently *(delta omitted pending verified runs)*, so
which experts sit where changes the last bits. Pin `--adapt-swaps 0 --peer-adapt-swaps 0` for identity checks, or run both sides with
`--reproducible`: it keeps the adaptive placement but takes its decisions from fixed costs, so greedy requests replayed one at a time
place their experts the same way. Both settings return prompt loans before decode, so a copy's completion time does not pick the
expert tier. This changes which path computes an expert, not the arithmetic of either path.

### Prefill

Prefill is a different computation from decode: fp16 and BF16 GEMMs, int8 MMQ, and FP4 tensor cores for NVFP4 experts. The gate
scores the decode path. A solo request reads a part of up to `--short-read` tokens (64) through decode windows; a batch slot reads
every part batched, so a short prompt rounds differently solo and in a slot (about 1e-3 relative in the GDN state). Decode rows
themselves have the same bits solo and batched ([greedy identity](quality.md#greedy-identity)).

| Path | Format | Rounding |
|---|---|---|
| Dense projections | fp16 weights and activations, cuBLAS, fp32 accumulate | fp16 activations |
| Routed experts, MMQ | q8_1 activations, int8 mma | int8 activation rounding (every MMQ format) |
| Routed experts, FP4 tensor cores (NVFP4, chunks of 1,024 or more) | E2M1 activations with a UE4M3 scale per 16 values and one fp32 scale per token; `mma kind::mxf4nvf4` | W4A4; numerics change against MMQ |
| Routed experts, fused int8 (native packs, chunks of 2,048 or more): IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K or Q8_0 gate/up (uniform, plus IQ2_S+IQ2_XXS on v1), Q2_0, IQ4_NL or Q8_0 down (plus Q4_K down where 256 divides expert width) | weights decoded to their exact int8 values in the mma fragments, int8 activations, int32 dot products, fp32 scales and sums | the same int8 activation rounding as MMQ, summed in another order (rel RMS 3e-5 to 6e-5 against the earlier fused kernels) |
| Routed experts, CPU pool (chunks under 2,048 tokens) | ggml dot products, the same as decode's RAM tier | the CPU rounding above |
| Attention | int8 and fp16 KV: q and p in fp16, one fp16 mma, fp32 accumulate | output within 1.5e-3 of an FP64 reference |
| GDN | chunked delta rule, 16 tokens per chunk; state and gates fp32; BF16 and TF32 tensor cores | output depends on where the 16-token grid falls (about 1e-3 relative) |

Rounding moves with the chunking: the K/V rounding follows the chunk boundaries, and `--prefill auto` picks the chunk cap from the
placement (16,384 tokens on one card that holds every expert in VRAM, up to 65,536 when experts stream from RAM;
[guide](../models/qwen38-flash-next.md#long-prompts)). Prompts above the cap read in the fewest equal chunks under it. The CPU computes a fixed 0.6 of streamed prompt experts.
Split reads across cards match a main-card read *(KLD and top-1 figures omitted pending verified runs)*.

Measured prefill numbers (NVIDIA-checkpoint NVFP4 pack, 400 W + 180 W, T 3, int8 KV, 100-chunk gate unless noted):

| Measurement | Result |
|---|---|
| FP4 tensor cores vs MMQ, 2,049-token prompts, 24 chunks | — |
| FP4 vs MMQ, 8,193-token prompts, 6 chunks | — |
| FP4 vs MMQ speed, 400 W + 180 W, cold | — |
| CPU share 0 (all GPU) against 1 (all CPU), NVFP4 DQ6_K, 20 chunks | — |
| Fused int8 kernels for every format of a native pack, against the earlier kernels (GSQ-RCO IQ3_XXS, RTX 5080, 360 W; wikitext-2 KLD against llama.cpp on the same GGUF, 4 chunks of 16,384, 8,192 prefilled, paired) | — |
| Streamed walk from 2,048-token chunks instead of 6,144 (same setup, 12 chunks of 4,096, 2,048 prefilled, paired) | — |
| K-quant MMQ against the FP16 path | — |

## QAD checkpoint

The [QAD pack](../model-file/qwen38-flash-next.md#flash-next-qad-pack) keeps the routed experts bit for bit and re-quantizes the checkpoint's
MXFP8 projections and NVFP4 shared experts to Q6_K. Gate: 100 chunks, 400 W + 180 W, tiers pinned, int8 KV; decode is
`basalt-bench` on two cards, int8 KV.

| Pack | PPL | KLD mean | same top-1 | decode |
| --- | --- | --- | --- | --- |
| NVFP4 | — | — | — | — |
| QAD | — | — | — | — |
| QAD, Q8_0 dense | — | — | — | — |

*(QAD vs NVFP4 paired dKLD/dNLL omitted pending verified runs.)* The Q6_K re-quantization is
+0.0039 [+0.0025, +0.0053] of that KLD; the rest is the checkpoint, which the distillation made sharper on wikitext and
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

## Candidate expert quantization

Not shipped. Measured for #37: experts-only candidates built by swapping the
expert section of the NVFP4 pack (`tools/convert/convert.py --sections-from`); every other section byte-identical. Gate: 100
wikitext-2 chunks, int8 KV, T=3. One KLD base per table; values do not compare across bases.

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Pack | Experts | PPL | KLD mean | Same top-1 |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 (re-measured) | 63.3 GiB | — | — | — |
| IQ2_S gate/up, Q2_0 down, imatrix only | 34.6 GiB | — | — | — |
| IQ2_S gate/up, Q2_0 down, GPTQ + imatrix | 34.6 GiB | — | — | — |
| IQ3_XXS gate/up, Q2_0 down, imatrix only | 39.3 GiB | — | — | — |
| GSQ-RCO IQ3_XXS | 40.0 GiB | — | — | — |

- The down projection cannot take an IQ2_S (or any block-256) type: at `n_ff = 640` the rows are not whole 256-value blocks,
  and the native expert format rejects non-whole blocks. Down takes a 64-block (Q2_0, 2.25 bpw) or 32-block (IQ4_NL, 4.5 bpw)
  type, which matches the shipped native packs, pairing IQ gate/up with Q2_0 or IQ4_NL down.
- Encode with `llama-quantize`, not ModelOpt's Python encoder: the same 48x512 experts take about 7 minutes in C++ against
  about 30 h in Python. Any GPTQ step runs in Python first; `llama-quantize` encodes.
- The GSQ-RCO IQ3_XXS row is not allocation-matched to the candidates. Its allocation file
  ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/tensor-allocation)) gives down
  IQ4_NL on 18 of 48 layers and Q2_0 on 30, where the candidates are Q2_0 throughout, and mixes gate/up over IQ2_XXS (18),
  IQ2_XS (20), IQ2_S (20), IQ3_XXS (12) and IQ3_S (26) across the 96 fused-expert tensors, where the candidates are uniform
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Pack | Experts | PPL | KLD mean | Same top-1 |
| --- | ---: | ---: | ---: | ---: |
| Matched allocation, unsloth imatrix | 39.9658 GiB | — | — | — |
| GSQ-RCO IQ3_XXS | 39.9658 GiB | — | — | — |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
0.0584 (gap 0.07). A faithful GPTQ run in this setup would have to beat GSQ at matched allocation by more than the 0.07
median gap (0.22 mean), with the imatrix source held fixed. Paired intervals were not recorded for either table.

## Measured costs

Gate: 100 chunks, 400 W + 180 W, tiers pinned. Paired against the default (Q6_K dense, int8 KV),
the mean over chunks with a 95% interval. **Lossless** means the interval contains 0 or the output is bitwise equal. **Measurable**
means it excludes 0.

| Switch | Paired dKLD [95% CI] | Top-1 points | Verdict |
|---|---|---|---|
| Q6_K dense projections, against BF16 dense | -0.0072 [-0.0086, -0.0058] | — | measurable |
| Q6_K dense, against Q8_0 dense | -0.0059 [-0.0074, -0.0043] | — | measurable |
| Q8_0 dense, against BF16 dense | -0.0014 [-0.0025, -0.0003] | — | measurable |
| int8 hc copy (`hc8`) in decode | -0.0002 [-0.0014, +0.0011] | — | lossless |
| int8 activations into GDN and QSA projections | -0.0004 [-0.0014, +0.0006] | — | lossless |
| int8 activations into the shared expert | +0.0005 [-0.0004, +0.0014] | — | lossless |
| int8 activations into the head | — | — | — |
| int8 activations into routed experts (W4A8) | +0.0002 [-0.0008, +0.0012] | — | lossless |
| fast math and approximate intrinsics | -0.0003 [-0.0012, +0.0006] | — | lossless |
| int8 KV against fp16 KV | +0.0000 [-0.0010, +0.0010] | — | lossless |
| fp16 KV prompt attention, one fp16 mma against hi + lo parts | -0.0003 [-0.0012, +0.0006] | — | lossless |
| k8v4 KV | +0.0056 [+0.0038, +0.0073] | — | measurable |
| CPU tier against GPU tiers | — | — | lossless |
| prompt path against decode | -0.0000 [-0.0010, +0.0009] | — | lossless |
| verify window width, T 1 against T 3 | 0 | — | lossless, 5,100 of 5,100 rows bitwise equal |
| fp16 against fp32 indexer keys (below 2,048 tokens) | 0 | — | no effect, 25,500 of 25,500 rows equal |
| Q5_0 down layers on MMQ prefill and the device-planned decode tail, against the dequant GEMM and the host-planned tail: UD-Q3_K_XL (20 such layers) | -0.0005 [-0.0014, +0.0005] | — | lossless |
| the same on UD-Q2_K_XL (one such layer) | +0.0004 [-0.0006, +0.0013] | — | lossless |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

### K8V5 experiment (single RTX 5090, 475 W)

`--kv k8v5` is rotated Q8_0 K plus rotated Q5_1 V (928 bytes per cell). Measured on `Qwen3.8-FN-NVFP4.v2`, 100 wikitext
chunks of 512 tokens, T 3 verify windows, `--spec 5`, adaptation off, and `--expert-cache 9000` pinned: without a fixed slot
count the automatic tier sizes itself from free VRAM, placement moves between processes, and rows stop being comparable.

| Format | KLD mean | KLD p99.9 | Top-1 | PPL | KV pool |
|---|---:|---:|---:|---:|---:|
| fp16 | — | — | — | — | 2,048 B/cell |
| int8 | — | — | — | — | 1,056 B/cell |
| k8v5 | — | — | — | — | 928 B/cell |
| k8v4 | — | — | — | — | 816 B/cell |

Paired over the 100 chunks, 95% chunk-bootstrap interval:

- k8v5 against int8 *(paired dKLD/top-1 omitted pending verified runs)*.
- k8v5 against fp16 *(paired dKLD/top-1 omitted pending verified runs)*.
- k8v5 against k8v4 *(paired dKLD/top-1 omitted pending verified runs)*.

The allocation deltas match the format exactly: at 4,096 cells the QSA layers take 5,505,024 B more than k8v4's pools and
6,291,456 B less than int8's, i.e. 112 B and 128 B a cell over 12 layers and 4,096 cells *(tail latency delta omitted pending verified runs)*.
while the mean is indistinguishable, and the maximum is below int8's (19.86 against 20.06). Verify-window width does not
change the output: T 1 and T 5 against T 3 are 5,100 of 5,100 rows bitwise equal, and two runs of one format with the
tiers pinned are row-for-row identical.

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

UD-IQ1_S, converted as shipped (layer 18: IQ2_S gate, IQ2_XXS up; each half on its own format's kernels, the same bits as
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

IQ2_S, IQ3_XXS and IQ3_S gate/up with Q5_1 down can use the device-planned tail. On the mixed IQ3_S-Q4 pack, enabling
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

## 6-bit dense projections

The NVFP4 pack's default `DQ6_K` stores attention q/k/v/o, GDN qkv/z/out and the shared experts' gate/up as Q6_K. The `DQ8` variant
stores them as Q8_0. Each tensor is quantized once from NVIDIA's BF16, never from the Q8_0 copy (which would round twice).

Speed, 400 W + 180 W, ABBA, 6 fresh processes per arm:

| Test | 8-bit dense tok/s | 6-bit dense tok/s | Change |
|---|---:|---:|---:|
| prose | — | — | — |
| conversation | — | — | — |
| structured | — | — | — |
| prefill 8K and 32K | — | — | — |

Quality: the Q6_K against Q8_0 dense row of [measured costs](#measured-costs).

## Drafting does not change output

The drafter proposes; verify decides. A window runs T rows (default 8) through the same kernels. Each row's logits equal plain decode's
at any width, and a rejected row leaves no trace. Solo windows of 17 to 32 rows use `rec_tree32_kernel` for the recurrence.
The wide cases in `dec_gdn_parity` check bitwise agreement across window widths from 1 to 32.

- **Exactness:** 275 prompts, 256 greedy tokens, `--spec 0` against `--spec 7`, tiers pinned. IQ3_XXS: 275 identical, 62,271 of 62,271
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
- **Forced windows:** Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- **Sampled requests** are drawn from the model's distribution, but the window length sets which random draw each position uses, so a
  seeded sampled reply can differ between window widths.
- **Logit bias** is applied on every verified row, and a draft is accepted only if it equals the biased pick. A -100 bias never yields
  the token. A biased request accepts fewer drafts.

## Request grammar

- **Grammar** is checked after each window. The first refused token is redrawn under the grammar mask, and the window ends there. The
  prompt is not constrained. Tool-call grammars start at the call opener. Relaxed drafting is off for a request with a grammar.

## Relaxed drafting

Under sampling, a draft with target probability P or more is kept even when the target's own draw would differ. At that row the output
is then greedy: total-variation distance from the model's distribution is 1 - p(d), and 0 elsewhere. Greedy, `logit_bias`, JSON
formats, the quality gate, batch slots and tool-name tokens stay exact.

Replay, per generated token (TV = mean total-variation per token; gain = extra tokens per window):

| Model | Temperature | Exact accept | P = 0.5 gain / TV | P = 0.3 gain / TV | P = 0.2 gain / TV |
|---|---|---|---|---|---|
| IQ3_S, natural prompts | 1.0 | — | — | — | — |
| IQ3_XXS, natural prompts | 1.0 | — | — | — | — |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

Quality, IQ3_S served with temperature 1.0, top_p 0.95, top_k 20, thinking off, paired per item: gsm8k (300 items) exact 0.947, P = 0.5
0.973 (+0.027 ± 0.020), P = 0.3 0.980 (+0.033 ± 0.022); MMLU-Pro (280) exact 0.682, P = 0.5 0.714 (+0.032 ± 0.040), P = 0.3 0.725.
The KLD gate cannot see this change, because it scores logits and relaxed drafting changes which token is emitted. Drafts kept by the
rule *(token-rate figures omitted pending verified runs)*. Diversity is what this costs; these tasks do not measure it.

`--relaxed-drafting` alone means 0.5 *(throughput gains omitted pending verified runs)*.

## Two-stage verify head

The verify window reads all 248,320 rows of the head for every column. Two stages avoid the full read:

- **Q8_0 head (NVFP4 pack), exact.** Each row is held as bit planes. A screen reads each row's block scales and bits 2 to 7, and
  bounds every logit with an interval that provably holds it. Rows whose upper bound reaches the column's K-th largest lower bound are
  scored exactly. Every consumer reads the exact head's values, so the result is lossless by proof. K is 1 for greedy, `top_k` for a
  sampled list of 64 or fewer, and 0 (all rows exact) otherwise. Exact rows per column on real inputs: K=1 2 on average; K=20 301;
  K=64 1,214.
- **Q6_K head (IQ3_S pack), approximate tail.** Every row is scored from a 2-bit copy. Rows within 4 of the 64th-best approximate logit
  are rescored exactly. The softmax tail outside them carries the copy's error *(RMS and recall figures omitted pending verified runs)*.
  at margin 4 on 3,614 real inputs.

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

## Several cards

`gpu-mode peer` on two cards against one card (BF16 KLD through the decode path, 100 chunks, `--kv int8`, window 3): 0.06174 against
*(paired KLD and top-1 figures omitted pending verified runs).* A peer's prompt stages run each card's own
cuBLAS algorithms; `--diag-main-card-bits` gives them the main card's and the stages are then bitwise
([diagnostics](../configuration/diagnostics.md)). `gpu-mode split` against `--diag-gpu-same` is bitwise under the same flag, tokens and logits.

## GDN split across two cards

With a peer card faster than the main card, each GDN mixer may be split by key head. The split changes reduction order, so output
changes in the last bits. Quality against the BF16 reference, swapped card order (peer at 400 W), NVFP4, 20 chunks, whole mixer against
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

## Video input

A video reaches the encoder as transformers' Qwen3VLVideoProcessor prepares it. On four clips the sampled frames, canvas, groups and
timestamps are identical. Frames convert to RGB with their own colour matrix, as PyAV's do *(per-pixel error figures omitted pending verified runs)*.
What differs is the resize: the image path's Pillow-style bicubic against torchvision's float antialiased bicubic.

A group's two frames go through the patch embedding's two temporal taps apart (W0 a + W1 b, rel L2 6e-7 to 9e-7 against double
precision). A picture keeps the summed taps. In the prompt, the template's whole video marker
becomes per-group `<t seconds>` text and pads, as the processor at the model's release (transformers 4.57.1) writes it.

## Lossy routing flags

What the two flags do, on every MoE model: [quality](quality.md#lossy-routing-flags). On Flash-Next they need the device-planned
MoE tail, and `--route-prior` adds LAMBDA to the router logit (the log probability of its softmax; bare 0.5).
`--route-tail-skip` alone is R 9 (k = 10).

Quality gate (100 chunks, 400 W + 180 W, int8 KV, both flags together) and prose decode:

| Pack | Flags | PPL | KLD mean | Same top-1 | Prose tok/s |
|---|---|---:|---:|---:|---:|
| IQ3_S | off | — | — | — | — |
| IQ3_S | 1.5 / 7 | — | — | — | — |
| NVFP4 | off | — | — | — | — |
| NVFP4 | 1.5 / 7 | — | — | — | — |
| NVFP4 | 16 / 1 | — | — | — | — |
| Q8_0 | off | — | — | — | — |
| Q8_0 | 16 / 1 | — | — | — | — |

The flags' speed comes from fewer misses, so it grows with the share
of experts outside VRAM, and so does the error. The bare defaults are not measured.
