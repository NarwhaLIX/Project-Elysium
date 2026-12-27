# Hy4-flash precision

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

Where Hy4-flash rounds and how its output compares. Guide: [Hy4-flash](../models/hy4-flash.md).
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

## Summary

- **Against BF16:** Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- **Placement decides rounding.** A GPU expert and a CPU expert round their activations differently, so a different tier size
  can change the text. With the tiers pinned, a fixed prompt repeats exactly.
- **Drafting does not change output.** With the tiers pinned, drafted decoding gives plain decoding's tokens.
- **The output head is Q8_0 on the card.** The pack stores it in BF16 and the engine rounds it to Q8_0 as it loads. That is
  lossy against BF16, but within placement noise ([below](#the-output-head)).

## Weights

The published pack, from Tencent's BF16 checkpoint ([model file](../model-file/hy4-flash.md#hy4-flash-nvfp4-pack)). Every rounding is
deterministic and runs once in the converter; `convert.py --verify` repeats it and compares the bytes.

| Tensors | Stored as | From the BF16 checkpoint |
| --- | --- | --- |
| Routed experts (layers 1 to 41) | NVFP4 (E2M1, a UE4M3 scale per 16 values, an FP32 scale per matrix) | tensor scale amax / (6 x 448); per 16 values the UE4M3 scale with the least squared error among half to four times amax / 6 (the 27B pack's rounding) |
| Attention, latent, shared-expert, dense-FFN, Engram and indexer projections; token embedding | Q8_0 | ggml's reference rounding, byte for byte AngelSlim's Q8_0 tensors |
| Output head | BF16 | as stored; the engine rounds it to Q8_0 as it loads (ggml's reference rounding) |
| Norms, hyper-connections, router, biases | F32 | as stored |
| Engram table | E4M3 codes, no scale | each BF16 value to the nearest code, ties to even *(exact/RMS error omitted pending verified runs)* |
| Vision encoder and projector | BF16 (convolutions and position table F32) | as stored |
| DFly2 drafter | BF16 in the file; projections rounded as they load, the attention's gate and output and the MLP to Q4_0 and the rest to Q8_0 (ggml's reference roundings; `kv_b` stays BF16), vectors widened to FP32; the drafts pick from the target's Q8_0 head through a 2-bit copy of its rows, the rows near the copy's best scored exactly | drafting only: cannot change output |

The routed experts' weight RMS error is 0.081 in NVFP4 (the Q4_K_M test pack: 0.071 gate and up, 0.077 Q4_K down, 0.018 Q6_K
down on 19 layers).

## Where each stage rounds

| Stage | Format | Arithmetic |
| --- | --- | --- |
| Routed experts | NVFP4 | q8_1 activations on the GPU, Q8_0 on the CPU; prompt chunks of 256+ rows with all layer experts on the GPU run two-term FP4 activations on FP4 block-scaled tensor cores (fp16 SwiGLU and down intermediates, clamped SwiGLU limit 10, fp32 accumulation); shorter chunks and partial-GPU layers fall back to MMQ (int8 mma) |
| Q8_0 projections | Q8_0 (2D dense projections repacked in-place to `q8_planes`) | decode: `q8_1` activations (`native_q8_planes_mmvq` / paired `native_q8_planes_mmvq_segments`, one fp32 block-chain order across all window widths); prompt: `prefill::q8` int8 tensor cores (fp32 activation block scales, fp16 weight scales transposed into scratch, fp32 accumulation; fused `mul_sigmoid_q8_planes` / `swiglu_q8_planes`); 3D per-head `attn_k_b` / `attn_v_b` stay on Q8_0 MMQ (prompt) and `q8_0_heads_gemv` (decode) |
| Output head | Q8_0 | q8_1 activations, fp32 logits |
| Engram rows | E4M3 | decoded to fp32; the per-head norms and everything after in fp32, every norm with FP32's machine epsilon ([below](#the-engram-gates-epsilon)) |
| Norms, router, hyper-connections | F32 | fp32 |
| Sparse layers' rows | fp16 (`--kv fp8`: FP8 row, [below](#attention-caches)) | decode: fp32 scores, softmax and accumulation; prompt: fp16 tensor cores, fp32 accumulation |
| Window layers' rings | fp16 | as the sparse layers' rows |
| Indexer pooled keys | fp16 | a prompt scores them on tensor cores with the query in two fp16 halves |

A decode row's arithmetic does not depend on how many rows share its window.

## Attention caches

- **`--kv fp16` (default):** the rows as fp16, as Basalt's other models keep theirs and as llama.cpp's BF16 reference run kept
  its cache. The values fit fp16 with room: the latent is at most sqrt(512) x 0.652 = 14.8 and the rope values at most 89 over
  all 42 layers' weights, and fp16 has 3 more mantissa bits than BF16.
- **`--kv fp8`:** vLLM's `fp8_ds_mla` row of 656 bytes for the sparse layers. Bytes 0 to 511 are E4M3 codes of the 512 latent
  values, rounded to BF16 first; bytes 512 to 527 four fp32 scales, one per 128 values, each
  `2^ceil(log2(max(amax / 448, 1e-4)))`; bytes 528 to 655 the 64 roped values in BF16. A code is `E4M3(v / scale)`, to nearest
  even, saturating. A code times its power-of-two scale is exact in BF16 and in fp16, so every reader decodes the row exactly:
  decode attention in fp32, prompt attention's tensor cores in fp16, the drafter's gather into its fp16 scratch. The window
  rings and the pooled keys stay fp16.
- **`--kv fp8` against BF16:** Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- Needles in a 253,410-token prompt are found with both formats.
- Pin the tier when comparing formats: this model declares no `quality_flags` for the gate, so pass `--expert-cache N` (and the
  same count) to both runs. Without it the freer VRAM of fp8 moves experts onto the card and the two runs are not comparable: an
  unpinned pair reads 0.2085 against 0.2030, the opposite sign to the pinned one.

## Experts and placement

- **Tiers round differently.** An expert on the GPU and the same expert on the CPU quantize their activations differently,
  so which experts are resident can change a token. Placement follows routing, and the main card's copies refill after a long
  prompt or an image.
- **Pinned for checks.** Identity checks pin the tiers (`--diag-tier-frozen`).
- **Clamped SwiGLU** on the routed experts (limit 10), not on the shared expert.

## Prompt path

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

- **FP8 prompt attention:** with `--kv fp8`, a chunk of 32-head rows runs a 16-warp kernel with the same arithmetic class as
  the other chunk kernel (fp16 q and p, fp32 accumulation and softmax statistics); its rows differ from that kernel's in
  summation order only.
- **Indexer scores:** the tensor-core scores split each query into an fp16 high part, accumulated in fp32, and its rounding
  residual, accumulated in fp16; the parity test puts them within 3e-7 relative of the fp32 scores. The top-K select on
  given scores is exact, ties included.

## Drafting

`--spec` verifies up to 6 rows at once (the default). Each verify row equals plain decode's, including the indexer's pooled keys,
which are built from the same raw rows whichever window completes a group. The drafter reads the target's caches without writing
them and keeps its block's rows in scratch, so a rejected block leaves nothing behind. With the tiers pinned, drafted output is
plain decoding's token for token. The drafter's own rounding (Q8_0 and Q4_0 projections, the head's 2-bit screen, FP8 block
rows with `--kv fp8`) changes only which drafts are accepted.

## Against the BF16 reference

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Engram gate epsilon | PPL | KLD mean | Top-1 |
|---|---:|---:|---:|
| FP32 (the engine's) | — | — | — |
| bf16 | — | — | — |

The base was built with FP32's epsilon in the llama.cpp port's Engram gate ([below](#the-engram-gates-epsilon)). An earlier
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

### Hybrid K-quant packs

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Pack | Disk | RAM loaded (tot.) | Mean KLD | Median KLD | p99 KLD | Top-1 | Mean `\|dlogp\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25L-Q6_K / 16L-NVFP4 | 169.6 GiB | 100.0 GiB (107.2) | — | — | — | — | — |
| 25L-Q5_K / 16L-Q4_K-Q5_K | 159.7 GiB | 91.0 GiB (98.2) | — | — | — | — | — |
| Official NVFP4 (above) | 147.8 GiB | 77.8 GiB (85.4) | — | - | — | — | - |
| 25L-Q4_K / 16L-Q3_K | 139.7 GiB | 71.0 GiB (78.2) | — | — | — | — | — |

### The Engram gate's epsilon

The gate norms the stream and the key with FP32's machine epsilon, as Maya and Strata do. bf16's
(0.0078125) is what an unset `nn.RMSNorm` eps resolves to in vLLM's bf16 forward, and what the earlier base kept. That
epsilon swamps small keys. After a line end sampled as `},` `\n` ` ` instead of `},\n` ` `, the next row put 77 to 94% on
`...\n`, with byte tokens, `\x7f` and U+FEFF behind it. With FP32's epsilon the same prefix gives ` {"` at p 1.000.

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

A harness of JSON, SEO tags and a JS sitemap at temperature 0.9 and top_p 1.0 gives 3 to 4 stray answers in 48 with bf16's
epsilon and 0 in 48 with FP32's.

### The output head

The head reads 742 MB as BF16 and 394 MB as Q8_0; the room goes to the expert tier (on an RTX 5090, 137 instead of 133 copies
a layer). Measured through the gate above (T 1, tiers frozen), against the same build with the BF16 head:

| Head | Placement | Chunks | PPL | KLD mean | Top-1 |
|---|---|---:|---:|---:|---:|
| BF16 | pinned, 130 copies a layer | 50 | — | — | — |
| Q8_0 | pinned, 130 copies a layer | 50 | — | — | — |
| BF16 | auto (133) | 100 | — | — | — |
| Q8_0 | auto (137) | 100 | — | — | — |

*(Head KLD/top-1 deltas omitted pending verified runs.)* Placement
alone moves more: the same 50 chunks with the BF16 head score 0.21549 at 133 copies against 0.21232 at 130.

## Lossy routing flags

What the flags do: [quality](quality.md#lossy-routing-flags). Here k is 16, so `--route-tail-skip` takes R 1 to 15 (bare 15), and
`--route-prior` adds LAMBDA to the sigmoid score plus its bias, which the top 16 is taken from (bare 0.01).

Two cards (400 W + 180 W), the default placement, the BF16 head. Speed: `basalt-bench -t conv,struct,prose
--seed 1`, one cold run each (off twice, before and after the rest); ms a window is the step time. CPU and bus picks: the run's `TIER final` line. Quality: the gate at 50
chunks against the bf16-epsilon BF16 base (12,750 rows).

| Flags | CPU / bus picks | conv tok/s, ms/w | struct tok/s, ms/w | prose tok/s, ms/w | KLD | Same top-1 |
|---|---:|---:|---:|---:|---:|---:|
| off | — | — | — | — | — | — |
| `--route-tail-skip 15` | — | — | — | — | — | — |
| `--route-tail-skip 12` | — | — | — | — | — | — |
| `--route-tail-skip 8` | — | — | — | — | — | — |
| `--route-prior 0.01` | — | — | — | — | — | — |
| `--route-prior 0.03` | — | — | — | — | — | — |
| `--route-prior 0.1` | — | — | — | — | — | — |
| both (0.1, 12) | — | — | — | — | — | — |

Decode here waits on the CPU's experts and the bus copies, so dropping them pays directly *(miss-drop percentages omitted pending verified runs)*: `--route-tail-skip 15`
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
