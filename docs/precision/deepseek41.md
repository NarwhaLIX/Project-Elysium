# DeepSeek-V4.1-Flash precision

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

Where DeepSeek rounds and how its output compares. Guide: [DeepSeek](../models/deepseek41.md).
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

Test setup: RTX 5090 at 400 W with an RTX 5060 Ti at 180 W, 121 GiB of RAM. Geometry: 5120 hidden, 40 layers,
384 routed experts (top-6) plus one shared, a 128-token window, a two-level top-512 indexer, and an Engram table on two layers.

## Summary

- **Placement decides rounding.** A GPU expert and a CPU expert round differently, so a different RAM
  tier size can change the text. A fixed prompt on a fixed memory budget repeats exactly.
- **Drafting does not change output.** With placement fixed, every row of a verify window equals plain decode's, bit for bit.
- **Against BF16:** Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).

## Where each stage rounds

| Stage | Format | Arithmetic |
|---|---|---|
| Routed experts (UD-IQ1_M) | IQ1_S, IQ2_XXS or IQ2_XS gate/up; IQ1_S, IQ2_XXS, IQ2_S or IQ2_XS down | q8_1 activations (GPU), Q8_K (CPU); fp32 scales |
| Routed experts (UD-Q2_K_XL) | IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS gate/up; IQ2_XXS, IQ3_XXS, IQ3_S or MXFP4 down | q8_1 activations (GPU), Q8_K (CPU; MXFP4: Q8_0); fp32 scales |
| Routed experts (STQ PAIR1, layout v8) | 16x16 Hadamard-128 rotated PAIR1 trellis tiles (types 192..212 and 213..216, 1.00 to 4.00 bpw) | fp32 activations with fp16x2 codebook decode and fp32 accumulation (GPU), signed 15-bit (`q15`) Hadamard-128 rotated activations with pure-integer pair decode (bit-exact across scalar, AVX2, AVX2-VNNI, and AVX-512), fp16 dequant and fp16 GEMM (prompt); clamped SwiGLU in fp32 |
| Attention and shared-expert projections | Q6_K, Q5_K or Q8_0 | q8_1 (decode); fp16 block-scaled int8 mma (prompt) |
| Engram table | IQ4_NL, Q5_K, Q6_K, MXFP4 or MXFP8, 256 values per row | dequantized to fp32 on the host |
| Compressor and indexer projections | BF16 | fp32 activations and accumulation |
| Norms, router, hyper-connections | F32 | fp32 |
| Window rows (the latest 128 latents) | E4M3, a power-of-two scale per 32 values (`--kv fp16`: fp16) | decoded to fp16; fp16 tensor-core MMA flushed to fp32 per 32-dim / 16-key tile, fp32 softmax and merge (~3e-4 rel RMS vs fp32) |
| Compressed rows | E2M1, an E4M3 scale per 16 values (`--kv fp16`: fp16) | decoded to fp16; fp16 tensor-core MMA flushed to fp32 per 32-dim / 16-key tile, fp32 softmax and merge (~3e-4 rel RMS vs fp32) |
| Indexer keys and queries | E2M1, a power-of-two scale per 32 values (`--kv fp16`: fp16 keys, fp32 queries) | fp32 scores |
| Output head | Q6_K | q8_1 activations, fp32 logits; when all experts on the head card are GPU-resident with spare VRAM headroom, greedy and narrow `top_k <= 64` decode (and DSpark) use a two-stage verify head (`q6k_vhead`: 2-bit proxy screening top-256 candidates, exact `Q6_K` `native_mmvq` rescoring on candidates, matching full `native_mmvq` on target top candidates; in DSpark, `q6k_vhead` runs before `dspark_markov_bias`, so proposals can differ if Markov bias would lift a token outside the raw top-64 while target verification remains lossless); full exact `native_mmvq` runs directly for wide sampling, logit bias, penalties, or `--diag-logits`, and lazily recomputes before `resample_row`, `row_logprobs`, or `copy_logits` |

The NVFP4 pack differs in four rows: routed experts NVFP4 (E2M1 codes, an E4M3 scale per 16 values, an FP32 scale per matrix;
q8_1 activations on the GPU, Q8_0 on the CPU), attention and shared-expert projections Q8_0 of NVIDIA's FP8 values, the Engram
table MXFP4 (E2M1 codes, a power-of-two scale per 32 values), the output head Q8_0. It is not scored against BF16.

All activations between stages are fp32. A decode kernel's output does not depend on how many tokens share its launch (bitwise).

With the default `--kv fp8`, the attention caches round as the model's reference does (`act_quant`, `fp4_act_quant`; the code is Project Maya's, by way
of Strata) and keep the codes and scales: 920 bytes per position instead of 3,200 in fp16. A code times its scale is the
rounded value exactly, so the caches hold what fp16 copies of the rounded values would, except values below fp16's range.
Logits equal a build that keeps those rounded values in fp16 caches, bit for bit (greedy, pinned placement, two cards and one,
200 tokens of prose and of structured output, a 16,384-token prompt). `--kv fp16` keeps the values unrounded.

## Experts and placement

- **Tiers round differently.** A GPU expert and the same expert on the CPU round differently (q8_1 and Q8_K
  round activations differently). So which experts are resident can change a token.
  On GB10, a cold SSD read can run on the CPU from the staging ring until the expert qualifies for GPU admission.
  With automatic placement on Flash 1017 UD-IQ1_M, this changed mean KLD against BF16 from 0.279737 to 0.280268
  (paired difference +0.000531 ± 0.000772) and top-1 agreement by +0.0314 ± 0.0983 percentage points.
  These are paired standard errors over 100 WikiText-2 chunks with FP8 KV and speculation off
  .
- **Repeatable.** Placement moves only at token boundaries and follows routing. A fixed prompt on a fixed memory budget repeats exactly.
  A different RAM tier size can change the text.
- **Clamped SwiGLU** (routed and shared): gate capped, up clamped to ±limit, `silu(gate) * up` in fp32.
- **STQ `v8` GPU modes:** Supported on single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer` (including `-DPEER_ADA=ON`). Peer decode runs the same `exl3_expert_grouped_v8` float-activation kernel as the main card (bitwise identical per expert); peer prefill runs the same fused (`<= 24` rows) and FP16-dequant + GEMM (`> 24` rows) kernels over peer-homed and rate-balanced RAM experts, matching single-card prefill within FP16 GEMM rounding.

## Prompt path

Prompt chunks run MMQ products (q8_1, int8 mma, fp32 accumulation). Against decode they change numerics:

| Part | Change |
|---|---|
| Routed experts in prompt chunks | a different int8 reduction order |
| Shared expert | about 1e-3 per layer |
| Attention projections | about 2e-3 relative RMS per layer |
| Compressed rows | the same packed rows as decode (bitwise on random inputs); selected ids identical |
| Sparse attention | fp16 tensor cores over the decoded rows (exact in fp16), 2.1e-4 relative RMS against fp32; bitwise independent of token count |
| Router logits | — |

With a second card, each layer's experts split between the cards, both on MMQ. An expert gives the same bits on either card for
the same launch, but MMQ's stream-k split depends on how many experts share a launch, so moving experts between launches moves the
rounding on either card. The last prompt row's KL, two cards, 400 W + 180 W, RAM tier pinned:

| Prompt | Split across the cards vs the main card's launches | Main card's launches halved vs whole |
|---|---:|---:|
| 600 tokens | — | 7.4e-3 |
| 2,500 tokens | — | 1.8e-2 |
| 15,400 tokens | — | 1.4e-2 |

The halved launches' smaller buffers also moved four experts a layer into the main card's homes. Greedy text parts after 3 to 24
tokens either way. A fixed prompt on a fixed placement repeats exactly.

Against BF16 (100 chunks, the same placement: homes main card 34, second card 45, RAM 305), the split moves the score within
noise:

| Prompt experts | PPL | KLD mean | Top-1 |
|---|---:|---:|---:|
| Main card only | — | — | — |
| Split across the cards | — | — | — |

*(Paired KLD and top-1 differences omitted pending verified runs.)*

### Prompt skip

Past layer 20, a row reads only its own 127-position window and layer 20's compressed rows. A row more than 2,668 positions from the
read's end (20 × 127 + 128) therefore stops at layer 20's compressor. `--no-prompt-skip` runs every row.

- The math is the same: an 8K read matches a full read bit for bit in the layer outputs, the last prompt token and 60 generated tokens.
- In a real read the rounding moves. The last prompt row against a full read: KL 2.4e-6, 1.7e-4 and 7.7e-5 at 8K, 32K and 64K. Another
  chunk size on a full read moves the same row by KL 3.2e-5, 8.4e-4 and 1.2e-3.
- State is saved or resumed only at a read's end.

## Verify windows

`--spec` runs up to 8 rows at once (the default is 6). With placement fixed (`--diag-tier-frozen --diag-tier-ram 304`), every row's logits equal plain decode's, bit for bit, in windows of 2, 3, 5 and 8 rows, for the drafter too. Sampled text at
temperature 1 matches plain decode. With tiers moving, rows round as under any placement: forced through the plain text, 15 to 25 prose
picks and 1 to 6 code picks differ over 800 tokens.

Where a promotion lands decides which experts the CPU computes later, so it moves the rounding too. Sending one to the second card
only when what it replaces there has gone unused 1,280 lookups longer than the main card's oldest (rather than any longer) scores
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

Bandwidth-proportional rank striping, load-aware peer promotion and background main-to-peer rebalancing in `--gpu-mode peer` leave
decode execution bitwise identical across the two cards (1-token decode-only prompts match 900/900 greedy tokens with frozen tiers),
but moving experts between the main card and the second card changes which experts join the peer-side prompt reduction (`PeerShare`),
which copies survive a prompt cache loan, and which misses are promoted in adaptive mode. Against `dsv41-bf16-base.kld`
(SHA-256 `f3b1a7e2d6d9ab47b98f7c18de8558a2455f907aae2f26dd53144f484aa63608`, 100 WikiText-2 chunks, 25,500 rows at `T = 3` with
256-token peer prefill and `--kv fp8`) on `DeepSeek-V4.1-Flash-1214` (two cards at 300 W each, 133 peer homes and 251 RAM homes per
layer), both frozen zero-loan striping (`--expert-cache 4000 --diag-tier-frozen`, 100 main copies, 0 loans, 0 promotions) and default
adaptive placement (116 main copies, loans and promotions active) stay within noise:

| Mode | Placement | PPL | PPL ratio (B/A) | KLD mean | Paired KLD (B - A, 95% CI) | Top-1 | Paired Top-1 (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen, zero loans (`--expert-cache 4000`) | banded -> striped | — | — | — | — | — | — |
| Default adaptive | banded -> striped | — | — | — | — | — | — |

## Against llama.cpp

Basalt's kernels are its own ports of the same graph. Per-layer tensors on the same weights, relative RMS: router logits 1e-7 (decode),
hyper-connection chain 1e-7 (decode) to 5e-5 (prompt), `attn_out` 4e-3 to 1.1e-2 (llama.cpp's own prompt noise is the same size). Top-512
selection overlap 0.998 over a 6,250-token prompt. Greedy decoding reproduces llama.cpp's first 16 tokens on two of three fixtures.

## Against the BF16 reference

Reference: [quality](quality.md#the-bf16-reference). 25,500 rows each; the published packs on two cards (400 W + 180 W), UD-Q2_K_XL
on one:

| Pack | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|
| 1017 UD-IQ1_M (the published pack) | — | — | — | — | — |
| UD-IQ2_XXS (published, fp16 caches) | — | — | — | — | — |
| GSQ-RCO IQ2_XXS (tested, not shipped) | — | — | — | — | — |
| UD-Q2_K_XL (converted, not published) | — | — | — | — | — |
| STQ-1.75bpw-Q8Trunk (1.750 bpw, 121.0 GiB active) | — | — | — | — | — |
| STQ-FullLoopCoda (2.139 bpw avg, 145.6 GiB active) | — | — | — | — | — |

The UD-Q2_K_XL row is one RTX PRO 6000 Blackwell Max-Q at 300 W with 121 GiB of RAM (homes main card 153, RAM 159, file 72).
The STQ rows are two RTX 5070 Ti 16 GB cards at 300 W each with 183 GiB of RAM (`--gpu-mode split --kv fp8`, 0% spill).

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

The Engram projection as one MMQ GEMM and the indexer scores on the tensor cores change the prompt's rounding, not its quality
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

Decode sparse MQA on FP16 tensor cores (`--kv fp8` and `--kv fp16`) likewise preserves quality against the scalar FP32 kernel
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

Prompt skip cannot be scored this way (512-token chunks). On a 64K prompt, the 200 tokens after it match `--no-prompt-skip` closely
(KL mean 6.2e-4 between the two runs).

## 1214 UD-IQ1_M

The [GGUF pack with the release's DSpark drafter](../models/deepseek41.md#pack) and BF16 projector is 242.104 GiB.
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

One cold decode run on an RTX 5090 at 400 W and RTX 5060 Ti at 180 W, 121 GiB RAM, FP8 KV, default drafting.
The quality and decode runs both placed 37 experts per layer on the main card, 45 on the peer, 302 in RAM and none on disk.

| Fixture | Generated tokens | tok/s | ms/window |
|---|---:|---:|---:|
| Conversation | 844 | — | — |
| Structured output | 8192 | — | — |
| Prose | — | — | — |

The [1017 routing measurements](#lossy-routing-flags) used a different placement and a separate session.
The two runs below reproduce the 1214 settings:

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt --gpu 0,1 --gpu-mode peer --kv fp8 --kld 100 --kld-base dsv41-bf16-base.kld
basalt-bench --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt --gpu 0,1 --gpu-mode peer --kv fp8 -t conv,struct,prose --seed 1
```

### 1214 STQ packs

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Pack | Avg bpw | Loaded (RAM + VRAM) | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt` | 3.250 | ~217 GiB | — | — | — | — | — |
| `DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt` | 2.750 | ~185 GiB | — | — | — | — | — |
| `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` | 2.250 | ~154 GiB | — | — | — | — | — |
| `DeepSeek-V4.1-Flash-1214-STQ-1.750bpw.basalt` | 1.750 | 122.1 GiB | — | — | — | — | — |

*(Legacy on-policy domain KLD/top-1 measurements omitted pending verified Project Elysium runs.)*

Reproduce the WikiText-2 KLD row for any tier with:

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt --kv fp16 --ple-io direct --kld 100 --kld-base dsv41-1214-base.kld
```

## Lossy routing flags

What the flags do: [quality](quality.md#lossy-routing-flags). Here k is 6, so `--route-tail-skip` takes R 1 to 5 (bare 5), and
`--route-prior` adds LAMBDA to `sqrt(softplus(logit)) + bias`, which runs about 0.5 to 3 (bare 0.1).

Two cards (400 W + 180 W), the default placement (RAM tier 308 of 384 experts per layer). Speed: `basalt-bench -t conv,struct,prose
--seed 1`, one cold run each (off twice, before and after the rest); ms a window is the step time, which drafting luck does not move.
CPU and bus picks: the run's `TIER final` line. Quality: the gate at 100 chunks against the BF16 base.

| Flags | CPU / bus picks | conv tok/s, ms/w | struct tok/s, ms/w | prose tok/s, ms/w | PPL | KLD | Same top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | — | — | — | — | — | — | — |
| `--route-prior 0.1` | — | — | — | — | — | — | — |
| `--route-tail-skip 5` | — | — | — | — | — | — | — |
| `--route-tail-skip 3` | — | — | — | — | — | — | — |
| both (0.1, 5) | — | — | — | — | — | — | — |

On two cards fewer picks miss both GPUs, so each flag has less to win and less to cost than on one card *(miss rates omitted pending verified runs)*: `--route-prior 0.1`
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

`--route-prior` on one card: UD-IQ1_M on a 32 GB card with a 123 GiB RAM tier
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| `--route-prior` | Picks in VRAM | PPL | KLD | Same top-1 | tg conv | tg struct | tg prose |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | — | — | — | — | — | — | — |
| 0.1 | — | — | — | — | — | — | — |
| 0.25 | — | — | — | — | — | — | — |
| 0.5 | — | — | — | — | — | — | — |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

Reproduce (the base is basalt-kld-bases):

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --gpu 0,1 --kld 100 --kld-base dsv41-bf16-base.kld -- --route-prior 0.1
basalt-bench --model DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --gpu 0,1 -t conv,struct,prose --seed 1 -- --route-prior 0.1
```
