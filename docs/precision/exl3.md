# EXL3 packs

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

Packs built with `convert.py --exl3` run routed experts in EXL3 form. Guides: [Flash-Next](../models/qwen38-flash-next.md), [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md).
Conversion: [Flash-Next EXL3 pack](../model-file/qwen38-flash-next.md#flash-next-exl3-pack),
[Qwen4-35B-A3B EXL3 pack](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack). The measurements below are Flash-Next's.
Method: [wikitext KLD](quality.md#wikitext-kld); the [quality suite](quality-suite.md) has no Flash-Next reference yet.

Test setup: RTX 5080 16 GB (PCIe 4.0 x16) at 396 W, Ryzen 9 5900X, 62 GB of system RAM, one card, default flags. Each number names its pack.

EXL3 layers run the device-planned decode tail on the main card, as the other native formats do. A single-stream window
has no PCIe share, so the experts the card does not hold run on the CPU; batch windows and the route flags
(`--route-tail-skip`, `--route-prior`) apply. EXL3 packs have no CPU warm-up.

## Routed experts

Each blob keeps the checkpoint's three mul1 trellises and six fp16 `suh` / `svh` vectors. The converter reorders tiles
by output and preserves their words. A matrix represents `W = diag(suh) H inner H diag(svh)`, where `H` is a
normalized 128-wide Hadamard transform and `inner` contains fp16 mul1 codebook values.

The converter and kernels support integer K from 1 through 8 and half-integer K of 1.5, 2.5 and 3.5. K measures
trellis bits per weight. Gate and up share a K. Down may use a different K. Each pair applies to every expert in
the layer. [File layout](../model-file/qwen38-flash-next.md#flash-next-exl3-pack)

EXL3 experts run on Arm64 with NEON kernels and on x86-64 with AVX kernels. Basalt refuses EXL3 experts with a second GPU in peer or split mode.

| Path | Weights | Activations and accumulation |
|---|---|---|
| GPU decode | Exact fp16 codebook values | fp32 transform per expert and matrix. A power-of-two scale per 128 inputs and two fp16 values (`hi + lo`). Tensor-core MMA in fp32 with separate `hi` and `lo` sums. |
| CPU | Codebook's affine form before rounding to fp16 | fp32 transform per expert and matrix. Int16 activations with one scale per 128 inputs. Exact int32 sums per block, combined in fp32. |
| Prompt | `W` in the original basis, computed in fp32 and rounded once to fp16 | fp16 GEMM. |

Both decode paths treat a transformed block of 128 inputs with `amax < 2^-100` as zeros.

## Other tensors

| Tensor | Pack format |
|---|---|
| Dense projections, shared experts | Reconstruct `W` in double. Use Q8_0 when source EXL3 K > 6. For K ≤ 6, use Q6_K on rows made of whole 256-value blocks and Q8_0 elsewhere. `--dense-q8-0` forces Q8_0 for all these projections. |
| Output head, token embedding | Q8_0. |
| Indexer q/k projections, router, hyper-connection matrices, GDN alpha/beta, PLE key/value projections | BF16. |
| Norms, GDN state tensors, convolution weights | F32 or F16. |
| N-gram table | With `ngram_embedding.safetensors` in the checkpoint: its EXL3 rows and head biases, as stored ([below](#n-gram-table)). Otherwise, or with `--ngram-from-base`, the base pack's. |
| Tokenizer, drafter, vision | Copied from the base pack. |

## N-gram table

A checkpoint's `ngram_embedding.safetensors` holds the table as EXL3 ring rows: an fp16 scale and `row_dim` steps of K bits
(K = 1 to 8; `row_dim` = `n_embd` / 16, 160 for Flash-Next and 128 for Qwen4-35B-A3B; `2 + row_dim K / 8` bytes), type
`180 + K`, and a vector of `row_dim` fp16 biases per hash head, 16 heads (`per_layer_token_embd.head_bias`). The converter copies
the rows byte for byte after checking the file's byte ranges, its row count and its hash constants against the base pack; the
table may end in padding rows past the last head's vocabulary, which take the last head's bias and which no hash reaches.
`meta.exl3.n_gram_table` records which table the pack has, and the conversion prints it. A table whose row width is not the
base pack's is refused; `--ngram-from-base` takes the base pack's instead.

The CPU decodes a row as the mul1 codebook value at the step's state, times the scale, plus the head's bias, in fp32.
Rows are read like any other table type.

## Measured

The EXL3 packs below were converted with the NVFP4-DQ8 pack as base. Except the EXL3R_8 row of the n-gram table, they use its
Q8_0 n-gram table, not the checkpoint's.

### N-gram table rows

The 3.68 bpw pack with the base pack's Q8_0 table (Qwen3.8-FN-EXL3-3.68) against the same pack with the checkpoint's
EXL3R_8 table (Qwen3.8-FN-EXL3-3.68-ng8). Quality is the [wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, `--t 3`,
both at the same expert placement (`pcie_frac` 0.55). Speed is `basalt-bench -t conv,struct,prose -p 16384 --seed 1` at a 396 W power
limit on an RTX 5080, one build and session, two alternating rounds (first / second).

| Table | Table size (B) | Mean KLD | Top-1 agreement | PPL | 16K prompt (tok/s) | conv (tok/s) | struct (tok/s) | prose (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base's Q8_0 | 54,400,261,120 | — | — | — | — | — | — | — |
| Checkpoint's EXL3R_8 | 51,840,248,832 | — | — | — | — | — | — | — |

*(Paired KLD difference omitted pending verified Project Elysium runs.)*
chunks); top-1 agreement is the same within +0.07 points (-0.17 to +0.32). The engine decodes a row to fp32 where ExLlamaV3
rounds it to fp16, a difference of at most half an fp16 step. `exl3_ngram_parity` (bit-identical to its oracle at K = 1 to 8,
and to `tools/convert/exl3.py`'s checksums): passes.

### Quality against BF16

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Pack | Mean KLD | Median KLD | KLD p99 | Top-1 agreement | PPL |
|---|---:|---:|---:|---:|---:|
| EXL3 3.18 bpw | — | — | — | — | — |
| EXL3 3.68 bpw | — | — | — | — | — |
| NVFP4-DQ8 | — | — | — | — | — |

### Speed

`basalt-bench -t conv,struct,prose --seed 1` and `-p 16384` at a 396 W power limit, so each pack places its expert
tiers as it would for a user. The EXL3 rows use `--kv int8`, and their 16K prompt and decode numbers come from separate
commands. Each run is a fresh engine; two alternating rounds (first / second).

The EXL3 rows below predate the prompt dequantizer's four-expert launch, which on an RTX 5090 at 475 W raised the 16K
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| Pack | 16K prompt (tok/s) | conv (tok/s) | struct (tok/s) | prose (tok/s) | Experts on the SSD |
|---|---:|---:|---:|---:|---:|
| EXL3 3.18 bpw | — | — | — | — | none |
| EXL3 3.68 bpw | — | — | — | — | none |
| UD-IQ4_XS | — | — | — | — | 0.7 GiB |
| NVFP4-DQ8 | — | — | — | — | 13 GiB |

With about 57 GiB of RAM free at start, both EXL3 packs hold every expert the GPU does not in RAM. The 3.68 bpw pack is
at the limit: with a little less, the RAM budget has no room for the adaptive tier's swap places (the start log says
*(hit-rate and decode delta omitted pending verified Project Elysium runs).*

The route flags run on EXL3 packs, and both are lossy. On 3.18 bpw, conv / struct / prose: `--route-tail-skip 9`
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

### Where decode time goes

`--decode-timing` on the serve engine the bench drives (conv and prose, `--seed 1`, RTX 5090 at 475 W), ms per token,
from the per-window line divided by its tokens: `pool` is the host's expert-pool call for a layer (the non-resident
experts' CPU decode), `wait` is the host waiting for the GPU to reach the next layer, `draft` is the MTP window. Every
ms of a window is one of these: the host alternates between the pool and waiting for the GPU.

| Pack | fixture | ms/token | pool | wait | draft | tokens/window |
|---|---|---:|---:|---:|---:|---:|
| EXL3 3.68 | conv | — | — | — | — | — |
| NVFP4-DQ8 | conv | — | — | — | — | — |
| EXL3 3.68 | prose | — | — | — | — | — |
| NVFP4-DQ8 | prose | — | — | — | — | — |

The pool is at least half of every row, and it is where EXL3 loses. Two things scale it: how many experts a layer must
decode on the CPU, and what one costs.

| Pack | cache | bytes per slot | misses per layer-window (conv / prose) | pool per miss (conv / prose) |
|---|---:|---:|---:|---:|
| EXL3 3.68 | 10,575 slots, 21.84 GiB | 2.21 MB | — | — |
| NVFP4-DQ8 | 8,743 slots, 22.51 GiB | 2.64 MB | — | — |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

That is the whole gap: `--adapt-swaps`, which trades nothing but residency, moves it end to end on EXL3 conv. Hit rate
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

`gdn_commit_lazy` is not a cost of its own. It runs on a second stream beside the MoE block, and once its commit
items are claimed its L2 prefetch loop turns on the combine's `cseen` markers (`ring | 0x80000000` while the combine
waits for the CPU pool, `ring | 0x40000000` for the peers' rows) and ends when they clear, so its launch time measures
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

#### Can the pool wait be hidden?

No, on one sequence. `--wait-stats` measures how often the wait kernel waits on pool work *(percentages omitted pending verified runs)*.
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

The chain a layer cannot break is `attention + hc + router` -> the pool's rows -> the combine -> the next layer.
`start_split_multi_native` would only buy overlap with GPU work that does not read those rows, and the hit path is
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

#### What one miss costs, instruction by instruction

`perf` over the whole engine under the conv bench (`--seed 1`, 475 W), so the shares cover prefill and load too and
say where the pool's cycles go rather than what a window costs: the trellis rows kernel dominates pool work (`rows_nt1`, `rows_nt<2>`, `rows_nt<3>`), followed by `prep_avx2`, `memmove`, `wait_ready`, and worker claim-and-park time *(profile percentages omitted pending verified runs)*.

`exl3_cpu_parity --bench` on this machine (Core Ultra 9 285K, no AVX-512), 3.5 bpw, one thread, one expert:

| tokens | µs per expert | GB/s of weights | marginal µs a token |
|---:|---:|---:|---:|
| 1 | — | — | — |
| 2 | — | — | — |
| 3 | — | — | — |
| 4 | — | — | — |

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

That shared part cannot be made cheaper by a kernel change. `perf stat` over the bench: 196.6 G instructions in 42.3 G
cycles *(IPC and cache-miss figures omitted pending verified runs)*. The
kernel is issue-bound with no memory stall left to remove, so a wider gather, an aligned window in place of a
`boff`-offset one, one pass over a tile instead of eight, or a copy avoided would buy nothing: none of them is where a
cycle goes. An issue-bound trellis decode can only be cut by issuing fewer instructions per weight, and both routes
are closed — a layout that feeds the madds directly is a different pack, and the same expert bits have to decode to
the same values, so the bytes cannot change; AVX-512, which would halve the instructions per 16 weights, does not
exist on this CPU class. What is left is 2 window loads, a `palignr`/`pshufb` pair and 4 `mullo`/`maddubs`/`madd`
triples per 16 weights per group, 8 groups a tile. That is the format, not waste.

*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

#### The dequantizer runs beside the GEMMs

The prompt path turns each routed expert's trellis into fp16 before its GEMMs (13 MB of gate/up and 3.3 MB of down a
expert). That transform used to sit on the compute stream between the previous expert's GEMMs and its own, so none of it
was hidden. The dequantized ring is now two batches deep (`DQ = 8`) and the dequantizer runs on its own stream: a
batch's slots are made while the batch before still reads the other half of the ring, the compute stream waits on a
slot's `dq_done` event before that slot's first GEMM, and the dequantizer waits on its `dq_free` event, recorded after
the slot's last GEMM, before writing the slot again — so no launch reads a slot before it is written, or writes one
that is still being read.

`--prefill 16384`, EXL3 3.68, interleaved A/B, six pairs, `--seed 1`: **6,379 6,383 6,384 6,408 6,414 6,411** with the
overlap against serial *(raw timings and delta omitted pending verified runs)*: the slowest overlap
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

### Device-planned tail quality

EXL3 3.18 bpw, [wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, `--t 3`. The device-planned tail moves the
experts that the host-planned path read over PCIe to the CPU, so the GPU and CPU kernels round different experts.
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

### Kernel parity

Decode parity uses Flash-Next expert geometry and a double-precision reference. Aggregate relative error is
`sum(abs(got - ref)) / sum(abs(ref))`.

| Path | Coverage | Pass condition |
|---|---|---|
| GPU decode | All 11 K values and 7 mixed gate/down pairs | Aggregate relative error < 1e-4 and element relative error < 1e-3. Bit-identical across pass widths and positions. |
| GPU prompt dequantization | EXL3 weights reconstructed to fp16 | *(ULP tolerance omitted pending verified runs.)* |
| CPU decode | All 11 K values, scalar and AVX2 | Aggregate relative error < 1e-3 and per-row error < 1e-2. AVX2 bit-identical to scalar, and across batch positions. |

There is no AVX-512 kernel: AVX-512 CPUs run the AVX2 one.

### CPU kernel time

One expert (gate, up and down at that K), 4 tokens, one thread, AVX2 on a Ryzen 9 5900X, median of 5 runs
(`exl3_cpu_parity --bench`).

| K | Time per expert (µs) |
|---:|---:|
| 3.0 | — |
| 3.5 | — |
| 4.0 | — |
