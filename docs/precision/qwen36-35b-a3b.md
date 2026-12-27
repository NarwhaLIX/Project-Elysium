# Qwen3.6-35B-A3B precision

> [!NOTE]
> **Legacy Upstream Basalt Note:** This page preserves upstream Basalt's format and methodology notes for legacy `.basalt` packs — it is **not** a Project Elysium benchmark. All measurement result cells and unbenchmarked performance/accuracy values have been blanked (`—`) or omitted pending verified Project Elysium runs (see [Benchmarks](../elysium/benchmarks.md)).

What the `qwen35moe` pack costs against the BF16 model. What each stage stores and where it rounds is in
[compute detail](qwen35moe.md); the method is the [quality suite](quality-suite.md).

- **KV cache:** `--kv fp16` (default), `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5`; the rounding is the one
  in [Qwen3.8-27B](qwen38-27b.md#where-each-stage-rounds). `k8v5` stores K as Q8_0 blocks and V as Q5_1 blocks, both turned
  by the normalized Hadamard transform, and turns the output back after attention; one card and not with `--kv-resident`.
- **Drafting:** greedy output with `--spec` on is bitwise identical to plain decoding.

## Quality against BF16

Method: the [quality suite](quality-suite.md). The reference is the BF16 model in vLLM writing its own greedy assistant turns
(thinking off, Qwen's chat template) for the suite's 417 conversations, then its top-K log-probabilities over those streams. The
pack scores through the decode path with every conversation, the long ones included (`--quality-max-context 34000`), on the
RTX 5090 alone.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 experts, Q8_0 attention, FP8 head | 417, 190,794 | — | — | — | — | — |

The reference and its corpus are in the legacy upstream quality-v2 corpus
(`qwen36-35b-a3b/`).

## Wikitext KLD

100 chunks of 512 tokens, 25,500 rows, one RTX 5090 at 475 W, `--spec 5`, one-token verify windows:

| KV cache | KLD mean | KLD p99.9 | Top-1 | PPL |
| --- | ---: | ---: | ---: | ---: |
| fp16 | — | — | — | — |
| int8 | — | — | — | — |
| k8v5 | — | — | — | — |
| nvfp4 | — | — | — | — |

*(Paired k8v5 vs int8/fp16 dKLD and top-1 omitted pending verified Project Elysium runs.)*
against nvfp4 -0.00310 [-0.00347, -0.00275] and +0.77 [+0.54, +1.00] points (better). Two runs of one format are row-for-row
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
