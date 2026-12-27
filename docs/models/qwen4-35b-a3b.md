# Qwen4-35B-A3B

> [!NOTE]
> **Elysium Support (`qwen4exp` — Transitive Upstream `.basalt`-Only Adapter):** `src/models/qwen4exp/` is untouched upstream Basalt code (`.basalt` only), transitively inheriting pure-FP32 GDN prefill default (`prefill/gdn.cpp`) and `core::ExpertTier` upgrades (`RLS_ExactC_v05`, `kBusShareMin=0.0f`, portable staging) plus shared `--serve` features. Legacy upstream Basalt pack links and benchmark figures have been removed/blanked; see [Adapters & Model Support Matrix](../elysium/adapters-and-models.md) and [Benchmarks](../elysium/benchmarks.md).

Qwen's first Qwen4 release, on the Qwen4-Exp architecture (`qwen4exp`, the one [Flash-Next](qwen38-flash-next.md) runs) at its own
widths. Runs on one Blackwell GPU with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/qwen4-35b-a3b.md).

## Pack

One `.basalt` file, built from the official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B))
and RadixArk's DFlash 2 drafter:

- Source: supply a local `.basalt` pack built from the official checkpoint; no external prebuilt pack URL is bundled here.
- Legacy upstream Basalt measurement omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).
- Build it: [model file](../model-file/qwen4-35b-a3b.md).

Routed experts are NVFP4, rounded against statistics of the inputs each expert sees (weighted scales with error feedback); the
dense projections are int8 rows with one FP32 scale each, and the decode windows' output head an int8 copy of the same kind; the
hyper-connections are read as FP8 rows (E4M3, one BF16 scale each); the n-gram table is IQ4_NL, which is most of the file and is read from the
SSD (or from RAM with `--ple-io ram`); the vision tower, the MTP drafter with its draft vocabulary and the DFlash 2 drafter are
inside. Every stage and its quality cost: [precision](../precision/qwen4-35b-a3b.md).

Other sources convert with `convert.py --checkpoint`: RadixArk's NVFP4 checkpoint
([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), calibrated expert scales) keeps its expert codes
and scales, and Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), block FP8 experts)
is dequantized and rounded to NVFP4 once.

EXL3 packs are converted locally from ExLlamaV3's EXL3 quants and not published: [model file](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack), [precision](../precision/exl3.md).

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs apply Hadamard-rotated trellis coding and per-expert mixed-bitrate allocation (1.50 to 4.00 bpw) directly from BF16 — reaching quality comparable to or better than `NVFP4` at 4.00 bpw while keeping the 6–16 GB tiers close in fidelity at a smaller VRAM footprint — and retain the published pack's `dense_i8`, `head_i8`, `hc_fp8`, `IQ4_NL` PLE, DFlash 2, MTP and vision tower. Built locally (`v3` 5-tier lineup, [precision](../precision/qwen4-35b-a3b.md#stq-packs)):

| Pack | Routed experts avg bpw | Experts VRAM | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt` | 4.00 | 15.15 GiB | 30.30 GiB | 16–24 GB+ |
| `Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt` | 3.00 | 11.40 GiB | 26.55 GiB | 16 GB (100% VRAM) |
| `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` | 2.75 | 10.46 GiB | 25.62 GiB | 12 GB |
| `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` | 2.50 | 9.52 GiB | 24.68 GiB | 8 GB |
| `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt` | 2.00 | 7.65 GiB | 22.80 GiB | 6–8 GB |

Fixed non-expert VRAM overhead is about 4.5 GiB with DFlash 2 or 4.0 GiB with `--drafter mtp` before KV cache; experts that do not fit on the card stay in host RAM. With `--ple-io direct` (the default), the `10.73 GiB` n-gram table stays on NVMe (`0 GiB` extra RAM/VRAM); `--ple-io ram` locks it in host RAM.

EXL3/STQ packs run on one GPU only (`--gpu-mode peer` and `split` are refused at start; see [precision](../precision/qwen4-35b-a3b.md#stq-packs) for fp16-scored quality numbers vs. int8 serving examples):

```sh
bin/basalt serve Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt --kv int8 --max-context 262144 --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt --kv int8 --max-context 262144 --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt --kv int8 --max-context 131072 --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt --kv int8 --max-context 32768 --drafter mtp --ple-io direct --vision dynamic
bin/basalt serve Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt --kv int8 --max-context 32768 --drafter mtp --ple-io direct --vision dynamic
```

## Architecture

40 layers (30 gated delta-net, 10 QSA sparse attention with an indexer), hidden size 2,048, 16 attention heads (2 KV heads of
256), 4 hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on the second layer, and 256 routed experts per
layer (top-8) plus one shared expert. Partial rotary (a quarter of each head) with interleaved M-RoPE, native context
1,048,576. The pack's shape is the engine's `kA3b`: its kernels are built per shape, as Flash-Next's are.

## Chat

The pack names its chat protocol (`tokenizer.chat_protocol = qwen4`), and the server renders conversations with Qwen's own
encoder (`encoding_qwen4.py`, in `serve/models/qwen4_encoding.py`) rather than the compatibility Jinja template: tool
schemas, tool results in their own role, and the reasoning effort (`xhigh`, `high`, `low`, `off`) in the system turn.
The serve frontend already accepts the client effort spellings `none` and `disabled` (off), `medium` (high), and `max`,
`maximum` and `extreme` (xhigh), and lets `enable_thinking: false` win over an effort; Qwen4 maps those onto the
encoder's `off`, `low`, `high` and `xhigh` levels (`minimal` is thinking off, the model has no such level).
The encoder can append the [Qwen Sharp](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates) terse block
to the last leading client system message (trimmed content, two newlines, the block), or as its own system turn after
the effort/tools turn when none leads: `chat_template_kwargs.terse: true` asks for it, off by default; the server's
`--terse` (config `"terse": true`) makes it the default for requests that set no `terse` switch. The Sharp card reports
*(Third-party benchmark comparison numbers for the thinking-block option are omitted pending verified Project Elysium runs.)*
If the server cannot identify the Qwen4 protocol from the pack's metadata and the pack has no chat template, it reports
that it uses the bundled compatibility template. The protocol can also be inferred from the pack's pre-tokenizer.
With thinking on, that template defaults to `xhigh` reasoning effort; the Qwen4 encoder defaults to `high`.
The prompt is tokenized segment by segment, as the model's tokenizer reads the encoder's output: message text is data
(a control tag in it stays text) and no token spans two segments. Replies are read by token id, as the model's own
parser reads them: only the control tokens `</think>`, `<tool_call>` and `</tool_call>` end the thinking or open and
close a call, so the same characters written as ordinary text (prose about tool calling) stay text. When the request
offers no tools (including `tool_choice: "none"`), even a call written with control tokens stays in the reasoning or
answer as text. With tools enabled, a call written inside the thinking runs when the thinking ends on it.
If the thinking continues after the call, the call stays in the reasoning as text.
Generation stops on both `<|im_end|>` and `<|endoftext|>`. Sampling defaults are
the checkpoint's `generation_config.json` (temperature
1.0, top-p 0.95, top-k 20); request fields win.

With `reasoning_effort: "none"`, the prompt closes the thinking block. Any explanation the model writes
afterward appears in `content`. The parser cannot tell an explanation from a quotation by its wording.
For a separate reasoning channel, try `"low"` and validate the answer before parsing it.

## Images and video

Images need `--vision dynamic` (`basalt serve` starts with vision off). Each image takes 64 to 16,384 merged tokens
(the processor's `longest_edge` is 16,777,216 pixels). The encoder releases its workspace between requests.

- In [tensor mode](../configuration/gpus.md#tensor-mode) both cards keep their expert weights. The encoder allocates
  free VRAM on the second card for each image. If the largest image would not fit at startup, a warning estimates the
  limit in merged tokens and square pixels. Free memory can change. Use a smaller image or lower `--max-running` or
  `--max-context` to leave more room.
- Otherwise the encoder borrows expert-cache slots on the main card. It can reclaim spare KV backing while preserving
  resident tokens and active decode windows. On a layer split it returns the slots before a window reads, and the
  picture's rows go across both cards.

A video takes up to 12,288 merged tokens over all its frames by default (the video processor's own budget), sampled at 2
frames a second; `--video-max-tokens` sets another budget, up to 262,144. Qwen's long-video setting (`longest_edge`
469,762,048, about 224k video tokens) is `--video-max-tokens 229376` with a context to hold it.

## Settings

Given on the command line or in a config file ([configuration](../configuration/index.md)):

| Setting | What it does here |
| --- | --- |
| `--ple-io direct` or `ram` | `direct` (the default) reads the n-gram table's rows from the SSD, so it takes no RAM of its own; `ram` locks the table in RAM at start and reads its rows faster. A rotational disk needs `ram`. |
| `--kv` | `fp16` (default), `int8` (recommended) or `nvfp4` (7.0 KB a token against int8's 11.8; opt-in, [KV cache](#kv-cache-formats)). `k8v4` and `k8v5` are accepted as on Flash-Next and are not measured on this model. |
| `--max-context` | Default 8,192, up to 1,048,576. |
| `--drafter`, `--spec` | `dflash2` (the default) or `mtp`; `--spec` default 8, `0` turns drafting off ([drafting](#drafting)). |
| `--max-running` | The most requests that run at once, 1 to 64, default 1 (continuous batching: every slot's cells and state come from the KV pool; the batch windows are sized for N). |
| `gpu`, `gpu-mode`, `gpu-share` | Cards and what they do together: `peer` and `split` as on Flash-Next, the server's `tensor` (two cards, every layer split between them) and `pool` (one engine per card). One card by default. |
| `--vision`, `--video-max-tokens` | Images and video ([images and video](#images-and-video)). |

```sh
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 262144 --ple-io ram --vision dynamic
```

## Memory and cards

- **One card:** on a 32 GB card every expert is resident, and the n-gram table's rows are read from the SSD as they
  are needed (`--ple-io ram` locks the table in RAM instead, which reads its rows faster and takes the RAM).
- **16 GB cards:** the experts that do not fit stay in RAM in the shared expert tier, with the adaptive swaps placing the
  ones a conversation uses. On an RTX 5060 Ti alone (`"gpu": "1"`) drafting, images, video, tools and parallel slots all
  run. The shipped profile (`data/profiles/qwen4exp-40x256.prof`) was learned on that card.
- **Context:** `--max-context`, default 8,192, up to 1,048,576. `--kv` default `fp16`; `int8` (recommended) or `nvfp4`. At 1,048,576 cells every expert stays in VRAM with `--kv nvfp4` (RTX 5090, NVFP4 pack).
  `--kv-resident N` keeps N cells in VRAM and the rest in pinned RAM ([KV cache formats](#kv-cache-formats)).
  With `--kv int8`, `--kv-disk DIR` streams the remaining K/V blocks from disk instead. Set `--kv-resident N` explicitly
  (see the [resident minimum](../configuration/index.md#context-and-kv-cache)) and run one active conversation with
  conversation parking disabled. Split mode is unsupported. With multiple cards in peer mode, use `--no-prompt-split`.
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state
  from the KV pool ([running](../running.md#concurrent-requests)). Requests beyond the slots queue
  and are admitted as the pool has room. `--kv-pool N` or `full` holds that much of the pool's KV from the end of the start.
- **Several cards:** the engine is Flash-Next's, so `gpu-mode peer` (experts and prompt layers over up to 4 cards) and `split`
  (up to 8) take the same flags as there. A peer also takes the experts the elastic KV pushes off the
  main card: its room past the experts the main card lacks holds copies of the main card's coldest experts, so a long context's KV does not
  move those experts to the CPU ([GPUs](../configuration/gpus.md#peer-mode)). The DFlash 2 drafter runs beside a peer and
  with a layer split as on one card (on a split it sits on the main card and reads the tapped layers over mapped host memory). The server's
  `gpu-mode pool` runs one single-card engine per card, each needing room for the model and its KV cache, with `--max-running`
  per card ([GPUs](../configuration/gpus.md#request-pooling)).
- **Tensor mode:** `gpu-mode tensor` splits every layer and every expert between two cards
  ([GPUs](../configuration/gpus.md#tensor-mode)).

On two 16 GiB RTX 5070 Ti cards at 250 W each, the stock NVFP4 pack on v0.7.2 read a 519,647-token cold prompt at
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

### Direct n-gram row cache

With `--ple-io direct`, `--ple-row-cache N` sets a per-reader limit rounded down to a multiple of eight.
The index costs eight bytes per slot. Row storage grows in blocks of up to 4096 rows as requests arrive.
Each group of eight slots evicts its least recently used row. Eviction reuses storage and closing the reader
releases it. Set the limit to zero to skip caching.

## Drafting

On by default (`--spec` default 8; `--spec 0` turns it off): with the pack's DFlash 2 block drafter when it has
one (below), else with its MTP drafter. Greedy output is bitwise the same
with drafting on or off. The converter gives the drafter a draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`, the
`mtp/draft_vocab` section): its draft steps score those tokens' head rows, plus the conversation's own tokens that the list
lacks, instead of the whole 248,320-row head: an int8 head (`head_i8`, the published pack) or a Q6_K one is read in place
through the list, other heads from a copy of those rows. A pack converted without it drafts over the whole head and is
slower.
`--draft-vocab FILE` replaces the pack's list at load, without converting again. FILE holds int32 token ids in the
converter's `--draft-vocab` form: a base tier in strictly ascending order, then optionally an added tier in strictly
ascending order, no id twice, and at least 1,024 vocabulary tokens left out. It is read and checked once at start (a
malformed file is refused even with drafting off). The MTP scores the base tier and its 512 context rows, and the added
tier too for 32 rounds after a window holds one of its tokens; the block drafters (DFlash 2, DMTP) score the base tier
and their 1,024 context rows. A drafter whose head scores the whole vocabulary (a block drafter without the int8 head,
the MTP's whole-head diagnostic modes) refuses the flag. Each draft step reads one head row per listed token, so a
shorter base tier makes the steps cheaper; tokens it lacks are proposed only from the context rows. Greedy output is
the same with any list. Exactly sampled output keeps the model's distribution, but a seeded reply can differ, since the
drafts decide which draws are made. Under `--relaxed-drafting` the list changes which drafts can be kept, so no
equivalence holds.

`--mtp-window` limits MTP attention to the last N cells (default 32768, or 0 for every cell). A window shorter than the
configured context can keep the draft KV in a GPU ring backed by pinned host RAM, independent of the target's
`--kv-resident` setting. The ring also holds the cells written ahead of the current token and, with per-slot stores,
rollback history. If Basalt cannot pin the host copy, it keeps the draft KV in VRAM.

A whole working draft KV can grow elastically when the session supports elastic KV and there are no per-slot draft stores.
With per-slot stores the working KV is backed at startup, even when the stores and the target KV start smaller. When
the full int8 draft KV is backed, budget about 1.2 kB per configured cell (about 1.16 GiB at 1,048,576 cells). The
startup line beginning with `load: kv draft` reports the draft bytes backed at load.
With two or more slots, INT8 draft KV whole in VRAM (no draft window shorter than the context, no KV streaming) and
virtual memory management, each slot's draft store shares the working draft KV's address ranges: a slot whose store
holds the cells a draft round reads drafts there in place instead of copying its pages into the working KV and back.
The working draft KV is fully backed at startup. Each slot's codes and scales grow and shrink with its sequence,
rounded independently to allocation granules. The startup line beginning with `mtp: draft K/V:` reports the working
bytes and page tables.
On one GPU with every target expert resident, eligible slots share a draft pass so its layer weights are read once for
several slot rows. Other placements continue drafting slot by slot.

RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.8 GB of BF16 as released, stored rounded in the pack) joins a pack as its `dflash2` section and is then the default drafter (`--drafter mtp` takes
the MTP instead):

```sh
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 --into Qwen4-35B-A3B.basalt --undo-dir UNDO
```

It reads five target layers, each as the next layer's block input (the hyper-connection read's mixed rows), and drafts a
causal block of 7 tokens in one pass, its selector picking the path through the target head's top 16 candidates. With
the pack's draft vocabulary its head scores the list's base tokens and 1,024 context rows (the tokens the list lacks
that the conversations used: each draft's anchor, a prompt's latest 768) instead of every row, and its selector holds the
listed tokens' rows on the card: the whole codebooks stay in pinned host memory, read for the other tokens (the same
values, so the same drafts). It is
much faster than the MTP on structured output (nearly every draft kept, over 7 tokens a window) and a little slower on prose.

## Speed

No verified Project Elysium measurements are published yet for this model. Use `bin/basalt-bench` and record results in [Benchmarks](../elysium/benchmarks.md):

| Metric | Result |
| --- | :---: |
| Prompt read (`16K` / `32K` / `64K`) | — |
| Decode (`conv` / `struct` / `prose`) | — |
| Draft acceptance / avg draft length | — |
| Active lossy flags (`lossy=none` expected) | — |

### KV cache formats

`--kv nvfp4` (E2M1 codes, an E4M3 scale per 16 values, Hadamard-rotated) runs on the tensor-core attention for verify and batch windows and supports up to 64 slots (`tools/batch_identity.py`). It is opt-in (see [legacy precision notes](../precision/qwen4-35b-a3b.md#kv-cache)). Measured Project Elysium comparisons are pending ([Benchmarks](../elysium/benchmarks.md)):

| Test | `int8` | `nvfp4` |
| --- | :---: | :---: |
| Conversation | — | — |
| Structured output | — | — |
| Prose | — | — |
| Deep decode (`128K` / `500K` / `1M`) | — | — |
| Cold prompt read (`128K` / `500K` / `1M`) | — | — |

