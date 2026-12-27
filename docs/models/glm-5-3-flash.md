# GLM-5.3-Flash

> [!NOTE]
> **Elysium Support (`glm5next` — Transitive Upstream `.basalt`-Only Adapter):** `src/models/glm5next/` is untouched upstream Basalt code (`.basalt` only), transitively inheriting `core::ExpertTier` upgrades (`RLS_ExactC_v05`, `kBusShareMin=0.0f`, portable staging) and shared `--serve` features. Legacy upstream Basalt pack links and benchmark figures have been removed/blanked; see [Adapters & Model Support Matrix](../elysium/adapters-and-models.md) and [Benchmarks](../elysium/benchmarks.md).

Architecture id `glm5next`, file architecture `glm5-next`. One `.basalt` file: 45 model blocks and the pack's
next-n drafter as the last one, KDA (linear attention) blocks with sparse-MLA blocks between them, 288 routed
experts a layer with one shared expert, and mHC hyper-connections over four streams. What it supports next to
the others: [models](index.md).

## Pack

No published pack. Packs are converted from Unsloth's GGUFs with

```sh
python3 tools/convert/convert.py --gguf GLM-5.3-Flash-UD-IQ1_S-00001-of-0000N.gguf --out GLM5.3-Flash-UD-IQ1_S.basalt
```

(the shards after the first are found by name, the architecture is read from the GGUF, and the next-n block is
kept as the last block). The quantisations this page's numbers come from are UD-IQ1_S, 93,332,244,714 bytes for
the whole file, and UD-IQ2_XXS. A tiny runnable pack for the tests - 28 MiB, four blocks of hidden 256, its
routed experts IQ2_XXS over IQ3_XXS down:

```sh
python3 tools/convert/glm5next_tiny_pack.py
```

A pack keeps the source GGUF's `general.architecture`, `glm5-next`, and that is the name `basalt-bench` looks a
model's own fixtures up by: they live in `data/bench/glm5-next`, not under the build id.

Geometry: hidden 4,096; vocab 154,880; 288 experts a layer, 8 routed plus one shared 2,048 wide; indexer 32
cells of 128 over pools of 4, top-2,048; mHC 4 streams, 20 Sinkhorn steps; SwiGLU clamp 10; the first three
blocks dense. The dense part is 1,282 tensors and 5.88 GiB (the load line's 6,021 MiB), and stays on the
card; the routed experts are 78.0 GiB (about 6 MiB each) and live in RAM, with the card holding copies of
26 of the 288 a layer by default (7.04 GiB).

## Drafting

`--spec` is not raised for this model: it stays at 0, so the pack's next-n block (`blk.45`) drafts only when
asked, as `--spec 5`. It reads the model's own indexer cells and its
own latents, and its experts get a tier of their own; a card that cannot compute them warns at load and runs
every token as a full forward rather than failing the start. The model runs one slot: there is no batch window,
and the KDA state and conv window belong to one sequence, so it takes no slot flag (`--max-running`).

Drafting does not pay while the routed experts live in CPU RAM. With the UD-IQ3_XXS pack, `--gpu-mode peer` and
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

## Conversations

A parked conversation (`--conversation-cache-mib`, `--conversation-cache-disk-mib`) and a prompt-cache checkpoint keep
the KDA recurrent state, the conv windows and the indexer's pending window as the running state, and the MLA
latents, the drafter's latents and the indexer's pooled keys by position. A conversation read back goes on exactly
as one that never left the card: the same greedy picks after a park to RAM as without it, on a frozen tier. The disk
tier keeps a conversation from 2,048 tokens on.

## Memory and the expert tier

The tier is the model's, not a variant: experts are homed in RAM when RAM takes them all, and the main card
fills the rest of its free memory with copies (`expert homes of 288 per layer: main card 0, ... RAM 288`,
`VRAM expert tier 7.04 GiB, 26 of 288 experts per layer`). A decode window's routed experts are then split
between the card's grouped kernels and the CPU pool, and the line `TIER final: N lookups: A% VRAM, B% bus copy, C%
CPU` says how it went. `ModelSession::expert_counts()` also reports the per-request VRAM, peer/PCIe, and CPU
routed-expert counts when a request finishes.

A prompt chunk (a window of more than eight tokens) does not go through the tier's lookups: its pairs are grouped by
expert, each expert is staged on the card once and multiplied over all of its rows through the MMQ products
(`prompt_moe.hpp`), so every prompt row is a card row whatever the tier's placement. A prompt of 1,024 tokens or more
reads its experts through a ring of two layer slots, the next layer's copied while this one multiplies; the room for
the ring and an 8,192-token chunk is lent from the tier's copies and taken back when the prompt ends (`VRAM expert
tier lends ...`, then `takes back ...`). The window reads its sparse attention 64 rows at a time and its KDA
recurrence 256 tokens a launch, each row's arithmetic the same as a launch of its own.

**The two paths are not the same numbers, and the tier's choice between them is not a function of the input.**
The card multiplies a `q8_1` activation quantized on the device; the pool multiplies the activation
`kernels::cpu::native_quant_act` makes on the host. Each sits a few `1e-3` from the float reference, in its own
direction ([`tests/kernels/native_expert_parity.cpp`](../../tests/kernels/native_expert_parity.cpp)), and the
model's own pass test checks the consequence at the logits against a card capped at `--diag-tier-vram n_used` so that the pool computes the rest *(delta figures omitted pending verified runs)*
([`tests/models/glm5next/forward_test.cpp`](../../tests/models/glm5next/forward_test.cpp)). Which path an
expert takes follows which expert holds one of the card's slots, and the tier exchanges slots as it goes, so a
greedy run is not reproducible *(tier-share split percentages omitted pending verified runs)*.

Pin it when the number has to be read across runs:

- `--diag-tier-vram 8` (the pack's `n_used`, which is also the floor the tier enforces: fewer is refused)
  leaves exactly a token's worth of slots, so nothing is left for the clock to decide *(deterministic across runs; lookup-share percentage omitted pending verified runs)*.
- `--diag-tier-frozen` exchanges nothing after the start (`promoted 0`; tier shares omitted pending verified runs).
  Measured deterministic too.

The same holds for every tiered model; GLM only shows it more plainly because its experts are quantized so hard.

Within one process a pin fixes only the *starting* placement - the tier keeps adapting as it goes - so it is not
enough for comparing two requests inside a run *(per-row and aggregate nat deltas omitted pending verified runs)*. Two separate processes with either
pin agree pick for pick.

## Two cards

`--gpu 0,1 --gpu-mode peer` deals a second card a block of layers' expert homes, in the shared tier the other
mixture-of-experts models use ([several GPUs](../configuration/gpus.md)). The start adds `peer GPU 1: 2205 experts` -
the peer's CUDA ordinal, which is 1 inside the narrowed view however `nvidia-smi` numbers that card and whatever
order the two were given in - and reads `expert homes of 288 per layer: main card A, second card B, RAM C, file D`;
`TIER final` gains a `B% second card` term between VRAM and bus copy.

The peer computes its experts with the card's own grouped kernels, over a `q8_1` copy of the same block activations
the card quantizes on the device, so its rows are card rows rather than pool rows: the difference between the two
paths above is card-versus-pool, not one card versus another. Its share of a block goes out before the lookup, so the
peer works while the main card's launches and the pool's rows are in flight, and its rows land in the same pinned
block the pool writes into: `cudaDeviceCanAccessPeer` is 0 between consumer cards (checked on a GeForce RTX 4070 Ti
SUPER and a 5080, both ways), so every row a peer computes comes home over the host. In a prompt chunk the peer takes
its own experts and, priced against its link, a share of the RAM ones, through the prompt share the other expert
models use (`prefill::PeerShare`); its rows join the main card's before the weighted sum.

An sm_89 (Ada) card is accepted as the peer of a `-DPEER_ADA=ON` build, and an sm_86 or sm_80 (Ampere) card in a
`-DPEER_AMPERE=ON` build ([an older peer card](../configuration/gpus.md#an-older-peer-card)); the tier's kernels this
path uses are among those it compiles for the older peer. The drafter's tier stays on the main card whatever the cards: a draft is one row, and its block would compete
with 45 model layers for the peer's slots.

Peer speed, measured against the RTX 5080 alone with a GeForce RTX 4070 Ti SUPER as its peer - IQ1_S pack,
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

Pin the tier when a number has to read across runs; the arms never agree pick for pick, because a peer takes homes
the main card or RAM would otherwise have had:

```
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0              --diag-tier-frozen ...
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0,1 --gpu-mode peer --diag-tier-frozen ...
```

Both arms name the main card first. Where the Blackwell card is not ordinal 0, its ordinal goes first: `--gpu 1`
alone and `--gpu 1,0 --gpu-mode peer` reach the same two arms on such a machine.

`--diag-tier-vram` is the other pin, but it caps the main card's slots only: it leaves the deal of the peer's homes
alone, so use `--diag-tier-frozen` across a peer comparison. It is also a different regime, because frozen switches
off the promotions - and with them the peer's scratch slots, where it computes experts it does not hold. On live promotions the peer handles more lookups than in the frozen regime *(legacy upstream tier shares and wall-time figures omitted pending verified Project Elysium runs; see [Benchmarks](../elysium/benchmarks.md))*.

*Legacy upstream pinned and unpinned peer throughput/tier-share measurements omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

| fixture | one card | peer | | ms a window |
| --- | ---: | ---: | ---: | ---: |
| tg conv | — | — | — | — |
| tg prose | — | — | — | — |

tok/s and passes a second are the same figure in these rows: `--spec` is 0 for this arch (Drafting), so a window is one row.

## Parity

- Against the original checkpoint, tensor by tensor: every F32 tensor of all 46 blocks (norms, conv taps,
  biases, `A_log`, `dt_bias`, router and indexer weights, mHC bases and scales) is checked against the checkpoint's tensors *(numeric RMS values omitted pending verified runs)*.
  `tools/convert/verify_pack.py` verifies tensor equality against the source GGUF for IQ2_XXS. Outside the routed experts the pack is
  byte-identical to the GGUF it came from.
- The routed experts carry the quantization loss against the checkpoint's FP8 weights times `weight_scale_inv` *(relative RMS and correlation figures omitted pending verified runs)*.
- Every kernel against a double-precision CPU reference on the model's own geometry, in
  [`tests/models/glm5next/kernels/`](../../tests/models/glm5next/kernels): the KDA recurrence and its front and
  output norm, the key pooling, the indexer's scores and selection, the sparse-MLA read, the cell expansion. The
  engine against the checkpoint's own forward pass over the tiny pack, teacher-forced on the ids the reference
  itself fed: the prefill row's logits at cosine 0.9998 with the same top-5, so KDA, the indexer, the MoE, mHC and
  the head are right across a window
  ([`tests/models/glm5next/forward_test.cpp`](../../tests/models/glm5next/forward_test.cpp)).
- Engine against **llama.cpp over the same IQ1_S bytes** - two engines, one set of weights, so this measures
  Basalt's decode path and not the quantisation. `tools/ppl_gate.py`, 20 chunks of wikitext-2, 255 scored rows
  each, the tier pinned (`--diag-tier-vram 8`), the drafter off the scored rows:

  | | PPL | KLD mean (median, p99) | top-1 vs the base |
  | --- | --- | --- | --- |
  | llama.cpp's own rows (the base file) | — | - | - |
  | Basalt, IQ1_S pack | — | — | — |
  | Basalt, IQ1_S pack, peer on an RTX 4070 Ti SUPER | — | — | — |

  *(Legacy llama.cpp vs Basalt PPL/KLD/top-1 and peer agreement numbers omitted pending verified Project Elysium runs.)* How far the
  pack sits from the original model is a separate measurement against a BF16 base: [against the BF16
  reference](#against-the-bf16-reference).

  The peer row is the gate's control for *where* an expert gets computed. A row
  the peer computed is a grouped card kernel over a q8_1 activation where the pool's is fp32 CPU arithmetic, so a
  small per-row difference is the expected result; a row wired to the wrong expert or summed without the SwiGLU clamp
  is what would move perplexity by a multiple.
  Reproduce it with
  `python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base <llama.cpp's .kld> --out <dir> --architecture other --chunks 20`
  and the engine's own flags after it, which the gate hands to the engine: `--gpu 0 --vram-reserve-mib 512
  --diag-tier-vram 8` for the run above. Name the card even when one is enough: the gate puts the model on
  `--gpu 0,1 --gpu-mode peer` by itself when it sees two cards. The rows above give the gate the main card on its own
  for the first Basalt arm, and that card first with `--gpu-mode peer` for the peer arm, both with
  `--vram-reserve-mib 512`.

## Against the BF16 reference

The reference is the model in BF16: unsloth's BF16 GGUF (14 shards, 597.6 GiB) scored by `llama-perplexity` over 100
chunks of wikitext-2, `glm5-bf16-base.kld` *(base PPL figures omitted pending verified Project Elysium runs)*.

| Pack | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S (100 chunks) | — | — | — | — | — |
| UD-IQ3_XXS (20 chunks, peer, `--diag-tier-frozen`) | — | — | — | — | — |
| Q4_K_M (20 chunks) | — | — | — | — | — |
| NVFP4 (`nvidia/GLM-5.3-Flash-NVFP4`, 20 chunks) | — | — | — | — | — |

An NVFP4 pack (170.1 GiB, 159.5 GiB routed experts) can be built from `nvidia/GLM-5.3-Flash-NVFP4` against any existing
`glm5next` base pack with:

```sh
python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint NVFP4_DIR --out GLM-5.3-Flash-NVFP4.basalt
```

*(Legacy upstream Basalt tok/s, tier shares, KLD/NLL, and correlation figures omitted pending verified Project Elysium runs; see [Benchmarks](../elysium/benchmarks.md).)*

Reproduce it with
`python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base glm5-bf16-base.kld --out <dir> --architecture other --chunks 100`
and the engine's own flags after it, `--gpu 0 --vram-reserve-mib 512 --diag-tier-vram 8`. Over the first 20 chunks these
*Legacy upstream Basalt measurement prose omitted pending verified Project Elysium runs ([Benchmarks](../elysium/benchmarks.md)).*

## Speed

No verified Project Elysium measurements are published yet for this model. Use `bin/basalt-bench` and record results in [Benchmarks](../elysium/benchmarks.md):

| Metric | Result |
| --- | :---: |
| Prompt read (`16K` / `32K` / `64K`) | — |
| Decode (`conv` / `struct` / `prose`) | — |
| Draft acceptance / avg draft length | — |
| Active lossy flags (`lossy=none` expected) | — |

## Not measured

`gpu-mode split`; idle sleep and wake; `--kv` alternatives; pictures; prompt skip. `--logprobs` with
`K` is refused: the session reads a window's rows for the perplexity gate (`copy_logits`) but does not
implement `row_logprobs`, so a request asking for `K` gets "this model keeps no logits".
