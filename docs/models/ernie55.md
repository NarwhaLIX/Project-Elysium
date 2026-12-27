# ERNIE-5.5-Flash

> [!NOTE]
> **Elysium Support (`ernie55` — Transitive Upstream `.basalt`-Only Adapter):** `src/models/ernie55/` is untouched upstream Basalt code (`.basalt` only), transitively inheriting `core::ExpertTier` upgrades (`RLS_ExactC_v05`, `kBusShareMin=0.0f`, portable staging) and shared `--serve` features. Legacy upstream Basalt pack links and benchmark figures have been removed/blanked; see [Adapters & Model Support Matrix](../elysium/adapters-and-models.md) and [Benchmarks](../elysium/benchmarks.md).

Baidu's **ERNIE-5.5-Flash-Preview** ([Hugging Face](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview), Apache-2.0 preview
weights). Runs with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/ernie55.md).

The preview release is text-only (no vision encoder).

## Pack

The pack format `ERNIE-5.5-Flash-Preview-MXFP4.basalt` (`155.27 GiB` / `166.72 GB` with DSpark attached) is built locally from the upstream checkpoint; no external prebuilt pack URL is bundled here:

```sh
# Build a local .basalt pack with tools/convert/convert.py
```

Or build it directly from Baidu's official Hugging Face checkpoint (`baidu/ERNIE-5.5-Flash-Preview`), which includes
the main weights and the bundled `model.mtp.*` DSpark drafter tensors (detailed section layout:
[model file](../model-file/ernie55.md)):

```sh
hf download baidu/ERNIE-5.5-Flash-Preview --local-dir ./ERNIE-5.5-Flash-Preview
python3 tools/convert/convert.py \
  --checkpoint ./ERNIE-5.5-Flash-Preview \
  --out models/ERNIE-5.5-Flash-Preview-MXFP4.basalt \
  --workers 16
python3 tools/convert/dspark_ernie55_attach.py \
  --checkpoint ./ERNIE-5.5-Flash-Preview \
  --into models/ERNIE-5.5-Flash-Preview-MXFP4.basalt \
  --workers 16
```

- Routed experts (42 MoE layers × 512 experts, `133.88 GiB`): packed bit for bit as ggml `MXFP4` (`type 39`).
- Dense projections (`gguf`, `11.08 GiB`): 128×128 blockwise FP8 projections rounded once to `Q8_0`; `token_embd`, `output` head,
  compressor projections and indexer `wk` / `weights_proj` / `flash_gate` as `BF16`; norms, mHC mixers, sinks and routers as `F32`.
- Bundled DSpark drafter (`dspark`, `10.28 GiB`): attached without reconverting the main model (`--undo-dir DIR` keeps
  rollback state for `--roll-back`).

## Architecture

The `ernie55` architecture (code in `src/models/ernie55/`): 43 layers (1 dense + 42 Latent MoE), mHC 4-stream Sinkhorn-Knopp
residuals, and hybrid attention:

- **Attention:** 37× HCA layers (with weightless per-head Q-RMSNorm before RoPE, 128:1 compressed KV cache, VHA PostMix and
  attention sinks) and 6× sparse MLA-DSA layers (with a 64-head Lightning Indexer and 256-bin deterministic radix top-K).
- **MoE:** 512 routed experts per MoE layer, top-10 active + shared expert, latent down/up projections, and SiTU-GLU softcap
  `4.0 / 25.0`.
- **DSpark:** 3-stage SWA-mHC speculative drafter tapping target layers `[40, 41, 42]`, proposing up to 7 tokens per verify window.
- **Chat, reasoning and tools:** `serve/models/ernie55.py` implements Baidu's prompt template, `<ernie:think>` reasoning with
  `reasoning_effort` (`none`, `low`, `medium`, `high`, `max`), and parallel `<ernie:tool_call>` XML tool calling. When the request
  offers no tools, a call stays in the thinking or answer as text.

## Memory

- **Loaded footprint:** ~`152.6 GiB` total (`~9.1 GiB` GPU 0 dense/KV/DSpark + remaining experts distributed across GPU 0, peer
  GPUs, and page-locked system RAM). For 16–32 GB GPUs, 192 GB system RAM is recommended (`--ram-reserve-mib` reserves host RAM
  for the OS and serving guard).
- **Context (`--max-context`):** `1,024` to `1,048,576` (default `8,192`, native YaRN).
- **KV cache per position (`--kv`):**
  - `fp8` (default): ~`4.5 KB / token` (128:1 compressed HCA + FP8 MLA-DSA + MXFP4 indexer keys) — ~`1.13 GiB` at `262,144`
    context.
  - `fp16`: ~`8.7 KB / token`.
- **Conversation cache:** full hybrid HCA (`disk_row_cells = 128` pooled) + DSA (`k` / `v`) `save_cells` / `restore_cells`
  support (~`169 MB` on disk/RAM for a 35K-token FP8 conversation); DSpark sliding rings reset/rewind cleanly on restore.
- **Shipped profile:** `data/profiles/ernie55-43x512.prof` (180-request decode routing profile) places the hottest experts on the
  GPUs at start.
- **Prefill scratch:** temporary `R = 8192` aliased `PromptBufs` are lent from `ExpertTier` via `lend()` / `reclaim()`,
  preserving warm decode VRAM experts after each prompt.

## Cards

`gpu` names 1 to 6 cards ([GPUs](../configuration/gpus.md)):

- **One card (`"gpu": "0"`):** dense weights, KV cache, and the hottest routed experts sit on GPU 0; the remaining experts live
  in page-locked RAM and run on the CPU pool (multi-row AVX2 / AVX-VNNI `vpdpbusd` MXFP4 kernels) in parallel with GPU 0.
- **Peer (`"gpu": "0,1", "gpu-mode": "peer"`):** up to 6 cards (main + 5 peers). Each peer holds a contiguous block of MoE
  layers' experts, computes its resident experts and a multi-token-prioritized share of RAM experts over PCIe during decode, and
  splits each prompt layer's MoE work with the peer that owns that layer's block: the peer computes its own experts and a share of
  the RAM ones over its own link, priced from each card's link and SM clock (`ExpertTier::peer_take`). Best for strongly asymmetric
  pairs (such as a large main card with a smaller/slower peer) or 3 to 6 cards.
- **Split (`"gpu": "0,1", "gpu-mode": "split"`):** two-card layer split. Card 0 runs embeddings and layers `0..cut-1`, Card 1 runs
  layers `cut..42` together with the output head, sampling, and the DSpark drafter (`cut <= 40` when drafting); each card runs its
  own expert tier and `DecodeMoe` graph over one shared CPU expert pool, and the 4-stream mHC state crosses the cut via P2P (or
  pinned staging when non-P2P). The automatic cut weighs early MoE layers slightly higher from live free VRAM to equalize hit rates
  across both cards. Best for two symmetric smaller cards (such as two 16 GB cards), where splitting dense weights and KV caches
  replaces a small main-card LRU with deep dynamic LRU tiers on both cards; on strongly asymmetric pairs, `peer` remains faster.
- **`tensor`:** refused.

Example `basalt_config.json` for two 16 GB Blackwell cards and 192 GB RAM:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/ERNIE-5.5-Flash-Preview-MXFP4.basalt",
      "alias": "ernie-5.5-flash-preview-mxfp4",
      "gpu": "0,1",
      "gpu-mode": "peer",
      "max-context": 262144,
      "kv": "fp8",
      "spec": 8,
      "ram-reserve-mib": 24576
    }
  ],
  "engine": {
    "pool-workers": 20,
    "peer-reserve-mib": 350,
    "conversation-cache-disk-mib": 16384
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

## Flags

The model runs one slot and takes no slot flag (`--max-running`).

- `--kv fp8|fp16` — KV cache format (`fp8` default).
- `--spec N` — verify window size (default `8` when the `dspark` section is present, `0` to disable).
- `--draft-experts N` — per-stage GPU-0 expert cache slots for DSpark, 0 to 128 (default, or any negative N: sized by GPU 0's
  free VRAM; `0`: CPU-only with L3-grouped warming, freeing ~321 MiB VRAM on GPU 0 for main-model experts).
- `--route-tail-skip [R]` / `--route-prior [LAMBDA]` — optional lossy decode routing flags (default off; bare `--route-prior`
  uses `0.05`; see [precision](../precision/ernie55.md#lossy-routing-flags)).
- `--diag-rows N` / `--draft-log PATH` — diagnostic chunk cap and drafter acceptance log.

## Benchmarks

- **Hardware:** 2× NVIDIA RTX 5070 Ti (16 GB each, SM 12.0), Intel Core Ultra 7 270K Plus (AVX2 + AVX-VNNI), 192 GB DDR5-6200
- **Footprint:** `152.6 GiB` loaded (`GPU 0: 9.1 GiB`, `GPU 1: 14.6 GiB`, `RAM: 128.9 GiB`, `--gpu 0,1 --gpu-mode peer --kv fp8`) — load timing omitted pending verified Project Elysium runs

### `basalt-bench` (`--kv fp8`, `power limit 300 W`, `--gpu 0,1 --gpu-mode peer`)

| Test | Throughput | Accept % | Draft Len |
|---|---:|---:|---:|
| `pp16384` | — | — | — |
| `pp65536` | — | — | — |
| `tg conv` | — | — | — |
| `tg struct` | — | — | — |
| `tg prose` | — | — | — |

### Long-Context Serve (`--gpu 0,1 --gpu-mode peer --kv fp8`)

| Workload | Throughput | Details |
|---|---:|---|
| **Prefill `0–8K` (`R=8192`)** | — | — |
| **Prefill `16K` (16,608 tok)** | — | — |
| **Prefill `64K` (66,363 tok)** | — | `basalt-bench pp65536` (BF16 Tensor-Core Lightning Indexer) |
| **Prefill `131K` (131,072 tok)** | — | — |
| **Prefill `170K` (170,328 tok)** | — | — |
| **Sustained Decode (`7.5K` ctx, 1,305 tok)** | — | — |
| **Decode @ `16K / 24K` ctx** | — | `ctx=65536` |
| **DSpark Draft Latency** | — | `conv --spec 3` |
| **CPU MXFP4 Kernel (1-thread, 2-tok down)** | — | — |
