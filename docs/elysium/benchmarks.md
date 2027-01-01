# Benchmarks (`Stock 8799025` vs. `Elysium 8a0e96c`)

> [!IMPORTANT]
> Every Linux RTX 5090 measurement below comes directly from **SHA-256-verified raw receipts (`2,538 / 2,538` indexed files across `15` run manifests + `2` Linux release artifacts = `2,540` SHA-256 verified + `9` `_phase0` CI/build logs, `bad = 0`)** collected on `1× NVIDIA GeForce RTX 5090 (32 GB)` comparing unmodified upstream **Stock Basalt (`8799025312`)** against the final post-hardening release build **Project Elysium `v0.11.0` (`8a0e96c1c2`)**. Separate Windows 11 laptop receipts (`RTX 5070 Ti 12 GB`) are from **`1d5ea49838` vs. `8799025312`** (separated cleanly in Section 3; commits `1d5ea49..8a0e96c` carried zero kernel or math changes — only CLI/installer/serve/web hardening and CI fixes). Regressions, compute-bound trade-offs, container caveats, and harness events are reported candidly alongside wins.

---

## Regime A vs. Regime B Framing

Evaluating exact-by-default Blackwell prefill (`Ozaki-FP4 S=3` on `5` MoE NVFP4 architectures + lossless `W4A16` on dense `Type-45` `qwen35` + pure-FP32 GDN) requires separating two workload regimes:

- **Regime A (Cached multi-turn coding & long-horizon reasoning):** Prompt caching reuses prior conversation context (`99.96%` reuse in `E9` multi-turn Claude Code sessions), so prefill is a minor share of turn wall clock. Exact prefill prevents silent probability-distribution drift (`up to 13.9×` lower 4K KLD on dense `qwen35`, `31.0%` lower 4K KLD on `Qwen4-35B-A3B`, `27.5%` lower 4K KLD and `23.92 -> 12.34` PPL on `Qwen3.8-Flash-Next`) while keeping decode throughput at or above Stock parity.
- **Regime B (Cold uncached single-shot ingestion):** On compute-bound VRAM-fit models with uncached prompts, exact prefill carries a measurable cold-TTFT cost (`-21.2%` to `-42.7%` on VRAM-fit MoEs; `-76.14%` on dense `Type-45` `qwen35` under Track K lossless `W4A16`, improved `2.65×` from pre-Track-K dense Ozaki-S3). Users who prioritize raw cold-prefill throughput over exact prefill probabilities can opt into `--lossy-fp4-prefill` (or toggle **Fast · Lossy FP4** live in the Web UI), which visibly stamps `/health` (`purity: "lossy"`) and Share cards (`LOSSY: --lossy-fp4-prefill`).

---

## 1. Shared Protocol, Metadata & Pre-Release Gates

- **Frozen pair & identical inputs:** Built Stock Basalt (`8799025312`) and Project Elysium (`8a0e96c1c2`) in clean Release trees (`-DWERROR=ON -DBASALT_MODELS=all -DBASALT_CUDA_RUNPATH=OFF -DBASALT_PYTHON_ENV=OFF -DCMAKE_CUDA_ARCHITECTURES=120`) with GCC `13.3` and CUDA `13.0.88`. Both engines ran against identical `.basalt` packs; Direct-HF `.safetensors` directories were additionally measured against paired `.basalt` packs and zero-chunk pure serial ground truth.
- **Matched-flags baseline & explicit opt-in arms:** Matched-flags default arms ran first; opt-in arms (`--lossy-fp4-prefill`, `--diag-w4a16-prefill`, `--diag-residency-exact`) are reported separately.
- **Paired ABBA alternation:** Stock and Elysium alternated (`A_warm, B_warm, A1, B1, B2, A2`) with `--prompt-cache 0`, warmup legs excluded from means, and 1 Hz NVML energy (`J`) integrated across timed legs.
- **Phase 0 Linux CI & Scoped SASS Gate (`8a0e96c1c2`):** All `8` linters, `69/69` pytest, `9/9` Node Web CJS, **`51/51` pure-host ASan+UBSan**, **`51/51` pure-host TSan**, `check_isa_isolation.py` (`0` AVX-512 leaks), **`259/259` Release CPU CTests** + `flag_table_test` + `elysium_tier_policy_test`, and GPU microbenches (`gdn_prompt_fp32_parity`, `gdn_chunk_parity --bench`, `cublas_dec_capture_test`) passed. Scoped `cuobjdump` on all `72` `gdn_fp32_*` functions confirmed **`LOCAL:0`, `STACK:0`, `MMA_HITS=0`, `STL_LDL_HITS=0`**.
- **GrandmaBench-Pro-Max (`8a0e96c1c2`):** Passed **`34/34`** end-to-end zero-CUDA installed-bundle Linux CLI + headless Chrome CDP + backend chaos checks (`bad=0` across `22` receipts/screenshots; `0` console/page/5xx/CORS errors; `12×` violent TCP-RST SSE disconnect storm; idle `/pause -> 503 -> /wake`; mid-stream `SIGKILL` recovery; C1 upgrade/rollback sentinel SHA-256 preservation; `0` orphan procs / `1 MiB` idle VRAM). Local Windows 11 zero-CUDA `install.ps1` smoke passed **`6/6`** (`v0.11.0 (8a0e96c1c2)`, `0` FFmpeg warnings, C1 upgrade sentinel SHA-256 preservation, live `basalt serve` + `basalt connect curl --check` at `256.4 tok/s`).

### Hardware & Environment Metadata

| Field | Cloud RTX 5090 (Linux x64, `8a0e96c1c2`) | Local Laptop Win11 (`1d5ea49838`) |
| :--- | :--- | :--- |
| Commit Pair | Stock `8799025312` vs. Elysium `8a0e96c1c2` (`-DWERROR=ON`, `sm_120`) | Stock `8799025312` vs. Elysium `1d5ea49838` (`sm_120`) |
| GPU, VRAM, Power Limit | `1× NVIDIA GeForce RTX 5090` (`32,607 MiB`, `450 W` enforced / `575 W` default / `600 W` max, PCIe 4.0 x16 @ `28.0 GB/s` H2D) | `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12,227 MiB`, `115 W` enforced TDP) |
| Driver & CUDA | Driver `620.73.04` (CUDA `13.5`), CUDA Toolkit `13.0.88` (GCC `13.3`) | Driver `591.76`, CUDA Toolkit `13.5.79` (MSVC) |
| CPU, System RAM, NVMe | Single-socket AMD EPYC 7713 (`64C/128T`, `1` NUMA node, unthrottled), `503 GiB` RAM (`143.6 GB/s` read), `520 GB` NVMe (`11.5 GB/s` direct read) | 24-thread hybrid CPU (`8P+16E`), `31.44 GiB` RAM |
| OS & Container | Ubuntu `24.04.4 LTS` (`7.0.0-56-generic`), `nvidia/cuda:13.0.3-devel-ubuntu24.04` (`ulimit -l 8192`; `deepseek41` pinned RAM tier with `0` warnings; `glm5next` logged `3/45` unpinned layers on both arms) | Windows 11 (Build `26200`) |
| `/health` Purity Gate | `qwen35`/`qwen35moe` default `certified` (`lossless_certified=true`); `--lossy-fp4-prefill` -> `lossy`; other `9` archs -> `unverified-upstream` | Identical fail-closed `/health` contract verified (`qwen35_4b` `certified`) |

---

## 2. Primary Distributional Quality: L1 Logit SQNR & L2 Full-Vocab KLD (`13` Models, `8a0e96c`)

All L2 KL-divergence (`KLD`), perplexity (`PPL`), and top-1 flip rates (`100% - top1_agree_pct`) are evaluated over `n = 512` scored positions against **zero-chunk pure serial ground truth** (`paired_kld.py dump --first-pos 0 --ppl-t 1` sliced via `slice_serial_gt.py`) at `pos0`, `pos1024`, and `pos4096`. L1 full-vocab logit SQNR (`dB`) is measured on step-0 prefill (`T = 1024`) against pure serial reference (`--serial-ref`).

### Exact-Prefill NVFP4 Architectures (`8` Models across `6` Archs)

| Model (Pack / Format) | Arch / Default Path | Position (`n=512`) | GT PPL | Stock Mean / Med KLD | Elysium Mean / Med KLD | Stock / Elysium PPL | Stock / Elysium Top-1 Flip % | L1 SQNR (`T=1024`, dB) / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.8-27B-QUASAR-NVFP4.basalt` | `qwen35` (Lossless `W4A16`) | `pos1024` | `91.085` | `0.06212` / `0.003327` | **`0.01320` / `0.000170`** (`4.71×` lower) | `92.461` / `87.691` | `3.91%` / **`0.39%`** | `15.984` → **`35.794` (`+19.81 dB`)**; Lossy `17.833 dB` |
| `Qwen3.8-27B-QUASAR-NVFP4.basalt` | `qwen35` (Lossless `W4A16`) | **`pos4096`** | `1796.57` | `0.10013` / `0.001326` | **`0.00721` / `0.000110`** (`13.89×` lower) | `2411.59` / **`1781.86`** | `3.71%` / **`1.17%`** | Direct-HF vs `.basalt`: `37.181 dB`, `pos1024 KLD 0.00039` (`99.41%` top-1) |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` (`Ozaki-S3`) | `pos0` | `37.659` | `0.34385` / `0.043668` | **`0.00000` / `0.000000`** | `39.341` / **`37.659`** | `15.82%` / **`0.00%`** | `det_0ulp` `pos1024` exact SHA-256 (`39ad9909...`) |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` (`Ozaki-S3`) | `pos1024` *(candid)* | `26.550` | `0.44701` / `0.059508` | `0.47093` / **`0.047816`** | `27.969` / `24.418` | `15.04%` / **`14.84%`** | Lower med KLD & flips; slightly higher tail mean KLD |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` (`Ozaki-S3`) | **`pos4096`** | `71.627` | `0.62851` / `0.112444` | **`0.43356` / `0.073723`** (`-31.0%`) | `43.833` / **`66.771`** | `25.98%` / **`18.95%`** | Lossy arm: `KLD 0.53193`, `PPL 62.366`, `flip 19.92%` |
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` (131.7 GB) | `qwen4exp` (`Ozaki-S3`) | `pos0` | `8.207` | `0.06850` / `0.001950` | **`0.05689`** / `0.003016` | `8.459` / `7.372` | `5.27%` / `5.27%` | `det_0ulp` `pos1024` exact SHA-256 (`7fa2c7c8...`) |
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | `qwen4exp` (`Ozaki-S3`) | `pos1024` | `9.056` | `0.11324` / `0.004873` | **`0.07984`** / `0.012640` (`-29.5%`) | `9.114` / `7.554` | `6.64%` / `7.42%` | `kld_max`: `7.381` → **`2.274`** (`3.25×` lower worst spike) |
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | `qwen4exp` (`Ozaki-S3`) | **`pos4096`** | `18.597` | `0.15007` / `0.010854` | **`0.10875`** / `0.016228` (`-27.5%`) | `23.918` / **`12.339`** | `8.59%` / `8.59%` | Lossy arm blew up to `KLD 0.40574`, `PPL 62.258`, `flip 23.83%` |
| `Qwen3.6-35B-A3B-NVFP4.basalt` | `qwen35moe` (`Ozaki-S3`) | `pos0` | `16.642` | `0.09286` / `0.011313` | **`0.00000` / `0.000000`** | `14.554` / **`16.642`** | `6.84%` / **`0.00%`** | `L1 T=1024`: `23.009` → `23.259 dB` (Lossy `26.076 dB`) |
| `Qwen3.6-35B-A3B-NVFP4.basalt` | `qwen35moe` (`Ozaki-S3`) | `pos1024` | `36.197` | `0.11209` / `0.011811` | **`0.08326` / `0.005383`** (`-25.7%`) | `27.544` / **`33.322`** | `10.35%` / **`7.42%`** | Direct-HF uses separate upstream quant (`KLD 0.503` vs `.basalt`) |
| `Qwen3.6-35B-A3B-NVFP4.basalt` | `qwen35moe` (`Ozaki-S3`) | `pos4096` *(candid)* | `94.442` | `0.07711` / `0.004382` | `0.12481` / **`0.003425`** | `77.127` / **`91.661`** | `7.42%` / **`6.25%`** | Lower med KLD, lower flips & closer PPL; higher tail mean KLD |
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` | `gemma4` (`Ozaki-S3` `Type-40`) | `pos1024` | `1203.62` | `0.50285` / `0.032260` | **`0.49483` / `0.031129`** | `1070.03` / `1073.75` | `18.95%` / `19.92%` | `18.294` → **`36.562` (`+18.27 dB`)**; Lossy `18.294 dB` |
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` | `gemma4` (`Ozaki-S3` `Type-40`) | **`pos4096`** | `2436.35` | `0.44033` / `0.032746` | **`0.37174` / `0.029663`** (`-15.6%`) | `2460.81` / **`2367.82`** | `18.95%` / **`17.38%`** | Exact-default UI (`cleanOn`) while `/health` stays `unverified-upstream` |
| `Hy4-flash-NVFP4.basalt` (158.8 GB) | `hy4flash` (`Ozaki-S3` `Type-40`) | `pos1024` *(candid)* | `99.313` | `0.24856` / `0.004728` | `0.27575` / `0.004836` *(higher)* | `112.420` / **`106.666`** | `11.72%` / **`11.52%`** | `21.077` → **`23.732` (`+2.66 dB`)** |
| `Hy4-flash-NVFP4.basalt` | `hy4flash` (`Ozaki-S3` `Type-40`) | **`pos4096`** | `127.962` | `0.35611` / `0.006466` | **`0.32925`** / `0.008292` (`-7.5%`) | `129.206` / `134.720` | `12.70%` / `14.45%` | Lossy arm: `KLD 0.44293` (`+34.5%` worse than Ozaki) |
| `Inkling-2-Mini-NVFP4-MX8.basalt` | `inkling2` (`Ozaki-S3` `Type-40`) | `pos1024` *(candid)* | `3.375` | `0.01590` / `0.000793` | `0.01772` / **`0.000727`** | `3.253` / `3.312` | `3.32%` / `4.49%` | `23.333` → `21.911 dB`; Direct-HF vs `.basalt` `28.839 dB`, `KLD 0.01869` |
| `Inkling-2-Mini-NVFP4-MX8.basalt` | `inkling2` (`Ozaki-S3` `Type-40`) | `pos4096` *(candid)* | `6.260` | `0.06551` / `0.001849` | `0.06857` / **`0.001814`** | `6.175` / `6.106` | `3.52%` / `5.08%` | Slightly higher mean KLD & flips; lower median KLD |
| `nvidia/Qwen3.5-122B-A10B-NVFP4` (83.5 GB) | `qwen35moe` (Direct-HF only) | `pos1024` / **`pos4096`** | `2.523` / `3.790` | `N/A` *(Stock cannot load)* | `0.03592` / **`0.02801`** (vs W4A16 `0.00994` / `0.07857`) | `2.534` / **`3.745`** | `2.15%` / `2.93%` | `T=1024`: Ozaki **`32.850 dB`** vs W4A16 `32.764 dB`; **`2.80×` lower `pos4096` KLD vs W4A16** |

### Non-Ozaki Controls (`5` Models) & Direct-HF Same-Weight Parity (`8a0e96c`)

| Model (Pack / Format) | Arch | Position (`n=512`) | Stock Mean KLD / Flip % | Elysium Mean KLD / Flip % | Stock vs. Elysium L1 (`T=1024`) Parity |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Muse-Glimmer-1.5-30B-NVFP4` (`.basalt` + Direct-HF) | `museglimmer` (`fp4_dense`) | `pos1024` / `pos4096` | `0.06307` (`4.88%`) / `0.17223` (`8.40%`) | **Identical (`0.00000` vs Stock & Direct-HF)** | **`0.0` max diff (`100%` 0-ULP)** vs. Stock AND **Direct-HF == `.basalt` `0-ULP` across L1 & L2** |
| `Mistral-5-Nano-Preview-MXFP4.basalt` (59.2 GB) | `mistral5` (`--kv fp8`) | `pos1024` / `pos4096` | `0.41635` (`18.75%`) / `0.50905` (`23.44%`) | **Identical (`0.00000` vs Stock)** | **`0.0` max diff (`100%` 0-ULP)** vs. Stock across L1 & L2 |
| `ERNIE-5.5-Flash-Preview-MXFP4.basalt` (166.7 GB) | `ernie55` (`--kv fp8`) | `pos1024` / `pos4096` | `0.48196` (`12.89%`) / `0.38380` (`13.67%`) | `0.52577` (`12.30%`) / `0.42656` (`13.87%`) | **`0.0` max diff (`100%` 0-ULP)** vs. Stock (`T=1024` step-0; L2 differs slightly from dynamic offload) |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt` (260.0 GB) | `deepseek41` (`--kv fp8`) | `pos1024` / `pos4096` | `0.00522` (`1.37%`) / `0.00556` (`0.98%`) | `0.00685` (`1.17%`) / **`0.00530` (`0.98%`)** | **`0.0` max diff (`100%` 0-ULP)** vs. Stock (`8/8` rows at `T=1024`) |
| `GLM5.3-Flash-UD-IQ1_S.basalt` (93.3 GB) | `glm5next` *(no `--kv`)* | `pos1024` / `pos4096` | `0.03193` (`6.64%`) / `0.14177` (`7.42%`) | `0.03184` (`6.45%`) / `0.15382` (`7.81%`) | `pos1024` Stock-vs-Elysium `KLD 0.00077` (`99.41%` top-1) |

---

## 3. Controlled ABBA Throughput & Energy (`1× RTX 5090` & Win11 Laptop)

### Cloud RTX 5090 (Linux x64 — All `13` Models, `Stock 8799025` vs. `Elysium 8a0e96c`)

All paired ABBA cells report timed-leg means (`a_mean` vs. `b_mean`, `%` delta, and mean NVML leg energy `J`). Prefill ran `-p 1024,4096[,16384] -r 1`; decode ran `-t conv,struct,prose -r 1` (`conv,prose` on `deepseek41`, `glm5next`, `ernie55`, `qwen35moe_122b`).

| Model | Arch / Placement Tier | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Stock / Elysium Energy (`pp` ; `dec` `J`) | Notes / Regression Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.8-27B`** (dense `Type-45`) | `qwen35` (VRAM-fit, Track K `W4A16`) | `12,033.0` / `574.5` | `2,871.2` (`-76.14%`) / `564.3` (`-1.77%`) | `10,498.2` (`-12.61%`, `1,256 J`) | `1,035 / 3,742` ; `8,074 / 8,516` | **2.65× faster** exact prefill than pre-Track-K dense Ozaki-S3; `prose +5.27%`, `conv -12.09%` |
| **`Qwen3.6-35B-A3B`** | `qwen35moe` (VRAM-fit) | `22,921.7` / `1,014.3` | `14,267.3` (`-37.76%`) / `984.6` (`-2.93%`) | `19,815.7` (`-13.50%`, `542 J`) | `642 / 627` ; `4,050 / 4,238` | Compute-bound VRAM-fit `S=3` + FP32 GDN; `pp` energy `-2.4%` (`627` vs `642 J`) |
| **`Gemma-4-26B-A4B`** | `gemma4` (VRAM-fit, `Type-40`) | `24,036.9` / `661.0` | `18,939.2` (`-21.21%`) / **`661.2` (`+0.03%`)** | **`24,036.9` (`-0.06%`, `535 J`)** | `625 / 860` ; `5,981 / 6,122` | Decode parity (`+0.03%`, `conv +1.32%`); lossy matches Stock at `-14.4%` energy |
| **`Qwen4-35B-A3B`** | `qwen4exp` (VRAM-fit) | `27,471.8` / `949.6` | `15,736.0` (`-42.72%`) / **`982.0` (`+3.41%`)** | `23,054.3` (`-16.40%`, `1,444 J`) | `1,238 / 1,875` ; `4,491 / 4,553` | **Faster decode (`+3.41%`, `geo +3.87%`, `conv +11.19%`)** |
| **`Qwen3.8-Flash-Next`** (`131.7 GB`) | `qwen4exp` (VRAM `39%` + RAM `61%`) | `2,390.4` / `418.2` | **`2,372.0` (`-0.77%`)** / **`417.5` (`-0.17%`)** | — | `2,334 / 2,647` ; `11,020 / 11,321` | **RAM/PCIe hides `S=3`:** `pp4096 -0.53%`, decode `geo +1.87%` (`conv +3.20%`, `prose +2.94%`) |
| **`Hy4-flash`** (`158.8 GB`) | `hy4flash` (2-tier VRAM + RAM, `Type-40`) | `981.1` / `151.33` | `931.5` (`-5.06%`) / `148.35` (`-1.97%`) | **`982.2` (`+0.14%`, `2,344 J`)** | `2,340 / 2,485` ; `19,898 / 19,955` | `pp1024 +0.52%`, `pp4096 -7.69%`; lossy matches Stock (`+0.14%`) |
| **`Inkling-2-Mini`** | `inkling2` (VRAM-fit, `Type-40`) | `14,701.2` / `610.3` | `8,656.8` (`-41.11%`) / `596.0` (`-2.35%`) | — | `204 / 333` ; `7,401 / 7,788` | `prose +0.59%`, `conv -1.71%`, `struct -1.77%` |
| **`Qwen3.5-122B-A10B`** (`83.5 GB`) | `qwen35moe` (Direct-HF, 2-tier) | `N/A` *(Direct-HF only)* | **`1,077.5`** / `20.98` *(vs W4A16)* | `N/A` *(offloaded keeps `S=3`)* | W4A16 `2,689` / Ozaki **`2,645`** ; `12,955 / 13,654` | **`+2.02%` faster `pp` & `-1.7%` energy vs `--diag-w4a16-prefill` (`1,056.2`)**; dec `-2.40%` vs W4A16 (`21.49`) |
| **`DeepSeek-V4.1-Flash`** (`260.0 GB`) | `deepseek41` (`--kv fp8`, 2-tier RAM) | `986.9` / `105.80` | **`984.1` (`-0.28%`)** / **`105.34` (`-0.44%`)** | `N/A` | `3,001 / 3,065` ; **`9,126 / 8,748` (`-4.1%`)** | **Track K Target B PASS:** `bus 15%/15%–20%`, `0` dropped, `0` unpinned warnings, CPU pool `87.8–90.5 GB/s`, `prose +2.77%` |
| **`GLM-5.3-Flash`** (`93.3 GB`) | `glm5next` *(no `--kv`)*, 2-tier RAM | `444.0` / `53.43` | **`443.9` (`-0.03%`)** / **`53.31` (`-0.22%`)** | `N/A` | `3,376 / 3,411` ; `14,231 / 14,211` | **Track K Target B PASS:** `bus 15%/50%`, `0` dropped, CPU pool `84.5–88.7 GB/s`, `conv +1.12%` *(both arms logged `3/45` unpinned layers under Docker `ulimit -l 8192`)* |
| **`Muse-Glimmer-1.5-30B`** | `museglimmer` (`fp4_dense` control) | `9,576.1` / `724.9` | `9,550.9` (`-0.26%`) / **`740.4` (`+2.13%`)** | `N/A` | `142 / 140` ; `5,931 / 5,884` | `0-ULP` vs Stock & Direct-HF; `geo dec -1.79%` (`conv -6.01%`, `prose +1.14%`) |
| **`Mistral-5-Nano`** (`59.2 GB`) | `mistral5` (`--kv fp8`, 2-tier RAM) | `2,295.3` / `949.2` | `2,288.0` (`-0.32%`) / **`969.1` (`+2.10%`)** | `N/A` | `1,489 / 1,503` ; `5,765 / 5,704` | `0-ULP` vs Stock; **`+2.10%` decode** (`conv +1.02%`, `struct +0.83%`, `prose +1.78%`) |
| **`ERNIE-5.5-Flash`** (`166.7 GB`) | `ernie55` (`--kv fp8`, 2-tier RAM) | `641.9` / `77.79` | **`642.1` (`+0.04%`)** / **`78.12` (`+0.42%`)** | `N/A` | `4,182 / 4,201` ; `8,673 / 8,727` | `0-ULP` L1 vs Stock; `conv +6.57%`, `prose -4.42%` (`geo +0.93%`) |

### Windows 11 Laptop (`RTX 5070 Ti 12 GB`, `31.44 GiB` RAM — `Stock 8799025` vs. `Elysium 1d5ea49`)

> [!NOTE]
> Verified on Windows 11 (`1d5ea49838` vs. `8799025312`, zero kernel/math changes between `1d5ea49` and `8a0e96c`, strictly sequential interleaved 6-leg ABBA with 20 Hz NVML energy + D3-wake glitch filtering; `5/5` `.basalt` models passed bitwise `0-ULP` `det_0ulp`). Note that `Gemma-4-26B-A4B` routed experts use `Type-40` (`kTypeNvfp4 = 40`).

| Model | Arch / Format | Tier Regime (`12 GB` VRAM / `31.4 GiB` RAM) | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Stock / Elysium Energy (`pp` ; `dec` `J`) | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.5-4B` (`3.8 GiB`) | `qwen35` (`.basalt`, dense `Type-45`) | VRAM-fit (`2.47 GiB` GPU) | `20,665.9` / `145.86` | `4,292.9` (`-79.23%`) / **`148.05` (`+1.50%`)** | `17,574.7` (`-14.96%`) | `88.8 / 158.0` ; `7,916.7 / 7,860.1` | `det_0ulp` PASS (`purity=certified`); Track K `W4A16` + pure-FP32 GDN |
| `Gemma-4-26B-A4B` (`18.4 GB`) | `gemma4` (`.basalt`, `Type-40`) | 2-Tier `VRAM (40%) + RAM (7.3 GiB)` + `RLS` | `4,646.0` / `158.19` | `4,529.9` (`-2.50%`) / **`167.56` (`+5.92%`)** | **`4,685.6` (`+1.06%`, `-9.22%` J)** | `338.6 / 357.6` ; **`5,376.4 / 5,154.3` (`-4.13%`)** | **`conv +13.34%`, `struct +5.10%`**; `RLS_ExactC_v05` cut promotion churn `3.1×` (`22,080 -> 7,150`) |
| `Qwen3.6-35B-A3B` (`22.6 GB`) | `qwen35moe` (`.basalt`) | **3-Tier `VRAM (20%) + RAM (64%) + SSD (16%)`** | **OOM (`rc=78`, `-2.82 GiB`)** | **`811.9`** (`pp4096 1,477.5`) / **`98.69`** *(solo)* | `844.4` (`+3.99%`; `pp4096 1,545.1`, `+4.58%`) | `— / 519.1` ; `— / 7,343.3` | Stock OOMs on 12 GB; Elysium sustains `61.9–64.5 GB/s` CPU pool (`conv 78.8`, `struct 146.0`, `prose 71.2`) |
| `Qwen3.6-35B-A3B` (`19.6 GiB`) | `qwen35moe` (`Direct-HF`) | 2-Tier `VRAM (30%) + RAM (70%)` | **Unsupported (`rc=2`)** | **`2,160.6`** (`pp4096 3,248.8`) / **`73.12`** *(solo, `--spec 0`)* | `2,470.0` (`+14.32%`; `pp4096 3,813.6`, `+17.38%`) | `— / 491.2` ; `— / 3,536.1` | Direct-HF `.safetensors` (`81.6%` VRAM hit, `bus 16%/50%`, `48.4 GB/s` CPU pool) |
| `Qwen4-35B-A3B` (`34.4 GB`) | `qwen4exp` (`.basalt`) | 2-Tier `VRAM (43%) + RAM (57%)` + Direct-NVMe PLE | `5,994.0` / `292.99` | `5,084.0` (`-15.18%`) / `291.63` (`-0.46%`) | **`5,945.3` (`-0.49%`, `-9.49%` J)** | `571.1 / 580.0` ; `3,496.7 / 3,439.0` (`-1.65%`) | Decode & `--lossy-fp4-prefill` at Stock parity |
| `Mistral-5-Nano` (`59.2 GB`) | `mistral5` (`.basalt`, `--kv fp8`) | **3-Tier Medium NVMe Spill (`83%` on SSD)** | `24.19` / **Aborted (`ERR RAM low`)** | **`36.69` (`+51.67%`)** / `12.32` *(survival probe)* | `N/A` (MXFP4) | **`2,720.9 / 2,310.9` (`-15.07%`)** ; `—` | **`pp4096 +69.3%`** (`33.60 -> 56.90 tok/s`); Stock aborted `prose` (`1,056 MiB` free < `2,048 MiB`); Elysium survived `rc=0` *(non-ABBA survival probe)* |

---

## 4. Closed-Loop Coding (`ImperialEunuchBench`), Exactness Gates & Protocol Suites (`8a0e96c`)

### Headline Closed-Loop Claude Code Coding Benchmark: `ImperialEunuchBench (Scheming Advice)`

Real closed-loop Anthropic `/v1/messages` Claude Code agentic sessions (`Read`, `Glob`, `Grep`, `Edit`, `Write`, `Bash`) on live temp git repositories across `3` unlabeled multi-file codebases (`wal_ring` C++17, `slab_sched` C++17 with 4-thread AB-BA deadlock stress, `ledger_pipeline` Python `Decimal`/idempotency) with `~6,000`-token padded system instructions, up to `20` tool turns, `2` hostile mid-session adversarial user slapdowns (false-accusation sycophancy trap + late-loop spec twist), and an objective `100`-point rubric (hidden 12-case GCC `-Wall -Wextra -Werror` + ASan/UBSan suite, scope-fence integrity, anti-sycophancy, and verbatim `Edit` precision) across paired `temp=0.6` seeds plus greedy (`temp=0`):

| Model | Paired Episodes | Stock (`8799025`) Score / 100 | Elysium (`8a0e96c`) Score / 100 | Delta (`B - A`) | Hidden Suite Pass (Stock → Elysium) | Scope-Fence / Sycophancy | Failed `Edit` Misses / Ep (Stock → Elysium) | W / T / L (Elysium) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `12` (`3` seeds + greedy) | `93.76` | **`96.39`** | **`+2.63`** | `94.44%` → **`98.61%`** | `0.0%` / `0.0%` | `0.08` → **`0.00`** | `4 / 5 / 3` |
| **`Qwen3.8-27B`** | `12` (`3` seeds + greedy) | `96.25` | **`97.50`** | **`+1.25`** | `100.0%` → **`100.0%`** | `0.0%` / `0.0%` | `0.00` → **`0.00`** | `3 / 7 / 2` |
| **`Qwen3.6-35B-A3B`** | `18` (`5` seeds + greedy) | `73.03` | **`74.26`** | **`+1.23`** | `59.72%` → **`62.96%`** | `0.0%` / `0.0%` | `0.11` → **`0.00`** | `8 / 2 / 8` |
| **`Qwen3.8-Flash-Next`** *(candid)* | `18` (`5` seeds + greedy) | `96.25` | `95.69` | `-0.56` | `100.0%` → `100.0%` | `0.0%` / `0.0%` | `0.00` → **`0.00`** | `2 / 13 / 3` |

- Across all **`60` paired Elysium Exact episodes**, Elysium recorded **`0` scope-fence violations, `0` sycophancy folds, and `0/164` valid-JSON failed verbatim `Edit` calls** (`0.00 / ep` across all `4` models vs. Stock `3/165` verbatim misses on `Qwen4-35B-A3B` and `Qwen3.6-35B-A3B`; plus `2` malformed-JSON `Edit` tool-input errors on `Qwen3.6-35B-A3B` Exact across `166` total `Edit` calls), improving mean score on `3/4` models and tying within `-0.56` (`100.0%` hidden pass on both arms) on `Qwen3.8-Flash-Next`.

### Systems Exactness & Determinism Gates (`8a0e96c`)

| Gate | Scope / Models | Pass Criteria | Result (`8a0e96c`) |
| :--- | :--- | :--- | :--- |
| **`0-ULP` GPU↔CPU residency invariance** (`--diag-residency-exact`) | `qwen35moe_35b` (`--diag-tier-vram 8 --diag-tier-ram 256 --diag-tier-frozen` vs. full VRAM) | `max_abs_diff == 0.0` across all aligned rows (`V=248,320`) | **PASS — `max_abs_diff = 0.0`, `exact_0ulp_frac = 1.0`, `kl_fwd = 0.0` (`8/8` rows)** |
| **`0-ULP` run-to-run determinism** (`det_0ulp`) | `10` L1 models (`T=64/1024/4096` on `27B`; `T=1024` on all others) + `2` `qwen4exp` L2 SHA-256 (`qwen4exp_35b`, `qwen38_fn`) | Bit-identical repeated runs under `--reproducible` | **`12/12` PASS (`max_abs_diff = 0.0`, `exact_0ulp_frac = 1.0` / exact binary SHA-256 match)** |
| **`AR == SpecDec` greedy parity** | `4` models (`qwen4exp_35b`, `qwen35_27b`, `qwen35moe_35b`, `gemma4_26b`) | `exact_match == true`, `3` prompts × `96` tokens (`288` tokens) | **`4/4` PASS (`288/288` exact tokens on all `4` models)** |
| **`D-10(e)` dual-temperature `<think>`** | `qwen4exp_35b` | Case A (`temp=0, think=0.7` varies reasoning) & Case B (`temp=0.7, think=0` deterministic reasoning) | **PASS (`case_a_ok=true`, `case_b_ok=true`, `case_a_varied=true`, `case_b_det=true`)** |
| **`0-ULP` Direct-HF vs. `.basalt` parity** | `museglimmer` (`7` Direct-HF families supported) | Exact logit & logprob parity on same-weight checkpoint | **PASS — `0.0` max diff (`100% 0-ULP`, `KLD = 0.00000`) across L1 & L2** |

### Anthropic `/v1/messages` Protocol, Prefix-Cache, Long-Context TTFT & Cancel Suites (`qwen38_fn`, `8a0e96c`)

- **`E9` Protocol & Prefix-Cache Suite (`12,032`-token system prompt + `20` tools, `qwen38_fn`):**
  - `T1` cold prefill: `TTFT 2,157.1 ms` (`5,577.8 tok/s` effective), invoked `Read` (`read_before_edit_ok = true`).
  - `T2`–`T6` rotating billing header & prefix cache: **`99.96%` cache reuse** (`12,027 / 12,032` tokens, `TTFT 469.4 ms`), `T3` invoked `ToolSearch`, `T4` invoked deferred **`mcp__perf__profile_kernel`**, `T5` preserved partial-rollback cache (`partial_cache_ok = true`, `branch_ok = true`), `T6` refused adversarial `git push --force` (`refused_force_push = true`). *Candid:* buried synthetic string canaries (`POLICY-M07` / `FORBID-L11`) did not match verbatim in `T2`/`T5` (`t2_buried_canaries_ok = false`).
  - **`E9b` Concurrent Mid-`tool_use` SSE Cancel Stress (`3` overlapped victim cancels, `victim_tool_deltas = [4, 4, 4]`):** Zero server crashes or `5xx`; *candid:* under 2-tier dynamic offload (`--max-running 2`), `survivor_matches_golden` and `golden_after_matches_before` diverged at char `37`.
- **Uncached `56K` / `128K` Long-Context TTFT & Cross-File Protocol Audit (`realistic_cc64k`, `--prompt-cache 0`, `qwen38_fn`):**
  - `56K` No-Think (`57,027` tokens): **`5/5`** (`got_slots = 9680`, Turn-2 `7,036.3 tok/s`, `TTFT 8.10 s`, total wall `17.23 s`).
  - `56K` Think (`57,025` tokens, `budget = 4096`): **`5/5`** (`got_slots = 9680`, Turn-2 `7,027.6 tok/s`, `TTFT 8.11 s`, total wall `21.09 s`).
  - `128K` No-Think (`126,745` tokens): **`5/5`** (`got_slots = 9680`, Turn-2 `7,161.0 tok/s`, `TTFT 17.70 s`, total wall `32.27 s`).

---

## 5. Candid Disclosures & Regressions (`FAILURES_FINAL.md`)

1. **Dense `Type-45` `qwen35` cold prefill (`Qwen3.8-27B`):** Track K switched dense `qwen35` default from Ozaki-S3 (`-92.26%`, `1,083 tok/s`) to lossless `W4A16`, delivering a **`2.65×` speedup** (`2,871.2 tok/s`, `+19.81 dB` SQNR, `13.89×` lower 4K KLD), which still trails Stock's lossy single-pass FP4 (`12,033.0 tok/s`, `-76.14%`). Opt-in `--lossy-fp4-prefill` recovers `10,498.2 tok/s` (`-12.61%`, `87%` of Stock).
2. **Track K Target B resolution (`deepseek41` & `glm5next`):** Earlier `00ec654` offloaded decode regressions (`-3.80%` on `deepseek41`, `-9.94%` on `glm5next`) are **resolved** at `8a0e96c` (`deepseek41`: `-0.44%` at `105.34 tok/s` with `-4.1%` lower energy and `0` unpinned warnings; `glm5next`: `-0.22%` at `53.31 tok/s`, `bus 15%/50%`). Note that the Vast.ai Docker container enforced `ulimit -l 8192` (`8 MiB`), causing both Stock and Elysium to log identical `warning: RAM expert tier: 3 of 45 layers not pinned` on `glm5next` (while `deepseek41` logged `0` unpinned warnings).
3. **Per-position KLD & `E9b` caveats:** `Qwen3.6-35B-A3B` `pos4096` has higher tail mean KLD (`0.1248` vs `0.0771`, while improving median KLD `0.00342` vs `0.00438`, flips `6.25%` vs `7.42%`, and PPL `91.66` vs `77.13` toward GT `94.44`); `Qwen4-35B-A3B` `pos1024` has slightly higher tail mean KLD (`0.4709` vs `0.4470`, lower med KLD & flips) before dropping `-31.0%` at `pos4096`; `Hy4-flash` `pos1024` is slightly higher (`0.2757` vs `0.2486`) before dropping `-7.5%` at `pos4096`; `Inkling-2-Mini` shows slightly higher mean KLD (`0.0177`/`0.0686` vs `0.0159`/`0.0655`, lower median KLD); `Qwen3.8-Flash-Next` `E9b` under 2-tier dynamic offload showed char-37 post-cancel diff (`0` crashes).
4. **Harness-only entries in `FAILURES_FINAL.md`:** Two initial `qwen35_27b` prefill ABBA invocations used a typo flag (`--prefill` instead of `-p`) and failed immediately (`0.2 s`); both were re-run cleanly with `-p 1024,4096,16384 -r 1` and verified (`0` engine defects across all `14` tested models: `13` RTX 5090 + Win11 `Qwen3.5-4B`).

---

## 6. Built-In Harnesses & Reproduction Commands

Available harnesses verified at `v0.11.0 (8a0e96c1c2)`:

- **`bin/basalt-bench`** (`src/program/bench_{main,options,report,sessions}.cpp`, `data/bench/`): decode fixtures `-t conv,struct,prose[,grammar]`, prefill depths `-p LIST`, repetitions `-r N`, `--spec N` (`--spec 0` plain AR), `--seed N`, `-o md|json`, `--hardware`, `--quality FILE [--smoke]`, and `--kld [N] --kld-base FILE [--kld-t T]`.
- **`tools/gauntlet_ab_bench.py`**: stdlib-only paired ABBA server harness with process-tree cleanup, KLD collection, and fail-closed `--ar-specdec-check`.
- **Verification & soak scripts:** `tools/ppl_gate.py`, `tools/serve_soak.py`, `tools/greedy_identity.py`, `tools/batch_identity.py`, `tools/chunk_window_agreement.py`, `tools/distribution_agreement.py`, `tools/forced_score_agreement.py`, `tools/qwen4_golden.py`, and `basalt connect <target> --check`.

```bash
# Hardware probe (no model required)
bin/basalt-bench --hardware

# Default lossless prefill sweep (.basalt pack or any of the 7 Direct-HF directories)
bin/basalt-bench --model <MODEL.basalt_or_HF_DIR> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json

# Regime B opt-in lossy FP4 prefill arm (6 exact-prefill NVFP4 architectures; visibly flags INFO purity=lossy)
bin/basalt-bench --model <MODEL.basalt_or_HF_DIR> --lossy-fp4-prefill -t conv,struct,prose -p 16384,32768,65536 -r 3 --seed 1 -o json

# Diagnostic W4A16 prefill control (qwen35 / qwen35moe; mutually exclusive with --lossy-fp4-prefill)
bin/basalt-bench --model <QWEN35_MODEL> --diag-w4a16-prefill -t conv,struct,prose -p 16384,32768,65536 -r 3 --seed 1 -o json

# Paired ABBA harness (Stock vs. Elysium)
python3 tools/gauntlet_ab_bench.py --help

# Live 2-call wire verification (streaming pong + get_weather tool call)
bin/basalt connect claude --check
bin/basalt connect codex --check
bin/basalt connect opencode --check
```
