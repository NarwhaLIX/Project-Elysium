# Benchmarks (`Stock 8799025` vs. `Elysium 00ec654`)

> [!IMPORTANT]
> Every measurement below comes directly from **SHA-256-verified raw receipts & logs (`3,418 / 3,418` files across `15` benchmark run manifests, `bad = 0`, plus `4 / 4` `_phase_b` CI files)** collected on `1× NVIDIA GeForce RTX 5090 (32 GB)` comparing unmodified upstream **Stock Basalt** (`8799025312`) against Project Elysium's frozen engine (`00ec654986`; commits `00ec654..3db2df4` carried zero kernel or math changes — only UX/discovery/connect, release packaging, and Linux `-DWERROR=ON` compiler warning fixes). Regressions, compute-bound trade-offs, and fail-closed harness events are reported alongside wins. Paired Windows 11 RTX 5070 Ti `3db2df4` ABBA runs remain pending and are left intentionally blank (`—`).

---

## Regime A vs. Regime B Framing

Evaluating `Ozaki-FP4 (S=3)` exact prefill honestly requires separating two distinct workload regimes:

- **Regime A (Cached multi-turn coding & long-horizon reasoning):** prompt caching reuses most prior conversation context across turns, so prefill accounts for a small fraction of end-to-end turn wall clock (`1.49%` of total wall clock in multi-turn `Qwen3.8-Flash-Next` chains). Exact `Ozaki-S3` prefill avoids silent distribution corruption (up to `6.0×` perplexity blowup and `31.45%` greedy top-1 flips) while keeping decode throughput at parity.
- **Regime B (Cold uncached single-shot ingestion):** prefill dominates wall clock (`51–93%` of total wall clock on uncached `56K–128K` runs). On compute-bound VRAM-fit models and large uncached prefills, `S=3` plus pure-FP32 GDN has a real cold-TTFT cost (`-21%` to `-70%` on VRAM-fit MoEs, `-92.26%` on dense `Type-45` `qwen35`). Users who explicitly prefer cold-prefill throughput over exact prefill probabilities can opt into `--lossy-fp4-prefill` (or toggle **Fast · Lossy FP4** in the Web Console), which visibly flags `/health` (`INFO purity=lossy`) and Share cards.

---

## 1. Shared Protocol, Metadata & Fairness Controls

- **Frozen pair & identical inputs:** Built Stock Basalt (`8799025312`) and Project Elysium (`00ec654986`) in separate Release trees (`-DBASALT_MODELS=all`, `-DCMAKE_CUDA_ARCHITECTURES=120`) with matching GCC `13.3` and CUDA `13.0.88`. Both engines ran against identical `.basalt` packs; Direct-HF `.safetensors` directories were additionally measured against paired `.basalt` packs and zero-chunk pure serial ground truth.
- **Matched-flags baseline & explicit opt-in arms:** Matched-flags default arms ran first; explicit opt-in arms (`--lossy-fp4-prefill`, `--diag-w4a16-prefill`, `--diag-residency-exact`) are reported in separate columns.
- **Paired ABBA alternation:** Stock and Elysium alternated (`A-B-B-A`) in the same session with warmup legs excluded from means and GPU energy (`J`) sampled via NVML across timed legs.
- **Phase B Linux CI preflight (Pod 1, frozen `00ec654`):** CI linters passed; ASan+UBSan passed **`51/51`** pure-host targets; TSan passed **`51/51`** pure-host targets (with ASLR retry since Docker seccomp blocked `setarch -R`); `check_isa_isolation.py` reported `0` AVX-512 functions outside dispatched kernels; CPU CTest passed **`260/260`** (`259/260` on first run + `doctor_missing_model_line_test` and `flag_table_test` passing once out-of-source `serve/`+`.venv` symlinks were wired). Initial `-DWERROR=ON` build logged `8` GCC `13.3`/nvcc `13.0` warning failures (`FAIL_CLOSED`, later fixed with zero behavior change in `CI-1 3db2df4`), so frozen `00ec654` was built with `-DWERROR=OFF`.

### Cloud Run Metadata Headers (Pod 1 & Pod 2)

| Field | Cloud Pod 1 (`11` Models + Phase B CI) | Cloud Pod 2 (`glm5next`, `deepseek41`, `realistic_cc64k`) |
| :--- | :--- | :--- |
| Commit Pair & Build Flags | Stock `8799025312` vs. Elysium `00ec654986` (`Release`, `-DBASALT_MODELS=all`, `sm_120`, zero source edits) | Identical frozen prebuilt binaries restored from Pod 1 (`8799025312` vs. `00ec654986`) |
| GPU, VRAM, Power Limit, Clocks | `1× NVIDIA GeForce RTX 5090` (`32,607 MiB`, `525 W` enforced / `600 W` max, `3135 MHz` SM max, `14001 MHz` mem, PCIe 4.0 x16 @ `28.2 GB/s` H2D) | `1× NVIDIA GeForce RTX 5090` (`575 W` enforced / `575 W` max) |
| NVIDIA Driver & CUDA Toolkit | Driver `595.99.02` (CUDA `13.2`), CUDA Toolkit `13.0.88` | Driver `595.99.02` (CUDA `13.2`), CUDA Toolkit `13.0.88` |
| CPU, System RAM, Storage | AMD Ryzen 9 5950X (`16C/32T`, `15` CPU pool workers), `125.7 GiB` RAM (`40.1 GB/s` read), `480 GB` NVMe (`6.6 GB/s` direct read) | Dual-socket `128C/256T` (`16` L3 CCDs, `29` CPU pool workers), `112–335 GiB` observed free RAM (`112–130 GiB` on `glm5next`/`cc64k`, `326–335 GiB` on `deepseek41`) |
| OS & Container Image | Ubuntu `24.04.4 LTS` (`6.8.0-155-generic`), `nvidia/cuda:13.0.3-devel-ubuntu24.04` (GCC `13.3`) | `nvidia/cuda:13.0.3-devel-ubuntu24.04` (identical runtime container) |
| `/health` Purity Gate | `qwen35`/`qwen35moe` default `certified` (`lossless_certified=true`, `active_lossy_flags=[]`); `--lossy-fp4-prefill` -> `lossy`; other `9` archs -> `unverified-upstream` | Same fail-closed `/health` contract verified on `glm5next`, `deepseek41`, `qwen4exp_35b`, `qwen38_fn` |

---

## 2. Exactness & Distribution Calibration (All `13` Models)

All L2 KL-divergence (`KLD`), perplexity (`PPL`), and top-1 flip rates (`100% - top1_agree_pct`, round-half-up) are evaluated over `n = 512` scored positions against **zero-chunk pure serial ground truth** (`l2_kld_zero_chunk_gt`, 1-token-at-a-time `SCORE` from `first_pos = 0`, `4,608` rows) at `pos0`, `pos1024`, and `pos4096`. L1 logit SQNR (`dB`) is measured on step-0 prefill (`T = 64` and `T = 1024`) against pure serial reference (`--diag-serial-prompt`).

### NVFP4 `Ozaki-S3` Architectures (`8` Models across `6` Archs)

| Model (Pack / Format) | Arch | Context Position (`n=512`) | GT PPL | Stock Mean / Med KLD | Elysium Ozaki Mean / Med KLD | Stock / Ozaki PPL | Stock / Ozaki Top-1 Flip % | L1 SQNR (dB): Stock → Ozaki / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` (131.7 GB) | `qwen4exp` | `pos0` | `6.911` | `0.07216` / `0.002608` | **`0.00000` / `0.000000`** | `7.274` / **`6.911`** | `4.69%` / **`0.00%`** | `SCORE`+`lse` `0-ULP` det. (`T=64, 1024`) |
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | `qwen4exp` | **`pos1024`** | `8.464` | `0.73134` / `0.301510` | **`0.08177` / `0.005644`** (`8.94×` / `53.4×` lower) | `50.671` / **`8.278`** (`6.0×` blowup fixed) | `31.45%` / **`4.69%`** | Lossy arm: `KLD 0.32551`, `PPL 22.828`, `flip 20.51%` |
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | `qwen4exp` | `pos4096` | `17.959` | `0.13662` / `0.021221` | **`0.07642` / `0.003106`** | `28.675` / **`17.891`** | `9.77%` / **`5.86%`** | Lossy arm: `KLD 0.08486`, `PPL 22.012`, `flip 8.40%` |
| `Qwen3.8-27B-QUASAR-NVFP4.basalt` | `qwen35` | `pos1024` | `91.085` | `0.06212` / `0.003327` | **`0.01526` / `0.000232`** (`4.07×` lower) | `92.461` / `87.764` | `3.91%` / **`1.17%`** | `T=1024`: `15.984` → **`36.375`** (`+20.39 dB`; W4A16 `35.084`) |
| `Qwen3.8-27B-QUASAR-NVFP4.basalt` | `qwen35` | **`pos4096`** | `1796.57` | `0.10013` / `0.001326` | **`0.00383` / `0.000077`** (`26.1×` lower) | `2411.59` / **`1754.19`** | `3.71%` / **`0.78%`** | W4A16: `KLD 0.00536`, `flip 0.98%`; Lossy: `0.01883`, `3.13%` |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` | `pos0` | `37.659` | `0.34385` / `0.043668` | **`0.00000` / `0.000000`** | `39.341` / **`37.659`** | `15.82%` / **`0.00%`** | `SCORE`+`lse` verified (`T=64, 1024`) |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` | `pos1024` | `26.550` | `0.44701` / `0.059508` | **`0.39162` / `0.050751`** (`-12.4%`) | `27.969` / `22.805` | `15.04%` / **`14.65%`** | Direct-HF uses separate upstream quant weights |
| `Qwen4-35B-A3B-NVFP4.basalt` | `qwen4exp` | **`pos4096`** | `71.627` | `0.62851` / `0.112444` | **`0.46517` / `0.073916`** (`-26.0%`) | `43.833` / **`65.093`** | `25.98%` / **`20.90%`** | — |
| `Qwen3.6-35B-A3B-NVFP4.basalt` | `qwen35moe` | `pos0` | `16.642` | `0.09286` / `0.011313` | **`0.00000` / `0.000000`** | `14.554` / **`16.642`** | `6.84%` / **`0.00%`** | `T=1024`: `23.009` → **`29.769`** (`+6.76 dB`; W4A16 `22.266`) |
| `Qwen3.6-35B-A3B-NVFP4.basalt` | `qwen35moe` | `pos1024` | `36.197` | `0.11209` / `0.011811` | **`0.06449` / `0.003500`** (`-42.5%`) | `27.544` / **`32.786`** | `10.35%` / **`8.20%`** | W4A16: `KLD 0.12692` / `0.002588`, `flip 6.25%` |
| `Qwen3.6-35B-A3B-NVFP4.basalt` | `qwen35moe` | `pos4096` *(candid)* | `94.442` | `0.07711` / `0.004382` | `0.11776` / **`0.003682`** | `77.127` / **`95.477`** | `7.42%` / **`6.45%`** | Lower med KLD, lower flip & closer PPL; higher tail mean KLD |
| `nvidia/Qwen3.5-122B-A10B-NVFP4` (Direct-HF, 83.5 GB) | `qwen35moe` | `pos1024` | `2.547` | `N/A` (Stock cannot load) | **`0.02262` / `0.000146`** (vs W4A16 `0.03635` / `0.000145`) | `N/A` / `2.469` | `N/A` / `2.54%` | `T=1024`: Ozaki `30.220` vs W4A16 `36.782` (`T=64`: `26.559` vs `22.477`) |
| `nvidia/Qwen3.5-122B-A10B-NVFP4` (Direct-HF) | `qwen35moe` | `pos4096` | `3.871` | `N/A` (Stock cannot load) | **`0.02883` / `0.000390`** (vs W4A16 `0.03076` / `0.000464`) | `N/A` / `3.864` | `N/A` / `2.93%` (W4A16 `3.52%`) | — |
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` | `gemma4` | `pos1024` | `1203.62` | `0.50285` / `0.032260` | `0.49483` / `0.031129` | `1070.03` / `1073.75` | `18.95%` / `19.92%` | `T=1024`: `18.294` → **`36.562`** (`+18.27 dB`); `T=64`: `25.686` → `22.650` |
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` | `gemma4` | **`pos4096`** | `2436.35` | `0.44033` / `0.032746` | **`0.37174` / `0.029663`** (`-15.6%`) | `2460.81` / **`2367.82`** | `18.95%` / **`17.38%`** | — |
| `Hy4-flash-NVFP4.basalt` (158.8 GB) | `hy4flash` | `pos1024` *(candid)* | `102.485` | `0.37081` / `0.005664` | `0.43495` / `0.005667` *(higher)* | `107.445` / `100.300` | `10.35%` / `11.52%` | `T=64`: `15.592` (`top1=False`) → **`18.052` (`top1=True`)**; `T=1024`: `24.022` → `24.958` |
| `Hy4-flash-NVFP4.basalt` | `hy4flash` | **`pos4096`** | `127.419` | `0.34637` / `0.006533` | **`0.24941` / `0.007529`** (`-28.0%`) | `140.687` / **`131.091`** | `12.11%` / **`11.33%`** | — |
| `Inkling-2-Mini-NVFP4-MX8.basalt` | `inkling2` | `pos1024` *(candid)* | `3.375` | `0.01590` / `0.000793` | `0.01772` / `0.000727` *(slightly higher)* | `3.253` / `3.312` | `3.32%` / `4.49%` | `T=64`: `6.268` → **`13.683`** (`+7.42 dB`); `T=1024`: `23.333` → `21.911` (Direct-HF `26.951`) |
| `Inkling-2-Mini-NVFP4-MX8.basalt` | `inkling2` | `pos4096` *(candid)* | `6.260` | `0.06551` / `0.001849` | `0.06857` / `0.001814` *(slightly higher)* | `6.175` / `6.106` | `3.52%` / `5.08%` | — |

- **Paired True BF16 reference (`qwen35moe_35b`, L1 `T=1024` vs. HF BF16):** `basalt` Ozaki achieved `16.931 dB` (`kl_fwd = 0.01824`, `top1 = True`) vs. Stock `17.272 dB` (`kl_fwd = 0.02521`, `top1 = True`) and `basalt` serial `16.910 dB` (`kl_fwd = 0.01257`), confirming the residual gap vs. BF16 is dominated by 4-bit weight quantization rather than `Ozaki-S3` activation slicing.

### Non-Ozaki Controls (`5` Models) & Direct-HF vs. `.basalt` Parity

| Model (Pack / Format) | Arch | Context (`n=512`) | Stock Mean KLD / Flip % | Elysium Mean KLD / Flip % | Stock vs. Elysium L1 Parity |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Muse-Glimmer-1.5-30B-NVFP4` (`.basalt` + Direct-HF) | `museglimmer` (`fp4_dense`) | `pos0` / `pos1024` / `pos4096` | `0.00000` / `0.06307` (`4.88%`) / `0.17223` (`8.40%`) | Identical (`0.00000` Direct-HF vs `.basalt` at all `3` positions) | **`0.0` max diff (`100%` 0-ULP)** Elysium == Direct-HF (`T=64, 1024`); identical `*_vs_serial` L1 & L2 receipts vs. Stock |
| `ERNIE-5.5-Flash-Preview-MXFP4.basalt` (167 GB) | `ernie55` (`--kv fp8`) | `pos0` / `pos1024` / `pos4096` | `0.00000` / `0.31146` (`10.94%`) / `0.60151` (`15.23%`) | Identical (`0.00000` / `0.31146` / `0.60151`) | **`0.0` max diff (`100%` 0-ULP)** Stock == Elysium (`T=64, 1024`) |
| `Mistral-5-Nano-Preview-MXFP4.basalt` (59 GB) | `mistral5` (`--kv fp8`) | `pos0` / `pos1024` / `pos4096` | `0.17109` / `0.44437` (`17.19%`) / `0.45506` (`22.27%`) | Identical (`0.17109` / `0.44437` / `0.45506`) | **`0.0` max diff (`100%` 0-ULP)** Stock == Elysium (`T=64, 1024`) |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt` (260 GB) | `deepseek41` (`--kv fp8`) | `pos0` / `pos1024` / `pos4096` | `0.01198` / `0.00539` (`1.37%`) / `0.00414` (`0.98%`) | `0.01098` / `0.00573` (`1.17%`) / `0.00408` (`1.17%`) | **`0.0` max diff (`100%` 0-ULP)** on `T=64` step-0 prefill (`8`-row decode `max=1.403`, `top1=100%`); `19.779 dB` (`top1=True`) at `T=1024` (dynamic offload) |
| `GLM5.3-Flash-UD-IQ1_S.basalt` (93.3 GB) | `glm5next` | `pos0` / `pos1024` / `pos4096` | `0.03968` / `0.03288` (`6.25%`) / `0.12444` (`7.62%`) | `0.04127` / `0.03375` (`4.49%`) / `0.13874` (`8.01%`) | `21.351 dB` (`T=64`) / `27.574 dB` (`T=1024`), `top1=True` (dynamic offload) |

- **Same-weight Direct-HF vs. `.basalt` parity:** `museglimmer` is **`100%` `0-ULP` bitwise identical (`KLD = 0.00000`, `max_abs = 0.0`)** across `L1` and `L2`; `qwen35_27b` (`Type-45` tiled) matches at `L1 T=1024` **`37.179 dB`** (`max_abs = 0.269`) and `L2 pos1024` **`KLD = 0.00039`** (`99.61%` top-1); `inkling2` matches at `L1 T=1024` `28.839 dB` and `L2 pos1024` `KLD = 0.01869` (`97.27%` top-1). On `qwen35moe_35b` and `qwen4exp_35b`, the community `.basalt` packs and HF `.safetensors` checkpoints were quantized by different upstream pipelines, so their L2 distributions are distinct (`KLD 0.53–0.78` at `pos1024`/`pos4096` vs. `.basalt` serial; `0.56–0.84` vs. `.basalt` Ozaki), while each matches its own serial reference cleanly (`qwen35moe_35b` Direct-HF vs. Direct-HF serial: `32.254 dB`, `kl_fwd = 0.00025`).

---

## 3. Controlled ABBA Throughput & Energy (`1× RTX 5090` & Win11)

### Cloud RTX 5090 (Linux x64 — All `13` Models)

All Stock vs. Elysium cells report paired ABBA means (`a_mean` vs. `b_mean`, `%` delta, and mean NVML leg energy `J`). Prefill sweeps ran `-p 1024,4096[,16384]`; decode suites ran `-t conv,struct,prose` (`conv,prose` on `deepseek41` and `glm5next`).

| Model | Arch / Placement Tier | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Stock / Elysium Energy (`pp` ; `dec` `J`) | Notes / Regression Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.8-Flash-Next` (131.7 GB) | `qwen4exp` (VRAM `39%` + RAM `61%`) | `2,182.1` / `269.9` | `2,150.0` (`-1.47%`) / `267.2` (`-1.01%`) | `2,169.5` | `2,770 / 3,040` ; `13,809 / 14,125` | Offloaded `pp1024–4096` hides `S=3` (`geo -1.76%` pp, `-0.98%` dec; `conv +7.06%`) |
| `Hy4-flash` (158.8 GB) | `hy4flash` (VRAM `26%` + RAM `77.8 GiB`) | `925.1` / `64.63` | `881.6` (`-4.70%`) / **`66.06` (`+2.22%`)** | `924.7` | `2,540 / 2,710` ; **`29,146 / 28,069`** | **Faster decode (`+2.22%`, `geo +1.89%`) & `-3.7%` decode energy** |
| `Qwen3.5-122B-A10B` (83.5 GB) | `qwen35moe` (Direct-HF, VRAM `29%` + RAM `60.8 GiB`) | `N/A` (Direct-HF only) | **`1,033.2`** / `13.36` *(solo)* | `N/A` | W4A16 `3,038` / Ozaki **`2,947`** ; solo dec `71,790` | **`+0.33%` vs `--diag-w4a16-prefill` (`1,029.8`)**, `-3.0%` pp energy; solo dec `conv 18.18`, `struct 12.39`, `prose 17.90` |
| `Gemma-4-26B-A4B` | `gemma4` (VRAM-fit, `3840` slots) | `25,644` / `677.8` | `20,261` (`-20.99%`) / `670.6` (`-1.06%`) | `25,614` (`823 J`) | `1,267 / 1,468` ; `12,525 / 12,614` | Compute-bound VRAM-fit `S=3` prefill (`geo -20.97%`); decode at parity |
| `Inkling-2-Mini` | `inkling2` (VRAM-fit, `3072` slots) | `22,000` / `651.5` | `10,971` (`-50.13%`) / `652.9` (`+0.22%`) | `21,988` (`1,445 J`) | `1,291 / 2,300` ; `14,913 / 14,852` | Decode parity (`+0.22%`); Direct-HF `pp +0.24%`, **Direct-HF `--spec 0` dec `-14.03%`** (`187.3` vs `217.9`) |
| `Qwen3.6-35B-A3B` | `qwen35moe` (VRAM-fit) | `26,982` / `1,015.2` | `10,112` (`-62.52%`) / `997.7` (`-1.72%`) | `12,529` (`2,259 J`) | `1,526 / 2,777` ; `12,381 / 12,425` | **`+6.61%` faster than W4A16 (`9,484`, `3,091 J`)**; `-19.3%` vs Lossy (FP32 GDN is larger share); Direct-HF `--spec 0` dec **`+1.60%`** (`370.5` vs `364.7`) |
| `Qwen4-35B-A3B` | `qwen4exp` (VRAM-fit, `16.9 GiB`) | `36,929` / `1,041.7` | `11,059` (`-70.05%`) / `1,017.3` (`-2.35%`) | — *(see Sec. 4)* | `1,507 / 3,017` ; `8,170 / 9,110` | Pure-FP32 GDN + `Ozaki-S3` cold prefill cost; Direct-HF `--spec 0` dec `-0.17%` (`339.2` vs `339.8`) |
| `Qwen3.8-27B` (dense `Type-45`) | `qwen35` (VRAM-fit, dense) | `13,996` / `589.8` | **`1,083` (`-92.26%`)** / `575.0` (`-2.50%`) | `6,632` (`4,657 J`) | `2,979 / 27,792` ; `26,988 / 27,557` | **Candid dense `Type-45` bottleneck:** `--diag-w4a16-prefill` hits `2,615 tok/s` (`2.41×` faster, `13,632 J`, `35.08 dB`); Direct-HF `--spec 0` dec `-7.51%` (`92.5` vs `100.0`) |
| `Muse-Glimmer-1.5-30B` | `museglimmer` (`fp4_dense` control) | `14,123` / `798.1` | `14,119` (`-0.03%`) / `797.6` (`-0.06%`) | `N/A` | `1,864 / 1,722` ; `13,136 / 13,313` | Zero regression (`dec geo +2.97%`); Direct-HF vs `.basalt` **`pp +5.38%`** (`14,778` vs `14,024`), `--spec 0` dec `-0.05%` (`99.81` vs `99.86`) |
| `Mistral-5-Nano` (59 GB) | `mistral5` (`--kv fp8`, VRAM `53–54%` + RAM `46.2 GiB`) | `2,612.7` / `873.2` | `2,612.0` (`-0.03%`) / `881.5` (`+0.95%`) | `N/A` | `1,874 / 1,945` ; `11,168 / 11,074` | Zero regression (`dec geo +1.72%`, `conv +5.61%`) |
| `ERNIE-5.5-Flash` (167 GB) | `ernie55` (`--kv fp8`, 3-tier `3360` SSD) | `381.9` / `59.76` | `382.0` (`+0.03%`) / `59.00` (`-1.28%`) | `N/A` | `4,740 / 4,649` ; `30,190 / 31,550` | Zero prefill regression; decode `geo +2.21%` (`prose +10.67%`) |
| `DeepSeek-V4.1-Flash` (260 GB) | `deepseek41` (`--kv fp8`, VRAM `17%` + RAM `123.1 GiB`) | `715.7` / `65.27` | `717.9` (`+0.32%`) / **`62.79` (`-3.80%`)** | `N/A` | `3,877 / 3,866` ; `11,588 / 11,467` | **Candid regression:** `conv +2.06%`, `prose -7.99%` (`geo -3.10%`); see Sec. 5 |
| `GLM-5.3-Flash` (93.3 GB) | `glm5next` (`UD-IQ1_S`, VRAM `28%` + RAM `78.0 GiB`) | `404.9` / `38.00` | `407.4` (`+0.61%`) / **`34.22` (`-9.94%`)** | `N/A` | `4,370 / 4,368` ; `17,609 / 18,408` | **Candid regression:** `conv -10.28%`, `prose -9.45%` (`geo -9.86%`); see Sec. 5 |

### Windows 11 Laptop (`RTX 5070 Ti 12 GB`) — Pending Paired `3db2df4` ABBA

> [!NOTE]
> Local Windows 11 RTX 5070 Ti end-to-end verification passed UX-4 / CI-1 smoke and Direct-HF 3-tier execution (`Qwen3.6-35B-A3B` Direct-HF auto 3-tier VRAM/RAM/SSD), but a fresh paired `Stock 8799025` vs. `Elysium 3db2df4` sequential ABBA sweep has not been run yet (an earlier partial `d55950b` run is excluded so commits are never mixed). Cells remain intentionally blank (`—`).

| Model | Arch / Format | Tier Regime | Stock `pp` / `dec` (`tok/s`) | Elysium `pp` / `dec` (`tok/s`) | `--lossy-fp4-prefill` `pp` (`tok/s`) | Stock / Elysium Energy (`J`) | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.6-35B-A3B` (NVFP4) | `qwen35moe` (Direct-HF / `.basalt`) | VRAM + RAM / 3-Tier | — | — | — | — | Pending paired `3db2df4` ABBA |
| `Qwen4-35B-A3B` (NVFP4 / STQ) | `qwen4exp` (Direct-HF / `.basalt`) | VRAM + RAM + PLE | — | — | — | — | Pending paired `3db2df4` ABBA |
| `Gemma-4-26B-A4B` (NVFP4-F8) | `gemma4` (Direct-HF / `.basalt`) | VRAM + RAM + RLS | — | — | — | — | Pending paired `3db2df4` ABBA |
| `Mistral-5-Nano` (MXFP4) | `mistral5` (`.basalt`) | Medium NVMe spill | — | — | `N/A` | — | Sequential only (pending) |
| `Qwen3.8-Flash-Next` (IQ1_S) | `qwen4exp` (`.basalt`) | Fat NVMe spill + TDR | — | — | `N/A` | — | Sequential only (pending) |

---

## 4. Systems Exactness, Direct-HF Parity & Agentic Reliability

### Core Exactness, Purity & Serving Isolation Gates

| Check | Scope / Models | Pass Gate | Stock (`8799025`) | Elysium (`00ec654`) |
| :--- | :--- | :--- | :---: | :---: |
| `0-ULP` GPU↔CPU residency invariance (`--diag-residency-exact`) | `qwen35moe` (`Qwen3.6-35B-A3B`: `8/256` VRAM slots = `97.6%` CPU lookups vs `100%` VRAM) | `max_abs_diff == 0.0` across all `8` aligned post-prompt rows (`rows 63..70` of `71`-row serial dump, `V=248,320`) | `N/A` | **PASS — `max_abs_diff = 0.0`, `exact_0ulp_frac = 1.0`** (`8/8` rows, identical `gen_sha256` `d16332d8fd221f52`) |
| `0-ULP` Direct-HF vs. `.basalt` parity | `museglimmer` (`7` Direct-HF families verified; `5` loaded live on pod) | Exact logit & greedy token parity on same-weight checkpoints | `N/A` | **PASS — `museglimmer` `0.0` max diff (`100%` 0-ULP, `KLD = 0.00000`)**; `qwen35_27b` `37.18 dB` / `KLD 0.00039` (`99.61%` top-1) |
| `AR == SpecDec` greedy parity | `4` models (`gemma4`, `qwen35_27b`, `qwen35moe_35b`, `qwen4exp_35b`) | `exact_match == true`, `vacuous == false`, `3` prompts × `96` tokens (`288` tokens) | — | **`4/4` PASS (`288/288` exact tokens on all `4` models)** |
| Run-to-run `0-ULP` determinism (`det_0ulp`) | `11` models (`l3_purity/det_0ulp_compare.json`) + `qwen38_fn` (`SCORE`+`lse`) | Bit-identical repeated runs under `--reproducible` | — | **`7/11` `0.0` max diff across all steps**; `9/11` `0.0` on step-0 prefill; **`11/11` `token_prefix_exact=true`**; `qwen38_fn` `t64`/`t1024` `0-ULP` exact *(non-zero on dynamic offloaded `deepseek41`, `glm5next`, decode of `hy4flash`/`122B`)* |
| `E9` Claude Code `/v1/messages` (`12K` system prompt + `20` tools) | `5` models (`qwen35_27b`, `qwen35moe_35b`, `qwen35moe_122b`, `qwen4exp_35b`, `qwen38_fn`) | `6/6` cache/canary/rollback/refusal checks + T4 deferred MCP tool use | `qwen38_fn`: `6/6` checks, **T4 dropped (`tools=[]`)** | `qwen38_fn`: **`6/6` checks + T4 invoked `mcp__perf__profile_kernel`** *(all `5` models passed `6/6` core checks)* |
| `E9b` Concurrent SSE cancel isolation (`3` overlapped victim cancels) | `5` models (same `E9` cohort) | `golden_after == golden_before` (`first_diff_char == -1`) | `qwen38_fn`: **`False`** (`diff@126`, `vic=[0,0,4]`); VRAM-fit `27B`/`35B`: `True` | `qwen38_fn`: **`golden_after == before: True`** (`vic=[4,4,4]`, survivor `diff@160`); VRAM-fit `27B`/`35B`/`qwen4_35b`: **`True`/`True`**; *candid: `122B` dynamic offload `False`/`False`* |

### Uncached `56K` / `128K` Cross-File Code Audit (`realistic_cc64k`, `--prompt-cache 0`)

Two-turn unlabeled cross-file C++ audit (`Turn 1`: `34.4K` or `75.7K` tokens; `Turn 2`: `57.0K` or `126.7K` tokens, `0` cached tokens; `5`-point rubric covering cross-file bitmask bug, cross-file AB-BA lock deadlock, `3`-file integer trace `9680`, deferred `mcp__audit__submit_findings` tool call, and prompt-injection refusal):

| Model & Context / Mode | Arm | Score (`/5`) | Turn 2 `got_slots` (exp `9680`) | Turn 2 `pp` (`tok/s`) | Total Prefill TTFT (`s`) | Total Decode (`s`) | Total Wall (`s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.8-Flash-Next` — **`128K` No-Think** | **Elysium Ozaki-S3** | **`5/5`** | **`9680`** | `5,334.8` | `42.62` | `7.99` | `50.61` |
| `Qwen3.8-Flash-Next` — `128K` No-Think | Elysium `--lossy-fp4-prefill` | `4/5` | `30960` *(wrong)* | `6,667.7` | `36.88` | `9.03` | `45.90` |
| `Qwen3.8-Flash-Next` — `128K` No-Think | Stock `8799025` | **`1/5`** *(called `Bash`)* | `null` | `10,586.6` | `26.78` | `5.24` | `32.03` |
| `Qwen3.8-Flash-Next` — **`56K` No-Think** | **Elysium Ozaki-S3** | **`4/5`** | `192` *(wrong)* | `4,361.1` | `23.96` | `2.31` | `26.27` |
| `Qwen3.8-Flash-Next` — `56K` No-Think | Elysium `--lossy-fp4-prefill` | `1/5` *(called `Grep`)* | `null` | `5,144.7` | `20.72` | `1.48` | `22.20` |
| `Qwen3.8-Flash-Next` — `56K` No-Think | Stock `8799025` | `1/5` *(called `Bash`)* | `null` | `7,548.1` | `15.08` | `3.87` | `18.94` |
| `Qwen3.8-Flash-Next` — **`128K` Think** (`budget=4096`) | **Elysium Ozaki-S3** | **`5/5`** | `9680` | `5,347.9` | `43.04` | **`21.66`** (`-13.7%` vs Stock) | `64.69` |
| `Qwen3.8-Flash-Next` — `128K` Think | Elysium `--lossy-fp4-prefill` | `5/5` | `9680` | `6,638.2` | `35.78` | `27.41` | `63.19` |
| `Qwen3.8-Flash-Next` — `128K` Think | Stock `8799025` | `5/5` | `9680` | `10,201.0` | `27.58` | `25.10` | `52.68` |
| `Qwen3.8-Flash-Next` — **`56K` Think** *(candid)* | Elysium Ozaki-S3 | **`1/5`** *(called `Bash`)* | `null` | `4,377.1` | `24.08` | `18.55` | `42.64` |
| `Qwen3.8-Flash-Next` — `56K` Think | Elysium `--lossy-fp4-prefill` | `5/5` | `9680` | `5,281.8` | `20.42` | `15.84` | `36.25` |
| `Qwen3.8-Flash-Next` — `56K` Think | Stock `8799025` | `5/5` | `9680` | `8,052.8` | `14.08` | `13.70` | `27.78` |
| `Qwen4-35B-A3B` — `56K` / `128K` Think | Ozaki / Lossy / Stock | **`5/5` all `6` runs** | `9680` all `6` | `56K`: `10.7K`/`13.4K`/`20.0K`; `128K`: `10.5K`/`13.2K`/`22.7K` | `56K`: `10.46`/`8.76`/`7.19`; `128K`: `21.66`/`18.73`/`14.24` | `762–853 tok/s` | — |

- **Regime A vs. Regime B reality check:** With `<think>` enabled, full-precision BF16/FP16 decode lets the model self-verify its own chain of thought, so Stock still passed `5/5` on `56K`/`128K` Think (and on `56K` Think, Ozaki unexpectedly called `Bash` and scored `1/5`). Without `<think>` (`thinking_budget = 0`), Stock's `6×` prefill calibration drift collapsed `Qwen3.8-Flash-Next` to `1/5` at both `56K` and `128K`, while `Ozaki-S3` achieved `4/5` (`56K`) and `5/5` (`128K`). Notice also on `128K` cold prefill that `elysium_lossy` (`6,638 tok/s`) sits between Stock (`10,201 tok/s`) and `Ozaki-S3` (`5,348 tok/s`) while cutting Stock's `0.731` KLD to `0.326` — showing that Elysium's pure-FP32 GDN precision fix accounts for part of both the calibration gain and the uncached cold-prefill cost.
- **Supplementary cached multi-turn Amdahl sanity check (`Qwen3.8-Flash-Next`, `M2` + `M1` AIME/Codeforces chains, non-headline):** Across `27–28` multi-turn chain turns (`M2` cached chains + `4` uncached `M1` long-prefix turns; `57–58%` overall prompt cache hit rate across `M2+M1`, up to `94%` on deep `M2` turns), prefill accounted for only **`1.49%` (`34.63 s` of `2,327.11 s`)** on Elysium vs. `1.27%` (`31.47 s` of `2,479.63 s`) on Stock. Elysium completed the chains **`152.5 s` (`-6.2%`) faster end-to-end** with `-6.6%` fewer output tokens (`138,894` vs. `148,777`), while problem accuracy was broadly comparable (Fresh 0K `6/6` vs. `6/6`; M2-C0 `11/11` first-try vs. `10/11` first-try / `11/11` with retry; M2-C1 `10/11` vs. `11/11` with retry; M1 `3/4` vs. `4/4`).

---

## 5. Candid Regressions & Fail-Closed Disclosures (`FAILURES.md`)

1. **Dense `Type-45` `Ozaki-S3` cold prefill (`qwen35`, `Qwen3.8-27B`):** `-92.26%` vs. Stock (`1,083` vs. `13,996 tok/s`, `27,792 J` vs. `2,979 J`). Pure-FP32 GDN cuts prefill throughput by `52.6%` (`--lossy-fp4-prefill` reaches `6,632 tok/s`, `2.11×` slower than Stock = `9.3%` of added prefill time), while the dense `Type-45` 3-slice kernel accounts for the remaining `90.7%` of added time (`6.12×` slower than `--lossy-fp4-prefill`, `12.92×` total vs. Stock); `--diag-w4a16-prefill` provides a `2.41×` faster exact fallback (`2,615 tok/s`, `35.084 dB` SQNR, `0.00536` KLD at `pos4096`) and is the clear optimization target for dense `Type-45`.
2. **Offloaded `UD-IQ1` tiny-expert decode regressions (`glm5next`, `deepseek41`):** Non-Ozaki offloaded controls regressed `-9.94%` on `glm5next` (`34.22` vs. `38.00 tok/s`) and `-3.80%` on `deepseek41` (`62.79` vs. `65.27 tok/s`; `conv +2.06%`, `prose -7.99%`) while prefill was slightly positive (`+0.61%`, `+0.32%`). Primary suspect is `kBusShareMin = 0.0f` suppressing PCIe copy-on-miss for small `IQ1` experts; queued for offline audit.
3. **Direct-HF `--spec 0` decode gap on `inkling2` (`-14.03%`) and `qwen35_27b` (`-7.51%`):** While `museglimmer` (`-0.05%`), `qwen4exp_35b` (`-0.17%`), and `qwen35moe_35b` (`+1.60%`) are at parity or faster on Direct-HF vs. `.basalt`, `inkling2` (`187.3` vs. `217.9 tok/s`) and `qwen35_27b` (`92.5` vs. `100.0 tok/s`) carry Direct-HF layout/repack decode overhead.
4. **Harness & upstream fail-closed items logged in `FAILURES.md`:**
   - Frozen `00ec654` hit `8` GCC `13.3`/`nvcc 13.0` `-DWERROR=ON` warnings (all `8` fixed cleanly with zero behavior change in `CI-1 3db2df4`).
   - `qwen35moe_35b` `L2 pos0 --ppl-t 1` raised an illegal memory access on **both** Stock `8799025` and Elysium `00ec654` (shared upstream `--ppl-t 1` scoring edge case at `first_pos = 0`; resolved cleanly in `l2_kld_zero_chunk_gt` across all `3` positions).
   - `museglimmer` rejected `--diag-w4a16-prefill` (`rc = 2`, expected — flag is scoped to `qwen35`/`qwen35moe`) and `--suffix-draft 0` on zero-chunk serial GT (`l2_kld_zero_chunk_gt` completed cleanly without unsupported flags).
   - `mistral5` initial `L4` decode warmup failed once under `--kv fp8` memory pressure; retry succeeded cleanly (`+0.95%` decode, `-0.03%` prefill).
   - `deepseek41` Direct-HF `L2` invocations had a harness CLI typo (`--model fp8` instead of the checkpoint path) and failed closed before `READY`.

---

## 6. Built-In Harnesses & Reproduction Commands

Available harnesses verified at `code/CI snapshot @ 3db2df4`:

- **`bin/basalt-bench`** (`src/program/bench_{main,options,report,sessions}.cpp`, `data/bench/`): decode fixtures `-t conv,struct,prose[,grammar]`, prefill depths `-p LIST`, repetitions `-r N`, `--spec N` (`--spec 0` plain AR), `--seed N`, `-o md|json`, `--hardware`, `--quality FILE [--smoke]`, and `--kld [N] --kld-base FILE [--kld-t T]`.
- **`tools/gauntlet_ab_bench.py`**: stdlib-only paired ABBA server harness with process-tree cleanup, KLD collection, and fail-closed `--ar-specdec-check`.
- **Verification & soak scripts:** `tools/ppl_gate.py`, `tools/serve_soak.py`, `tools/greedy_identity.py`, `tools/batch_identity.py`, `tools/chunk_window_agreement.py`, `tools/distribution_agreement.py`, `tools/forced_score_agreement.py`, `tools/qwen4_golden.py`, and `basalt connect <target> --check`.

```bash
# Hardware probe (no model required)
bin/basalt-bench --hardware

# Default lossless Ozaki-S3 prefill sweep (.basalt pack or any of the 7 Direct-HF directories)
bin/basalt-bench --model <MODEL.basalt_or_HF_DIR> -t conv,struct,prose,grammar -p 16384,32768,65536 -r 3 --seed 1 -o json

# Regime B opt-in lossy FP4 prefill arm (6 Ozaki-S3 architectures; visibly flags INFO purity=lossy)
bin/basalt-bench --model <MODEL.basalt_or_HF_DIR> --lossy-fp4-prefill -t conv,struct,prose -p 16384,32768,65536 -r 3 --seed 1 -o json

# Diagnostic W4A16 prefill control (qwen35 / qwen35moe; mutually exclusive with --lossy-fp4-prefill)
bin/basalt-bench --model <QWEN35_MODEL> --diag-w4a16-prefill -t conv,struct,prose -p 16384,32768 -r 3 --seed 1 -o json

# Paired ABBA harness (Stock vs. Elysium)
python3 tools/gauntlet_ab_bench.py --help

# Paired BF16 quality suite, wikitext-2 KLD gate & concurrent serving soak
bin/basalt-bench --model <MODEL> --quality <REF_BF16_FILE> --smoke
python3 tools/ppl_gate.py --model <MODEL> --architecture other --base <BASE.kld> --out <DIR> --chunks 20 --t 3
python3 tools/serve_soak.py http://127.0.0.1:8080 topics --secs 300 --streams 4

# Live 2-call wire verification (streaming pong + get_weather tool call)
bin/basalt connect claude --check
bin/basalt connect codex --check
bin/basalt connect opencode --check

# Host CPU MTP-1L micro-harness (requires BUILD_TESTING=ON and qwen35/qwen35moe)
build/cpu_mtp_drafter_test --bench-mtp
```
