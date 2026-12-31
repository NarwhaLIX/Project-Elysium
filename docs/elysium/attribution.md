# Upstream Basalt Attribution & Licensing

Project Elysium is built directly on top of **Basalt** (`v0.11.0`, imported at root commit `8799025`), an MIT-licensed inference engine created by **Jesús Gulfo** and the Basalt contributors.

Project Elysium credits Basalt for the foundational C++/CUDA/Python engine pipework, including:

- Core artifact/GGUF loading (`src/artifact/`), memory/tier orchestration (`src/core/`), and OS platform abstractions (`src/platform/`)
- Base dense/MoE/attention/GDN CUDA and CPU kernels (`src/kernels/`, `src/prefill/`)
- The `10` model adapter directories / `11` architecture IDs in `src/models/` and `cmake/models.cmake` (with Project Elysium's Direct-HF and `Ozaki-S3` extensions in `qwen35`, `qwen4exp`, `gemma4`, `hy4flash`, `inkling2`, `museglimmer`, and `deepseek41`, plus surgical updates in `ernie55` [preload/`act_stride`], `glm5next` [preload/RNG], and `mistral5` [`act_stride` only])
- CLI programs (`bin/basalt`, `bin/basalt-bench`, `bin/basalt-vision`, `bin/basalt-device`), grammar, tokenizer, OpenAI/Anthropic serving stack (`serve/`), and web console framework
- Converter tooling (`tools/convert/`), flag generator (`tools/flags/`), quality/KLD harnesses (`tools/ppl_gate.py`, `tools/quality_suite/`), and `.basalt` pack format

Project Elysium is an independent derivative work; **no endorsement by Jesús Gulfo or the Basalt project is implied.**

## Retained Basalt Compatibility Seams

To keep upstream C++/CUDA pipework intact, preserve clean attribution, and avoid gratuitous breakage across headers, IPC contracts, build targets, and tests, the following internal identifiers are **intentionally retained**:

- C++ namespaces: `namespace basalt`, `namespace basalt::log`, `namespace basalt::core`, `namespace basalt::models::*`, `namespace basalt::platform`, `namespace basalt::program`
- Header tree and CMake project/options: `include/basalt/`, `project(basalt VERSION ...)`, `BASALT_MODELS`, `BASALT_*` CMake options, and the `7` frozen upstream `BASALT_*` env-var reads
- Executables and config/log conventions: `bin/basalt`, `bin/basalt-bench`, `bin/basalt-device`, `bin/basalt-vision`, `basalt::log::*` stderr format, `basalt_config.json`, `~/.cache/basalt/<id>/engine.log`
- Pack container format: `.basalt` (`BASALTMF` header, `ModelSourceKind::Basalt`)
- Wire-protocol compatibility strings tested by existing suites: `"service": "basalt"`, `"owned_by": "basalt"`, `/props` `"basalt"` key, and `window.BASALT_LOCALES` / `--basalt-*` CSS tokens
- Legacy upstream GitHub automation scripts retained for existing unit tests (`tools/community_apply.py`, `tools/community_calibrate.py`) still carry historical upstream owner/repo defaults; the corresponding GitHub workflows (`.github/workflows/community*.yml`, `review.yml`) were removed.

## Upstream Branding & Assets Removed

The following upstream Basalt branding, fundraising, and community artifacts were removed or replaced for Project Elysium:

- Upstream logo lockups, wordmarks, and donate badges (`assets/basalt-*`, `assets/donate/`, `docs/assets/`, `docs/img/frontend.webp`). Project Elysium's own logo assets now live in `assets/` (`elysium-minimal-horizontal-on-{dark,light}.svg`, `elysium-mark-{dark,light}.svg`).
- Upstream website, Discord, GitHub Sponsors, Ko-fi, PayPal links, and `.github/FUNDING.yml` / `release-discord.yml`
- Upstream community benchmark submission corpus (`docs/community/`), release notes (`docs/changelog/`), CI bot docs (`docs/ci/`), upstream release manifest pubkey (`docs/release-manifest.md`), and community hub (`docs/community.md`)
- Upstream mascot artwork and branding in `serve/web/`, plus third-party Hugging Face pack download links in `README.md` and `docs/`

## Licenses (`LICENSE` & `THIRD_PARTY_LICENSES`)

- **[LICENSE](../../LICENSE):** Preserves `Copyright (c) 2026 Jesús Gulfo` and the full MIT License permission notice and warranty disclaimer verbatim, with Project Elysium's modification copyright notice recorded underneath. (Because no individual source file carries a Jesús Gulfo header, root `LICENSE` is the sole copy of the upstream MIT notice and must remain intact in every source and binary distribution.)
- **[THIRD_PARTY_LICENSES](../../THIRD_PARTY_LICENSES):** Contains `18` notices total — all `17` upstream Basalt third-party notices preserved verbatim plus the appended **NVIDIA CUDA Toolkit EULA Attachment A** notice (added in `e0bbe08` for bundled cuBLAS/cuBLASLt runtime libraries in prebuilt release archives):
  - **MIT:** Strata (`Niko1221`), Project Maya (`mw00`), ggml / llama.cpp, llama.cpp `gguf-py`, ExLlamaV3, sushi (`STQ PAIR1`), stb_image (`v2.34`), DeepSeek-V4.1 chat encoding, `marked` (`v18.4.1`)
  - **Apache-2.0:** Infernix, ninfer, ingine-batch, ERNIE-5.5-Flash-Preview, Mistral 5 Nano Preview (note: model weights carry Mistral's separate license), Qwen4 chat encoding, Qwen Sharp Chat Templates
  - **LGPL-2.1+ (runtime-loaded only):** FFmpeg (`include/basalt/vision/ffmpeg_abi.hpp`)
  - **NVIDIA CUDA Toolkit EULA Attachment A (binary redistributables in prebuilt release archives only):** App-local `bin/cublas64_*.dll` + `bin/cublasLt64_*.dll` (Windows) and `bin/libcublas.so.*` + `bin/libcublasLt.so.*` (Linux), governed exclusively by NVIDIA's EULA Attachment A (never display drivers or `cudart`).
- **Additional companion license files kept intact:**
  - `serve/web/fonts/OFL.txt` (SIL OFL 1.1 for Geist Sans / Geist Mono `.woff2` fonts)
  - `tools/convert/qwen-community-license-1.0.txt` and `tools/convert/qwen4-apache-2.0.txt` (required by `tools/convert/test_qwen4exp_license.py`)
