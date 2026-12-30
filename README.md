# Strata-V100: Patches & Configurations for Dual Tesla V100 (Volta `sm_70`)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Upstream: Strata v0.2.45](https://img.shields.io/badge/upstream-Strata%20v0.2.45-blue)](https://github.com/Niko1221/Strata)
[![Target: sm_70 / CUDA 12.8](https://img.shields.io/badge/target-sm__70%20%2F%20CUDA%2012.8-lightgrey)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

> **Unofficial downstream derivative of [Strata](https://github.com/Niko1221/Strata).**
> This repository is a set of local patches, configuration templates, and measurement notes built on top of **Strata**, created by **Niko1221** and its contributors. It is **not** an independent inference engine, and we do not claim original authorship of Strata or its core architecture. All engine fundamentals, upstream kernels, the server, and the speculative decoding pipelines come from upstream Strata and the contributors it credits.

This repository collects what we learned (and what worked or failed) when running two specific large models on **2 × NVIDIA Tesla V100-SXM2 16 GB** cards (Volta, `sm_70`, NVLink-connected) on Windows. Our goal is simply to share settings and small patches that may help other V100 owners; results are specific to our hardware and test prompts.

---

## 1. What Is Here (and What Is Upstream's)

**From upstream Strata (not ours):**
- The Strata inference engine, server, model loading, MoE/packing pipelines, and speculative decoding framework (MTP / DFlash).
- The Volta `prefill70` attention kernel structure and fragment helpers that our small decode variant builds upon. Source headers in Strata credit community contributors (including `project-maya` by @merbanan and `cobra91/Strata-DualGPU#100`, as noted in the source files).
- Most of the 0.2.44 → 0.2.45 performance gains. When we compare against an older baseline, improvements inherited from upstream 0.2.45 are **not** claimed as ours.

**Local changes / integration in this repo (kept small and opt-in where possible):**
1. **Merge of existing local Glimmer patches onto upstream `v0.2.45`** (`engine 0.1.97`): the prior local dual-V100 v6.3 FFN tensor-parallel / NVLink P2P / multi-GPU CUDA Graph / `kVLoad` prefill work, merged while keeping upstream fallbacks (`#11431` pipeline progress, `#11458` split-K reduction semantics). Also carries an opt-in adaptation of upstream PR `#8418` (`STRATA_SPLIT_PF_PER_1K_MIB`, default off).
2. **One small opt-in Volta decode/verify attention kernel variant** (`k_split_attention70_v2`, `engine/src/glimmer/glimmer_attn70_v2.cuh` inside the patch series): it **combines existing upstream `prefill70` vectorized fragment loads and register online-softmax helpers with a split-KV decode schedule** and reuses Strata's existing `launch_gqa_split_reduce`. Enabled by `GLIMMER_DECODE_ATTN_V2=1`; defaults to `0` in code so the upstream kernel path is untouched unless requested.
3. **CUDA 12.8.1 build compatibility guards** for Glimmer cuBLASLt MXFP8 / NVFP4 prefill gates on `sm_70` (CUDA 12.8 otherwise fails to compile on some 0.2.45 headers), plus serve-layer compatibility for Codex messages without `call_id` and monitor UI display tweaks.
4. **Tuned configuration templates and A/B measurements** (`draft-k`, `--split-layer`, `GLIMMER_KV_SPLITS_*`, Qwen4 `--prefill`), with negative results documented so others don't repeat dead ends.

---

## 2. Baseline and Measurement Standards

We try to state the baseline next to every number. Different baselines are **not** interchangeable.

### 2.1 Version baselines

| Baseline name used below | Exact meaning |
|---|---|
| **Upstream 0.2.45 + local v6.3 baseline** | Upstream tag `v0.2.45` (`233fe3b`, engine `0.1.97`) merged with local Glimmer v6.3 FFN-TP / NVLink / multi-GPU graph patches and CUDA 12.8 build fixes, running the **original** `k_split_attention70` kernel and the stated template parameters (`draft-k=9`, `--split-layer 25`). |
| **Tuned (this repo's current templates)** | The same codebase with `GLIMMER_DECODE_ATTN_V2=1` (`k_split_attention70_v2`), `draft-k=7`, `GLIMMER_KV_SPLITS_T1=40`, `GLIMMER_KV_SPLITS_T16=40`, `--split-layer 26` (Glimmer), and `--prefill 4096` (Qwen4). |
| Earlier historical baselines in `TUNING.md` | Local `0.1.96` / `v0.2.44` engine builds and earlier Glimmer v6.3 milestones from November–December experiments. Those tables use their own baseline labels. |

> **Repository layout note:** `src/Strata-main/` in this repo currently tracks the earlier **`0.2.44`** (`engine 0.1.96`) source tree with historical integration scripts. The `0.2.45` work is delivered cleanly as **patch series / bundle under [`patches/v100-0245/`](patches/v100-0245/)** so `0.2.44` and `0.2.45` sources are never mixed. Patch provenance is verified: applying them onto clean upstream `233fe3b` reproduces the exact Git tree hash we compiled and benchmarked (`42ee37dbf92ab62efe0e0fc16d572b66a6d8674a`).

### 2.2 Hardware and software environment

| Item | Value used in our tests |
|---|---|
| GPUs | 2 × NVIDIA Tesla V100-SXM2 16 GB (`sm_70`, NVLink interconnect + host PCIe) |
| Host | CPU E5-2666 v3 (AVX2), 64 GiB RAM, Windows 10/11 x64 |
| Build toolchain | CUDA **12.8.1**, MSVC 2022 `14.44`, CMake + Ninja, `CMAKE_CUDA_ARCHITECTURES=70` |
| Glimmer model & runtime params | Muse-Glimmer 1.5 30B `IQ3_XXS` GGUF (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`), Q4_K DFlash drafter, Q8_0 mmproj, `--kv fp16`, `--kv-swa auto` (resolves to fp16), `--ctx 524288`, `--parallel 1`, `--host-selector 1`, `--suffix 1`, `--prefill-chunk 1536`, `GLIMMER_TP_FFN=1`, `GLIMMER_HETERO_FFN=1`, `GLIMMER_PREFILL_VLOAD=1` |
| Qwen4 model & runtime params | Qwen4-35B-A3B `UD-IQ4_XS` (`q4_lite` pack, `--native` trunk40, MTP drafter), template uses `--kv int8` and `--spec 5`; built with `STRATA_GEOMETRY=q4_lite`, `STRATA_PORTABLE=ON` |

### 2.3 Measurement rules (and known caveats)

- **Cold prefill:** measured with fresh salted prompts or verified `cached_tokens=0` from the server's `usage.prompt_tokens_details`. We use the engine's reported `prompt_ms` / `prompt_per_second`, not process wall time (model loading excluded). We keep **cold full prefill**, **incremental append prefill**, and **cached-prefix follow-up** in separate tables so they are never mixed.
- **Decode:** engine-reported `predicted_per_second`, greedy `temperature=0`. Long-context A/B requests used `reasoning_effort="low"` with `reasoning_budget_tokens=16` and fixed `max_tokens` (stated per table). Code task medians use 3–4 samples (`max_tokens=384`).
- **Outlier handling:** on this setup, suffix-automaton speculative drafts occasionally hit near-100% acceptance bursts (250–330 t/s single-turn spikes on follow-up turns). We exclude or explicitly flag those burst samples when comparing steady-state decode. Day-to-day drift on this machine is roughly 1.5–2%.
- **Quality & parity checks actually run:**
  - Greedy output SHA-256 parity compared across decode variants on our test prompts (the tested v2 variants produced identical text hashes; speculative verification checks against the target model).
  - Microbenchmark comparison of `k_split_attention70_v2` against the original kernel over 60 configurations: max absolute difference `~7e-9` to `2e-8` (floating-point reduction order / `ex2.approx` level).
  - Basic chat smoke tests and a 37,468-token needle retrieval check on port 8083 (`KX-7391-DELTA-8821`, found).
- **What we did NOT run:** we did **not** run upstream's formal quality suites (e.g. Golden-36, 454-question suite, `quant_quality.py`, or `force_check.py gate`). Our results should not be read as formal upstream quality certification.
- **Hardware telemetry caveat:** this workstation had a pre-existing V100 driver/NVML issue (`nvidia-smi` / NVML reported `Failed to initialize NVML: Unknown Error` while CUDA itself worked). We could not log GPU temperature/power through NVML during runs. Treat numbers as single-machine observations, not guaranteed targets.

---

## 3. Measured Results Against Stated Baselines

All rows below come from the `v0.2.45 + local v6.3 baseline` codebase on the hardware above.

### 3.1 Glimmer long-context decode and cold prefill

| Workload | Baseline config (`v0.2.45` + v6.3 local) | Tuned config | Measured change |
|---|---|---|---|
| Cold code prompt, **323,296 tok** (`cached=0`) | `draft-k=9`, original attention, `split-layer 25` | (baseline reference) | Prefill **1509.8 t/s** (214.1 s); decode **43.0 t/s** (acceptance 0.325) |
| Cold code prompt, **318,840 tok** (`cached=0`, identical prompt string across sweep) | Same prompt with `draft-k=7`, decode v2, splits 40, `split-layer 25` | Same but `--split-layer 26` (final) | Prefill **1510.8 → 1551.0 t/s** (**+2.65%**, 211.0 s → 205.6 s); decode **72.3 → 73.6 t/s** |
| Cold code prompt at ~319K, final tuned vs `43.0 t/s` reference | Baseline `draft-k=9` above (323,296 tok) | Final `draft-k=7` + decode v2 + splits 40 + `split-layer 26` (318,840 tok) | Decode **43.0 → 73.6 t/s** (roughly **+70%**; prompts differ slightly by 4.5K tokens as stated); pure cached follow-up decode **72.5 t/s** |
| Chinese dialogue appended to **321,826 tok** (`max_tokens=128`, `draft-k=5` on both sides for a like-for-like kernel comparison) | v1 attention, default splits: turn0 / turn1 **61.0 / 63.6 t/s** | Decode v2 + `splits T1=40,T16=40` (`draft-k=5`): turn0 / turn1 **80.8 / 84.9 t/s** | **+32.5%** on turn0, **+33.5%** on turn1. (Note: final template uses `draft-k=7`; K5/K7 were close at 320K code, K7 much better at 16K/32K code.) |
| Code rewrite task, **15,577 / 30,404 tok** (3-sample medians) | v1 `draft-k=5`: **~169 / 147.4 t/s**; v1 `draft-k=9`: **192.3 / 171.9 t/s** | Final (`draft-k=7`, decode v2, splits 40, `split-layer 26`): **194.8 / 176.4 t/s** | Slightly faster than `draft-k=9` on v1; ~15% faster than `draft-k=5` at 16K and ~20% faster at 32K |

**Honest prefill note:** cold 320K prefill still takes about **3.4 minutes** on two V100s (~1,550 t/s). Our prefill-side gain from pipeline rebalancing was modest (+2.7%); the large gains are on decode. Around 80% of cold 320K prefill time is spent in global-layer attention compute, which we did not manage to speed up further.

### 3.2 Qwen4 cold prefill (`--prefill auto` → `4096`, on `v0.2.45` `q4_lite` engine)

| Cold prefill length | `auto` (t/s) | `4096` (t/s) | Change |
|---|---:|---:|---:|
| 7.4K | 2466 | 3529 | **+43%** |
| 8.1K (task prompt) | 2490 | 3119 | **+25%** |
| 16K | 3566 | 4028 | **+13%** |
| 41K | 4782 | 5183 | **+8.4%** |
| 75K | — | — | Roughly unchanged |
| 220K (extreme long) | 5795 | 5433 | **-6.2% regression** |

Task decode stayed in the same `225–234 t/s` band (no measured regression). We kept `4096` in the template because our common prompts are mostly below 100K, but users working mostly above 200K cold prompts may prefer reverting to `auto`.

---

## 4. Things We Tried That Did Not Help (Avoiding Repeat Mistakes)

Sharing negative results openly is half the point of this repo:

- **FP8/Q8 KV cache for Glimmer** was dropped from our long-context config; we stayed with `--kv fp16` for workload quality/stability reasons. (Qwen4's template still uses its own `--kv int8` setting.)
- **Increasing `draft-k` blindly at 320K:** K9 is great on 16–32K clean code rewriting but wasteful on low-acceptance long contexts (Chinese acceptance fell to 0.15–0.20 at K9). `draft-k=7` was a compromise, not a universal optimum.
- **Nonexistent `GLIMMER_TP_BLOCKS` variable:** an early test of ours reported a negative result from setting `GLIMMER_TP_BLOCKS=80`. We later checked the source and found **this environment variable does not exist** — that test was a placebo measurement dominated by noise, and its conclusion was retracted. The real variable is `GLIMMER_V70_BLOCKS` (and it was not needed for decode v2).
- **`--draft-min-prob`:** acceptance went up, but per-round device-to-host probability copies and sync made decode **4–13% slower**.
- **Prefill 16-token-per-CTA rewrite sharing K/V fragments:** microbenchmark accuracy was fine, but reloading `qa` from shared memory and tail-wave quantization made it **~33% slower** than `k_prefill_attention70` at 311K. Not adopted.
- **Changing `kLd` in `prefill70` away from 144:** `kLd=136/152` were ~13% slower and `160` ~28% slower in our vectorized-load microbenchmarks.
- **Inlining away Volta `shfl.sync` helper calls ("v3" experiment):** ptxas on CUDA 12.8 emits ~70 `CALL.REL` stubs per tile for `shfl.sync` inside conditional branches. Removing them dropped SASS `CALL` count from 74 to 1, but:
  - Decode v3 became **12–22% slower** at narrow `T` because dropping `if (row_ok)` made inactive warps run full MMA tiles unnecessarily.
  - Prefill v3 produced **bit-identical output (`max_abs=0`)** but ran at roughly the **same speed** (+1%), showing shuffle calls are not the prefill bottleneck.
- **PTX cache hints (`ld.global.cs` / `.nc` / `.cg`) on KV loads:** matched or slightly trailed the compiler's default load instructions.

---

## 5. Repository Layout & Quick Start

### Layout
- `config-templates/` — portable configuration templates with relative paths. The tuned values above are already written here. On an unpatched engine, `GLIMMER_DECODE_ATTN_V2` is simply ignored (falls back to the original kernel), while `draft-k` and `split-layer` are standard CLI args.
- `patches/v100-0245/` — the verified `0.2.45` patch series, combined patch, and small incremental git bundle, with exact CMake flags in [`patches/v100-0245/README.md`](patches/v100-0245/README.md).
- `src/Strata-main/` — upstream `0.2.44` source tree with local integration scripts (used by `build-engine.bat` in its default form). Kept separate from the `0.2.45` patches.
- `bench/` — benchmark helpers. No model weights, compiled `.exe` files, or bundled Python runtimes are stored in this repository.
- **Chinese documentation (detailed):**
  - [`Strata-0245-V100调优与长上下文优化.md`](Strata-0245-V100调优与长上下文优化.md) — full Chinese report with forensic details, microbenchmarks, split sweeps, and rollback steps.
  - [`TUNING.md`](TUNING.md) — cumulative tuning notes and A/B history.
  - [`迁移与使用说明.md`](迁移与使用说明.md) — migration and runtime package instructions (Chinese).
  - [`glimmer-TP-优化总结与交接文档.md`](glimmer-TP-优化总结与交接文档.md) — earlier Glimmer FFN TP handoff notes.

### Applying the `v0.2.45` patches onto upstream Strata

Weights are **not** distributed here. You will need to obtain the model files listed in `config-templates/*.json` yourself and adjust relative paths to your model layout.

```bash
# 1. Clone upstream Strata at the exact baseline tag
git clone https://github.com/Niko1221/Strata.git strata-0245
cd strata-0245
git checkout -b v100-local-0245 v0.2.45   # commit 233fe3b

# 2. Apply our local patches (from this repo's patches/v100-0245 directory)
git apply /path/to/strata-0.2.45-v100-local-combined.patch
# Or use `git am` on the 0001-*.patch ... 0005-*.patch series for separate commits.
```

Build for `sm_70` with CUDA 12.8.1 and MSVC 2022 — exact verified CMake options are in [`patches/v100-0245/README.md`](patches/v100-0245/README.md):
- Glimmer target: `strata-glimmer` with `-DSTRATA_BUILD_GLIMMER=ON`
- Qwen4 target: `strata` with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_PORTABLE=ON`

Before running, the patch README recommends upstream's cleanroom checks (`tools/check_no_ggml.py --sources` and `tools/check_no_mmq.py`), which passed on our local builds.

### Rollback / disabling local changes without rebuilding
- Disable decode attention v2: set `GLIMMER_DECODE_ATTN_V2` to `"0"` in `config-templates/glimmer.json` (or remove it).
- Restore original layer split / draft depth: `--split-layer` back to `"25"`, `--draft-k` back to `"5"` (or `"9"` for short code tasks).
- Restore Qwen4 prefill policy: `--prefill` back to `"auto"`.

---

## 6. Scope and Limitations

- Tested **only** on **2 × Tesla V100 (`sm_70`) on Windows**. Multi-GPU flags, `split-layer`, and Volta-specific kernels here are tuned for this two-card setup; they are not tested here on other GPU models, Linux, or single-card setups.
- Glimmer preallocates global FP16 KV on startup for `--ctx 524288` on our Solo configuration; make sure both 16 GB cards have enough free VRAM with your chosen split and FFN placement.
- Local v6.3 patches exist because of specific dual-V100 needs. Upstream Strata evolves quickly; if upstream implements equivalent or better solutions natively, **prefer upstream**.

---

## 7. Acknowledgements

- **[Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors.** Everything starts from their engine, server, and open-source MIT code. If you find Strata useful, please star or consider supporting [upstream](https://github.com/sponsors/Niko1221) directly.
- Referenced upstream/community work integrated or credited: upstream PR `#8418` (opt-in `STRATA_SPLIT_PF_PER_1K_MIB`), `#11431` and `#11458` (whose pipeline and split-K semantics we respected during local merges), and the Volta `prefill70` provenance credited in source headers (`project-maya` by @merbanan, `cobra91/Strata-DualGPU#100`).
- Model authors and quantization publishers for the Muse-Glimmer and Qwen model weights referenced by our configs (weights are not bundled in this repository).
- DeepSeek (AI assistant) was used as an external review reference for ideas to check; its suggestions were independently verified against source code and benchmarks, and we kept the parts that survived measurement. The mistakes and negative results listed above are ours to own and report honestly.

We welcome corrections, reproducible benchmark reports from other dual-V100 owners, and pull requests. If something here works worse on your machine than upstream, please tell us — that feedback is just as valuable as positive numbers.

---

## License

This derivative work is released under the **MIT License**, the same license as upstream Strata. The upstream copyright notice (`Copyright (c) 2026 Niko1221 and the Strata contributors`) is preserved in [`LICENSE`](LICENSE). Model weights, when obtained separately, remain subject to their own licenses.
