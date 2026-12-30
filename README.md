# Strata-V100: Patches & Configurations for Dual Tesla V100 (Volta `sm_70`)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Upstream: Strata v0.2.45](https://img.shields.io/badge/upstream-Strata%20v0.2.45-blue)](https://github.com/Niko1221/Strata)
[![Target: sm_70 / CUDA 12.8](https://img.shields.io/badge/target-sm__70%20%2F%20CUDA%2012.8-lightgrey)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

Mirrors: [GitHub](https://github.com/xiongtingyi2017/strata-v100) · [Gitee](https://gitee.com/xiontingyi2017/strata-v100) (both are maintained from the same commit; the account names differ by one letter only because that is how they were registered on each platform).

> **Unofficial downstream derivative of [Strata](https://github.com/Niko1221/Strata).**
> This repository is a set of local patches, configuration templates, and measurement notes built on top of **Strata**, created by **Niko1221** and its contributors. It is **not** an independent inference engine, and we do not claim original authorship of Strata or its core architecture. All engine fundamentals, upstream kernels, the server, and the speculative decoding pipelines come from upstream Strata and the contributors it credits.

This repository collects what we learned (and what worked or failed) when running two specific large models on **2 × NVIDIA Tesla V100-SXM2 16 GB** cards (Volta, `sm_70`, NVLink-connected) on Windows. Our goal is simply to share settings, small patches, and reproducible measurement methods that may help other V100 owners. We try to report boundaries, caveats, and negative results with the same care as positive numbers; anything measured on one machine should be treated as a starting hypothesis for yours, not a guaranteed specification.

---

## 1. What Is Here (and What Is Upstream's)

**From upstream Strata (not ours):**
- The Strata inference engine, server, model loading, MoE/packing pipelines, and speculative decoding framework (MTP / DFlash).
- The Volta `prefill70` attention kernel structure and fragment helpers that our small decode variant builds upon. Source headers in Strata credit community contributors (including `project-maya` by @merbanan and `cobra91/Strata-DualGPU#100`, as noted in the source files).
- Most of the 0.2.44 → 0.2.45 performance gains. When we compare against an older baseline, improvements inherited from upstream 0.2.45 are **not** claimed as ours.

**Local changes / integration in this repo (kept small and opt-in where possible):**
1. **Merge of existing local Glimmer patches onto upstream `v0.2.45`** (`engine 0.1.97`): the prior local dual-V100 v6.3 FFN tensor-parallel / NVLink P2P / multi-GPU CUDA Graph / `kVLoad` prefill work, merged while keeping upstream fallbacks (`#11431` pipeline progress, `#11458` split-K reduction semantics). Also carries an opt-in adaptation of upstream PR `#8418` (`STRATA_SPLIT_PF_PER_1K_MIB`, default off).
2. **One small opt-in Volta decode/verify attention kernel variant** (`k_split_attention70_v2`, `engine/src/glimmer/glimmer_attn70_v2.cuh` inside the patch series): it **combines existing upstream `prefill70` vectorized fragment loads and register online-softmax helpers with a split-KV decode schedule** and reuses Strata's existing `launch_gqa_split_reduce`. Enabled by `GLIMMER_DECODE_ATTN_V2=1`; defaults to `0` in code so the upstream kernel path is untouched unless requested.
3. **CUDA 12.8.1 build compatibility guards** (`patches/v100-0245/0004-*.patch`) for Glimmer cuBLASLt MXFP8 / NVFP4 prefill gates on `sm_70`. Upstream `0.2.45` guards these paths with `CUDART_VERSION >= 12080`, but the MXFP8 and `cuda_fp4.h` / cuBLASLt FP4 symbols used by them require **CUDA 12.9+**. Consequently, compiling unpatched `v0.2.45` Glimmer headers with CUDA 12.8.1 fails at compile time. Patch `0004` changes those two gates from `12080` to `12090`, disabling the MXFP8/NVFP4 toolkit paths on CUDA 12.8 while leaving FP16 Volta kernels untouched. Also included: serve-layer compatibility for Codex messages without `call_id` and monitor UI display tweaks.
4. **Tuned configuration templates and A/B measurements** (`draft-k`, `--split-layer`, `GLIMMER_KV_SPLITS_*`, Qwen4 `--prefill`), with negative results and missing experimental cells disclosed explicitly.

---

## 2. Baseline and Measurement Standards

We try to state the baseline next to every number. Different baselines are **not** interchangeable.

### 2.1 Version baselines

| Baseline name used below | Exact meaning |
|---|---|
| **Upstream 0.2.45 + local v6.3 baseline** | Upstream tag `v0.2.45` (`233fe3b`, engine `0.1.97`) merged with local Glimmer v6.3 FFN-TP / NVLink / multi-GPU graph patches and CUDA 12.8 build fixes, running the **original** `k_split_attention70` kernel and our previous local template parameters (`draft-k=9`, `--split-layer 25`). Note: `draft-k=9` was **our own previous template setting**, not upstream's code default (`draft_offer_k` defaults to `15` in `glimmer_engine.cu`). |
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

- **Cold prefill vs. cached-prefix append:** cold prefill is measured with fresh salted prompts or verified `cached_tokens=0` from the server's `usage.prompt_tokens_details`. Where a multi-turn ladder reuses KV from earlier turns, we state the exact `cached_tokens` count next to it and never label an append run "cold". We use the engine's reported `prompt_ms` / `prompt_per_second`, not process wall time (model loading excluded). **Cold full prefill**, **incremental append prefill**, and **cached-prefix follow-up** are kept in separate rows or tables.
- **Decode:** engine-reported `predicted_per_second`, greedy `temperature=0`. Long-context A/B requests used `reasoning_effort="low"` with `reasoning_budget_tokens=16` and fixed `max_tokens` (stated per table). Code task medians use 3–4 samples (`max_tokens=384`).
- **Outlier handling:** on this setup, suffix-automaton speculative drafts occasionally hit near-100% acceptance bursts (250–330 t/s single-turn spikes on follow-up turns). We exclude or explicitly flag those burst samples when comparing steady-state decode. Day-to-day drift on this machine is roughly 1.5–2%.
- **Quality & parity checks actually run:**
  - Greedy `text_sha` parity was verified **across the tested v2 decode variants** on our Chinese ladder and code prompts (e.g. at 321,826 tok turn0 `text_sha = a5add61b6447…` and turn1 `d18eef5cf648…` were identical across all tested v2 variants). Note honestly: the v1 control rows in our earlier lever-sweep JSONL log did not persist response hashes, so we only claim recorded hash parity where hashes were stored. Speculative decoding verifies candidate tokens against the target model by design.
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
| Cold code prompt, **318,840 tok** (`cached=0`, identical prompt string across sweep) | Same prompt with `draft-k=7`, decode v2, splits 40, `split-layer 25` | Same but `--split-layer 26` (final) | Prefill **1510.8 → 1551.0 t/s** (**+2.65%**, 211.0 s → 205.6 s); decode **72.3 → 73.6 t/s** (+1.8%) |
| Cold code prompt at ~319K, final tuned vs `43.0 t/s` reference | Baseline `draft-k=9` above (323,296 tok) | Final `draft-k=7` + decode v2 + splits 40 + `split-layer 26` (318,840 tok) | Net end-to-end decode **43.0 → 73.6 t/s** (**+71.2%**; prompts differ slightly by 4,456 tokens as stated — **multi-variable net change, decomposed below**); pure cached follow-up decode **72.5 t/s** |
| Chinese dialogue at **321,826 tok** context (`max_tokens=128`, `draft-k=5` on both sides for a like-for-like kernel comparison) | v1 attention, default splits: turn0 / turn1 **61.0 / 63.6 t/s** | Decode v2 + `splits T1=40,T16=40` (`draft-k=5`): turn0 / turn1 **80.8 / 84.9 t/s** | **+32.5%** on turn0, **+33.5%** on turn1 (single-kernel + splits comparison at fixed K5; full 2×2 below). Final template uses `draft-k=7`. |
| Code rewrite task, **15,577 / 30,404 tok** (3-sample medians) | v1 `draft-k=5`: **~169 / 147.4 t/s**; v1 `draft-k=9`: **192.3 / 171.9 t/s** | Final (`draft-k=7`, decode v2, splits 40, `split-layer 26`): **194.8 / 176.4 t/s** | Slightly faster than `draft-k=9` on v1 (+1.3% / +2.6%); faster than v1 `draft-k=5` (+15% / +20%). These two baselines mix kernel and K changes; see §3.1.1 for fixed-path comparisons. |

**Honest prefill note:** cold 320K prefill still takes about **3.4 minutes** on two V100s (~1,550 t/s). Our prefill-side gain from pipeline rebalancing was modest (+2.65%); the large gains are on decode. Around 80% of cold 320K prefill time is spent in global-layer attention compute (~169 s of 214 s estimated from per-layer timings), which we did not manage to speed up further.

#### 3.1.1 Decomposing the decode gain: separating kernel, splits, draft-k, and layer split

Changing `draft-k` from 9 to 7, enabling decode v2 + splits 40, and moving `split-layer` from 25 to 26 are **four coupled variables**. To avoid attributing the entire `43.0 → 73.6 t/s` (+71.2%) net difference to the new kernel, we report the controlled sub-experiments we actually ran — and state plainly which combinations were **not** measured.

**First, where did `draft-k=9` come from?**
It was **not** an upstream default (`draft_offer_k` defaults to `15` in upstream `glimmer_engine.cu`); `9` was our own previous local template value, selected because K9 won on **16K–32K code rewriting** (`192.3 / 171.9 t/s` on v1, vs ~`169 / 147.4 t/s` for v1 K5). On the same v1 baseline, K9 also measured **122.5 / 128.6 t/s** decode at 64K / 129K cold code prompts (acceptance `0.465 / 0.562`). It only became mismatched at longer, lower-acceptance contexts: at 323K code acceptance fell to `0.325`, and on Chinese long dialogue acceptance dropped to `0.15–0.20`. So changing K9 → K7 corrects a **workload-specific mismatch in our own old template**, not a defect in an upstream default.

**A. 2×2 factorial: attention kernel × KV split count (`draft-k=5` held fixed, `--split-layer 25` unchanged)**

Workload: Chinese long-dialogue ladder, `max_tokens=128`. Exact context/cache breakdown from server logs:
- **Turn 0 (`t0`):** `prompt_tokens = 321,826`, of which `cached_tokens = 129,132` were reused from the previous 128K ladder step (so this is an **incremental append prefill of ~192.7K tokens onto a 129K cached prefix**, followed by decode at 321.8K context — *not* a `cached=0` cold run).
- **Turn 1 (`t1`):** pure cached follow-up — `prompt_tokens = 321,979`, `cached_tokens = 321,953` (**26 uncached tokens**), decode at ~322K context.

| Attention kernel | `GLIMMER_KV_SPLITS_T1` / `_T16` | Turn 0 decode (t/s) | Turn 0 vs v1 default | Turn 1 decode (t/s) | Turn 1 vs v1 default |
|---|---|---:|---:|---:|---:|
| v1 (`k_split_attention70`) | default / default | 61.0 | — | 63.6 | — |
| v1 (`k_split_attention70`) | 40 / 40 | 68.1 | **+11.64%** (splits only) | 69.0 | **+8.49%** (splits only) |
| v2 (`k_split_attention70_v2`) | default / default | 79.4 | **+30.16%** (kernel only) | 81.2 | **+27.67%** (kernel only) |
| v2 (`k_split_attention70_v2`) | 40 / 40 | 80.8 | **+32.46%** (combined) | 84.9 | **+33.49%** (combined) |

- **Main effect of the v2 kernel:** +30.2% / +27.7% at default splits (and +18.7% / +23.0% when comparing v2 vs v1 at splits=40: `68.1 → 80.8`, `69.0 → 84.9`).
- **Interaction (effects are not additive):** increasing splits helps substantially on the slower v1 kernel (`61.0 → 68.1`, `63.6 → 69.0`), but yields much less once v2 is active (`79.4 → 80.8` = **+1.76%** on turn0; `81.2 → 84.9` = **+4.56%** on turn1). Once kernel compute per tile is cheaper, other costs (KV scan memory traffic, draft verification, non-global layers) occupy a larger share of the critical path. We did not run a further profiled decomposition of the remaining per-round time, so we state this as an observed interaction, not a proven root-cause breakdown.
- **Output parity scope for this table:** `text_sha` hashes persisted in the logs match across the v2 variants (`a5add61b6447…` at t0, `d18eef5cf648…` at t1); the v1 control rows were run by an earlier script that did not record output hashes. Also note v2 with `T1=40,T16=20` regressed to `68.0 / 72.5 t/s` — split counts must be tuned on the actual KV split tree, not assumed monotonic.

**B. `draft-k` sweep with the kernel path held fixed (v2, `T1=40, T16=40`)**

Workload: **identical cold code prompt string**, `prompt_tokens = 318,840`, `cached_tokens = 0`, `max_tokens = 160` (follow-up `max_tokens = 128`, `cached = 318,839`).

| `draft-k` | `--split-layer` | `--prefill-chunk` | Cold 320K decode (t/s) | Cached follow-up decode (t/s) | `draft_n` (total drafted positions for 160 output tokens) | `draft_n_accepted` |
|---|---:|---:|---:|---:|---:|---:|
| `5` | 25 | 3072* | 72.5 | 70.6 | 232 | 117 |
| **`7` (template)** | **25** | **1536** | **72.3** | **72.2** | **301** | **118** |
| `9` | 25 | 1536 | 64.6 | 61.2 | 368 | 125 |
| `9` (repeat) | 25 | 3072 | 64.5 | 61.2 | 368 | 125 |

*\* For K5, the logged cold run at `pc1536` was not recorded in this sweep — only `pc3072` (`72.5 t/s`). `--prefill-chunk` affects prefill batching rather than decode; empirically for K9 it changed decode by 0.1 t/s (`64.6` vs `64.5`), within noise. Holding v2+splits40 fixed and changing `draft-k` 9 → 7 improves 320K cold decode by **64.6 → 72.3 t/s (+11.92%)** (using the same `pc1536` pair; or `64.5 → 72.3` / +12.09% at `pc3072`).*

**Why a *lower* headline acceptance rate gives a *higher* tokens/s here** — a key methodological point: raw acceptance ratio (`acc_n / draft_n`: K5 = 0.504, K7 = 0.392, K9 = 0.340) must not be compared across `draft-k` values without normalizing by how many positions you pay to verify per round. Estimating verify rounds as `rounds ≈ out_tokens - draft_n_accepted` (one target bonus token per round; ±1 round if the last round is truncated by `max_tokens`):

| `draft-k` | Est. rounds for 160 output tokens | Mean drafted positions per verify round (`draft_n / rounds`) | Mean accepted draft tokens per round (`acc_n / rounds`) | Approx. output tokens per round (incl. bonus) |
|---|---:|---:|---:|---:|
| `5` | ~43 | 5.40 | 2.72 | ~3.72 |
| `7` | ~42 | 7.17 | 2.81 | ~3.81 |
| `9` | ~35 | 10.51 | 3.57 | ~4.57 |

*(Drafted positions per round slightly exceed `draft-k` because `--suffix 1` suffix-automaton drafts can extend the verification sequence beyond the base DFlash offer width.)*

K9 actually commits **more tokens per verify round** (~4.57 vs ~3.81 for K7, +20%), yet runs **slower** (`64.6` vs `72.3 t/s`). The reason is that to get those extra ~0.76 tokens per round, K9 verifies a **47% wider batch per round** (`10.51` vs `7.17` positions) and drafts **22% more total positions per emitted token** (`368` vs `301` positions for the same 160 tokens). At ~320K context length, each target verify pass attends over a large KV cache; widening `T` from ~7 to ~10.5 raises per-pass cost by more than the extra tail-token acceptance saves. That is also why K9's low `0.15–0.20` acceptance on Chinese text is doubly expensive.

**C. Choosing K7 over K5, and the `split-layer 25 → 26` step**
- **K5 vs K7 on the same v2 path:** at 320K cold code they are tied within noise (`72.5` vs `72.3 t/s`). On **15.6K / 30.4K code rewriting** measured on the **same v2 path**, K7 is clearly faster than K5: **195.8 / 174.3 t/s** vs K5's **171.7 / 154.6 t/s** (**+14.0% / +12.7%**). (Separately, on the older v1 path K9 gave `192.3 / 171.9 t/s` and v1 K5 gave `~169 / 147.4 t/s`; we keep engine paths labeled so those are not mixed into a single-factor claim.) K7 was therefore chosen as a compromise between short/medium code and 320K long context, **not** as a universal optimum for all content.
- **Layer split step (fixed K7 + v2 + splits 40):** moving `--split-layer` `25 → 26` on the identical 318,840-token prompt changed cold prefill from **1510.8 → 1551.0 t/s (+2.65%)** and cold decode from **72.3 → 73.6 t/s (+1.8%)**, and follow-up decode from `72.2` to `72.5 t/s` (+0.4%, within day-to-day noise). Sweep neighbors: `27` gave `1507.5 t/s` prefill / `72.5` decode, and `28` (which flips global layers to 7/6) dropped prefill to `1382.4 t/s (-8.5%)`.

**D. What was NOT measured (explicit missing cells)**
We did **not** measure `v1 + draft-k=7` or `v1 + splits40` on the exact 318,840-token cold code prompt, and the `43.0 t/s` v1+K9 reference came from a 323,296-token prompt rather than the 318,840-token string. Therefore **we do not publish an invented three-way additive split of `43.0 → 73.6`** on the code prompt. What is directly measured and defensible is:
- v2 kernel and splits contributions separated cleanly in the fixed-K5 2×2 factorial above (~28–30% kernel, ~8–12% splits at v1, small residual splits gain on v2);
- `draft-k` 9 → 7 contribution measured at fixed v2+splits40 on code (**+11.92%**, `64.6 → 72.3` at `pc1536`);
- `split-layer` 25 → 26 contribution measured at fixed v2+splits40+K7 on code (**+1.8% decode, +2.65% prefill**).
We regard this partial-factorial reporting as more honest than forcing four coupled changes into a single headline percentage.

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
- **Increasing `draft-k` blindly at 320K:** K9 is effective on 16–32K code rewriting but wasteful on low-acceptance long contexts (Chinese acceptance fell to 0.15–0.20 at K9). `draft-k=7` is a compromise, not a universal optimum.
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
- `config-templates/` — portable configuration templates with relative paths (`bin/strata-glimmer.exe`, `models/*.gguf`, `Strata-data/tokenizer/...`). The tuned values above are already written here. On an unpatched engine, `GLIMMER_DECODE_ATTN_V2` is simply ignored (falls back to the original kernel), while `draft-k` and `split-layer` are standard CLI args.
- `patches/v100-0245/` — the verified `0.2.45` patch series, combined patch, and small incremental git bundle, with exact CMake flags in [`patches/v100-0245/README.md`](patches/v100-0245/README.md).
- `src/Strata-main/` — upstream `0.2.44` source tree with local integration scripts (used by `build-engine.bat` in its default form). Kept separate from the `0.2.45` patches.
- `bench/bench_profile.py` — reproducible cold prefill / decode benchmark script (salted cache-busting prompts, optional `--spawn` isolated server instances that clean up only their own process trees).
- `fix_v100_driver.bat` / `fix_v100_driver.ps1` — optional Windows driver hot-binding helper (see caveat below).
- `start-glimmer.bat`, `start-qwen4.bat`, `stop-services.bat`, `launch.py` — local launcher scripts (expect a local runtime package layout; see below).
- **Chinese documentation (detailed):**
  - [`Strata-0245-V100调优与长上下文优化.md`](Strata-0245-V100调优与长上下文优化.md) — full Chinese report with forensic details, microbenchmarks, split sweeps, and rollback steps.
  - [`TUNING.md`](TUNING.md) — cumulative tuning notes and A/B history.
  - [`迁移与使用说明.md`](迁移与使用说明.md) — migration and runtime package instructions (Chinese).
  - [`glimmer-TP-优化总结与交接文档.md`](glimmer-TP-优化总结与交接文档.md) — earlier Glimmer FFN TP handoff notes.

> **Source repo vs. self-contained runtime package — please do not confuse the two.** This Git repository contains **source, patches, configs, scripts, and docs only**: it does **not** include model weights, compiled `.exe` files, or a bundled Python runtime, and `launch.py` / `start-*.bat` reference `runtime/python` from a local bundle. Building from source requires **Visual Studio 2022 (C++ workload) and CUDA 12.8**. Separately, `export-for-migration.bat` (`export_for_migration.py`) can export a self-contained ~48 GB local runtime directory (with `bin/`, `runtime/python/`, and model files) from an already-built working installation, which then runs on another machine without installing Python, CUDA Toolkit, or VC++ redistributables there.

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

### Re-sweeping parameters on your own machine (recommended)

Constants like `--split-layer` and `GLIMMER_KV_SPLITS_*` depend on card interconnect (NVLink vs. PCIe), host PCIe lane width/CPU speed, and VRAM residency. On a different dual-V100 setup, treat `26` and `40` as starting points and re-measure:
1. Put your built binary at `bin/strata-glimmer.exe` (or edit `"exe"`) and point `--model` / `--draft` / `--mmproj` / `tokenizer` in `config-templates/glimmer.json` to your local files.
2. **Stop any running production server first** (both cards only have 16 GB each; `--spawn` checks that its own port is free, but it cannot protect against GPU out-of-memory if another server is loaded). Never run two GPU benchmarks concurrently.
3. Use `--spawn` so each variant runs in an isolated process tree, and write the flag override in `--set-arg=FLAG=VALUE` form (with the outer `=` so `argparse` does not parse the inner `--flag` as an option):
   ```bash
   # Example: compare split-layer 25 vs 26 at 64K (add your own lengths such as 318000)
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 65536 --samples 3 --max-tokens 128 --set-arg=--split-layer=25 --variant sp25
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 65536 --samples 3 --max-tokens 128 --set-arg=--split-layer=26 --variant sp26

   # Example: toggle decode v2 off/on (KEY=VAL env overrides; __UNSET__ removes a key)
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 131072 --samples 3 --env GLIMMER_DECODE_ATTN_V2=0 --variant v1-k7
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 131072 --samples 3 --env GLIMMER_DECODE_ATTN_V2=1 --variant v2-k7
   ```
   Note: `bench_profile.py`'s built-in prompt corpus is Python source code (deterministic, cache-busted); it is good for code-like prefill/decode, but acceptance rates on Chinese prose or dialogue will differ, so also test with prompts matching your own workload.

### Windows V100 driver hot-binding helper (`fix_v100_driver`, optional)

Some V100 systems on Windows show the card as **"3D Video Controller"** or throw **Code 10** after reboot, driver update, or a hard power event. `fix_v100_driver.ps1` (launched via right-click → **Run as administrator** on `fix_v100_driver.bat`) does **not** download or modify driver files; it locates the newest `nv_dispwi.inf_amd64_*` directory already present in `C:\Windows\System32\DriverStore\FileRepository`, runs `pnputil.exe /add-driver ... /install` and `pnputil.exe /scan-devices`, and re-binds that INF to PCI devices with `VEN_10DE`. It requires that the driver package is already in the Driver Store (if not, install the official driver package once first).

- **Recommended only on dedicated V100 compute nodes.** The script targets NVIDIA PCI devices by vendor ID `VEN_10DE`; if your workstation also has a GeForce card driving a display, read `fix_v100_driver.ps1` carefully and assess the risk before running it, because binding `nv_dispwi.inf` can affect NVIDIA display device bindings.
- Our own preference: do **not** run it unnecessarily, and do not treat a driver script as a fix for hard system resets (`Kernel-Power 41`), which on our machine point to power/thermal/hardware domains outside this repo's scope.

### Rollback / disabling local changes without rebuilding
- Disable decode attention v2: set `GLIMMER_DECODE_ATTN_V2` to `"0"` in `config-templates/glimmer.json` (or remove it).
- Restore original layer split / draft depth: `--split-layer` back to `"25"`, `--draft-k` back to `"5"` (or `"9"` for short code tasks).
- Restore Qwen4 prefill policy: `--prefill` back to `"auto"`.

---

## 6. Scope and Limitations

- **Hardware scope:** tested **only** on **2 × Tesla V100-SXM2 16 GB (`sm_70`) with NVLink on Windows**. Single V100 cards, PCIe-only dual V100 cards, 4/6-GPU systems, and Linux are **not** covered by our measurements here.
- **Interconnect and topology matter — architecture note:** upstream Strata's standard multi-GPU Glimmer configuration uses layer-wise splitting (`--split-layer`). In a layer-split schedule, contiguous blocks of layers run on each card and mainly boundary activations (plus draft tensors) cross between cards; cross-GPU traffic per token is modest, so layer-split is relatively forgiving of interconnect bandwidth and works well on ordinary PCIe multi-GPU hosts. Our local Glimmer v6.3 path instead enables **FFN tensor parallelism** (`GLIMMER_TP_FFN=1`), which partitions FFN matrices across both cards and exchanges partial results **on every FFN layer** (52 layers). That communication pattern is much heavier and is precisely why this configuration benefits strongly from SXM2 NVLink P2P — and why copying our FFN TP settings onto a PCIe-only board without NVLink may not reproduce our numbers. This is a difference in trade-offs, not a criticism of upstream's approach: layer-split is the more general and broadly applicable design, whereas FFN TP here is a niche choice for NVLink-paired cards. For PCIe-only or larger-GPU-count setups, upstream's layer-split path (or other engines targeting those topologies) is the more natural starting point.
- **Model scope:** only Muse-Glimmer 1.5 30B (`IQ3_XXS`) and Qwen4-35B-A3B (`UD-IQ4_XS`) were tuned and measured here. Benchmarks in **this repository** do not yet cover NemoChonk or other model families, and we do not claim that our tuned values transfer to them. Model coverage is intentionally narrow; the reusable parts for other models are the measurement discipline, negative results, and the Volta attention kernels themselves.
- **Patch maintenance / upstream drift:** these patches pin upstream `v0.2.45` (`233fe3b`). Strata releases frequently (e.g. `0.2.42 → 0.2.44 → 0.2.45` within weeks). Some items here (parameter templates, CUDA 12.8 gate fix, decode attention v2) are small enough to port easily, whereas the historical Glimmer v6.3 FFN TP merge is larger and will naturally age. We prefer keeping local kernels opt-in and small so upstream can be adopted quickly; **when upstream implements equivalent or better features natively, prefer upstream.**
- **VRAM:** Glimmer preallocates global FP16 KV on startup for `--ctx 524288` on our Solo configuration; make sure both 16 GB cards have enough free VRAM with your chosen split and FFN placement.

---

## 7. Acknowledgements

- **[Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors.** Everything starts from their engine, server, and open-source MIT code. If you find Strata useful, please star or consider supporting [upstream](https://github.com/sponsors/Niko1221) directly.
- Referenced upstream/community work integrated or credited: upstream PR `#8418` (opt-in `STRATA_SPLIT_PF_PER_1K_MIB`), `#11431` and `#11458` (whose pipeline and split-K semantics we respected during local merges), and the Volta `prefill70` provenance credited in source headers (`project-maya` by @merbanan, `cobra91/Strata-DualGPU#100`).
- Model authors and quantization publishers for the Muse-Glimmer and Qwen model weights referenced by our configs (weights are not bundled in this repository).
- DeepSeek and other AI assistants were used as external review references for ideas to check (including critiques of this repository's baselines and reporting); every suggestion was independently verified against source code and benchmark logs, and we kept only the parts supported by measurement. All mistakes, missing experimental cells, and negative results listed above are ours to own and report honestly.

We welcome corrections, reproducible benchmark reports from other dual-V100 owners (especially reports showing our settings failing on PCIe-only or different CPU platforms), and pull requests. Long-lived open-source value comes from reproducible, falsifiable measurements that accumulate across machines — far more than from a single impressive number on one workstation.

---

## License

This derivative work is released under the **MIT License**, the same license as upstream Strata. The upstream copyright notice (`Copyright (c) 2026 Niko1221 and the Strata contributors`) is preserved in [`LICENSE`](LICENSE). Model weights, when obtained separately, remain subject to their own licenses.

---

*A single person's small step is insignificant. Each person's small step, together, asks the way to the heavens.*

个人的一小步，微不足道。每个人的一小步，向天问道。
