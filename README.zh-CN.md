# Strata-V100：双 Tesla V100（Volta `sm_70`）补丁与调优配置

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Upstream: Strata v0.2.45](https://img.shields.io/badge/upstream-Strata%20v0.2.45-blue)](https://github.com/Niko1221/Strata)
[![Target: sm_70 / CUDA 12.8](https://img.shields.io/badge/target-sm__70%20%2F%20CUDA%2012.8-lightgrey)](LICENSE)

[English](README.md) · **简体中文**（本页与英文首页 `README.md` 内容一一对应，数据口径完全同步）

镜像仓库：[GitHub](https://github.com/xiongtingyi2017/strata-v100) · [Gitee](https://gitee.com/xiontingyi2017/strata-v100)（两个镜像由同一提交同步维护；账号拼写差一个字母是因为在两个平台注册时本就如此，并非笔误）。

> **本项目是 [Strata](https://github.com/Niko1221/Strata) 的非官方下游衍生仓库。**
> 本仓库是在 **Strata**（作者 **Niko1221** 及其贡献者）之上整理的一组本地补丁、配置模板与实测记录。它**不是**一套独立自研的推理引擎；我们不声称拥有 Strata 或其核心架构的原创著作权。引擎基础、上游内核、服务端以及投机解码框架全部来自上游 Strata 及其源码中致谢的贡献者。

本仓库记录在 **2 × NVIDIA Tesla V100-SXM2 16 GB**（Volta，`sm_70`，NVLink 互联）Windows 机器上运行两个特定大模型时的经验、有效与无效的尝试。我们的目标很朴素：把可能有用的配置、小补丁和可复现的测量方法分享给其他 V100 用户。我们努力让**边界条件、注意事项和负结果**与正向跑分受到同等重视——在一台机器上测出的数字，对别的机器只能当作待验证的起点假设，而不是承诺的性能指标。

---

## 1. 仓库里有什么（哪些属于上游，哪些是本地改动）

**来自上游 Strata（非我们所创）：**
- Strata 推理引擎、服务端、模型加载、MoE / 打包管线与投机解码框架（MTP / DFlash）。
- Volta `prefill70` 注意力内核结构与 fragment 辅助函数——我们的 decode 小变体正是基于它们组合而成的。Strata 源码头文件已注明社区贡献者（包括 `project-maya` 作者 @merbanan 与 `cobra91/Strata-DualGPU#100`，详见源文件）。
- `0.2.44 → 0.2.45` 升级带来的大部分性能提升。凡是以更旧版本为基线做对比时，继承自上游 `0.2.45` 的收益我们**不计入**自己的贡献。

**本仓库的本地改动 / 整合（尽量保持小而可选）：**
1. **将本地既有的 Glimmer 补丁合并到上游 `v0.2.45`**（`engine 0.1.97`）：包含此前的本地双 V100 v6.3 FFN 张量并行 / NVLink P2P 直传 / 多卡 CUDA Graph / `kVLoad` prefill 工作，合并时保留上游回退路径（`#11431` 流水进度、`#11458` split-K 归约语义）。另含上游 PR `#8418` 的可选本地适配（`STRATA_SPLIT_PF_PER_1K_MIB`，默认关闭）。
2. **一个小型的可选 Volta decode/verify 注意力内核变体**（`k_split_attention70_v2`，位于补丁序列的 `engine/src/glimmer/glimmer_attn70_v2.cuh`）：它**把上游已有的 `prefill70` 向量化 fragment 加载与寄存器在线 softmax 辅助函数，与 split-KV decode 调度方式组合起来**，并复用 Strata 已有的 `launch_gqa_split_reduce`。通过 `GLIMMER_DECODE_ATTN_V2=1` 开启；代码中默认为 `0`，不主动开启就不会改动上游原内核路径。
3. **CUDA 12.8.1 编译兼容护栏**（`patches/v100-0245/0004-*.patch`），针对 `sm_70` 上 Glimmer 的 cuBLASLt MXFP8 / NVFP4 prefill 门控：上游 `0.2.45` 用 `CUDART_VERSION >= 12080` 开启这些路径，但其中用到的 MXFP8 和 `cuda_fp4.h` / cuBLASLt FP4 符号实际需要 **CUDA 12.9+**。因此在 CUDA 12.8.1 下直接编译未打补丁的 `v0.2.45` Glimmer 相关头文件会在编译期报错失败。补丁 `0004` 把这两处门控从 `12080` 改为 `12090`，在 CUDA 12.8 上关闭 MXFP8/NVFP4 toolkit 路径，同时完全保留 FP16 Volta 内核路径。另包含：Codex 无 `call_id` 消息的服务层兼容，以及监控面板显示微调。
4. **调优后的配置模板与 A/B 实测**（`draft-k`、`--split-layer`、`GLIMMER_KV_SPLITS_*`、Qwen4 `--prefill`），并显式披露负结果与未测的实验空格。

---

## 2. 基线与测量标准

我们尽量在每个数字旁写清基线。不同基线之间**不可混用**。

### 2.1 版本基线

| 下文使用的基线名称 | 精确含义 |
|---|---|
| **上游 0.2.45 + 本地 v6.3 基线** | 上游标签 `v0.2.45`（`233fe3b`，`engine 0.1.97`）合并本地 Glimmer v6.3 FFN-TP / NVLink / 多卡图补丁与 CUDA 12.8 编译修复，运行**原始** `k_split_attention70` 内核，并使用我们**此前本地模板的参数**（`draft-k=9`、`--split-layer 25`）。注意：`draft-k=9` 是**我们本地上一版模板的取值**，不是上游代码默认值（上游 `glimmer_engine.cu` 中 `draft_offer_k` 默认是 `15`）。 |
| **调优后（本仓库当前模板）** | 同一份代码库，开启 `GLIMMER_DECODE_ATTN_V2=1`（`k_split_attention70_v2`），`draft-k=7`，`GLIMMER_KV_SPLITS_T1=40`、`GLIMMER_KV_SPLITS_T16=40`，`--split-layer 26`（Glimmer），`--prefill 4096`（Qwen4）。 |
| `TUNING.md` 中更早的历史基线 | 本地 `0.1.96` / `v0.2.44` 引擎构建，以及 11–12 月更早的 Glimmer v6.3 里程碑版本。那些表格使用各自标注的基线名称。 |

> **仓库目录结构说明：** 本仓库内的 `src/Strata-main/` 目前仍是较早的 **`0.2.44`**（`engine 0.1.96`）源码树及历史整合脚本。`0.2.45` 的改动以 [`patches/v100-0245/`](patches/v100-0245/) 下的**补丁序列 / bundle** 形式干净交付，避免 `0.2.44` 与 `0.2.45` 源码混杂。补丁来源已核验：把补丁应用到干净的上游 `233fe3b` 上，可复现出我们实际编译和测试所用的 Git tree 哈希（`42ee37dbf92ab62efe0e0fc16d572b66a6d8674a`）。

### 2.2 硬件与软件环境

| 项目 | 本次测试所用配置 |
|---|---|
| GPU | 2 × NVIDIA Tesla V100-SXM2 16 GB（`sm_70`，NVLink 互联 + 主机 PCIe） |
| 主机 | CPU E5-2666 v3（AVX2），64 GiB 内存，Windows 10/11 x64 |
| 编译工具链 | CUDA **12.8.1**、MSVC 2022 `14.44`、CMake + Ninja、`CMAKE_CUDA_ARCHITECTURES=70` |
| Glimmer 模型与运行参数 | Muse-Glimmer 1.5 30B `IQ3_XXS` GGUF（`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`）、Q4_K DFlash 草稿模型、Q8_0 mmproj；`--kv fp16`、`--kv-swa auto`（解析为 fp16）、`--ctx 524288`、`--parallel 1`、`--host-selector 1`、`--suffix 1`、`--prefill-chunk 1536`；`GLIMMER_TP_FFN=1`、`GLIMMER_HETERO_FFN=1`、`GLIMMER_PREFILL_VLOAD=1` |
| Qwen4 模型与运行参数 | Qwen4-35B-A3B `UD-IQ4_XS`（`q4_lite` 包，`--native` trunk40，MTP 草稿），模板使用 `--kv int8` 与 `--spec 5`；编译开启 `STRATA_GEOMETRY=q4_lite`、`STRATA_PORTABLE=ON` |

### 2.3 测量规则（与已知限制）

- **冷 prefill 与缓存前缀追加严格区分：** 冷 prefill 使用带随机盐值的新提示词，或以服务端 `usage.prompt_tokens_details` 中确认 `cached_tokens=0` 为准。多轮阶梯测试若复用了前几轮 KV，我们在数字旁写明 `cached_tokens` 具体数值，绝不把追加轮标成“冷启动”。耗时采用引擎报告的 `prompt_ms` / `prompt_per_second`，不取进程墙钟时间（排除模型加载）。**全量冷 prefill**、**增量追加 prefill** 与**纯缓存命中追问**分行或分表呈现。
- **Decode：** 取引擎报告的 `predicted_per_second`，贪心解码 `temperature=0`。长上下文 A/B 请求使用 `reasoning_effort="low"`、`reasoning_budget_tokens=16`，并固定 `max_tokens`（各表单独注明）。代码改写任务中位数取 3–4 次样本（`max_tokens=384`）。
- **离群值处理：** 在本套配置上，suffix 自动机草稿偶发出现接近 100% 接受的爆发（追问轮单轮冲到 250–330 t/s）。比较稳态 decode 时，我们剔除或显式标注这类爆发样本。本机日间漂移约为 1.5–2%。
- **实际跑过的质量与一致性检查：**
  - 贪心输出 `text_sha` 一致性**在测过的 v2 decode 变体之间**验证通过（例如中文 321,826 tok 阶梯上 turn0 的 `text_sha = a5add61b6447…`、turn1 的 `d18eef5cf648…` 在所有受测 v2 变体中完全一致）。如实说明边界：早期 v1 对照行所在的 lever-sweep JSONL 日志**没有保存输出哈希字段**，所以我们只对存有哈希的记录声明哈希一致。投机解码在原理上会由目标模型逐 token 验证候选。
  - `k_split_attention70_v2` 与原内核在 60 组配置下的微基准对比：最大绝对误差 `~7e-9` 至 `2e-8`（属于浮点归约顺序与 `ex2.approx` 精度级别）。
  - 基本对话冒烟测试，以及 8083 端口上 37,468 token 的埋针检索检查（`KX-7391-DELTA-8821`，命中）。
- **没有跑过的检查：** 我们**没有**运行上游正式质量套件（如 Golden-36、454 题套件、`quant_quality.py` 或 `force_check.py gate`）。因此本仓库结果不应被解读为通过了上游正式质量认证。
- **硬件遥测限制：** 本工作站存在既有的 V100 驱动/NVML 异常（CUDA 计算正常，但 `nvidia-smi` / NVML 报 `Failed to initialize NVML: Unknown Error`），测试期间无法通过 NVML 记录 GPU 温度与功耗。所有数字请视为单机观测值，而非保证达到的目标值。

---

## 3. 基于明确基线的实测结果

本节全部行均来自上述硬件上的 `上游 0.2.45 + 本地 v6.3 基线` 代码库。

### 3.1 Glimmer 长上下文 decode 与冷 prefill

| 工作负载 | 基线配置（`v0.2.45` + 本地 v6.3） | 调优后配置 | 实测变化 |
|---|---|---|---|
| 冷代码提示，**323,296 tok**（`cached=0`） | `draft-k=9`、原注意力、`split-layer 25` | （基线参照点） | Prefill **1509.8 t/s**（214.1 s）；decode **43.0 t/s**（接受率 0.325） |
| 冷代码提示，**318,840 tok**（`cached=0`，扫描全程同一提示词字符串） | 同提示词，`draft-k=7`、decode v2、splits 40、`split-layer 25` | 同左，仅改 `--split-layer 26`（最终值） | Prefill **1510.8 → 1551.0 t/s**（**+2.65%**，211.0 s → 205.6 s）；decode **72.3 → 73.6 t/s**（+1.8%） |
| ~319K 冷代码提示，最终调优 vs `43.0 t/s` 参照点 | 上方 `draft-k=9` 基线（323,296 tok） | 最终 `draft-k=7` + decode v2 + splits 40 + `split-layer 26`（318,840 tok） | 端到端净 decode **43.0 → 73.6 t/s**（**+71.2%**；两次提示词长度相差 4,456 token，已如实注明——**这是四变量叠加的净变化，拆解见下**）；纯缓存追问 decode **72.5 t/s** |
| 中文长对话，**321,826 tok** 上下文（`max_tokens=128`，两边均固定 `draft-k=5` 做同口径比较） | v1 注意力、默认 splits：turn0 / turn1 **61.0 / 63.6 t/s** | Decode v2 + `splits T1=40,T16=40`（`draft-k=5`）：turn0 / turn1 **80.8 / 84.9 t/s** | turn0 **+32.5%**、turn1 **+33.5%**（固定 K5 下的内核+splits 对比，完整 2×2 见下）。最终模板采用 `draft-k=7`。 |
| 代码改写任务，**15,577 / 30,404 tok**（3 次样本中位数） | v1 `draft-k=5`：**~169 / 147.4 t/s**；v1 `draft-k=9`：**192.3 / 171.9 t/s** | 最终组合（`draft-k=7`、decode v2、splits 40、`split-layer 26`）：**194.8 / 176.4 t/s** | 比 v1 `draft-k=9` 快一点（+1.3% / +2.6%）；比 v1 `draft-k=5` 快约 +15% / +20%。这两个基线混了内核与 K 值两个变量，单变量对比见 §3.1.1。 |

**关于 prefill 的诚实说明：** 320K 冷 prefill 在双 V100 上仍需约 **3.4 分钟**（约 1,550 t/s）。我们通过流水均衡在 prefill 上只拿到了温和收益（+2.65%）；大幅收益集中在 decode 端。冷 320K prefill 约 **80%** 的时间（按单层耗时推算 214 s 中约 169 s）花在全局层注意力张量核计算本身，这部分我们尚未能进一步提速。

#### 3.1.1 拆解 decode 收益：把内核、splits、draft-k 与 split-layer 分开看

`draft-k` 9→7、开启 decode v2+splits 40、`split-layer` 25→26 是**四个相互耦合的变量**。为避免把整个 `43.0 → 73.6 t/s`（+71.2%）的净差全算到新内核头上，我们只报告实际跑过的受控子实验，并明确写出哪些组合**没有测过**。

**先交代 `draft-k=9` 的来历：**
它**不是**上游默认（上游 `glimmer_engine.cu` 里 `draft_offer_k` 默认是 `15`）；`9` 是我们本地上一版模板的取值，当时选它是因为 K9 在 **16K–32K 代码改写**上胜出（v1 上 `192.3 / 171.9 t/s`，优于 v1 K5 的 `~169 / 147.4 t/s`）。在同一 v1 基线上，K9 在 64K / 129K 冷代码提示的 decode 也测到 **122.5 / 128.6 t/s**（接受率 `0.465 / 0.562`）。它只是在更长、接受率更低的内容上才失配：323K 代码接受率降到 `0.325`，中文长对话接受率降到 `0.15–0.20`。因此把 K9 改为 K7，修正的是**我们旧模板在特定负载上的失配**，而不是上游默认设置的缺陷。

**A. 2×2 析因：注意力内核 × KV splits 数（固定 `draft-k=5`，`--split-layer 25` 不变）**

工作负载：中文长对话阶梯，`max_tokens=128`。服务端日志中的精确上下文/缓存构成：
- **Turn 0（`t0`）：** `prompt_tokens = 321,826`，其中 `cached_tokens = 129,132` 复用了上一档 128K 的缓存前缀（即这是**在 129K 缓存前缀上增量追加约 192.7K token 后的 decode**，不是 `cached=0` 的纯冷 prefill 后 decode）。
- **Turn 1（`t1`）：** 纯缓存追问——`prompt_tokens = 321,979`，`cached_tokens = 321,953`（**未命中增量仅 26 token**），在约 322K 上下文处测 decode。

| 注意力内核 | `GLIMMER_KV_SPLITS_T1` / `_T16` | Turn 0 decode (t/s) | Turn 0 相对 v1 默认 | Turn 1 decode (t/s) | Turn 1 相对 v1 默认 |
|---|---|---:|---:|---:|---:|
| v1（`k_split_attention70`） | 默认 / 默认 | 61.0 | — | 63.6 | — |
| v1（`k_split_attention70`） | 40 / 40 | 68.1 | **+11.64%**（仅改 splits） | 69.0 | **+8.49%**（仅改 splits） |
| v2（`k_split_attention70_v2`） | 默认 / 默认 | 79.4 | **+30.16%**（仅改内核） | 81.2 | **+27.67%**（仅改内核） |
| v2（`k_split_attention70_v2`） | 40 / 40 | 80.8 | **+32.46%**（两者同改） | 84.9 | **+33.49%**（两者同改） |

- **v2 内核的主效应：** 在默认 splits 下为 **+30.2% / +27.7%**（在 splits=40 下对比 v2 与 v1 则为 **+18.7% / +23.0%**：`68.1 → 80.8`、`69.0 → 84.9`）。
- **交互效应（两者不可简单相加）：** 提高 splits 在较慢的 v1 内核上收益明显（`61.0 → 68.1`、`63.6 → 69.0`），但内核换成 v2 后收益大幅收窄（turn0 `79.4 → 80.8` 仅 **+1.76%**，turn1 `81.2 → 84.9` 为 **+4.56%**）。当单 tile 内核计算变快后，其他开销（KV 访存带宽、草稿验证、非全局层等）在每轮关键路径中的占比上升。我们未再对剩余每轮耗时做细粒度 profiling 拆解，因此这里只报告观测到的交互现象，不把它包装成已证实的根因分解。
- **本表的输出一致性范围：** 日志中保存了哈希的 v2 变体之间 `text_sha` 完全一致（t0 为 `a5add61b6447…`，t1 为 `d18eef5cf648…`）；v1 对照行来自未记录输出哈希的早期脚本。另注意：v2 若配 `T1=40, T16=20` 会回退到 `68.0 / 72.5 t/s`——splits 数值必须在实际 KV 切分树上实测，不能想当然地认为越大越好。

**B. 固定内核路径（v2、`T1=40, T16=40`）下扫描 `draft-k`**

工作负载：**完全相同的冷代码提示词字符串**，`prompt_tokens = 318,840`，`cached_tokens = 0`，`max_tokens = 160`（追问 `max_tokens = 128`，`cached = 318,839`）。

| `draft-k` | `--split-layer` | `--prefill-chunk` | 320K 冷 decode (t/s) | 缓存追问 decode (t/s) | `draft_n`（160 个输出 token 对应的总草稿位置数） | `draft_n_accepted` |
|---|---:|---:|---:|---:|---:|---:|
| `5` | 25 | 3072* | 72.5 | 70.6 | 232 | 117 |
| **`7`（模板值）** | **25** | **1536** | **72.3** | **72.2** | **301** | **118** |
| `9` | 25 | 1536 | 64.6 | 61.2 | 368 | 125 |
| `9`（重复） | 25 | 3072 | 64.5 | 61.2 | 368 | 125 |

*\* K5 在这次扫描中只记录了 `pc3072` 的冷跑行（`72.5 t/s`），未记录 `pc1536` 的冷跑行。`--prefill-chunk` 改变的是 prefill 批大小而非 decode；实测 K9 在 `pc3072` 与 `pc1536` 下 decode 只差 0.1 t/s（`64.5` 对 `64.6`），在噪声范围内。固定 v2+splits40 后把 `draft-k` 从 9 改为 7，320K 冷代码 decode 提升为 **64.6 → 72.3 t/s（+11.92%）**（同为 `pc1536` 配对；若取 `pc3072` 则是 `64.5 → 72.3`，+12.09%）。*

**为什么这里“接受率”更低，`tokens/s` 反而更高**——这是读投机解码数据时极易误读的一点：脱离每轮需要验证多少个草稿位置去谈接受率比值（`acc_n / draft_n`：K5=0.504、K7=0.392、K9=0.340），是没有意义的。按 `轮数 ≈ out_tokens - draft_n_accepted` 估算验证轮数（假设每轮奖励 1 个目标模型 token；若最后一轮被 `max_tokens` 截断则有 ±1 轮误差）：

| `draft-k` | 160 个输出 token 估算轮数 | 每轮验证的平均草稿位置数（`draft_n / 轮数`） | 每轮平均接受的草稿 token 数（`acc_n / 轮数`） | 每轮实际提交的总 token 数（含奖励 token） |
|---|---:|---:|---:|---:|
| `5` | ~43 | 5.40 | 2.72 | ~3.72 |
| `7` | ~42 | 7.17 | 2.81 | ~3.81 |
| `9` | ~35 | 10.51 | 3.57 | ~4.57 |

*（每轮草稿位置数略大于 `draft-k`，是因为 `--suffix 1` 的 suffix 自动机草稿会在 DFlash 基础提案宽度之外额外拼接可复用位置。）*

K9 每轮实际提交的 token 数确实更多（约 4.57 对 K7 的 3.81，多约 20%），但跑得**更慢**（`64.6` 对 `72.3 t/s`）。原因在于：为了每轮多拿这约 0.76 个 token，K9 每轮要多验证 **47% 更宽的草稿批次**（`10.51` 对 `7.17` 个位置），且产出同样 160 个 token 需要起草 **多 22% 的总位置数**（`368` 对 `301`）。在约 320K 上下文长度下，每次目标模型验证都要扫过庞大的 KV 缓存，把宽度 `T` 从约 7 拉到约 10.5 所增加的单轮计算/访存开销，超过了尾部第 8～10 个草稿位置带来的额外接受收益。这也是为什么 K9 在中文文本上 `0.15–0.20` 的接受率代价格外沉重。

**C. 为什么选 K7 而不是 K5，以及 `split-layer 25 → 26` 这一步**
- **K5 与 K7 在同一 v2 路径上的比较：** 在 320K 冷代码上两者在噪声内持平（`72.5` 对 `72.3 t/s`）。但在**同一 v2 路径**实测的 **15.6K / 30.4K 代码改写**任务上，K7 明显优于 K5：**195.8 / 174.3 t/s** 对 K5 的 **171.7 / 154.6 t/s**（K7 领先 **+14.0% / +12.7%**）。（作为历史参照，旧 v1 路径上 K9 为 `192.3 / 171.9 t/s`、v1 K5 为 `~169 / 147.4 t/s`；我们把引擎路径分开标注，不把它们混成单变量结论。）因此 K7 是兼顾短中代码与 320K 长上下文的折中选择，**不是**对所有内容都普适的最优点。
- **层切分这一步（固定 K7 + v2 + splits 40）：** 在同一 318,840-token 提示词上把 `--split-layer` 从 `25` 改为 `26`，冷 prefill 从 **1510.8 → 1551.0 t/s（+2.65%）**，冷 decode 从 **72.3 → 73.6 t/s（+1.8%）**，追问 decode 从 `72.2` 到 `72.5 t/s`（+0.4%，在日间漂移范围内）。邻近扫描值：`27` 为 prefill `1507.5 t/s` / decode `72.5`；`28`（使全局层分布变成 7/6）prefill 降到 `1382.4 t/s（-8.5%）`。

**D. 没有测过的组合（显式披露缺失格）**
我们没有在 318,840-token 这条代码提示词上测过 `v1 + draft-k=7` 或 `v1 + splits40`，而 `43.0 t/s` 的 v1+K9 参照点来自 323,296-token 提示词（相差 4,456 token）。因此我们**不给出**针对代码提示词 `43.0 → 73.6` 的臆造三方线性加和分解。能够直接由测量支撑、站得住脚的结论是：
- 内核与 splits 各自的贡献，由上面固定 K5 的 2×2 析因表清晰分离（v2 内核默认 splits 下约 +28～30%，splits 在 v1 上约 +8.5～11.6%，在 v2 上剩余收益约 +1.8～4.6%）；
- 在代码提示词固定 v2+splits40 下测得的 `draft-k` 9→7 贡献（`pc1536` 下 **+11.92%**，`64.6 → 72.3`）；
- 在代码提示词固定 v2+splits40+K7 下测得的 `split-layer` 25→26 贡献（decode **+1.8%**，prefill **+2.65%**）。
我们认为这种部分析因的报告方式，比把四个耦合改动揉进一个亮眼的头条百分比更诚实。

### 3.2 Qwen4 冷 prefill（`--prefill auto` → `4096`，基于 `v0.2.45` `q4_lite` 引擎）

| 冷 prefill 长度 | `auto` (t/s) | `4096` (t/s) | 变化 |
|---|---:|---:|---:|
| 7.4K | 2466 | 3529 | **+43%** |
| 8.1K（任务提示词） | 2490 | 3119 | **+25%** |
| 16K | 3566 | 4028 | **+13%** |
| 41K | 4782 | 5183 | **+8.4%** |
| 75K | — | — | 基本不变 |
| 220K（超长提示） | 5795 | 5433 | **-6.2% 回退** |

任务 decode 保持在原来的 `225–234 t/s` 区间（未观察到回退）。模板保留 `4096` 是因为我们的常用提示大多在 100K 以下；若你主要处理 200K 以上的冷提示，建议改回 `auto`。

---

## 4. 试过但无效的方向（避免别人重复踩坑）

公开负结果和交出正收益同样重要：

- **Glimmer 的 FP8/Q8 KV cache**：已从长上下文配置中撤下；出于本负载质量与稳定性考虑保持 `--kv fp16`。（Qwen4 模板仍沿用其自身的 `--kv int8` 设置。）
- **在 320K 盲目加大 `draft-k`**：K9 适合 16–32K 代码改写，但在低接受率长上下文下很浪费（中文接受率降到 0.15–0.20）。`draft-k=7` 是折中，不是通用最优。
- **不存在的 `GLIMMER_TP_BLOCKS` 变量：** 早期我们曾测试 `GLIMMER_TP_BLOCKS=80` 并得出“负收益”结论。后来核对源码发现**这个环境变量根本不存在**——那次测试本质上是被噪声主导的安慰剂测量，结论已正式撤回。真实存在的 Volta 块数开关是 `GLIMMER_V70_BLOCKS`（且 decode v2 不依赖它）。
- **`--draft-min-prob`：** 接受率是上升了，但每轮设备到主机的概率拷贝与同步使 decode **慢了 4–13%**。
- **Prefill 每 CTA 处理 16 token 并共享 K/V fragment 的重写：** 微基准数值精度没问题，但因从共享内存重复加载 `qa` 以及尾波量化效应，在 311K 处比 `k_prefill_attention70` **慢约 33%**，未采纳。
- **把 `prefill70` 的 `kLd` 从 144 改掉：** 在向量加载微基准中，`kLd=136/152` 慢约 13%，`160` 慢约 28%。
- **内联展开 Volta `shfl.sync` 辅助调用（“v3”实验）：** CUDA 12.8 的 ptxas 在条件分支内为 `shfl.sync` 生成每 tile 约 70 个 `CALL.REL` 桩函数。消除后 SASS `CALL` 数从 74 降到 1，但：
  - Decode v3 在窄 `T` 下反而**慢了 12–22%**——因为去掉 `if (row_ok)` 判断后，非活跃 warp 被迫跑满整个 MMA tile 的无用功。
  - Prefill v3 输出**逐 bit 一致（`max_abs=0`）**，但速度**基本不变**（+1%），说明 shuffle 调用根本不是 prefill 的瓶颈。
- **在 KV 加载上试 PTX cache hint（`ld.global.cs` / `.nc` / `.cg`）：** 与编译器默认加载指令持平或略慢。

---

## 5. 仓库结构、快速开始与复现方法

### 目录说明
- `config-templates/` — 使用相对路径的可移植配置模板（`bin/strata-glimmer.exe`、`models/*.gguf`、`Strata-data/tokenizer/...`），已写入上述调优值。在未打补丁的引擎上，`GLIMMER_DECODE_ATTN_V2` 会被静默忽略（自动回退原内核），`draft-k` 与 `split-layer` 则是标准命令行参数。
- `patches/v100-0245/` — 已核验的 `0.2.45` 补丁序列、合并补丁与小体积增量 git bundle；精确 CMake 参数见 [`patches/v100-0245/README.md`](patches/v100-0245/README.md)。
- `src/Strata-main/` — 上游 `0.2.44` 源码树及本地整合脚本（`build-engine.bat` 默认使用它编译），与 `0.2.45` 补丁分开存放。
- `bench/bench_profile.py` — 可复用的冷 prefill / decode 基准脚本（自动加盐防缓存命中；支持 `--spawn` 隔离进程测试，只清理自身进程树）。
- `fix_v100_driver.bat` / `fix_v100_driver.ps1` — 可选的 Windows 驱动热绑定脚本（注意事项见下文）。
- `start-glimmer.bat`、`start-qwen4.bat`、`stop-services.bat`、`launch.py` — 本地启动脚本（依赖本地运行包目录布局，见下）。
- **详细中文专题文档：**
  - [`Strata-0245-V100调优与长上下文优化.md`](Strata-0245-V100调优与长上下文优化.md) — 完整的 0.2.45 中文报告，含根因画像、微基准、split 扫描与回滚步骤。
  - [`TUNING.md`](TUNING.md) — 累积调优笔记与历史 A/B 记录。
  - [`迁移与使用说明.md`](迁移与使用说明.md) — 跨机迁移与运行包说明。
  - [`glimmer-TP-优化总结与交接文档.md`](glimmer-TP-优化总结与交接文档.md) — 早期 Glimmer FFN TP 逐轮交接档案（过程记录，非最新参数口径）。

> **源码仓库 ≠ 自包含运行包（请勿混淆）。** 本 Git 仓库里**只有**源码、补丁、配置、脚本和文档：它**不包含**模型权重、编译好的 `.exe` 或打包好的 Python 运行时，且 `launch.py` / `start-*.bat` 默认引用运行包内的 `runtime/python`。从源码编译需要 **Visual Studio 2022（C++ 工作负载）与 CUDA 12.8**。另一方面，在本机已搭好环境的情况下运行 `export-for-migration.bat`（`export_for_migration.py`），可以导出一个约 **48 GB** 的自包含运行目录（含 `bin/`、`runtime/python/` 与模型文件），拷到另一台机器后双击 `start-glimmer.bat` / `start-qwen4.bat` 即可运行，目标机无需预装 Python、CUDA Toolkit 或 VC++ 运行库。

### 本地运行包内的常用操作（仅当你已导出或拷入完整运行包时适用）

| 操作 | 脚本 / 命令 | 默认地址 |
|---|---|---|
| 启动 Glimmer（生产） | 双击 `start-glimmer.bat` | `http://127.0.0.1:8083` |
| 启动 Qwen4（生产） | 双击 `start-qwen4.bat`（与 Glimmer 共用 8083，切换前先停旧服务） | `http://127.0.0.1:8083` |
| 停止本目录全部模型进程 | 双击 `stop-services.bat` | — |
| 离线自检（不占显存） | `runtime\python\python.exe launch.py check` | — |
| 导出约 48 GB 迁移运行包 | 双击 `export-for-migration.bat` | — |
| 从源码重编引擎（需 VS 2022 + CUDA） | `build-engine.bat glimmer` 或 `build-engine.bat qwen4-portable` | — |

**不要同时启动两套模型**：两套都会占满双卡大部分显存，先 `stop-services.bat` 停掉一套再启动另一套。

### 把 `v0.2.45` 补丁应用到上游 Strata

本仓库**不分发模型权重**。你需要自行获取 `config-templates/*.json` 中列出的模型文件，并根据自己的目录调整相对路径。

```bash
# 1. 在精确基线标签处克隆上游 Strata
git clone https://github.com/Niko1221/Strata.git strata-0245
cd strata-0245
git checkout -b v100-local-0245 v0.2.45   # 提交 233fe3b

# 2. 应用本地补丁（位于本仓库 patches/v100-0245 目录）
git apply /path/to/strata-0.2.45-v100-local-combined.patch
# 或对 0001-*.patch ... 0005-*.patch 使用 git am，保留分提交历史。
```

使用 CUDA 12.8.1 和 MSVC 2022 针对 `sm_70` 编译——精确验证过的 CMake 选项见 [`patches/v100-0245/README.md`](patches/v100-0245/README.md)：
- Glimmer 目标：`strata-glimmer`，开启 `-DSTRATA_BUILD_GLIMMER=ON`
- Qwen4 目标：`strata`，开启 `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_PORTABLE=ON`

运行前建议执行补丁 README 中列出的上游 cleanroom 检查（`tools/check_no_ggml.py --sources` 与 `tools/check_no_mmq.py`），这些检查在我们的本地构建上均已通过。

### 在你自己的机器上重扫参数（推荐）

`--split-layer` 与 `GLIMMER_KV_SPLITS_*` 这类常数依赖卡间互联（NVLink 还是 PCIe）、主机 PCIe 通道宽度/CPU 速度以及显存驻留情况。换一套双 V100 平台时，请把 `26` 和 `40` 当作起点重新实测，而不是盲抄：
1. 把编译好的二进制放到 `bin/strata-glimmer.exe`（或修改模板 `"exe"` 字段），并把 `config-templates/glimmer.json` 里的 `--model` / `--draft` / `--mmproj` / `tokenizer` 指向你的本地文件。
2. **先停掉正在运行的生产服务**（每张卡只有 16 GB 显存；`--spawn` 只检查自己的端口是否空闲，无法防止与其他已加载模型争抢显存导致 OOM）。任何时候都不要并发跑两个 GPU 测试。
3. 使用 `--spawn` 让每个变体在独立进程树中运行；覆盖参数时写成 `--set-arg=FLAG=VALUE` 形式（外层多一个 `=`，避免 `argparse` 把里面的 `--flag` 误解析成选项）：
   ```bash
   # 示例：在 64K 比较 split-layer 25 与 26（可把 lengths 换成自己的长度，如 318000）
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 65536 --samples 3 --max-tokens 128 --set-arg=--split-layer=25 --variant sp25
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 65536 --samples 3 --max-tokens 128 --set-arg=--split-layer=26 --variant sp26

   # 示例：关闭/开启 decode v2 内核对照（env 覆盖支持 KEY=VAL，__UNSET__ 表示删除该变量）
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 131072 --samples 3 --env GLIMMER_DECODE_ATTN_V2=0 --variant v1-k7
   python bench/bench_profile.py --profile glimmer --spawn --port 8095 --lengths 131072 --samples 3 --env GLIMMER_DECODE_ATTN_V2=1 --variant v2-k7
   ```
   注意：`bench_profile.py` 内置语料是 Python 源码（确定性加盐构造，防缓存命中），适合代码类 prefill/decode 基准；在中文散文或对话上的草稿接受率会不同，因此还应搭配符合你自身业务分布的提示词一起测。

### Windows V100 驱动热绑定脚本（`fix_v100_driver`，可选）

部分 Windows V100 机器在重启、驱动更新或断电硬关机后，设备管理器里显卡会变成 **“3D 视频控制器”** 或报 **Code 10**。`fix_v100_driver.ps1`（通过右键 `fix_v100_driver.bat` → **以管理员身份运行**启动）**不会下载或修改驱动文件**：它在 `C:\Windows\System32\DriverStore\FileRepository` 下寻找已存在的最新 `nv_dispwi.inf_amd64_*` 目录，执行 `pnputil.exe /add-driver ... /install` 和 `pnputil.exe /scan-devices`，把该 INF 重新绑定到 `VEN_10DE` 的 PCI 设备上。前提是 Driver Store 里已经有驱动包（没有的话需先用官方安装包装一次驱动）。

- **建议只在纯 V100 计算节点上使用。** 脚本按厂商 ID `VEN_10DE` 匹配所有 NVIDIA PCI 设备；如果你的机器同时插有正在正常输出画面的 GeForce 桌面显卡，请先通读 `fix_v100_driver.ps1` 并评估风险再运行，因为绑定 `nv_dispwi.inf` 可能影响 NVIDIA 显示设备的驱动绑定。
- 我们自己的原则：**没有必要时不要运行它**；更不要把它当成整机硬重启（`Kernel-Power 41`）的解药——本机遇到的硬重启指向供电/散热/硬件层面，超出本仓库范围。

### 不重新编译即可回滚本地改动
- 关闭 decode 注意力 v2：把 `config-templates/glimmer.json` 中 `GLIMMER_DECODE_ATTN_V2` 改为 `"0"`（或删除该项）。
- 恢复原层切分与草稿深度：`--split-layer` 改回 `"25"`，`--draft-k` 改回 `"5"`（短代码任务也可改回 `"9"`）。
- 恢复 Qwen4 prefill 策略：`--prefill` 改回 `"auto"`。

---

## 6. 适用范围与局限性

- **硬件范围：** 实测**只覆盖** Windows 上的 **2 × Tesla V100-SXM2 16 GB（`sm_70`，带 NVLink）**。单卡 V100、无 NVLink 的 PCIe 双卡、4/6 卡平台以及 Linux，本仓库均**没有实测数据**。
- **互联与拓扑为什么关键（架构层面的说明）：** 上游 Strata 常规的多卡 Glimmer 方案是层切分（`--split-layer`）。在层切分调度中，连续层块分别放在两张卡上，跨卡传输的主要是层块边界激活（外加少量草稿张量），每 token 跨卡通信量不大，因此对互联带宽相对不敏感，在普通 PCIe 多卡主机上就能很好工作。我们本地的 Glimmer v6.3 路径则启用了 **FFN 张量并行**（`GLIMMER_TP_FFN=1`），把 FFN 矩阵切到两张卡上，并在**每个 FFN 层**（52 层）交换部分结果。这种通信模式重得多，也正是它在 SXM2 NVLink P2P 下收益明显的原因——同样意味着把这套 FFN TP 配置照搬到没有 NVLink 的纯 PCIe 底板上，未必能复现我们的数字。这是不同取舍，不是对上游方案的批评：层切分是更通用、适用面更广的设计；这里的 FFN TP 则是面向 NVLink 双卡特定场景的小众选择。如果你的机器是纯 PCIe 互联或卡数更多，上游 layer-split 路径（或面向那些拓扑设计的其他引擎）会是更自然的起点。
- **模型范围：** 这里只调优并实测了 Muse-Glimmer 1.5 30B（`IQ3_XXS`）和 Qwen4-35B-A3B（`UD-IQ4_XS`）。**本仓库**的基准测试目前尚未纳入 NemoChonk 或其他模型族的数据，也不声称我们的调优数值可直接迁移到它们。模型覆盖面刻意保持窄；对其他模型真正可复用的部分是测量纪律、负结果记录，以及 Volta 注意力内核本身。
- **补丁维护与上游演进速度：** 这批补丁钉在上游 `v0.2.45`（`233fe3b`）上。Strata 迭代很快（例如几周内连发 `0.2.42 → 0.2.44 → 0.2.45`）。其中小项（参数模板、CUDA 12.8 门控修复、decode 注意力 v2）移植成本低，会腐坏得慢一些；而体量大得多的历史 Glimmer v6.3 FFN TP 合并补丁自然会随时间老化。我们尽量把本地内核做成可选、小体量，以便快速跟随上游；**一旦上游原生实现了等价或更好的功能，请优先使用上游。**
- **显存占用：** 在 Solo 配置下，Glimmer 启动时会按 `--ctx 524288` 一次性预分配全局 FP16 KV。使用你自选的 split 与 FFN 放置方案时，请确认两张 16 GB 卡都有足够空闲显存。

---

## 7. 致谢

- **[Strata](https://github.com/Niko1221/Strata)，作者 Niko1221 及 Strata 贡献者们。** 一切都始于他们的引擎、服务端和 MIT 开源代码。如果你觉得 Strata 有用，请给上游点星，或直接考虑[赞助上游](https://github.com/sponsors/Niko1221)。
- 整合或参考的上游/社区工作：上游 PR `#8418`（可选 `STRATA_SPLIT_PF_PER_1K_MIB`）、`#11431` 与 `#11458`（本地合并时遵循了它们的流水与 split-K 语义），以及源码头文件中标注的 Volta `prefill70` 出处（`project-maya` 作者 @merbanan、`cobra91/Strata-DualGPU#100`）。
- 配置中引用的 Muse-Glimmer 与 Qwen 模型权重的作者及量化发布者（模型权重不随本仓库分发）。
- 在方案设想和仓库基线/表述的外部评审中，我们参考了 DeepSeek 等 AI 助手提出的待核查建议；每条建议都经过对照源码与实测日志的独立核验，只保留有测量依据的部分。文中所列的一切失误、未测空格与负结果，都由我们自己如实承担和报告。

欢迎纠错、欢迎其他双 V100 用户提交可复现的基准报告（尤其是发现我们的参数在纯 PCIe 或不同 CPU 平台上效果变差的报告），也欢迎 PR。开源项目长久的价值，来自跨机器不断累积、可复现且可证伪的测量——远比一台机器上跑出一张漂亮的截图更重要。

---

## License（许可证）

本衍生作品按与上游 Strata 相同的 **MIT License** 发布。上游版权声明（`Copyright (c) 2026 Niko1221 and the Strata contributors`）完整保留在 [`LICENSE`](LICENSE) 中。另行获取的模型权重仍受其各自的许可证约束。

---

个人的一小步，微不足道。每个人的一小步，向天问道。
