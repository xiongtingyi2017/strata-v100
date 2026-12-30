# 双 Tesla V100 推理调优指南：Muse-Glimmer 与 Qwen4（思路、实测、死路与脚本）

> 本文整理在 **2× NVIDIA Tesla V100-SXM2-16GB（NVLink 底板直联 + 主机 PCIe 3.0 x8×2）** 上，对 **Muse-Glimmer 1.5 30B IQ3_XXS**（Strata 定制引擎 v6.3）与 **Qwen4-35B-A3B UD-IQ4_XS**（官方 Strata `engine 0.1.96`）所做优化的**方法论、已落地配置、真实收益数据、已证伪的弯路，以及可直接复用的基准测试脚本**。
>
> 所有改动遵循上游 **opt-in** 原则：新 kernel / 新路径在源码中默认关闭（或保持上游默认值），由配置文件 `"env"` 显式开启，并如实标注数值精度性质（逐 bit 等价 / FP32 求和顺序级 / FP16 缓冲级）。

---

## 0. 实验基线硬件与软件环境

| 项目 | 配置 |
|---|---|
| GPU | 2 × Tesla V100-SXM2-16GB（compute capability **7.0**，Volta；有 FP16 Tensor Core，**无 INT8 Tensor Core / 无原生 `cp.async`**） |
| 互联拓扑 | 卡间 **NVLink 底板直联**；主机到双卡为 **PCIe 3.0 x8 + x8**（SFF-8654 8654i 连线） |
| 系统内存 | 64 GiB（Qwen4 的 PLE 表常驻内存 `--ple-io ram` 约需 11 GiB） |
| 编译工具链 | CUDA 12.8，MSVC `/MT`（Qwen4 静态运行时），Ninja + CMake |
| 引擎版本 | Glimmer 定制分支 **v6.3**（`bin/strata-glimmer.exe`）；Qwen4 官方源码 **v0.2.44（engine 0.1.96）** 本地编译（`bin/strata.exe`） |
| 生产配置模板 | [`config-templates/glimmer.json`](config-templates/glimmer.json) / [`config-templates/qwen4.json`](config-templates/qwen4.json) |

**Volta 架构先验（决定了很多旋钮在 V100 上的生死）**：
- Volta 的整数点积走 **CUDA Core `__dp4a`**（约 31 TOPS/卡），而 FP16 Tensor Core 走 HMMA/WMMA（`m16n16k16` WMMA 封装实测纯寄存器峰值约 **105~106 TFLOPS/卡**）。因此在 V100 上，把低比特权重反量化到 FP16 走 Tensor Core 往往比硬磕 int8 点积更有空间。
- 任何依赖 `cp.async`（异步全局→共享内存拷贝）的 sm_80+ kernel（例如部分 GDN 分块扫描、两遍法 QSA 选块核）在 Volta 上**编译期或运行期直接拒绝**，调对应 env 纯属浪费时间。

---

## 1. 通用调优方法论（血泪沉淀的 8 条规则）

### 1.1 Profiling 必须全层扫描，禁止单层采样
层间异质性（混精量化、条件分支、KV cache 状态、加载期打包失败静默回退）是慢路径 bug 的温床。

- **真实教训**：Glimmer 草稿模型里有 4 个矩阵回退成了 Q6_K 慢路径，恰好分布在**第 2、4 层**；只打印第 0 层（恰好全是正常的 packed Q4_K）时“一切正常”，导致多绕一整轮排查。
- **固化工具 1：全层权重精度直方图（默认开启，无需开关）**。引擎加载完权重即打印全层 GGUF 原始量化类型与 Volta 快路径打包计数：
  ```text
  [glimmer] draft all-layer GGUF qtype histogram: Q4_K:41 Q6_K:4 (total=45) | loaded: packed=45 unpacked=0
  [glimmer] target all-layer GGUF qtype histogram: ... | owner mats packed=... unpacked=0 ffn_tp_layers=52 ...
  ```
  判读：`unpacked` 或 `unpacked qtypes: ...` 不为 0 时，优先查这些矩阵为何被加载期保护逻辑跳过打包（膨胀倍数闸、元素上限闸、`load_kv_stacked_or_split` 手工拼接绕过分支等）。
- **固化工具 2：双卡 CUDA Graph 节点按层分组签名审计**：
  设置 `GLIMMER_GRAPH_NODE_AUDIT=1` 启动（默认关、平时零开销），首次图捕获完成后自动按“结构签名”（`gridDim/blockDim/sharedMemBytes`，**不含 `kp.func`**——不同量化类型的模板实例函数指针不同，纳入函数指针会造成满屏误报）把节点聚类，输出 `[graph-audit] ... classes=K sizes=[...]`，对比少数派组是否出现**突变小组**。注意目标模型存在合法混精差异（如 4 层 Q4_K 小矩阵），不要求只有 1 类。
- **避坑**：旧 `.dec-diag` 逐层 event 计时在双卡下已损坏（在 dev-0 上下文创建的 event 录到 dev-1 stream，触发 `invalid resource handle` 并强制关闭双卡图），不要使用。图内计时请用 `GLIMMER_PROFILE=1`（打印 `avg_draft / avg_target / avg_taps`）或在同一 stream 上写 `%globaltimer` 到本卡显存的临时探针（测完删净）。

### 1.2 改 kernel 前先区分“纯 GPU 时间”和“请求墙钟时间”
- Qwen4 自带 **27 阶段 prefill 计时**：设 `"STRATA_PREFILL_TIMING": "1"`（或环境变量）后，引擎日志会打印每次 prompt 的阶段明细：
  ```text
  strata prefill timing: 56246 tokens, GPU timeline 8431 ms, wall 8553 ms, host staging ...:
    gemm gate/up 1642 (19.5%) qsa attn 1226 (14.5%) ... (未归类的间隙只有 2 ms)
  ```
  阶段包含 `gemm gate/up`、`gemm down`、`dequant`、`wait copy`（等专家跨卡/PCIe 拷贝）、`qsa select`（稀疏索引选块）、`qsa attn`、`gdn recurrence`、`hc write` 等。
- 引擎内置事件追踪：设 `"STRATA_TRACE": "1"`，打印 `r0 / prompt start / lent ... / prompt chunk ... / read ... tokens (batched) in X ms / refill start / refilled N slots ... in Y ms / prompt done` 的精确相对毫秒。
- **典型发现**：Qwen4 在 18.8 万 token 冷 prefill 上纯 GPU 时间线已达 **~6200 t/s**，但 API 端到端只有 ~5500 t/s——差的约 1.2 秒花在请求准备（~150ms）和预填结束后**把借出的 1712 个专家缓存槽位（每卡约 2.7 GiB）重新装回显存的 `refill`（~890 ms）**上。没有这个拆解，盲目去调 GEMM kernel 只会事倍功半。

### 1.3 冷 Prefill 基准的三个卫生条件
1. **防前缀缓存命中**：聊天模板本身有固定头部（约 100~150 tokens），会被 prefix cache 复用。在**用户正文最开头**拼接随机 `CACHE_BUSTER` 字符串（每次请求唯一），保证正文 0 复用，并在结果里核对 `usage.prompt_tokens_details.cached_tokens`（允许等于模板头部那百来个 token，不应上千）。
2. **MoE 基准不能用重复单词凑 token**：重复同一个词会让 Router 把所有 token 路由到极少数专家，专家缓存命中率与 GEMM tile 形态完全失真。本仓库脚本从 Python 标准库/源码目录抽取数万行真实代码，固定随机种子洗牌后截取，路由分布接近真实代码库 prompt。
3. **非破坏性与进程清理**：测隔离变体时起独立 server 子进程，结束时用 `psutil` 只杀**本次 `Popen` 句柄的 `proc.children(recursive=True)` + `proc` 自身**，绝不用全局 `taskkill /IM python.exe` 或未经路径过滤的 `wmic` 批量杀进程。

### 1.4 统计纪律：交错顺序 + 多样本中位数 + 全新进程
- V100 显存频率/温度漂移、Windows 页面缓存与专家缓存冷热度会造成 ±2~5% 漂移。
- **短变体（<3% 预期收益）必须用 ABBA（A1→B1→B2→A2）或 ABCCBA（A1→B1→C1→C2→B2→A2）交错**，每个格子 ≥3~4 个样本取**中位数**；A1 和 B1 都尽量是全新进程（冷缓存、冷 expert 路由热度）。
- 本项目中 `STREAM_MIN=1024` 首轮 28K 测出 +3.7%，放到同轮 3 样本终验 + R16 组合中确认到了 +6.4%~+8.1%——单跑两轮时间分离的数据不可靠。

### 1.5 先看源码里的宏开关与 compute capability 闸，再写 benchmark
不要只看注释就测一个 env——很多环境变量有硬编码宏或架构闸：
- `STRATA_PA_FAST`：在 `qsa_prompt_attn.cu` 的 HIP 分支里，CUDA 下无效。
- `STRATA_PATTN_SM60`：只接受 `sm_6x`，在 Volta `sm_70` 上直接拒绝（只编了 Pascal 专用路径）。
- `STRATA_GDN_CHUNKED` / `STRATA_GDN_TC`：硬检查 `cc >= 8`（依赖 `cp.async`），Volta 上跑不起来。
- `STRATA_GDN_REC_WARP=2`：相反，这是 **`cc == 7.0`（仅 Volta）专用**的 4 累加器链拆分递推核，Turing/sm_80+ 反而用不了。

### 1.6 数据驻留 GPU，跨卡走 NVLink，绝不绕 PCIe/主机中转
双卡 decode 中任何“D2H 回主机内存 → CPU 处理/标记 → H2D 到另一张卡”的往返都要经慢速 PCIe（本机 x8）并引入同步气泡。原则：
- 层间激活交接、草稿 tap 张量、草稿输出的 token id 全部在两张 GPU 之间经 **NVLink P2P/UVA 直传**，CPU 最多只保留一次极小的 pinned 64B 结果读取用于接受率判断与流式输出。
- **CUDA Graph 捕获细节**：流捕获期间 **`cudaMemcpyPeerAsync` 会被拒绝**（`operation not permitted when stream is capturing`）；改用 `cudaMemcpyAsync(..., cudaMemcpyDefault, stream)`——底层同样走 NVLink P2P DMA，但可以正常图捕获。
- 跨设备 CUDA event 必须在**对应设备上下文创建并销毁**（用 `CudaEventGuard` RAII），严禁一个全局 event 跨 dev-0/dev-1 混用。

### 1.7 显式命名精度语义，关键路径做逐 bit / 埋针回归
把优化分为三级并在文档和提交说明中写清楚：
- **逐 bit 等价**：纯数据通路/指令调度优化（如 Glimmer `kVLoad`、免 barrier 对照核）。跑 `temperature=0` 同 prompt 输出逐字符 diff + 长上下文埋针检索验证。
- **FP32 求和顺序级**：如 GDN 链拆分（改变部分和分组顺序，误差约 1e-6 级，与 4bit 量化误差差 3~4 个数量级）。跑输出语义一致性检查。
- **缓冲精度级**：如 Qwen4 `STRATA_PF_R16=1`（预填专用残差存为 `R*0.25` 缩放 FP16，仅存在于 prefill 工作区，decode 路径完全不读它）。报告里明确说明，并给出关闭开关（回退到原路径的 env 写法）。

### 1.8 区分“对 8K 好”与“对 200K 好”，拒绝顾此失彼的伪优化
小模型或小 chunk 常常靠“减小缓冲/减少固定开销”让 8K 数字暴涨，但牺牲长上下文专家缓存或流水效率。必须同时报告 **8K / 28K / 56K / 116K / 188K** 多档位曲线和紧随 prefill 的 decode 速度，再决定是否进默认模板。

---

## 2. Glimmer（Muse-Glimmer 1.5 30B IQ3_XXS）调优全景

模型特征：**稠密 30B**（每层全参数激活，不像 MoE 只激活 3B），52 层（`SSSG` 模式：39 个窗口 2048 的 SWA 滑窗层 + 13 个 `l%4==3` 的全局注意力层），使用 DFlash 草稿模型投机解码。

### 2.1 核心优化路线与实测收益

#### A. Decode：只切 FFN 的张量并行（FFN-only TP）+ 纯 NVLink P2P + 双卡 CUDA Graph
- **为什么只做 FFN TP 而不做全量 TP**：Attention 的 QKV / WO 全切（`GLIMMER_TP=1`）每层需要 3 次跨卡同步往返和更多分片 kernel 发射（52 层小 GEMV 切得更碎）。实测全量 TP 单轮 target 时间从 27.4ms 涨到 33.4~34ms，short 从 76.3 掉到 68.3 t/s、prefill 掉到 ~2000 t/s——**已撤回代码**。只把 FFN（权重最大的部分，52/52 层）切开，跨卡交换用融合归约，配合 `--split-layer 25` 的层切分流水。
- **KV/量化打包路径补全（去掉慢速回退）**：
  - 放开 `pack_sb` 对 **Q2_0 → `kQ8`** 打包的体积膨胀保护（Q2_0 打包后膨胀 ~3.78x，原来被 >1.5x 保护误杀），让 FFN TP 52/52 层全部覆盖；
  - 修复 `load_kv_stacked_or_split`（Q8_0 K/V 手工拼接绕过了 `load_mat` 打包）和草稿 `df_fc.weight`（K=33280、N=6656 的 Q4_K 被元素上限闸挡住）；
  - 草稿 4 个 `Q6_K` 层按精度重打包进快路径（见 1.1 节的教训）。最终目标属主矩阵日志 `owner mats packed=208 unpacked=0`。
- **投机与后缀策略**：`--draft-k 5`（K4/K6 实测均不如 K5）；关闭 Wide-32/64 suffix（`GLIMMER_SUFFIX_WIDE=0`——W=64 suffix 会走 T>16 预填充 GEMM，每轮 244~258ms 却只平均接受约 5 个 token，严重倒亏；保留 ≤16 窄 suffix）。
- **纯 NVLink 数据通路**：第 25 层交接改为 `cudaMemcpyAsync(..., cudaMemcpyDefault)` 直传（去掉原来的 `h_stage_res` 主机内存中转）；草稿 tap 由源 `w.stream` 直接 `cudaMemcpy2DAsync` 写到目标卡 `tw.taps`（少一跳 `w.tap_stage`）；FFN TP 对端 kernel 直接 **UVA P2P 读属主的 `x_norm`**（每层 0.219 → 0.196 ms）；草稿 token 从 GPU1 直接 D2D 写入 GPU0 目标 token 缓冲；嵌入表在 GPU0 显存另存一份副本（注意：原 `d_emb_table` 是 `cudaHostRegister` 的**映射主机内存**，跨卡读它会走 PCIe！），供 `graph_draft` 在 GPU 上 gather。
- **双卡 CUDA Graph**（`GLIMMER_MULTI_GRAPH` 默认开）：此前 `model.num_gpus == 1` 限制导致双卡 target forward 每轮由 CPU 发射上千次 kernel（~13~26ms 发射开销）。开启后覆盖贪心解码；非贪心采样（`temperature>0`）自动回退 eager，同样正常。

**Glimmer 生产关键参数与 env**（`config-templates/glimmer.json`）：
- 参数：`--gpus 2 --split-layer 25 --draft-k 5 --suffix 1 --host-selector 1 --ctx 524288 --kv fp16 --kv-swa auto --prefill-chunk 1536 --parallel 1`（`--kv q8_0` 实测已证伪，保持 `fp16`）。
- `env`：
  ```json
  {
    "GLIMMER_TP_FFN": "1",
    "GLIMMER_SUFFIX_WIDE": "0",
    "GLIMMER_HETERO_FFN": "1",
    "GLIMMER_PREFILL_VLOAD": "1"
  }
  ```
  其中 `GLIMMER_HETERO_FFN=1` 为混精 `gate+up` 异构单发射融合（`tiles70::block_hetero2`）。

**实测速度演进**（详见 [`glimmer-TP-优化总结与交接文档.md`](glimmer-TP-优化总结与交接文档.md) 顶部汇总表与 0.14.1 节）：
- 相对同引擎最初干净默认基线（默认 `draft-k 8`，已修复早期 NaN/乱码问题）：short decode 从 **52.9** 提升至 **~81.7 t/s**（约 +54%），代码 decode 从 **58.0** 提升至 **~89.8 t/s**（384-token 代码段约 102 t/s，真实定点编辑任务达 **231.9~234 t/s**，草稿接受 1354/1801），16K 上下文 decode 从 **~109.4** 提升至 **~230~235.6 t/s**，32K prefill **~2460 t/s**。相对最初基线，中期 v3 版本即实现 short +42.7%、16K decode +84.5%、code +38.9%，且输出与干净基线 100% 逐字符一致。相比同双卡 NVFP4 版本，IQ3_XXS 在本机综合质量与速度更优，选为最终方案。

#### B. Prefill v6.3：针对 200K 长上下文的 `k_prefill_attention70` `kVLoad` 内核
- **瓶颈定位（全 52 层分段计时）**：200K 级 prefill 中，非注意力的线性投影/FFN 耗时随深度**恒定约 496 ms/1536 chunk**（有效算力 ~74.7 TFLOPS/卡，已近 Volta dequant+GEMM 实用上限）；唯一线性膨胀的是 **13 个全局层（`L%4==3`）的注意力**——在深度 204K 处，GPU0 的 `attn` 占 chunk 时间 **56%**。
- **微基准证伪的方向**：不是 HBM 带宽瓶颈（把 KV 工作集压到 4 MiB 全命中 6MB L2 后，kernel 时间变化 **<0.6%**）；强压寄存器升 occupancy 会触发栈溢出反而掉到 0.13~0.96x。瓶颈在 **SMEM/L1 数据通路**：标准 `wmma::load_matrix_sync` 在 QK 循环里只有 **64.35 TFLOPS**，换自定义向量 fragment 加载升到 **75.11 TFLOPS（+16.7%）**。
- **落地改动（cleanroom，源码 `glimmer_prefill70.cuh` 中 `k_prefill_attention70<kQ8, kVLoad>`）**：
  1. 先用探针打印 CUDA 12.8 `sm_70` `wmma` fragment 的真实 lane↔元素索引，再用对齐的 `int4`（LDS.128）/ `uint2`（LDS.64）做自定义向量加载，绕开 `load_matrix_sync` 的保守访存序列；
  2. 用 **P 矩阵寄存器双候选 shuffle（`load_p_shfl`）** 替代“softmax 结果写私有 SMEM `s_p` → `__syncwarp()` → `load_matrix_sync` 读回”：利用 Volta `accumulator` 到 `matrix_a` 的双射关系，提前打包两份候选 half2，在目标 lane 本地按 `lane&2` 选择，**完全不读写 `s_p` 并省掉两处 `__syncwarp()`**（K/V 双缓冲外层 `__syncthreads()` 保留）；
  3. softmax 用 `ex2.approx.ftz`。
  - 踩坑记录：shuffle 打包时不能用源 lane 的 `lane&2` 预选寄存器对（目标行 bit1 在源 lane 上未知），必须传双候选给目标 lane 自选。
- **收益与正确性**：源码默认 `kVLoad=false`（opt-in），生产用 `"GLIMMER_PREFILL_VLOAD": "1"` 开启。干净 ABBA（全新进程冷缓存）：**22.74 万 token 冷 prefill 130.45s → 125.64s（吞吐 +3.83%，1742.9 → 1810.1 t/s）**，68K +1.63%，38.9K +1.06%；与 v6.2 **数学逐 bit 等价**，22 万 token 三埋针+口令输出 100% 逐字一致，4 个模板实例 0 栈溢出。把 env 改为 `"0"` 无需重编译即可切回 v6.2 注意力。

---

## 3. Qwen4-35B-A3B（UD-IQ4_XS，MoE + MTP 投机）调优全景

模型特征：35B 总参 / ~3B 激活的 MoE（40 个 MoE 层、256 专家路由 + 共享专家），混合 GDN 线性注意力与 QSA 稀疏全注意力（4 流超连接 HC 残差），外挂 MTP 草稿层。

### 3.1 引擎升级：0.1.79 → 0.1.96（`STRATA_PORTABLE=ON` 可移植编译）
- **提速出处核查**：官方 Qwen4 大提速在 **v0.2.37（engine 0.1.89）**（Volta 专属调优、4P+8C FP16 HMMA 分组专家核、V100 Xid 8 / Xid 31 稳定性修复）；别和官方宣传里 Muse-Glimmer 的 DFlash-2 4x、NemoChonk 的 38.5→41.3 t/s 混淆。本机从本地 `v0.2.44` 源码编出 **engine 0.1.96**（`STRATA_GEOMETRY=q4_lite`、`STRATA_PORTABLE=ON`、`STRATA_Q4S=ON`、`CMAKE_CUDA_ARCHITECTURES=70`、`STRATA_OWN_CPU_QUANT=OFF`），其中 `STRATA_PORTABLE=ON` 关闭 `-march=native`、锁定 **AVX2+FMA+F16C+BMI2** 基线，避免换到老 CPU 服务器报 SIGILL，且静态 MSVC 只依赖 `cudart/cublas/cublasLt` 与系统 DLL。
- **可复现编译**：根目录运行 `build-engine.bat qwen4-portable`（Glimmer 为 `build-engine.bat glimmer`），自动 cmake 配置、`-j 12` 编译并复制到 `bin\`。
- **ABCCBA 实测 decode**（A1→B1→C1→C2→B2→A2 交错，4 样本中位数，MTP `--spec 5 --spec-min-p 0.5`，`--kv int8`，`--layer-split 20`）：

| 负载 | 旧 0.1.79 + 原 env | 新 0.1.96 + 原 env | 新 0.1.96 + 零 env | 提升（新原 env vs 旧） |
|---|---:|---:|---:|---:|
| 短对话 decode | 167.0 t/s | **180.65 t/s** | 179.8 t/s | **+8.2%** |
| 代码 decode | 269.95 t/s | **273.55 t/s** | 271.8 t/s | **+1.3%** |
| 8K 上下文 decode | 189.25 t/s | **194.85 t/s** | 191.65 t/s | **+3.0%** |

- **投机接受阈值**：`--spec 5`（每窗口最多 5 草稿 token）配 `--spec-min-p 0.5`（草稿置信度低于 0.5 直接截断，不浪费验证算力）——对 MoE + Q4 量化权重尤其重要，因为 i-quant 验证单 token 的解码开销比稠密权重更高。
- 模板中保留的 decode/prefill 基础 env（原样实测优于零 env）：`STRATA_PF_WMMA=1`、`STRATA_SM70_PERF=1`、`STRATA_SELECT_SIMT=1`、`STRATA_PF_WMMA_LEAN=1`、`STRATA_PREFILL_PROMOTE=2048`、`STRATA_SPLIT_MTP_BATCH=1` 等（完整列表见 [`config-templates/qwen4.json`](config-templates/qwen4.json)）。

### 3.2 冷 Prefill：从瓶颈拆解到最终 3 项 env 优化

#### 第一步：用 27 阶段计时定位 188K 长上下文画像
在 `cached_tokens=0` 的 18.8 万 token 冷 prompt 下（单 stage GPU 时间线 ~30.3s，纯 GPU 吞吐 ~6200 t/s）：
- **MoE 专家相关** ~33.4%（`gemm gate/up` 18.0% + `gemm down` 8.7% + dequant/copy/combine ~6.7%）；
- **QSA 稀疏注意力系列** ~26.3%（`qsa attn` 14.2% + **`qsa select` 索引选块 9.4%** + `qsa proj` 2.1%）。注意 `qsa select` 随上下文**超线性增长**（28K 时 82ms → 56K 时 280ms → 188K 时 2858 ms）；
- **GDN 线性注意力** ~17.1%；**超连接 HC 读写** ~14.3%。
- 端到端 `prompt_per_second`（如 28K 约 4100~4290 t/s）比纯 GPU 速率低，主要差在每次请求后 **~890 ms 的专家槽位回填 `refill`** 和 ~150 ms 请求准备。

#### 第二步：已证伪 / 未采纳的 prefill 方向（避免重复踩坑）
| 尝试 | 实测结果（对比同轮基线） | 放弃原因 |
|---|---|---|
| `--prefill auto:16384`（16K 大 chunk） | 28K 掉到 3663 t/s（基线 4149，约 -12%），decode 也降 | 双卡层切分是两级流水，chunk 太大导致只有 2 个 chunk 时填排管道占大部分时间 |
| `--no-prefill-borrow`（预填缓冲常驻、不借专家槽位） | 8K 从 2389 涨到 3543 t/s（+48%），但 56K 掉到 4424 t/s（-12%），decode 掉到 ~135 t/s（-11%） | 预填永久占用约 2.7 GiB/卡，挤占专家缓存导致 `gemm gate/up` 与 `dequant` 耗时翻倍。得不偿失 |
| 固定 `--prefill 4096` / `3072` / `2048` 小 chunk | 4K chunk 在 28K 达 **4882 t/s（+16.8%）**、7.2K +40%，但 188K 掉到 5262 t/s（基线 5461，-3.6%）；3K/2K 在 116K/188K 掉 6%~21% | 借用槽位少了确实让回填从 890ms 降到 ~250ms；但超过 ~12 万 token 后，每 token 分摊的专家 GEMM tile 变小（`moe_gemm` 从 8112ms 涨到 10177ms），专家流式趟数也变多。**适合纯短中 prompt 场景，不适合 200K 主力** |
| `STRATA_EXPERT_I8=0` + `STRATA_PF_WMMA=1` | 2377 / 4142 / 5001 t/s（与基线 2389 / 4149 / 5048 持平） | 基线的快核已经等价高效（`gemm gate/up` 数字完全相同） |
| 再叠加 `STRATA_PREFILL_MMQ=0`（纯 FP16 反量化+cuBLAS 回退） | 28K 掉到 ~3347 t/s（-20%），`dequant` 从 160ms 涨到 1012ms | 每次预填重复反量化大块权重成 FP16，开销远大于 GEMM 收益 |
| `--prefill-pipe 0`（关均匀切 chunk） | 与 `pipe 1` 无显著差异 | 原模板 `STRATA_PREFILL_STREAM_MIN=4096` 卡住了 `pipe 1` 的 `尾块 >= stream_all_min` 触发条件，改回 1024 后 `pipe 1` 才真正发挥作用 |

#### 第三步：采纳的 3 项 prefill env（已写入 `config-templates/qwen4.json`）
```json
"STRATA_PREFILL_STREAM_MIN": "1024",
"STRATA_PF_R16": "1",
"STRATA_GDN_REC_WARP": "2"
```
- **`STREAM_MIN` 4096 → 1024**：让 1024~4095 的尾巴走流式全量专家预取（`stream_all`）而非 8 槽慢速 staging（实测 3588 token 尾巴原先 `wait copy` 占比高达 20%），并解除 `pipe=1` 均匀切分的阻塞。
- **`PF_R16=1`**：预填缓冲内的超连接残差 R 以 `R*0.25` 缩放 FP16 存放（零额外显存，复用 `m.R` 下半区，跨层在首尾各转换一次），`hc write` 阶段耗时直接减半（56K 从 401ms → 186ms）。
- **`GDN_REC_WARP=2`**：Volta 专用 4 累加器链拆分递推核，打破 32 步依赖 FFMA 链的延迟下限，递推 kernel 自身快约 6~9%。

**纯净终验结果**（不开 `STRATA_PREFILL_TIMING`/`STRATA_TRACE` 等诊断开销，全新进程、正文 `cached=0` 冷 prefill，2 样本中位数）：

| 冷 prefill 长度（真实 token 数） | 改前模板 | 新默认模板（3 env） | 提升 |
|---|---:|---:|---:|
| ~2.8 万 tokens | 4292.4 t/s | **4641.8 t/s** | **+8.06%** |
| ~11.6 万 tokens | 5496.6 t/s | **5725.2 t/s** | **+4.14%** |
| ~18.8 万 tokens | 5561.3 t/s | **5811.6 t/s** | **+4.51%** |

- decode 实测无回退（新配置 171.2/167.9 t/s vs 原配置 168.6/168.6 t/s）。
- 精度与回退：只开前两项（`STREAM_MIN=1024` + `PF_R16=1`，不开 `GDN_REC_WARP`）时固定探针贪心输出与基线**逐字一致**；三项全开输出语义一致（GDN 求和顺序级差异）。若需严格逐 bit 一致，将 `STRATA_PF_R16` 改为 `"0"`（或删掉）并删掉 `"STRATA_GDN_REC_WARP"` 即可，保留 `STREAM_MIN=1024` 仍有约一半以上收益。

---

## 4. 复现与 A/B 测试脚本

### 4.1 生产一键脚本（根目录）
| 脚本 / 文件 | 作用 |
|---|---|
| `start-glimmer.bat` | 启动 Glimmer 生产配置（端口 8083，自动开浏览器，端口与 `--port` 可在脚本内调整） |
| `start-qwen4.bat` | 启动 Qwen4 生产配置（与 Glimmer 统一端口 8083，切换前先停旧服务；自动加载本指南 3.2 节的新 prefill env） |
| `stop-services.bat` | 用包内 `psutil` 精确停掉**本目录** `bin/` 和便携 Python 下的模型相关进程（约 3 秒清零，不误杀其他目录程序，不依赖 PowerShell `taskkill` 或 `PATHEXT`） |
| `launch.py` | 统一启动器：按当前文件夹自动从 `config-templates/` 生成绝对路径 JSON；按物理内存自动缩放 Qwen4 KV 内存缓存槽位；`python launch.py check` 做离线自检（不起模型、不占显存） |
| `build-engine.bat` | `build-engine.bat glimmer` 或 `build-engine.bat qwen4-portable` 重新编译并更新 `bin/` 下的 exe |

### 4.2 基准脚本 `bench/bench_profile.py`
已放在仓库 [`bench/bench_profile.py`](bench/bench_profile.py)（仅依赖标准库 + `psutil`，使用便携 Python 即可运行；无硬编码机器路径，自动从 Python 标准库源码生成真实路由分布语料）。所有结果追加保存为 JSON Lines，便于多轮画图和写报告。

**模式 A：直接测正在运行的服务（非破坏性，绝不停服务）**
```bat
runtime\python\python.exe bench\bench_profile.py ^
  --profile glimmer --url http://127.0.0.1:8083 ^
  --variant baseline --lengths 8192,32768,65536 --samples 3 --max-tokens 64
```
Qwen4 同理换 `--profile qwen4 --url http://127.0.0.1:8083`（两套模型默认都用 8083，且不能同时占用双卡运行，切换前必须先停掉旧服务）。

**模式 B：隔离拉起临时实例，对比不同 env / 参数组合（测完自动只杀该实例进程树）**
先确保没有其他模型占满双卡显存（可先运行 `stop-services.bat` 停掉生产服务，测完再启动）。
```bat
:: 例 1：测 Qwen4 原 prefill 行为（手动指定 STREAM_MIN=4096 覆盖模板默认）
runtime\python\python.exe bench\bench_profile.py --profile qwen4 --spawn --port 8095 ^
  --variant old-smin4096 --set-arg=--prefill=auto ^
  --env STRATA_PREFILL_STREAM_MIN=4096 --env STRATA_PF_R16=0 --env STRATA_GDN_REC_WARP=0 ^
  --lengths 32768,65536 --samples 3

:: 例 2：测新组合（直接用模板默认 env，也可逐项 --env 覆盖做拆解）
runtime\python\python.exe bench\bench_profile.py --profile qwen4 --spawn --port 8095 ^
  --variant new-combo --lengths 32768,65536 --samples 3

:: 例 3：给 Glimmer 对比 GLIMMER_PREFILL_VLOAD 开 / 关（ABBA 顺序依次运行）
runtime\python\python.exe bench\bench_profile.py --profile glimmer --spawn --port 8095 ^
  --variant vload-on --env GLIMMER_PREFILL_VLOAD=1 --lengths 65536 --samples 3
runtime\python\python.exe bench\bench_profile.py --profile glimmer --spawn --port 8095 ^
  --variant vload-off --env GLIMMER_PREFILL_VLOAD=0 --lengths 65536 --samples 3
```
常用参数说明：
- `--env KEY=VAL`：可重复传入；设 `--env KEY=__UNSET__` 表示从环境字典中**删除**该键（测“未设置”语义时用）。
- `--set-arg=--prefill=16384`：覆盖模板 `args` 中的引擎参数（注意外层必须用 `=` 连接，否则值以 `--` 开头会被 argparse 误判为选项；`--set-arg=--prefill` 不带内层 `=` 表示删除该参数及其值）。
- `--flag --no-prefill-borrow`：追加无值的布尔型 flag。
- `--timing`：拉起实例时自动加 `STRATA_PREFILL_TIMING=1`（Glimmer 额外加 `GLIMMER_PROFILE=1`），方便去 `bench/_bench_out/bench_<profile>_<port>.engine.log` 看分阶段耗时。
- `--out <path.jsonl>`：指定结果文件位置（默认 `bench/_bench_out/results.jsonl`）。每条记录包含每次请求的 `prompt_tokens`、`cached_tokens`、`uncached_tokens`、`prompt_ms`、`prompt_tps`、`decode_tps` 以及每组中位数汇总 `summary`。

---

## 5. 若继续深挖，值得投入的两个方向（供社区参考）
1. **Volta（sm_70）QSA `qsa select` 的 Tensor Core 选块核**：当前选块两遍法 `qsa select` 在 188K 已占单 stage 9.4% 且随长度平方增长，而官方 `qsa_block_scores_tc` 依赖 sm_80+ 路径。若用 Volta `wmma` 16×16×16（或编译期 `m8n8k4` 片段封装）写一个全层通用、通过 `qsa_select` 对等性测试的打分+早退核，对 200K+ 冷 prefill 比抠 MoE GEMM 更有空间。
2. **预填槽位回填（`refill` ~890 ms）的主机拼装并行化**：目前每张卡的回填 staging 拼装由主线程串行 memcpy 完成（~400ms/卡）。若能将组装改多线程并行，或将回填任务挂到与下一轮 decode 重叠的后台流并加安全栅栏，短中上下文的端到端 prefill TTFT 还能砍掉近 1 秒，而**不需要**像 `--no-prefill-borrow` 那样永久牺牲专家缓存。

---

## 6. 双卡流水线窗口（`--pipeline-windows`）与 MTP 草稿落点（2026-12-27 实测）

社区 fork（如 `jmnargi/Strata-V100`）常推荐 `--pipeline-windows 2` 配合把草稿层放到首卡（`STRATA_MTP_STAGE0=1`）。上游 0.1.96 已内置该特性，但源码中 `mtp_first` 默认只在 AMD HIP 下开启，CUDA 下默认放在末卡 GPU1 并打印警告。我们在 **2× Tesla V100 16GB（NVLink 300G 互联，PCIe 3.0 x8）+ `layer_split 20` + `--spec 5` + `STRATA_SPLIT_MTP_BATCH=1`** 下用 `bench/bench_profile.py --spawn` 做了隔离实例交叉 A/B/C（8K / 32K 纯冷提示词 `cached=0`，生成 256 token，合并多批次中位数）：

| 方案 | 8K decode 中位数 (n=7/3/8) | 32K decode 中位数 | 32K 冷 prefill 中位数 | 结论 |
|---|---|---|---|---|
| **A：模板现状** `--pipeline-windows 2`（草稿在 GPU1） | **185.8 t/s** | **167.1 t/s** | **4562 t/s** | **最优，保持默认** |
| **B：`STRATA_MTP_STAGE0=1`**（草稿挪到 GPU0） | 163.0 t/s（-12%） | 135.9 t/s（-19%） | 3994 t/s（-12%） | 明显负优化，**不要开** |
| **C：关闭流水线** `--pipeline-windows 0`（C1/C2 两轮共 8 样本） | 166.4 t/s | 160.7 t/s | 4531 t/s | 比 A 慢 8%–10% |

日志核对要点：
- B 组草稿层确实移到了 CUDA0（CUDA0 草稿头预留从 `+0 MiB` 变为 `+178 MiB`，CUDA1 加载后剩余显存从 1.70 GiB 升至 3.20 GiB），两组的专家缓存槽位完全相同（双卡各 5120 slots、100% 常驻）。变慢与专家缓存容量无关：一是草稿链每步跨卡读取源 hidden rows 与流同步开销抵消了重叠收益；二是草稿 KV 的 prompt 预填挪到关键路径所在的 stage 0 上，拖慢了 `--prefill-pipe 1` 的首尾流水（32K 冷 prefill 从 ~4.56k 降到 ~4.0k t/s）。
- 即使草稿在末卡 GPU1，`--pipeline-windows 2` 在我们 NVLink 双卡上仍比纯串行快 8%–10%（decode 中位数 185.8 / 167.1 对 166.4 / 160.7 t/s），说明上游“两段式分割流水线不如串行”的旧警告（基于 2× R9700 无 NVLink）不适用于 NVLink 双 V100。
- 注意 decode 测试会被自然 EOS 提前截断（部分样本只生成 70–180 token 就结束），单样本波动可达 ±10%，因此务必用多轮交叉（A→C→A）合并中位数判断，单轮对比容易得出假阳性结论。

---

## 7. Strata 0.2.45 升级与 Glimmer 长上下文深度优化（2026-12-30 实测）

完整数据、机理、外部方案核查与回滚步骤见专项报告：[Strata-0245-V100调优与长上下文优化.md](Strata-0245-V100调优与长上下文优化.md)。0.2.45 对应的源码改动不在本仓库 `src/Strata-main`（仍为 0.2.44）上直接混改，而是通过 [patches/v100-0245/](patches/v100-0245/) 提供已验证的标准补丁与增量 git bundle（上游 `v0.2.45` `233fe3b` → 本地 `40c950c`）。

核心实测结论（2× V100 sm_70，`--kv fp16`）：
1. **Decode 注意力 v2 内核（`GLIMMER_DECODE_ATTN_V2=1`）**：`k_split_attention70_v2` 用向量化 fragment 加载 + 寄存器在线 softmax + 双缓冲预取 + `load_p_shfl` 把每 64-key tile 压缩到 1 次 barrier，327K 单层注意力快 50–60%（误差 ~1e-8，输出无损）。端到端：32 万代码冷提示 decode **43.0 → 72.3 t/s（+68%）**，32 万中文对话 decode **61.0/63.6 → 80.8/84.9 t/s（+33~35%）**。
2. **`draft-k=7` 是长文与代码任务的甜点**：32 万代码 decode 72.3 t/s 追平 K5 并明显优于 K9（64.5 t/s），同时 16K/32K 代码改写任务 decode 达 **195.8 / 174.3 t/s**（优于旧 K9 的 192.3 / 171.9）。
3. **`--split-layer` 25 → 26 均衡双卡预填流水**：原切分 GPU0/GPU1 为 25/27 层（6/7 全局层），GPU1 偏重；26 实现 26/26 层均衡且保持 6/7 全局层方向，32 万冷 prefill **1510.8 → 1551.0 t/s（+2.65%）**，16K 预填同步 +2.4%。`split=28`（7/6 全局层）反而掉预填 8.5%。
4. **Glimmer `--kv-swa` / `--kv` 保持 fp16 与 KV 常驻显存**：当前构建 Solo 模式全局 KV 启动即预分配，13 个全局层在 320K 仅占约 3.2 GB，不存在外部方案所述的“KV 溢出到 host / Graph OOM”问题。
5. **Qwen4 `--prefill 4096`**（0.2.45 `q4_lite` 引擎实测）：7.4K / 8.1K 预填提升 +43% / +25%，16K +13%，41K +8.4%，decode 不回退；220K 极端冷预填 -6.2%（已写入便携 `qwen4.json`）。
6. **经验证未采纳**：Prefill 16-token/CTA 共享 KV 核（慢 33%）、Prefill `kLd` 改 136/152/160（慢 13–28%）、去 `shfl.sync` CALL 桩的 v3（decode v3 因失去非活跃 warp 跳过快照反而慢 12–22%；prefill v3 逐位一致但速度持平）、PTX `ld.global.cs/.nc/.cg` 缓存提示（与默认持平或略慢）、`--draft-min-prob`（D2H 同步拖慢）。
