# Muse-Glimmer 1.5 30B 双 V100 解码优化 — 总结、进展汇报与交接文档

> **【已收官定稿】当前最终版本为 v6.2（见 0.15~0.18 节）**：双 V100 + NVLink，`GLIMMER_TP_FFN=1` + `GLIMMER_HETERO_FFN=1`，`start-glimmer.bat` 直接启动即可复现（**唯一保留的 Glimmer 启动脚本**；旧 `run_glimmer*.bat` 已于 2026-12-27 迁移收尾时删除，下文中历史实测记录里提到的旧脚本名均指该生产入口）。code ~89.8 t/s（384 tok 代码段 ~102）、short ~81.7、16K dec ~235、32K prefill ~2460 t/s；收官 8 项回归 `ALL PASS=True`、文本与 v6 逐字一致、cleanroom 全过、ninja 源码与线上 exe 同步。


> **【v6.3 长上下文 Prefill 更新（2026-12-27 15:30，当前 8083 已上线）】**：在 v6.2 基础上新增 Volta prefill 注意力 kernel 优化 `GLIMMER_PREFILL_VLOAD=1`（`k_prefill_attention70` 模板参数 `kVLoad`：自定义向量 fragment 加载 + P 矩阵 warp shuffle 免 SMEM 往返，**数学与 v6.2 逐 bit 等价**）。源码默认仍为 0（opt-in），生产 `strata-glimmer.json` `env` 已开启。干净 ABBA（A1-B1-B2-A2、全新进程冷缓存）：**22.74 万 token 冷 prefill 130.45s → 125.64s（吞吐 +3.83%，1742.9 → 1810.1 t/s）**，68K token 冷 prefill **+1.63%**，38.9K token 冷 prefill **+1.06%**；decode 参数与路径完全未动。详见 **0.20 节**（含 200K 瓶颈画像、Volta 峰值探针与“微基准基线栈溢出虚增对比增益”新教训）。v6.2 原注意力路径无需重编译，把 `GLIMMER_PREFILL_VLOAD` 改为 `"0"` 即可切回。

> **最新状态（2026-12-27 凌晨，v2 修复与实测，结论以本节和 `## 0` 为准）**：原先的显存阻塞已不存在（qwen4 进程早已不在，8083/8086 当前均未监听，双卡空闲各 15924 MiB）。更重要的是：**此前引擎 baseline 本身就是坏的（logits NaN，输出全是乱码/U+FFFD），旧文档里的 52.6 tok/s、35% 接受率等解读均建立在坏输出上**。本轮修掉了 5 个真 bug，在干净重编的引擎上实现真实无损提速：
>
> | 配置（2×V100，temp=0） | short256 decode | 16K summary decode | 16K prefill | code decode |
> |---|---|---|---|---|
> | 生产默认基线（`draft-k 8`） | 52.9 tok/s | 109.4 tok/s | 2472.9 tok/s | 58.0 tok/s |
> | 线上配置 v3：`GLIMMER_TP_FFN=1` + `GLIMMER_SUFFIX_WIDE=0` + `--draft-k 5`（Q2_0 52/52 + 融合归约 + NVLink P2P + 双卡图，见 0.6~0.8） | 75.5（+42.7%） | 201.8（+84.5%） | 2380.7（-3.7%） | 80.6（+38.9%） |
> | 线上配置 v4（v3 参数不变 + 0.10 节：FFN 对端 UVA 直读、草稿 token NVLink 直传目标卡、嵌入表驻留 GPU0 显存） | 77.1~80.1（+45~51%） | ~200（+82%） | ~2390（-3.4%） | 81.4~82.2（+40~42%） |
> | **当前线上配置 v5（v4 参数不变 + 0.11 节：草稿 4 个 Q6_K 矩阵加载时转 packed Volta Q4_K，消除草稿图内 prefill 反量化回退）** | **80.1~83.3（中位 81.9，较基线 +55%）** | **~204~210（16K dec 210.1）** | **2401（16K pp）** | **86.5~87.0（较基线 +49%）** |
| **当前线上配置 v6（v5 参数不变 + 0.11.2 节：`wkv` 拼接 Q8_0 打包为 `tiles70 kQ8` + `df_fc` 打包 + 图审计结构分类版）** | **80.4（short 贪心第 525 字符处 ULP 分叉轨迹，区间 77.9~80.6）** | **16K dec 222.1（v5 为 210~213）** | **2398~2400（不变）** | **88.4~88.5（较 v5 86.5 +2.3%，较基线 +52%）** |
| **当前线上配置 v6.1（v6 参数不变 + 0.15 节：`tiles70::block_hetero2` 混精 `gate+up` 异构单发射融合，配置 `GLIMMER_HETERO_FFN=1`）** | **81.3~81.4（与 v6 逐字一致）** | **16K dec 中位 235.6（ABBA off 233.1）** | **2390~2397（不变）** | **89.3~89.5（ABBA off 中位 88.5，净 +1.0 t/s；与 v6 逐字一致）** |
| **当前线上配置 v6.2（v6.1 + 0.17 节：`k_block`/`hetero2_body` 的 `s_x` 部分列写入优化，默认生效无需 env）** | **81.7~81.9（与 v6.1 逐字一致）** | **16K dec 与 v6.1 持平** | **~2390（不变）** | **256 tok 89.7~89.8；384 tok 窗口中位 102.1 vs v6.1 101.7（8 样本零重叠，逐字一致）** |
>
> **v6 补充（0.14 节）**：8083 线上 v6 全量回归 8/8 全过（贪心长文/采样/32K 埋针/前缀缓存/定点编辑，日志 0 错误）；NInfer 路线调研确认 V100 无硬件 DP4A，NInfer-all 在 V100 跑同款 IQ3_XXS 的速度显著低于我们当前配置。
> 一致性：当前线上推荐配置在最终重编回归（`mg_final/k5_mgraph`）中三种负载输出与生产默认基线（K8）**100% 逐字符完全一致**（first-diff = -1），`reasoning_content + content` 全量比较。详见 `## 0`。

## 0. v2 修复与实测（2026-12-27 凌晨，当前有效结论）

### 0.1 本轮修掉的 5 个真 bug（全部已写入源码并验证）
改动文件均位于 `src/Strata-main/engine/src/glimmer/`：`glimmer_engine.cu`、`glimmer_model.hpp`、`glimmer_runtime_flags.hpp`、`glimmer_main.cpp`。

1. **TP CUDA event 设备归属错误**：`ev_tp_x` / `ev_tp_wo` 原只在 GPU0 创建，在 GPU1（层 25~51 owner，d=1）上 `cudaEventRecord` 返回 `invalid resource handle`，未检查返回值污染 CUDA last-error，随后被 `to_f16_perm` 的 `check_last` 抛出。
   - 修复：改为 `CudaEventGuard ev_tp_x[2]`、`ev_tp_wo[2]`，分别在设备 0/1 创建、使用与析构；所有 TP `cudaEventRecord` / `cudaStreamWaitEvent` 返回值均加 `GLIMMER_CUDA_CHECK`。
2. **kIQ3S 被误判为 Q6_K（全局 NaN 的主根因）**：`tiles70::Kind` 枚举里 `kNone=0, kIQ3S=1`，而 `GpuMatrix::packed_q6k()` 写的是 `packed && tiles_kind == 1`（历史遗留 `1`=Q6_K 哨兵）。模型 L4 的 `attn_q`/`attn_gate` 是 qtype=21（IQ3_S），被路由进 `q6k_block` 按 Q6_K 布局读 IQ3_S 字节 → 产生 `±3.69e8` 垃圾和 NaN，后续层与 logits 全部 NaN，贪心恒输出 token 0、高温恒 202047（全是 U+FFFD），并被 suffix 复制刷出虚高 tok/s。
   - 修复：`packed_q6k()` 改为 `packed && qtype == 14 && tiles_kind == 1`；`volta_iq3_gu` 条件同步排除 `packed_q6k()`。
   - 独立数值验证：`tp_work/test_tiles70_qtypes.exe` 对真实权重 qtype 8/10/11/16/17/18/19/21/22/23/29 验证 `tiles70::block` 与 `dequant_f16` 均 cos=1.000000，证明 tiles70 kernel 本身无误。
3. **TP decode / 顺序路径在 owner `d=1` 时分片半区交换（Full TP 输出乱码的原因）**：`load_*_tp` 按 shard id `s`（0/1）存分片，而组装/顺序函数按“本地/对端调用顺序”写 `col0=0` / `col=shard`；d=1 时本地是 shard 1、对端是 shard 0，导致第 25 层起 q/k/v/gate 半区互换、down 输入列与激活列错配。
   - 修复：`run_qkv_tp_decode` 显式令 `q0=(d==0)?tp_q[d]:tp_qx[d]`（k/v/g 同理）；`run_qkv_sequential`、`run_ffn_shard_sequential`、`run_wo_sequential` 改为 `for (s=0; s<2; ++s)` 按 `lw.*[s]` 与规范列偏移 `s*q_shard` / `s*kv_shard` / `s*shard` 计算，down shard `s` 读 `x_col0=s*shard`、`beta = s==0?0:1`。（`run_wo_tp_decode` 原 d=1 swap 逻辑核对无误，未改。）
4. **混合量化导致 FFN TP 几乎全层静默回退（此前“TP 不提速”的真正原因）**：原 `load_ffn_tp` 要求同层 `gate/up/down` 三个 qtype 相等，而本模型每层三者基本不同（如 L0 gate=11/up=22/down=22），只有极少数层成功却照样打印 `TP scratch ready`。
   - 修复：`load_ffn_tp` 分别取 `qt_g/qt_u/qt_d`、`kind_g/kind_u/kind_d`（各自在双卡一致且非 kNone，允许三者不同），分别 pack/切片/上传并写各自的 `qtype` 和 `tiles_kind`。`ffn_tp_shard_compute` 去掉单一 kind 参数：`kind_g==kind_u` 时用 `tiles70::block(kind_g, 2, ...)` 合并发射共享输入 perm，否则分两次 nseg=1；down 用 `kind_d`。
   - 实测加载日志：`TP scratch ready: ffn_shard=9984 ffn_layers=48/52`（其余 4 层含 Q2_0 qtype=42 等自动回退整矩阵 FFN，正常共存）。
5. **FFN TP 单向归约（性能优化）+ Wide suffix 吞吐黑洞治理**：
   - `run_ffn_tp` 由双向 all-reduce 改为单向归约：owner 分片结果直接写 `w.branch`，peer 写 `tp_branch[p]` 后 record `ev_tp_down[p]`；owner 在 `w.stream` 等事件后做一次 `cudaMemcpyPeerAsync` 拉到 `tp_sum[d]`，再用本地 `k_tp_fold_add_f32`（float4 就地加）累加进 `w.branch`。下一层 peer FFN 必须等同层 `w.stream` 下一轮的 `ev_tp_x[d]`（在 pull 之后），天然防止覆盖 `tp_branch[p]`。
   - **Wide-32/64 suffix 黑洞**：`[RPROF]` 实测普通 DFlash W=9 verify 仅 36~43ms，而 suffix `W=64` 走 T>16 预填充 GEMM 每轮 244~258ms，平均只接受约 5 token，严重倒亏。新增开关 `GLIMMER_SUFFIX_WIDE`（`glimmer_runtime_flags.hpp` 默认 `true` 不改上游默认行为；设 `0` 关闭 `can_wide32`/`can_wide64` 的 4 处入口，保留 ≤16 窄 suffix）。
   - `draft-k` 范围放宽：`glimmer_main.cpp` 与 `glimmer_engine.cu` 的 `draft_offer_k` 允许整数 **1..15**（原仅限 4/7/8/15）。
   - profile 计时修正：`GLIMMER_PROFILE=1` 时 `t1` 前同步 draft/target stream，避免把异步 draft 执行混入 target 时间。
   - 临时 `GLIMMER_NAN_TRACE` / `[RPROF]` / `prof_fw_*` 调试探针已全部清理并从干净源码重编验证。

### 0.2 最终干净重编回归（`tp_work/run_matrix.py`，结果存 `tp_work/matrix_runs/final-summary.json`）
| 组别 | env / args | short med (3次) | 16K pp / dec | code dec | 与基线文本 diff |
|---|---|---|---|---|---|
| `final/base_default_k8` | 默认（K8） | 52.9（52.8/53.1/52.9） | 2472.9 / 109.4 | 58.0 | 参考 |
| **`final/win_k5`** | `TP_FFN=1, SUFFIX_WIDE=0, --draft-k 5` | **69.5**（69.2/69.5/70.3） | **2385.2 / 180.2** | **74.6** | **三项全 -1（100% 一致）** |
| `final/win_k4` | 同上但 `--draft-k 4` | 69.4（69.4/68.9/69.6） | 2388.3 / 179.2 | 71.7 | 三项全 -1 |

其他已测结论：
- **Full TP（`GLIMMER_TP=1`）全面不如 FFN-only TP**（修复后实测 short ~59.1、prefill 掉到 ~2034），不建议开 `GLIMMER_TP=1`。
- **K3** 在 16k 单项偶发达 217.5 tok/s（suffix 命中波动），但 short/code 不如 K5；K2 更差。**K5 综合最优，K4 备选**。
- `GLIMMER_TP_BLOCKS` 默认 160 最优；强制 64/80 降低 block 并行度反而变慢，**不要设该 env**。
- **不要设 `GLIMMER_DRAFT_DEVICE=0`**：该非默认放置下 `ev_tap_done` 存在设备归属不匹配（日志报 invalid resource handle）；默认 draft 放置正常。`--host-selector` 0/1 差别很小，生产保持 `1`。
- 基线自身的确定性说明：baseline 在两次运行间 short 文本可在 ~879 字符后因 suffix 游标时序自然发散（正常散文措辞差异）；本轮干净回归中推荐组与当轮基线三项均 -1。

### 0.3 生产固化方式（已完成，8083 正在运行优化配置）
- **2026-12-27 00:34 用户批准固化**：优化参数已合并进正式 `E:\strata-v100\strata-glimmer.json`（`--draft-k 5` + `"env": {"GLIMMER_TP_FFN": "1", "GLIMMER_SUFFIX_WIDE": "0"}`），原配置备份在 `strata-glimmer.json.bak-k8`。已通过 `run_glimmer_service.bat` 启动 8083 常驻服务并实测通过（引擎命令行确认 `--draft-k 5`，日志确认 `ffn_layers=48/52`，代码试生成 `predicted_per_second` 达 109.4 tok/s）。以后本地双击 `run_glimmer_service.bat` 或 `run_glimmer.bat` 均直接启动此优化配置。
- `server.py` 的 `child_env`（约 L5235）会把配置 JSON 里的 `"env"` 字典逐项写入引擎子进程环境（`env[str(k)] = str(v)`），因此 `GLIMMER_TP_FFN` 和 `GLIMMER_SUFFIX_WIDE` 直接写在 config JSON 的 `"env"` 里即可生效。`lib_dirs` 已含 CUDA 12.8 bin，DLL 路径无忧。
- 启动入口参考：
  - 旧版终端启动：`E:\strata-v100\run_glimmer_service.bat`（写死 `--config E:\strata-v100\strata-glimmer.json`）。若要让 bat 直接吃到优化参数，需把 `strata-glimmer-tp-k5.json` 的内容合并进 `strata-glimmer.json`，或把 bat 的 `--config` 指向新文件。
  - 源码版终端启动（推荐）：`E:\strata-v100\run_glimmer.bat`（同样指向 `strata-glimmer.json`，开浏览器 `--open`）。
- **截至交接时，8083/8086 均无服务在跑，双卡空闲各 15924 MiB，没有任何进程被本轮测试遗留**。若要恢复 8083 生产服务，直接执行 `run_glimmer_service.bat`（合并配置后）或用新配置启动 `server.py` 即可。

### 0.4 环境异常与测试工具索引（`E:\strata-v100\tp_work\`）
- **NVML 当前损坏**：`nvidia-smi` 报 `Failed to initialize NVML: Unknown Error`（驱动库版本号与驱动一致，但 NVML 初始化失败）。**CUDA 运行时完全正常**。查空闲显存用 `python tp_work/gpu_free.py`（内部用 `ctypes` 调 `cudart64_12.dll` 的 `cudaMemGetInfo`），两卡应各 ≥13000 MiB（正常空闲为 15924 MiB）。
- 直接手动启动 `strata-glimmer.exe` 必须把 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin` 放到 PATH 最前，否则报 DLL not found（退出码 `-1073741515`）。经 `server.py` 启动则由 config `lib_dirs` 处理。
- 确认 `.dec-diag` 标记文件不存在（该工具在双卡下因跨设备 CUDA event 录制已损坏，存在时引擎会 eager 报错 HTTP 400，详见 0.12 节）。
- 工具脚本（均在 `E:\strata-v100\tp_work\`）：
  - `run_matrix.py`：纯 Python UTF-8 HTTP 矩阵测试器。`run_suite(tag, cases)` 自动做显存/端口预检、只 taskkill 自己 Popen 的 `/PID /T /F` 进程树；测 short256×3、16k summary、code，比较 `reasoning_content+content` first-diff，文本与 JSON 存 `matrix_runs/`。调用示例：
    ```bash
    python -c "import sys; sys.path.insert(0, r'E:\strata-v100\tp_work'); from run_matrix import run_suite; run_suite('check', [{'name':'k5','env':{'GLIMMER_TP_FFN':'1','GLIMMER_SUFFIX_WIDE':'0'},'args':{'--draft-k':5}}])"
    ```
  - `gpu_free.py`：绕过 NVML 查双卡空闲显存（MiB）。
  - `profile_decode.py` / `profile_decode` 相关日志：逐环节 dec-diag 与 `GLIMMER_PROFILE=1` profile。
  - `test_tiles70_qtypes.cu` + `build_qt_test.bat`：真实权重 tiles70 kernel 与反量化余弦一致性测试。
  - `test_ffn_tp_shard.cu` / `build_tp_attn.bat` / `test_tp_attn.cu`：TP 分片几何与数值独立验证。
  - `ninfer-glimmer.md`：NInfer 参考笔记（本地副本）。注意纠正：V100 单卡 59.4 tok/s 是 **code、7 drafts** 而非 K4；V100 story 为 31.9/33.1、summary 为 37.9/38.3。
  - 矩阵结果汇总：`matrix_runs/v2-summary.json`、`v3-summary.json`、`final-summary.json`（权威最终结果看 `final-summary.json`）。

### 0.5 NVFP4 模型实测（2026-12-27 00:40 左右，2×V100，临时停 8083 在 8086 上测，测完已恢复 8083）
- NVFP4 权重 `Muse-Glimmer-1.5-30B-NVFP4.gguf`（16.36 GB）全部为 **qtype=40**（417 个量化矩阵纯 NVFP4，其余为 norm）。在 V100（sm_70）上：无 Blackwell FP4 Tensor Core / cuBLASLt 路径、无 Ada sm_89 快路径，且 `tiles70::raw_kind_for_type(40)` 返回 `kNone` → **FFN TP 与 Full TP 均为 0/52 层生效**（各组日志 `tp_log` 全为空），只能走通用反量化 + DP4A / FP16 GEMM。
- 配置来源：`strata-glimmer-nvfp4.json` 默认值（`--draft-k 8`、`--kv q8_0`、`--suffix 1`、端口 8084；未改动该原文件）。测试通过 `run_matrix` 改 `BASE_CFG` 与请求 `model` 字段在 8086 跑，结果在 `matrix_runs/nv4-summary.json`、`nv4b-summary.json`、`nv4c-summary.json`。
- 结果汇总（NVFP4 组间文本：16k/code 全部 100% 一致；short 在 307/654 字符后因草稿宽度/游标差异晚期发散，非 NaN）：

| 组别 | 参数 | short med | 16K pp / dec (48tok) | code dec |
|---|---|---|---|---|
| `nv4/base_k8`（NVFP4 默认） | K8, 宽 suffix 开 | 25.6 | 2063.5 / 72.1 | 26.1 |
| `nv4/k5_sw0` | K5, `SUFFIX_WIDE=0` | 33.4 | 2059.0 / 59.5 | 35.4 |
| `nv4b/k8_sw0` | K8, `SUFFIX_WIDE=0` | 25.4 | 2057.3 / 53.2 | 26.0 |
| **`nv4b/k4_sw0`**（NVFP4 短文最优） | **K4, `SUFFIX_WIDE=0`** | **34.2**（+33.6%） | 2055.4 / 59.9 | **35.9**（+37.5%） |
| `nv4c/k4_sw1` | K4, 宽 suffix 开 | 25.8 | 2050.1 / **86.9** | **36.4** |
| `nv4c/k3_sw0` | K3, `SUFFIX_WIDE=0` | 32.6 | 2051.9 / 60.6 | 35.5 |

- 规律与结论：
  1. **NVFP4 提速主要来自把 `--draft-k` 降到 4~5（收窄 verify 宽度）**，单独 `SUFFIX_WIDE=0` 配 K8 完全无提速（25.4 vs 25.6）。原因是 V100 上 NVFP4 verify 走通用反量化 GEMM，对宽度 T 非常敏感。
  2. 宽 suffix 对 NVFP4 是双刃剑：对散文/普通对话多走无效宽验证，拖慢 short；但对重复度极高的 16k 总结材料（48 token 内大量复制）和代码模板命中时单次收益大（K4 sw1 的 16k 达 86.9、code 36.4，但 short 掉到 25.8）。因此追求短文/通用对话选 `K4 + SUFFIX_WIDE=0`，追求代码/重复文本复制可考虑 `K4` 保留默认宽 suffix。
  3. **即便调优后，NVFP4（~34-36 tok/s）仍远慢于当前 IQ3_XXS 优化配置（short 69.5 / code 74.6 / 16K 180.2）**。NVFP4 在双 V100 上的意义主要是更高精度/质量，不是速度；要让它也吃上双卡 FFN TP，必须扩展 `tiles70` 支持 NVFP4（或改造 FFN TP 走非 tiles70 的通用分片 GEMM，收益未知）。
  4. **显存互斥警告**：8083（IQ3_XXS）运行后双卡仅剩约 6120 / 3378 MiB 空闲，`run_glimmer_nvfp4.bat`（端口 8084）不能在 8083 运行时同时启动，必须先停 8083。若以后要给 NVFP4 用调优参数，建议把 `--draft-k` 改为 `4`（按需加 `"env": {"GLIMMER_SUFFIX_WIDE": "0"}`）。

### 0.6 Q2_0 tiles70 支持（FFN TP 52/52 全覆盖）—— 已上线 8083（2026-12-27 00:55）
- 背景：逐层诊断（`decdiag-ffn_tp_hs1-short.txt`）发现 48/52 FFN TP 剩下的 4 个回退层（L09/L11/L17 因 `up`、L43 因 `down` 含 qtype=42 `Q2_0`）单层 FFN 耗时 0.68~0.75ms，是正常 TP 层 0.33ms 的 2 倍多。
- 根因与改动：`glimmer_tiles70.cu` 的 `pack_sb` 早已支持 Q2_0 → `kQ8` 打包（`case 42: return kQ8`），但 `kind_of` 的“体积膨胀 >1.5x 即拒绝”保护把 Q2_0（膨胀 ~3.78x）挡住了。已改为对 `ggml_type == 42` 放行（仍保留 `pack` 的 scale f16 范围检查与 `kind_of` 的 1 GiB 空闲显存兜底检查），并加开关 `GLIMMER_TILES70_Q20`（**默认开启**，设 `0` 可恢复旧行为）。`kQ8` 枚举值为 10，不与 v70 packed 的 `tiles_kind=0` 冲突。
- 离线数值验证（未停 8083，在 GPU0 余量上跑 `tp_work/test_tiles70_qtypes.exe`）：真实权重 `blk.8.attn_q.weight`（qt=42）`deq_maxerr=1.907e-06`（0 NaN），`block` T=1/T=10 `cos=1.000000`。额外显存开销每卡约 100~150 MB。
- 停机窗口实测（`matrix_runs/q20a-summary.json`、`q20b-summary.json`，基线仍是 `final/base_default_k8`）：

| 配置 | short med | 16K pp / dec | code dec | 说明 |
|---|---|---|---|---|
| 生产默认基线（K8，旧二进制） | 52.9 | 2472.9 / 109.4 | 58.0 | `final/base_default_k8` |
| FFN TP 48/52 + K5 + sw0（Q20=0） | 69.8 | 2390.5 / 182.4 | 74.0 | 同窗口对照 `q20a/off_k5` |
| **FFN TP 52/52 + K5 + sw0（Q20 开）** | **72.4（+36.9% vs 基线）** | **2375.5 / 189.7（+73.4%）** | **77.2（+33.1%）** | `q20a/on_k5`，生产已自动生效 |
| FFN TP 52/52 + K4 + sw0 | 74.1 | 2387.6 / 188.2 | 75.2 | short 略高、code 略低，`--draft-k` 保持 5 |
| FFN TP 52/52 + K6 + sw0 | 72.3 | 2387.9 / 185.5 | 76.3 | 三项均不优于 K5 |
| K5 + sw0 + `--prefill-chunk 2048` | 75.5 | **2322.7** / 183.7 | 76.2 | prefill 比 1536 更慢，保持 `--prefill-chunk 1536` |

- 一致性：Q20 开 vs 关的 short 和 16K **100% 一致**，code 在 888 字符处晚期发散（核查片段为方法名列表的自然措辞差异，非数值异常）；K6/K4 与 K5 的 short 文本均 100% 一致。
- 对比 NInfer 口径澄清：NInfer 单卡 V100 IQ3_XXS 稳态 `ninfer-serve` 256 token 为无草稿 48.2 / 带草稿 61.4 tok/s（V100 PCIe 16GB 口径；SXM2 标称 75.5 含结尾一次吐出的 25 个控制 token），prefill 约 885~980 tok/s；我们双卡当前 short 72.4 / code 77.2 / prefill ~2375 已全面超过 NInfer 单卡 V100，但距离其高端显卡或多卡并发吞吐口径仍有差距。
- 后续候选（未做）：多卡 CUDA Graph 或合并双卡跨设备事件/减少 CPU kernel 发射（当前双卡不走 CUDA Graph，`prof` 下 CPU 发射约 13~26ms vs GPU verify ~35ms）、prefill FFN 分片双卡并发（当前 owner 顺序跑两 shard 以保留 chunk 流水线重叠，导致 FFN TP 下 prefill 比 baseline 低 ~3.8%；注意不能让 owner 在 prefill 里阻塞等待 `wp.stream` 的 peer 任务，否则掐断 chunk 流水）。

### 0.7 第三轮 A/B：自适应草稿与 Prefill staging 已证伪并清除，保留融合归约 FFN TP（2026-12-27 01:20 已上线 8083）
- 用户要求“别写屎山代码”。三项候选全部先实现并独立 A/B，结论如下（结果 JSON 在 `tp_work/matrix_runs/opt_a-summary.json`、`opt_b-summary.json`、`clean_final-summary.json`）：
  1. **保留：FFN TP 融合归约 + peer 先提交**（无开关，直接作为 FFN TP 正式实现）：
     - `run_ffn_tp` 把 peer 侧计算放到 owner 之前提交（让 GPU1 更早开跑，不必等 CPU 发射完 owner 的 5~6 个 kernel），并返回 `tp_branch[p]` 指针；不再做 `cudaMemcpyPeerAsync` 到 `tp_sum[d]` 和 `k_tp_fold_add_f32`（该 kernel 已删，`tp_sum` 保留给 Full TP wo 使用）。
     - `k_residual_rmsnorm` / `k_residual_rmsnorm_vec` / `k_residual_rmsnorm_q8_1_vec4` / `k_residual_rmsnorm_q8_1`（及对应 `launch_residual_rmsnorm*`）新增末尾默认参数 `const float* branch2 = nullptr`：非空时第 1 步用 `b = branch[i] + branch2[i]` 求和后照常 `RMSNorm(b)*post_w` 加残差，与原来“先 fold 再 rmsnorm”的加法顺序 **bit-exact**。仅 `run_ffn_and_post_norm` 的非 host_ffn 分支传 `branch2`。
     - 防覆盖同步：peer 下一次写 `tp_branch[p]` 必须等下一层 `ev_tp_x[d]`（在 `w.stream` 上晚于本层读取它的 residual-rmsnorm），无需新事件。
  2. **已删除：DFlash 自适应草稿宽度**（纯 C++ `glimmer_draft_policy.hpp` + `GLIMMER_ADAPT_DRAFT` 等开关）。真机实测 `adp_def` 为 short 72.1 / 16k 183.3 / code 76.2，`trow=1.2` 为 66.5，均不如固定 K5（`ref_opt2` 73.7/193.5/77.5）——虽然它能使输出保持文本一致（`adp_def` 三项 diff 全 -1），但速度不胜出，源码与头文件已彻底删净。
  3. **已删除：Prefill 远端分片 DMA 到本地 staging 再反量化**（`tp_wstage` / `GLIMMER_TP_PREFILL_STAGE`）。真机实测 prefill 从 2390.6 降到 **2302.9 tok/s**（插 DMA 拷贝打断了原有 dequant+GEMM 流水），源码与缓冲已彻底删净。
- 干净源码重编最终回归（`clean_final/win_k5`）：short med **73.8**（73.3/73.8/73.8）、16K pp **2380.0** / dec **193.2**、code **77.7**，`ffn_layers=52/52`；与最初生产默认 K8（`final/base_default_k8`）三项文本 `first_diff` 全为 **-1**（100% 一致）。相对基线提升：**short +39.5%、16K decode +76.6%、code +33.9%**（prefill -3.8%）。
- 当前 `strata-glimmer.json` 无需改动（已是 `TP_FFN=1, SUFFIX_WIDE=0, draft-k 5`），8083 已用干净重编二进制重启并验证在线。

### 0.8 纯 NVLink P2P 直传 + 双卡 CUDA Graph —— 已上线 8083（2026-12-27 01:35）
- 硬件拓扑背景（用户提供）：GPU0↔GPU1 为 NVLink 底板直联（~300 GB/s 级双向带宽），而主机到每张卡只有 **PCIe 3.0 x8**（SFF-8654 连接，带宽低、延迟高）。因此 decode 中任何经主机内存中转的数据都极其不划算，且双卡 target forward 此前完全没走 CUDA Graph（`model.num_gpus == 1` 限制），CPU 每轮发射上千次 kernel（约 13~26ms）。
- 保留的正式改动（`glimmer_engine.cu` + `glimmer_runtime_flags.hpp`）：
  1. **纯 NVLink P2P 第 25 层交接**（`pipe_slot < 0 && num_gpus == 2 && pipe_p2p`）：不再走 `h_stage_res` 的 D2H+H2D 经 PCIe 主机内存中转，改为记录 `ev_p2p_handoff`（device 0，`DisableTiming`）后由 `ws[1].stream` 等待并用 `cudaMemcpyAsync(..., cudaMemcpyDefault, ws[1].stream)` 直传。非 P2P 回退分支原样保留。
  2. **跨卡 tap 纯 NVLink 直写**：`pipe_slot < 0 && pipe_p2p && d != draft_device` 时，在源 `w.stream` 上直接 `cudaMemcpy2DAsync(..., cudaMemcpyDefault)` 从 `w.res` 写到 `tw.taps`（源流顺序保证 `w.res` 不被下一层覆盖），随后 `ev_tap[d]` record + `tw.stream` 等事件，确保 `ingest_draft_taps` 在 `tw.stream` 上有序读取。去掉 `w.tap_stage` 多一跳、避开原来 `ev_tap_done` 只在 device 0 创建却在 device 1 record 的跨设备事件错误，且无主机标志、天然适合图捕获。
  3. **双卡 target CUDA Graph**（开关 `GLIMMER_MULTI_GRAPH`，**默认开启**，设 `0` 关闭）：
     - 新增 `run_or_capture_dual_graph`：先用 1 轮 eager warmup（`state 0→1`），再 `cudaStreamBeginCapture(s0)` + fork 事件纳入 `s1` + `body()` + join 事件合回 `s0` + `EndCapture` + `Instantiate` + `Upload`；失败自动永久回退 eager 不崩溃。宽度数组按 `T` 直接索引（`1..kMaxDraft`），覆盖 K5 的 `W=6`（旧的 `width_to_graph_idx` 只支持 1/2/4/8/16/32/64，不支持 W=6）。
     - 每次图启动前先 `ev_mg_pre`（device 1）让 `s0` 等 `s1` 已有工作（如 `d_pos` 更新）完成，再 `cudaGraphLaunch(exec, s0)`，随后 `ev_mg_bridge` 桥接让 `s1` 等整张图完成（保证 `read_argmax_ids` / `ingest_draft_taps` 读取安全）。
     - 启用条件：`multi_graph && num_gpus == 2 && pipe_p2p && !prof_ops_active && !has_cpu_ffn && !dec_diag && !prof_rounds && T in [1, kMaxDraft]` 且贪心模式（`LastGreedyArgmax`/`AllGreedyArgmax`）。非贪心采样自动走 eager（P2P 直传路径也已验证正常）。
     - 图缓存清理已加入析构与 `invalidate_target_cuda_graphs()`（动态权重重打包后自动重置重捕获）。
     - **踩坑记录**：图内不能使用 `cudaMemcpyPeerAsync`（流捕获报 `operation not permitted when stream is capturing`），必须用 `cudaMemcpyAsync(..., cudaMemcpyDefault, stream)`（UVA 同样走 NVLink P2P DMA 但可捕获）。
- 实测结果（`tp_work/matrix_runs/mg_a-summary.json`、`mg_b-summary.json`、`mg_c-summary.json`、`mg_final-summary.json`）：

| 配置（均 `TP_FFN=1, SUFFIX_WIDE=0`） | short med | 16K pp / dec | code dec | 与原始 K8 基线文本 diff |
|---|---|---|---|---|
| 原始生产默认基线 K8 | 52.9 | 2472.9 / 109.4 | 58.0 | — |
| 纯 NVLink P2P（关多卡图，K5） | 74.1 | 2389.4 / 196.1 | 76.9 | 参考 |
| **NVLink P2P + 多卡图（K5，线上当前配置）** | **75.5**（mg_b 75.5 / mg_final 75.5） | **2380.7 / 201.8**（mg_b 202.4） | **80.6**（mg_b 81.4） | **三项全 -1（100% 一致）** |
| 多卡图 K6 / K7 / K8 | 76.4 / 74.8 / 75.5 | 198.8 / 201.1 / 194.5 | 79.7 / 79.2 / 79.5 | 16K/code 均不如 K5，保持 K5 |

- 生产 8083 实测三类请求：贪心散文 74.7 tok/s、贪心快排代码 **90.4 tok/s**、temp=0.7 采样（eager P2P 回退）79.5 tok/s，文本均正常，日志确认 `W=6, W=16, W=8` 图捕获成功、`ffn_layers=52/52`。累计相对最初基线：**short +42.7%、16K decode +84.5%、code +38.9%**（代码负载最高单次超 90 tok/s），输出与原始基线 100% 逐字符一致。
- `--host-selector 0`（GPU 选择器）也测过（`mg_b/mg_hs0`：75.8/201.1/81.5，文本全一致），与默认 `--host-selector 1` 打平且多占 ~197 MB 显存，故生产保持 `1` 不变。

### 0.9 长上下文（64K/128K）与 Prefill 边界实测（2026-12-27 01:50）
- 测试脚本 `tp_work/run_longctx.py`（端口 8086，只清理自启进程，结果存 `tp_work/longctx_runs/summary.json`）。注意两个测试口径坑：
  1. `strata-glimmer.json` 自带 `"env"`（`TP_FFN=1, SUFFIX_WIDE=0`），`server.py` 会用它覆盖 Popen env——所以测试脚本里必须设 `cfg["env"] = {}` 并让每组 Popen env 完全独立。
  2. 对比图开关一致性时，各组 prompt 必须**完全相同**（每个 case 是全新进程、前缀缓存本来就是空的，不需要防缓存标记）。之前首轮在 prompt 里放了含 case 名的不同编号，导致 suffix 轨迹不同、假阴性误判开图变慢。
- 同 prompt 严格对照结果（`para` 重复文本，约 27.05 token/段，64K 组 `prompt_n=64281`；128K 组在 64K 前缀缓存基础上增量 prefill，`timings.prompt_n` 报的是新算 token 数 ~64.1k，decode 位置在真 128K 上下文处）：

| 配置（`--ctx 524288`） | 64K prefill pp | 64K decode | 128K 增量 prefill pp | 128K decode | 文本一致性 |
|---|---|---|---|---|---|
| 原始默认基线（K8, 无 TP, 无图；首轮带不同前缀头故 prompt_n 略异） | 2417.0 | **50.1** | 2134.5 | **46.6** | 口径略异不直比 |
| 我们优化：`P2P + 52/52 FFN TP + K5`（`same_nograph` 关多卡图） | 2330.0 | **99.1** | 1817.4 | **79.5** | — |
| **线上当前配置（同上 + 多卡图）**（`same_mgraph`） | **2332.5** | **105.4**（vs 基线 **+110%**） | 1817.2 | **80.8**（vs 基线 **+73%**） | **64K/128K 与无图全 -1（bit-exact）** |
| 同线上配置但 `--split-layer 27` | 2227.5 | 100.5 | 1751.1 | 81.2 | prefill 明显变慢，保持 split-layer=25 |

- Prefill 结论：
  - 短/中 prefill ~2380 tok/s、64K prefill ~2332 tok/s，约为 NInfer 单卡 V100（885~980 tok/s）的 2.4~2.7 倍；100% 输出无损（相对原始 K8 基线在 ≤16K 全一致）。
  - FFN TP 下 prefill 比无 TP 低 ~3.5% 的原因已确认：`glimmer_model.hpp` L1069 明确不加载属主整矩阵 FFN（`no owner-local whole copy`），prefill 只能顺序跑两个分片 GEMM（其中一半分片权重经 P2P 读远端再本地反量化）。这是为省显存与换 decode +40%~110% 的既定设计取舍。
  - 已排除的 prefill 调整：`--prefill-chunk 2048`（更慢）、`--split-layer 27`（更慢）、远端分片先 DMA 到本地 staging（更慢，已从源码删除）。`--split-layer 25`、`--prefill-chunk 1536` 保持最优。
- 生产 8083 已恢复运行最终配置并冒烟通过（88.5 tok/s 小请求）。相对 Qwen4-35B-A3B IQ4_XXS 的 150~200 tok/s：后者是激活 ~3B 参数的 MoE，Muse-Glimmer 是激活全 30B 的稠密模型，本机双 V100 在稠密 30B 上实现 75~105 tok/s 常规 decode 与 200+ tok/s 16K/64K 长上下文 decode，已属强表现。

### 0.10 环节级拆解与微基准定位（2026-12-27 02:15）
- **开双卡图 + `GLIMMER_PROFILE=1` 实测单轮耗时**（`matrix_runs/tiles_a/prof_k5`）：
  - `draft`（`draft_propose` 墙钟，含图外主机部分）：short **6.27~6.72 ms**、code **7.11 ms**；
  - `target verify`（图内执行 + argmax 读取）：short **27.79~27.95 ms**、code **27.65 ms**（比早期 eager verify ~36 ms 明显下降）；
  - `tap ingest`：~0.56~0.60 ms。窄 suffix 很少触发（K5 下 short 102 轮仅 6 次、code 90 轮仅 1 次）。
- **FFN TP launch 旋钮扫描结论**：`GLIMMER_TP_WARPS=4` 明显更慢（short 69.2 / code 73.8）；`warps=16`、`TP_BLOCKS=240/320` 均不超默认。**默认 `warps=8, target_blocks=160` 已最优**。
- **微基准拆解（`tp_work/bench_*.cu`，在 8083 空闲显存上离线跑，不占服务）**：
  - `tiles70` `k_block`（WMMA + 反量化查表，IQ3_XXS 为 64 regs/thread、约 16.6KB smem）冷 L2 有效带宽约 **420~473 GB/s**（V100 HBM2 峰值 ~900 GB/s），但属内存/LDS/屏障混合限制：双缓冲单屏障 `db1bar` 变体与基线持平，`tpw2`（单 warp 2 tile）更慢，均已放弃且不写入生产。
  - 52 层 `k_block` 冷 L2 总耗时（T=6，按真实逐层 `kind_of` 分布）：`wq` ~2.3 ms + `wgate` ~2.3 ms + `wkv`（N=512, kQ8）0.73 ms + `wo` ~2.0 ms ≈ **7.3~7.6 ms**，全部在属主单卡串行执行；FFN TP 分片 gate+up ~7.46 ms（~48/52 层 `gate`/`up` `Kind` 不同而分两次发射）+ down ~3.9 ms ≈ **11.4 ms**（两卡并行）。
  - 25 层 FFN TP 双卡图内对照：现有“对端 `cudaMemcpyAsync` 拉 `x_norm`”模式 0.219 ms/层，改为**对端 kernel 直接经 NVLink UVA 读属主 `w.x_norm`** 后降至 **0.196 ms/层**（52 层约省 1.2 ms/轮）。
  - 混精融合原型 `k_block2`（blockIdx 级分支同时跑两种 `Kind` 的 gate+up）仅快 ~5~6%（7.45→6.99 ms），收益太小不值得增加模板复杂度，未合入生产（原型文件仅在 `tp_work`）。
- **本轮在测改动（生产源码 `glimmer_engine.cu`）**：
  1. `run_ffn_tp` 在 `p2p_ok` 时对端不再 `cudaMemcpyAsync` 拷贝 `x_norm` 到 `tp_x[p]`，而是 `ffn_tp_shard_compute` 直接传属主 `w.x_norm`（UVA P2P 读，时序安全：对端读完早于 `ev_tp_down[p]`，而 `w.stream` 在 residual-rmsnorm 覆写 `w.x_norm` 前必等 `ev_tp_down[p]`）。非 P2P 保留原拷贝回退。
  2. 草稿 token 走 NVLink 不落地 PCIe：`draft_propose` 新增可选 `bool* staged_gpu0`，在两卡 `pipe_p2p && can_gpu_embed()` 且调用方传入时，在 `w.stream` 上用 `cudaMemcpyAsync(ws[0].d_tok_ids, w.df_ids, ..., cudaMemcpyDefault, w.stream)` 把 `w.df_ids` 直写 GPU0 目标 token 缓冲（NVLink P2P/D2D），CPU 只保留一次 64B pinned D2H 供接受率比对与流式输出；`forward_target` 新增末尾默认参数 `tokens_on_gpu0`（默认 `false` 不影响其他调用方），为 `true` 时跳过 `wait_h_tok`/H2D 拷贝。
  3. 配合 `--host-selector 0`（GPU 选择器，权重驻留 GPU 显存并编进 `graph_draft`）可消除原来 `host_selector=1` 每轮“3 次 D2H + 同步 + CPU select_chain15 + 2 次 H2D”的 PCIe 往返；代价是 GPU 多占 ~197 MiB 显存。
  - 注：曾考虑双卡开启 `gpu_anchor_emb`（GPU gather 嵌入），核查源码发现 `d_emb_table` 实为 `cudaHostRegister` 映射的**主机内存**（非显存），跨卡读它会走 PCIe 读主机权重，故给 GPU0 显存另分配了 `d_emb_vram`（一次性从主机拷入 `tok_embd` 原始字节，约 2.69 GiB，仅两卡 `p2p_ok` 且剩余显存 > size+1.5GiB 时分配，析构释放；`gather_embed_gpu` 优先用 `d_emb_vram`）。双卡 `gpu_anchor_emb` 仅在 `d_emb_vram` 就绪时启用（GPU1 经 NVLink P2P 从 GPU0 显存读一行嵌入进 `graph_draft`），避免走 PCIe 读主机内存。
- **窗口实测（`matrix_runs/uva-summary.json`、`matrix_runs/emb-summary.json`，均已自动恢复 8083）**：
  - 第一轮 `uva`（Q20/52-52 FFN TP + K5）：`hs1_gpu`（host_selector=1 + FFN UVA + token NVLink 直传）short 77.1 / 16K dec 198.5 / code 82.2；`hs0_gpu`（host_selector=0 选择器进 `graph_draft`）short med 81.0（三次 76.6/81.0/81.0，suffix 轨迹运气影响中位数）/ 16K 202.7 / code 82.3；16K、code 文本与基线全 -1，short 在 525 字符处正常英文措辞分叉。K6/K4 均不如 K5。
  - 第二轮 `emb`（加 `d_emb_vram` + 双卡 `gpu_anchor_emb`）：`hs1_ev` short 77.1 / 16K 200.3 / code 81.3，`hs0_ev` short 77.3 / 16K 240.1 / code 80.5；`hs1_ev`、`hs0_ev`、`hs0_ev_prof` 三项输出 100% 一致（diff 全 -1）。脚本未自动改 `--host-selector`（8083 仍以 `host_selector=1` 运行新二进制，冒烟 77.3 tok/s）。
  - `[PROFILE]`（`emb/hs0_ev_prof`）：`avg_draft` 仍为 **6.22~6.26 ms**（说明草稿耗时主要是 GPU 图内计算而非主机/PCIe 往返）、`avg_target` **27.44 ms**、`avg_taps` **0.56 ms**。离线微基准显示草稿 5 层 Q4_K GEMM 合计 2.69 ms（FFN 宽 19968，全在 GPU1 单卡跑）+ LM 头 ~1.1 ms，其余 ~2.3 ms 为 conv/rmsnorm（grid 仅 16 block）、split-K attention、topk16 等小 kernel。贪心路径每轮 PCIe 流量已降到 ~120 字节（4B anchor H2D + 64B D2H + argmax D2H），同步开销占比 <0.5%。
- **Full TP（QKV/WO 也分片进双卡图）A/B 已证伪并从源码彻底回滚**（2026-12-27 02:40，`matrix_runs/ftp-summary.json`）：
  - 曾把 `run_qkv_tp_decode` / `run_wo_tp_decode` 改写为图安全的 NVLink UVA + `cudaMemcpyAsync` + `branch2` 融合（`GLIMMER_TP=1` 覆盖 48/52 层，双卡图正常捕获 W=6）。结果 `avg_target` 反而从 27.4ms 涨到 **33.4~34.0ms**：short **68.3**（对照 FFN-only 76.3）、code **68.8**（对照 81.2）、16K prefill **2005**（对照 2396）。原因：每层从 1 次跨卡同步往返变成 3 次（QKV、WO、FFN），加上更小的分片 kernel、4 次 P2P 拉取与组装开销，远超省下的单卡计算时间。该实验代码已从 `glimmer_engine.cu` 全部撤回（`wo_branch2` 等零残留），保留仅 FFN TP 方案。
  - **回滚后干净重编线上 8083 实测**（配置不变：`TP_FFN=1, SUFFIX_WIDE=0, --draft-k 5, host-selector 1`）：散文 **77.1~80.1 tok/s**、代码 **81.4~82.2 tok/s**（相对最初默认 K8 基线 short 52.9 / code 58.0 提升约 **+45% / +41%**），日志确认 `device-VRAM embedding table ready (2.50 GiB on GPU0)`、`ffn_layers=52/52`、多卡图 `W=6` 正常捕获，源码与 `strata-glimmer.exe` 一致。
  - **线上 8083 直接长上下文复测**（`tp_work/longctx_runs/v4_online.json`，不停机直接打 8083）：64K prefill **2351.7**（vs `same_mgraph` 2332.5 略升）/ decode **89.0**（基线 K8 50.1，+78%；`same_mgraph` 当时 105.4 属 suffix 轨迹波动区间 89~105）、128K 增量 prefill **1821.4** / decode **94.7**（基线 46.6，**+103%**；`same_mgraph` 80.8）；测试前后两卡空闲显存稳定在 **3.42 / 2.99 GB**（含 2.5 GiB `d_emb_vram`），8083 健康检查 200。
  - **真实代码编辑负载实测（8083 线上，`tp_work/code_workload_results.json`，材料为真实 303 行 `connections.py` 全文件 ~3.2K token）**：
    - 定点修改并返回完整文件（贪心 temp=0）：decode **210.3 / 205.1 tok/s**（draft 接受 1356/1800 ≈ 75%，suffix 复制大幅命中；`exit_code` 修改正确生效，prefill 1796 tok/s，二次请求命中前缀缓存后 `prompt_n=1`）。
    - 给文件新增一个函数并返回完整文件（贪心）：**123.1 / 133.2 tok/s**。
    - 从零写代码模块（贪心，模型先输出长 thinking）：**84.3 / 84.0 tok/s**。
    - 同一编辑任务 `temperature=0.7` 采样（走 eager 非图回退）：**126.1 tok/s**。
- **新增启动参数 `--draft-min-prob P`（默认 `0.0` 关闭，实测建议保持关闭）**（2026-12-27 03:00，`cutoff_runs/summary.json`）：
  - 实现：`GlimmerOptions::draft_min_prob` + `glimmer_main.cpp` CLI 解析（合法范围 `0 <= P < 1`）；开启时在 GPU 上用 `k_draft_chosen_prob` 按草稿 LM 头 `w.logits`（同 `glimmer_logit_epilogue` scale/softcap）计算每个被选草稿 token 的真实 softmax 概率，`filter_draft_by_prob` 从第一个 `p < P` 的位置截断其后所有草稿；第 1 个草稿都低于阈值时走 `emit_one_width1`（W=1 图）单步解码。默认 `P=0` 时完全跳过概率 kernel 和额外同步，零开销。要改阈值直接在 `strata-glimmer.json` 的 `args` 里加 `"--draft-min-prob", "0.2"` 即可。
  - 阈值 A/B（K5，其余同线上配置）：`0.0` short 72.3 / code **82.1** / edit **207.9**；`0.2` 74.5 / 80.6 / 205.7；`0.35` 70.1 / 74.0 / 202.2；`0.5` **65.7 / 70.2 / 196.6**。
  - 结论：**截断在 V100 上得不偿失**——虽然 `0.2`/`0.5` 把提案数从 1810 砍到 1528 而接受数几乎不降（1354→1349），但 V100 verify 是权重 HBM 带宽主导，W=3..6 行验证耗时几乎不变，少送草稿省不了验证时间反而丢低概率位置的命中 token，外加每轮多 1 次概率 kernel 与额外流同步。与 NInfer 官方“不带置信度下限检查所有提案”的设定一致。**生产 `strata-glimmer.json` 保持不传该参数（即默认 0.0 关闭）**。

### 0.11 草稿 Q6_K 回退根治（2026-12-27 03:40，线上已切到 v5）

- **现象**：v4 下 `avg_draft` 高达 6.2~7.2 ms（代码负载基本无 suffix 时 ~7.05 ms），而同样形状的独立草稿图复刻只要 **4.40 ms**。
- **排除过程（纯 GPU 探针与图节点转储，所有临时诊断代码均已从源码删净）**：
  - `graph_draft` 确实捕获成功并运行（`exec=1 graph_used=1`），CPU 端 `pre`/`launch`/`suffix peek` 合计 **< 0.12 ms**。
  - 用 `%globaltimer` + `clock64()` 实测 GPU1 SM 频率：背靠背、带同步间隙、双卡扫显存后跑草稿图全程锁死 **1537 MHz**，排除功耗降频与 L2 冲刷，复刻图在所有这些条件下均稳定 **4.39~4.40 ms**。
  - **决定性证据**：转储真实 `graph_draft` 全部 176 个节点的 `grid/block` 后发现，5 层里**第 2、4 层**的 `wv` 和 `down` 不走 `q4k_block`（`grid=(16,13)` / `grid=(104,2)`），而是走 `k_f32_to_f16` + 6~7 个权重分块反量化 kernel（`grid 1024` / `grid 1664`）+ GEMM 的 **prefill 慢路径**；第 0、1、3 层全部正常。
  - **根因**：草稿 GGUF 是混精量化——45 个矩阵为 Q4_K（type 12），唯独 **4 个矩阵 `blk.2.attn_v.weight`、`blk.2.ffn_down.weight`、`blk.4.attn_v.weight`、`blk.4.ffn_down.weight` 是 Q6_K（type 14）**。`glimmer_model.hpp` 的 `load_mat` 因历史 `pack_q6k` 不完全 bit-exact 刻意跳过所有 Q6_K 的 Volta 打包，使这 4 个矩阵每轮草稿都执行“反量化成 FP16 权重 + GEMM”回退（仅 L2/L4 的 `down` 就占约 2.4 ms/轮）。
- **修复（已合入并在线运行）**：
  - 新增干净室自包含头文件 `engine/src/glimmer/glimmer_q4k_quant.hpp`：`quantize_rows_q4k`（RNE float→fp16、标准 Q4_K 12B scale/min 编码与 nibble 排布，8 线程按行并行，不依赖也不引入 ggml）。
  - `glimmer_model.hpp`：`load_mat` 末尾新增可选参数 `bool q6k_repack_q4k = false`（默认 `false`，主模型/其他后端零影响）；在 Volta `within_pack_cap` 分支内，当 `q6k_repack_q4k && qt == 14` 且 `v70::pack_supported` 时，先 `dequant_row(14)` 到 F32，再量化成标准 Q4_K 原始块并走原有 `v70::pack_q4k` 打包成 2304B tile（`m.qtype=12, packed=true, tiles_kind=0`）。`load_draft` 层内矩阵加载传入 `true`（遇到 Q4_K 不触发，仅这 4 个 Q6_K 生效），日志打印 4 行 `[glimmer] draft Q6_K ... repacked as packed Volta Q4_K`。
- **离线验证**（`tp_work/test_q6k_to_q4k.cu`）：4 个矩阵 `pack_q4k` 全部通过；相对 L2 量化误差约 **7.9%**（正常 Q4_K 水平）；`q4k_block` 实测 `down` **0.153 ms/个**、`wv` **0.018 ms/个**；加载时量化总耗时 **~0.23 s**。附带收益：打包后比原始 Q6_K 更小，**GPU1 空闲显存净增约 90 MB**（当前 GPU0/GPU1 空闲 3444 / 3080 MiB）。
- **端到端 A/B**（同机同请求，`q6k_base.json` vs `q6k_ab_runs/candidate.json`，生产配置不改参数、`--draft-min-prob` 仍关闭）：
  - short256：基线 76.3/77.1/77.1（中位 77.1）→ **83.3 / 80.1 / 81.9（中位 81.9，+6.2%）**
  - code 写 LRU：基线 82.1 / 81.2（接受 166/452、165/457）→ **86.9 / 87.0**（接受 165/457，**接受率不降**），线上 8083 实测 **86.5**
  - edit 定点编辑：210.3 → **214.7**（suffix 主导）；16K：dec 204.1 → **210.1**、pp 2396 → 2401（prefill 未受影响）
- **草稿剩余耗时结构（微基准参考）**：LM 头 `tiles70::block(kIQ4XS, N=202048, K=6656, T=15)` 约 **1.12~1.19 ms**（721 MiB，~620~650 GB/s）；`launch_logits_epilogue_topk16` 在均匀/随机均匀 logits 上 0.07 / 0.236 ms（真实 logits 分布下是草稿尾部一个可挖点）；gate+up 5 层合计约 1.17 ms（每层两 GEMM ~0.234 ms）；每层非 GEMM 小 kernel 合计 ~0.07 ms，已比较紧凑。
- **线上配置**：`strata-glimmer.json` 保持 v4 的参数与 env 不变（`--draft-k 5`、`--host-selector 1`、`--suffix 1`、`--split-layer 25`、`--prefill-chunk 1536`、`--ctx 524288`，env `GLIMMER_TP_FFN=1`、`GLIMMER_SUFFIX_WIDE=0`），二进制已包含本次改动且所有诊断桩已清除。
- **后续可挖方向**：主模型 target verify `avg_target` 仍约 27.3 ms（双卡合计权重带宽约 440 GB/s/卡量级，低于 HBM 峰值），是最大的剩余杠杆；草稿 LM 头 `tiles70` kIQ4XS kernel 的 LDS 查表/屏障优化是第二杠杆。
- **已证伪的 tiles70 方向（勿重试）**：`k_block` 的码表从共享内存 `s_t` 改为全局内存 `__ldg` 查表（L1 读码表、省掉 smem 表装载与 bank 冲突的假设）在 2026-12-27 离线微基准中明确变慢：52 层真实混精 FFN 本地半分片序列慢 **18%~22%**（12.57→15.29 ms），草稿 LM 头 `kIQ4XS` 慢 **18%~22%**（1.14→1.40 ms，各 warps/tb 组合全负收益）。原因是无合并随机 `__ldg` 在 Volta L1TEX 上波前（wavefront）事务数远多于共享内存并行 bank 访问。生产 `glimmer_tiles70.cu` 未做任何改动。

### 0.11.1 草稿 `df_fc`（`fc.weight`）补开 Volta 打包（2026-12-27 04:05）

- **发现**：草稿 `fc.weight`（K = n_taps×n_embd = 33280，N = 6656，Q4_K 124.6 MB）不在草稿 45 个层内矩阵直方图统计范围内，且 `load_draft` 传了 `allow_volta_pack=false`（旧注释担心 scratch/raw 布局），同时 `max_pack_elems = n_ff×H = 1.33 亿` 也小于它的 `2.21 亿` 元素——两道闸把它挡在 Volta 打包之外。
- **它每轮都在跑**：`ingest_draft_taps(commit_n, pos)`（`commit_n = accepted+1`）在图外 eager 调 `project(w, model.df_fc, ...)`。未打包时 `project_inner` 在 T≤16 全部落到 `glimmer_gemv_q8_1`（DP4A GEMV 列数线性耗时）。离线实测真实权重：
  - 未打包 `quant+gemv`：T=2 **0.263 ms**、T=4 **0.573 ms**、T=5 **0.587 ms**、T=6 **0.702 ms**、T=8 **0.936 ms**；
  - Volta packed（`to_f16_perm`+`q4k_block`）：全宽度 T=2..8 恒定 **0.22~0.24 ms**（T=4~8 提速 **2.5x~4.3x**）；`pack_q4k` 打包成功且打包字节数 == 原始 GGUF 字节数（**零额外显存**）；与 gemv 输出 rel_L2 差约 0.007（FP16 WMMA 累加序差异）。
- **改动**：`glimmer_model.hpp` 中 `df_fc` 的 `load_mat` 改为 `allow_volta_pack=true, max_pack_elems=0`（`pack_supported` 对 K=33280（130×256）、N=6656（416×16）原生满足；T=1 自动走 packed `q4k_vec`）。
- **线上窗口实测**（`fc_win_runs`）：
  - `GLIMMER_PROFILE=1`：`avg_taps` 从 **0.56~0.60 ms 降到 0.41~0.43 ms**；`avg_draft` 4.53 ms、`avg_target` 27.22~27.28 ms 不变。
  - 纯吞吐（与 v5 基线对比）：short 80.7/81.6/76.7（中位 80.7 vs v5 81.9，噪声内）、code 86.4/86.6（vs v5 86.5~87.0，噪声内）、edit **223.2**（vs 214.7，suffix 轨迹敏感）、16K dec 207.9 / pp 2401.3（pp 与 v5 2401 一致）。单轮净收益约 0.17 ms（~0.5% 周期），幅度小但稳定且 0 显存代价，予以保留。

### 0.12 两条核心工程教训与已固化的常规诊断（2026-12-27，必读）

1. **教训一：Profiling 必须全层扫描，禁止单层采样。** “只打印第 0 层”让本次 Q6_K 回退排查多绕了一整轮——草稿的 4 个 Q6_K 恰好全分布在第 2、4 层，第 0 层恰好全是正常的 packed Q4_K。**层间异质性（混精、条件分支、cache 状态、加载期打包失败回退）是这类 bug 的温床**。本次立功的是“把图节点按层分组后做全层签名对比”，现已固化为引擎内置诊断：
   - **图节点全层分组对比**：启动引擎时设环境变量 `GLIMMER_GRAPH_NODE_AUDIT=1`（默认关闭、零开销），`audit_graph_node_layers`（在 `glimmer_engine.cu` 中 `run_or_capture_graph` 上方）会在目标双卡 CUDA Graph 和草稿 `graph_draft` 首次捕获完成后各跑一次：
     - 对全部节点构造**纯结构签名**（kernel 只取 `gridDim`/`blockDim`/`sharedMemBytes`，**不含 `kp.func`**——目标模型混精 `tiles70::Kind` 模板不同导致函数指针每层不同，含 `func` 会全是误报；memset 含字节宽度，memcpy 记 `C`）；
     - 自动挑选“出现次数多且间距变异系数 CV<0.15 最均匀”的节点签名作层锚点，**严格用相邻锚点之间的闭开区间 `[pos[k], pos[k+1])` 分组**（绝不自行向尾部延伸拼接非层节点，否则最后一组会把 LM 头等尾部节点拼进来产生假异类）；
     - 按组内签名序列精确聚类成若干结构类，输出一行总览与最多 6 个少数派类别摘要（总输出行数有硬上限，绝不刷屏）：
       `[graph-audit] <tag>: nodes=... groups=... prefix=... tail=... classes=K sizes=[s1,s2,...]`，少数派类打印 `class size=.. groups=[..] len=.. (major ..) diffs: ...`。
     - 实测健康基线（`stage_win2_runs/B_audit_only`）：草稿 `draft_graph: nodes=160 groups=4 ... classes=1 sizes=[4]`（全部层块同类）；目标 `target_dual_graph_W6: nodes=1831 groups=105 ... classes=9 sizes=[43,30,13,9,5,2,1,1,1]`（锚点每层出现 2 次所以切出约 2×52 段，类别大小分布对应 Q4_K `wq`（4 层用 128 线程 `q4k_block`）与 `tiles70`、gate/up `kind_g==kind_u` 合并与拆开发射等**合法结构差异**——看 `classes` 和 `sizes` 是否出现**新的突变小组**即可，不要求目标模型只有 1 类）。
   - **旧 `.dec-diag` 全层阶段计时在双卡上已确认损坏，切勿使用**（2026-12-27 实测复核）：在 `E:\strata-v100\.dec-diag` 建标记文件后，引擎关闭 dual graph 走 eager，并把在 dev-0 上下文创建的 `dec_ev` CUDA event 录到 dev-1 的 stream 上（`diag_layer`），直接触发 `glimmer v70 f16 permute: invalid resource handle`，随后请求 HTTP 400（此前一次还连带报出 `glimmer_gemv_q8_1 failed for qtype=12 K=33280 ... T=3`）。测量逐阶段耗时应改用：
     - `GLIMMER_PROFILE=1`（图内运行，每请求打印 `[PROFILE] avg_draft / avg_target / avg_taps`）；
     - 或在 `diag_layer` 同款位置插 `%globaltimer` 写本卡显存缓冲（每层时间戳全在同一条 stream 上，兼容 CUDA Graph，无跨设备 event 问题）的临时探针（测完必须移除干净）。
   - 微基准测试同样必须覆盖全部层或报告逐层数据，禁止只测第 0 层再乘层数外推。

2. **教训二：加载时打印权重精度分布直方图。** 一行日志就能让“混精 GGUF + 刻意跳过的打包路径”这类组合在启动时现形，而不是跑几十秒窗口才发现。**已固化为引擎启动时默认打印的两行日志**（`glimmer_model.hpp` 中 `load` / `load_draft` 末尾，无需任何开关）：
   - `[glimmer] draft all-layer GGUF qtype histogram: Q4_K:41 Q6_K:4 (total=45) | loaded: packed=45 unpacked=0`（若存在未打包矩阵，还会紧跟 `| unpacked qtypes: ...` 列出其类型）。
   - `[glimmer] target all-layer GGUF qtype histogram: ... | owner mats packed=... unpacked=... ffn_tp_layers=52 attn_tp_layers=0 ...`
   - 解读规则：`GGUF qtype` 是原始文件量化类型直方图（全层矩阵，`total` 应与模型矩阵数吻合）；`packed/unpacked` 是加载后实际落到 Volta packed 快路径的数量。如果某量化类型大量落入 `unpacked`，就要立刻检查它对应的 `project`/`ffn` 路径是否会掉进慢速 prefill 回退。

### 0.12.1 主模型 W=6 双卡图内逐阶段精确计时（2026-12-27 04:13，`%globaltimer` 探针，已移除干净）

- **方法**：临时在 `forward_target_body` 的层循环设备设置完成之后（注意原代码 `cudaSetDevice(d)` 在循环顶 `if/else` 之后才执行，若放循环最顶对 GPU1 层发射 kernel 会因当前设备仍是 GPU0 报 `invalid resource handle`）和既有 4 个 `diag_layer(l, 0..3, w.stream)` 位置插 1 线程 `k_stage_stamp_tmp` kernel（读 `%%globaltimer` 写本卡预分配显存缓冲）。每层 5 个时间戳全部在同一条 `w.stream` 上，兼容 CUDA Graph 捕获，无跨设备 CUDA event 上下文问题。第 8 次 W=6 图发射后回读一次打印，测完已从源码完全删除并重链干净 exe 恢复 8083。
- **结果**（图内实测 52 层合计，与 `GLIMMER_PROFILE=1` 的 `avg_target ≈ 27.2 ms` 加上图尾 logits/argmax ~1 ms 吻合）：
  - `qkv`（`wq + wkv + wgate` 投影）：**6.66 ms**（每层均值 ~0.128 ms；GPU0 段合计 3.21、GPU1 段合计 3.45，因各层串行执行，全部计入关键路径）；
  - `attn`（纯注意力 + gate）：**2.55 ms**（每层 ~0.049 ms）；
  - `wo`：**2.71 ms**（每层 ~0.052 ms）；
  - `ffn`（从 wo 后包含 post_attn_norm/ffn_norm、`run_ffn_tp` 双卡并发本地半分片、跨卡等待、residual rmsnorm、tap 层拷贝）：**14.25 ms**（每层均值 ~0.274 ms）；
  - **各层 sum 总计 = 26.17 ms**（FFN 占 **54%**，注意力侧 `qkv+wo` 合计 **9.37 ms 占 36%**，纯 `attn` 占 **10%**）。
- **FFN `down` split-K / `target_blocks` 参数调优已证伪无收益**（真实权重离线微基准 `bench_ffn_real.py` / `run_interleaved_down.py`，每个 Kind 抽真实 FFN 半分片打包，避免 `cudaMemset` 均匀字节造成共享内存广播零冲突的假高带宽）：
  - 52 层本地半分片序列在默认 `gu(160,8) dn(160,8)` 下为 **12.55 ms**；`dn tb=140`（同 splits=3）交错 A/B 实测 **12.55 ms 完全持平**；`dn tb=192` 12.91 ms、`dn warps=4` 15.69 ms 均更慢。单轮顺序测出的 `tb=140` 12.58 vs `tb=160` 13.78 差异只是**首个候选冷启动测量偏差**，交错复测即消失。
  - 结论：FFN 本地计算 12.55 ms + 跨卡等待/norm/tap 约 1.7 ms = 图内 14.25 ms。`k_block` 对 IQ 类的随机共享内存码表查表（IQ3XXS 每 warp 每 superblock 64 条 LDS.64，且 8B 表项只映射 16 个 bank 对）已接近 Volta 共享内存带宽下限，**不要再去扫 `down` tb/warps 或重试 `__ldg`**；剩余杠杆主要在跨卡同步/重叠或计算量本身。 一行日志就能让“混精 GGUF + 刻意跳过的打包路径”这类组合在启动时现形，而不是跑几十秒窗口才发现。**已固化为引擎启动时默认打印的两行日志**（`glimmer_model.hpp` 中 `load` / `load_draft` 末尾，无需任何开关）：

### 0.12.2 `--kv q8_0 --kv-swa auto` 长上下文 A/B 已证伪（2026-12-27 04:20，线上保持 `--kv fp16` 不动）

- **背景**：外部审查建议把 `--kv fp16` 降为 `q8_0` 防止“512K KV 撑爆 DDR3 RAM”。实际模型 `n_kv=2`、`head_dim=128`（`kv_dim=256`），52 层中仅 **13 层为全局注意力层**（`sw_pattern` 每 4 层 1 层），39 层为 SWA（窗口固定 `sliding_window=2048`，环形 KV `swa_ring=3584`）。FP16 全局 KV 跑满 512K 也仅占 **6.50 GiB 显存**，启动日志明确 `host_mib=0.0`（**0 MiB 主机 RAM 驻留，无换页**）；`--kv-swa` 只是 SWA 层 KV 精度选项（`auto`→`fp16`），与上下文截断无关。本机内存为 64 GB DDR5-6000。
- **同窗口同二进制 A/B**（`kv_q8_runs/`，64K 全量预填 + 192 token 贪心总结，再续到 128K 增量预填 + 192 token 总结，`--kv-swa auto` 两者均为 fp16）：

| 指标 | `--kv fp16`（线上保留） | `--kv q8_0`（全局 13 层） |
|---|---|---|
| KV 启动确认 | `kv_global=fp16(res=13/13,host_mib=0.0)` | `kv_global=q8_0(res=13/13,host_mib=0.0)` |
| 64K prefill tok/s | **2343.5** | 2332.0 |
| 64K decode tok/s（draft 接受） | **109.4**（150/298） | **98.3**（146/310），慢 10.2% |
| 128K 增量 prefill tok/s | **1823.1** | 1804.2 |
| 128K decode tok/s（draft 接受） | **86.4**（144/310） | **61.0**（125/403），慢 29.4% |
| 128K 时两卡空闲显存 MiB | 3117 / 2751 | 4557 / 4431（多省约 1.5 GB/卡） |

- **结论**：q8_0 的全局 KV 只有 13 层×256 维，本身读取量很小（图内纯 `attn` 阶段仅 2.55 ms/轮，不是带宽瓶颈），量化后反而给 attention kernel 增加反量化开销（64K 接受率相近时 dec 仍慢 10%），且数值扰动使生成轨迹分叉后草稿接受率下降（128K 文本在第 126 字符处分叉，两者总结语义均正常但 q8_0 路径更短、接受数 125 vs 144）。线上 `strata-glimmer.json` **保持 `--kv fp16 --kv-swa auto` 与 `--ctx 524288` 不变**。

### 0.13 小 N 投影调优与 `wkv`（Q8_0 K+V 拼接矩阵）补打包上线 v6（2026-12-27 04:35）

- **前提：图内计时已给出关键路径分布**（见 0.12.1）：`qkv` 6.66 ms / `attn` 2.55 ms / `wo` 2.71 ms / `ffn` 14.25 ms。`wq/wgate/wo` 投影的 `target_blocks`/`warps` 离线扫描（真实 52 层打包权重，`bench_attn_proj_tb.py`）为近零收益：
  - 52 层 `to_f16_perm + wq + wgate` 基线 `(160,8)` = **4.89 ms**，交错复测最优 `(96,16)` 仅 **4.77 ms**（快 0.12 ms）；`wo` 基线 **2.36 ms**，最优 `(240,8)` 2.35 ms（持平）。`q4k_block` 保持 `v70::kDefaultTargetBlocks=240` 不动，生产未改这部分参数。
  - 但对比发现：`perm + wq + wgate` 只占 4.89 ms，图内 `qkv` 却为 **6.66 ms**——多出的 **~1.7 ms** 花在 `wkv`（52 层 Q8_0 K+V 拼接，K=6656、N=512）的未打包投影上（52 层 DP4A GEMV 离线实测 ~1.5~1.6 ms）。
- **根因**：`glimmer_model.hpp` 的 `load_kv_stacked_or_split` 在 K/V 均为 Q8_0 时手工把两矩阵原始字节拼接上传并返回，**绕过了 `load_mat` 的 Volta 打包分支**，因此直方图里长期有 `unpacked qtypes: Q8_0:104`（即 52 层 `wk/wv` 视图）。`tiles70` 本身支持 `kQ8`（`Kind=10`，`decode16` 纯位运算反量化无码表查表），打包后每层 packed 字节数与原始 Q8_0 **完全相等**（均 3.62 MB）。
- **修复（已在生产源码并在线运行）**：全部位于 `glimmer_model.hpp`：
  - `load_kv_stacked_or_split` 新增默认 `false` 参数 `bool pack_kv_q8 = false`，仅目标模型加载调用处传 `opts.tiles70_sm70`。
  - Q8_0 拼接分支在保留原始 `d_base` 缓冲给 `out_wk/out_wv` 非拥有视图继续可用的前提下（`d_base` 与 packed 缓冲都经 `gpu_alloc_upload` 登记进 `allocs_dev*_`，析构统一释放，无泄漏、无悬空指针；`repack_one`/`add_cand` 均跳过 `packed` 或非 `owns_mem` 视图），用 `tiles70::kind_of` + `tiles70::pack` 打包 `out_wkv` 并设为 `packed=true, tiles_kind=kind` 指向新 GPU 缓冲。
  - 直方图修正：`wkv` 已 packed 时只计 `wkv` 一次并跳过 `wk/wv` 视图，现在启动日志为 `owner mats packed=208 unpacked=0`（目标属主矩阵 100% 进入 packed 路径）。
- **离线精度**：52 层全部 `wkv` 对比 `gemv_q8_1` 参考输出，最大 rel_L2 = **0.00377**（FP16 WMMA 累加序正常差异）。
- **端到端 A/B**（`wkv_win_runs/`，先在同运行状态的 8083 上测基线再停机链接新二进制对比，生产参数/env 完全不变）：
  - `avg_target`：**27.22~27.28 ms → 26.61~26.67 ms**（稳定省 ~0.6 ms/轮，与离线预测 0.5~0.6 ms 一致）。
  - **code**：86.5 / 86.5 → **88.4 / 88.5 tok/s**（草稿接受 164/462 → 165/460，接受率不降）。
  - **16K**：dec 213.0 → **222.1 tok/s**，pp 2400.4 → 2398.0（不变）。
  - edit：232.2 tok/s（suffix 轨迹敏感）；short：77.9/80.4/80.6（中位 80.4，三次均在第 **525** 字符处与基线分叉——ULP 级累加顺序差异导致的正常英文措辞分叉，非异常；code 在第 **1081** 字符处分叉，文本均正常）。
  - **显存代价**：因保留原始 `d_base` 供视图使用，两卡各多用约 **110 MiB**（当前线上空闲显存 GPU0 **3336 MiB** / GPU1 **2964 MiB**），余量充足。若未来想省回这 110 MiB/卡，可在确认所有回退路径都走 `wkv` 后再释放/不分配 `d_base`（当前保留更稳妥）。

### 0.13.1 FFN 阶段跨卡同步/子区间拆解：跨卡开销很小，大头是 GEMM 本身（2026-12-27 04:37，探针已完全移除）

- **测量方法**（`ffn_dbg_runs/`，临时 `%globaltimer` 探针，测完源码已还原干净、重编干净 `.obj` 并拷回干净 v6 exe 恢复 8083）：在每层 FFN 阶段细分为 `preNorm`（pre-FFN `launch_residual_rmsnorm`）→ `gap`（norm 结束到 owner `ffn_tp_shard_compute` 前）→ `ownFFN`（owner 半分片 FFN 在 `w.stream` 上执行）→ `waitPeer`（`cudaStreamWaitEvent(w.stream, ev_tp_down[p])` 之后的 owner 流等待）→ `postNormTap`（post-FFN residual rmsnorm + tap 层拷贝）五段，同时在 `wp.stream` 上记录 `peerFFN` 起止。
- **52 层合计结果（图内 W=6 实测）**：
  - `preNorm` **0.489 ms** + `postNormTap` **0.588 ms** = **1.08 ms**（两个融合 rmsnorm 各约 5~6 µs/层的小 kernel 执行时间）；
  - `gap` **0.250 ms**（~4.8 µs/层流切换间隙）+ `waitPeer` **0.519 ms**（~10 µs/层跨卡事件唤醒与对端稍晚完成）= **跨卡同步/间隙合计仅 0.77 ms**；
  - `ownFFN` **12.774 ms**（peer 本地 FFN 合计 **12.42 ms**，min/max 每层 0.216~0.280 ms）——与离线真实权重本地半分片 12.55 ms 一致，**GEMM 本身占 FFN 阶段约 87%**；
  - 五段合计 **14.62 ms**（与此前 14.25 ms 吻合）。修正跨卡时钟偏移后，对端 `peer` 几乎与 `owner` 同时开工（仅早几微秒），不是“对端迟迟不启动”。
- **诊断坑记录（重要）**：同机两块 V100 的 `%globaltimer` **并不互相同步**，本次实测 dev1 与 dev0 的 `globaltimer` 恒定相差约 **519.89 ms**（跨卡相减若不先标定偏移会得到 ±519 ms 或 uint64 下溢成天文学数字）。**`%globaltimer` 只用于同设备同 stream 上的区间差**；跨设备先后关系靠 CUDA event 依赖（如 `o4` 在 `p7` 之后约 15 µs 这一依赖事实可校验偏移）校验。
- **结论**：FFN 跨卡同步/等待结构已经很紧，即使把全部 0.77 ms 跨卡间隙压成零，verify 最多也快约 2%，**不值得为此改复杂调度**。剩余真正大头是 `k_block` 的 GEMM 执行（本地 FFN ~12.8 ms、`wq+wgate` ~4.9 ms，有效权重带宽仅约 185~280 GB/s）。要进一步大幅突破（例如向 120~150+ tok/s 迈进），需要更高效的低比特解码 GEMM 结构（改变每线程瓦片/双缓冲流水线/减少随机查表依赖）或 NInfer 式深度融合，而非继续调参。

### 0.14 v6 线上全量回归与 NInfer 路线 / 低比特 GEMM 结构调研（2026-12-27 05:10）

#### 0.14.1 v6 生产 8083 稳定性与正确性回归：8/8 全部通过

在不中断 8083 的前提下，对当前干净 v6 二进制（`wkv` 打包 + `df_fc` 打包 + 草稿 Q6_K 重打包 + 默认权重直方图 + 可选图审计）跑了完整线上回归（脚本 `tp_work/regress_v6.py`，明细 `tp_work/v6_regress_results.json`）：

| 测试项 | 结果 | 关键指标 |
|---|---|---|
| 贪心长输出：中文分布式技术说明（1200 tok） | PASS | 67.3 t/s，0 U+FFFD，`finish=length` |
| 贪心长输出：Python LRU+TTL+pytest（1200 tok） | PASS | 105.1 t/s，0 U+FFFD |
| 贪心长输出：Softmax 交叉熵梯度推导（1200 tok） | PASS | 97.0 t/s，0 U+FFFD |
| `temperature=0.7, top_p=0.95` 采样 2 次（各 512 tok） | PASS | 82.6 / 82.7 t/s，0 U+FFFD，Leviathan 采样路径正常 |
| 32K 埋针检索（实测 33,412 prompt tok，密码 `739184`） | PASS | 命中 `739184`；pp **2464.2 t/s**，dec **103.3 t/s** |
| 同 prompt 二次请求验证前缀缓存 | PASS | `cached=33550, prompt_n=1`，wall **16.69s → 3.13s（5.33×）**，仍命中 `739184` |
| `connections.py` 真实定点编辑（两处指定修改） | PASS | `exit_code: int = 4` 与 `DEFAULT_TIMEOUT = 30` 均准确写入；**231.9 t/s**（草稿接受 1354/1801） |
| 服务日志增量与进程健康 | PASS | 新增 `native ERR` / `exhausted` / `Traceback` = **0**，`/v1/models` 200 |

- **采样可复现性说明（非 bug）**：两次未传 `seed` 的 `temperature=0.7` 请求得到逐字相同结果，是因为引擎默认 `seed=42`（`glimmer_engine.cu` 中 `opts.seed ? opts.seed : 42ULL`），且采样使用位置确定性哈希 `exp_race_u(seed, abs_pos, token_id)`；前缀缓存命中同一 `abs_pos` 后随机数序列完全确定。额外验证不同 `seed`（101 vs 202，`temp=0.8`）：输出明显不同，速度 70.2 / 73.9 t/s，确认采样确实生效而非退回贪心。
- **测试脚本自身 bug 记录**：首跑脚本 `run_test` 用 `r.pop("pass", True)` 把前 5 项的 `"pass"` 从字典里弹出，导致 JSON 顶层 `all_pass` 汇总成假 `false`（控制台打印的 8 行 `pass=` 实际全为 `True`）。已改为 `r["pass"] = r_pass` 保留字段，并从落盘指标逐项重算确认 **8/8 全过**。

#### 0.14.2 NInfer 调研：先分清三条不同代码线与模型，别把 NVFP4 的 200 t/s 直接对标 IQ3_XXS

本机与网络资料交叉核对后，NInfer 实际存在**三条容易混淆的代码线**：

1. **本机安装的 `F:\NInfer-Windows-V100X2-0.1.3`（Apache-2.0，`Havensky-stack/windows-ninfer-V100X2`）**
   - 继承自 `geoffwatts/ninfer-v100`（Volta 内核）、`tuxKOH/ninfer-V100X2`、`wamansou/ninfer-tp2-1m`（TP2）与 `ww485000/ninfer-windows-v100`。自带唯一模型是 **`Qwen3.8-27B-Coder390-W4A4-MTP-DFlash2.ninfer`（22.16 GiB）**；`使用说明.txt` 明确写明**不支持普通 GGUF**，只加载 `.ninfer` 制品。
   - **用户记忆中“NInfer 双 V100 Qwen3.8 27B 跑到 200 tps”的真实出处**：`geoffwatts/ninfer-v100` README 公布在 **Qwen3.8-27B NVFP4** 上，MTP **K=1**、草稿接受率 **99.2%** 时达 **218.98 t/s**，K=5 MTP 为 **199.58 t/s**（97.1% 接受率），DFlash2 K=7 为 **126.32 t/s**；而同一模型 `groupwise-int`（Q4/Q5 组量化）MTP K=5 仅 **130.96 t/s**、DFlash2 K=7 仅 **77.84 t/s**。作者原文明确标注 219 t/s 是 *“a deterministic continuation with unusually high, near-ceiling acceptance … a synthetic-corpus ceiling, not a general-generation rate”*；另在逐字复制 prompt 上 MTP 上下文查找可自动扩到 15 草稿跑出 201 t/s（平均 12.91 tok/轮）。
   - 速度差异主因是 **NVFP4 在 Volta 上的 QPN 预打包 FP16 Tensor Core 路径**：NVFP4 每个权重是 E2M1（仅 16 个离散值）× 16 元素组的 E4M3 缩放，乘积可精确落入 BF16/FP16；加载时在 GPU 上原地重排为 `mma` fragment 对应的 QPN 顺序后，反量化几乎不需要随机码表查表，配合 FP16 Tensor Core 直接乘加。这与 IQ3_XXS（8-bit 索引 → 256/512 项网格码本随机查表 + 符号位组合）的解码成本**不在一个量级**。并且该结论是在 **Qwen3.8 27B（4-bit NVFP4）+ 99% 接受率合成负载**上取得的，**不能直接当成我们这款 30B GSQ-RCO IQ3_XXS 在通用负载上的可达速度锚点**。

2. **`iamwavecut/ninfer-all`（文档站 `https://iamwavecut.github.io/ninfer-all`，同样 Apache-2.0）——唯一对同款 GSQ-RCO GGUF 原地执行的 NInfer**
   - 对 GGUF 各张量保留原量化格式，**激活统一量化成 `q8_1`**（32 值一组，一个 scale 一个 sum），按宽度分流（`docs/gguf.html`）：
     - **T=1..8（decode 与 6 草稿 verify）**：走向量核 `src/ops/linear/gguf/ggml_bridge_vec.cuh`（`vec_rows`）。每个 warp 管 2 行，lane `l` 负责第 `l, l+32, ...` 个 32 元素切片：先把权重切片**解码一次**成 8 个 `int32`（32 个 int8 字节），再与 T 列激活各做 8 次 `__dp4a`（`ggml_cuda_dp4a`），FP32 累加，最后 32 lane butterfly shuffle 归约。同层共享同一激活、同一输入类型的多个乘积可合并进最多 4 个乘积的一次发射（`jobs_kernel`），共享 `q8_1` 量化结果。
     - **更宽 prompt**：走 `mul_mat_q`（带 Ampere tile 表；IQ 系列在共享内存查码表 + 下一块权重预取重叠）；NVFP4 Blackwell 另有 W4A4 路径（与 Volta 无关）。
   - **NInfer-all 自己在 V100 上的实测数据**（`docs/ninfer-glimmer.md` 本地副本、`docs/performance/tesla-v100-2026-10.md`）：
     - Muse Glimmer IQ3_XXS 单卡 V100-SXM2 32GB（300W）：4K 无投机 decode **55.6 t/s**、4 草稿 **75.5 t/s**；64K 无投机 **51.0**、4 草稿 **69.3 t/s**；服务端 256-token 稳定测试 7 草稿 F16 KV 为 **52.6 t/s（4K）/ 47.8 t/s（64K）**，prefill 仅 **1000~1060 t/s**；单卡 V100 PCIe 16GB 无投机 **48.2**、默认草稿 **61.4 t/s**。同卡 NVFP4 路线更慢（仅 **20.7 t/s**）。
     - **对比结论**：我们双卡当前 code **88.5 t/s**、16K dec **222.1 t/s**、64K dec **~109 t/s**、32K pp **2464 t/s**，**已全面快过 NInfer-all 在 V100 上的官方公布速度**。它的 decode 比我们快的印象若来自 NInfer Windows 包，那是 Qwen3.8-27B NVFP4/Coder390 与合成高接受率负载的结果，不是这款 IQ3_XXS。
     - 官方对 Volta IQ 量化的瓶颈定性（`tesla-v100-2026-10.md`）：**“Volta multiplies integers only on its CUDA cores”**（整数矩阵乘没有 INT8 Tensor Core，FP16 Tensor Core 是另一回事）；**“IQ3_S's grid quantizations (IQ3_S, IQ3_XXS, IQ2_S) are bound by decoding, not by reading”**：5120×17408 矩阵在 T≤8 向量核上约 70 µs，即 **485–550 GB/s**（而同矩阵 IQ4_XS/Q4_K 能到 **704–785 GB/s**）。`gguf.html` 里 `mul_mat_q` 在 Tesla V100 对 `39936×6656` 的 `IQ3_XXS` 16 列实测 **504 µs，预取优化后 450 µs**（114 MB / 450 µs ≈ **253 GB/s 有效带宽**）。官方还明确总结：**“Verification of several drafts gains less than plain decode because the i-quants cost more arithmetic per byte … DFlash2's six-token verification is where the two meet”**。
   - **张量并行策略对比**（`docs/maintainer/tensor-parallelism.md`）：NInfer-all 对 Muse Glimmer 的 TP 切分 **2 个 KV 头的注意力 + 19,968 行 FFN**，每层做 **2 次跨卡归约交换**（一个 64-token decode 步共 104 次），LM 头与 DFlash2 drafter 也切分。我们此前实测 Full TP（QKV/WO 也切分）因跨卡同步从每层 1 次变 3 次，verify 从 27.4 ms 恶化到 33.4~34 ms，故只保留 **FFN TP（每层 1 次交换）+ owner 全量跑注意力** 是更适合我们同步开销结构的取舍，不建议改成 NInfer 式全层双交换 TP。

#### 0.14.3 硬核实测：Volta (sm_70) 无硬件 DP4A，NInfer `q8_1 + __dp4a` 向量路线不宜照搬

- 在本机 CUDA 12.8 上对 `sm_70` 用内联 PTX `dp4a.s32 %0, %1, %2, %0` 编译，`ptxas` 直接报 `Unexpected instruction types specified for 'dp4a'`（`dp4a.s32.s32` 四操作数形式由头文件 `sm_61_intrinsics.hpp` 发出，ptxas 对 `sm_70` 做软件展开，不像 Turing/Ampere 那样映射为单条硬件字节点积指令）。
- 用 `__dp4a` 加 `asm volatile` 屏障防编译器常数折叠实测（8 条独立累加链、满 occupancy）：**208.5 G 次 warp 级 `dp4a` 指令/s**，按每次展开约 2.35 条 SASS 整数指令估算已打满 V100 约 489.6 G SASS instr/s 的发射上限（等效 INT8 乘加约 26.7 T MAC/s ≈ 53 TOPS，但要消耗约 2.35 个发射槽/次，远贵于硬件 DP4A 的 1 槽）。
- 据此对 NInfer 的 `vec_rows`（`IQ3_XXS` T=6）做指令数粗算：每 lane 每 32 权重需 8 次 LDS 查表 + `ksigns`/`negate_bytes` 符号逻辑（约 80 条整数指令），再做 6 列 × 8 次 `__dp4a`（约 110 条 SASS）+ 12 次 `LDG.128` 激活读取，合计约 200+ SASS / 1024 权重。T=6 的每权重算术量约为 T=1 的 2.1 倍；按 NInfer 在 V100 实测向量核仅 27~36% 的发射效率外推，我们本地半分片 52 层 FFN 走该向量核预计需 **15~17 ms**，慢于现有 `k_block` 的 **12.55 ms**。**因此不引入 `q8_1 + __dp4a` 向量核替换 `k_block`**（`__dp4a` 仅在 T=1 GEMV 的 `wkv` 上曾比未打包快，但打包后 `wkv` 已走 `kQ8` TC 核）。

#### 0.14.4 低比特 GEMM 结构微基准实测（GPU1 真实权重离线，8083 未停服、生产代码未改）

测试夹具：`tp_work/bench_struct.py`（生成 `bench_struct.cu`）、`bench_mix.py` / `bench_mix2_run.py`、`bench_occ.py`。均使用**从 GGUF 抽出的真实权重经 `tiles70::pack` 打包**（52 层真实 `(kg, ku, kd)` 组合，本地 gate/up 各 `N=9984, K=6656`，本地 down `K=9984, N=6656`，`T=6`，基线 `gu(160,8) dn(160,8)`，同进程交错 A/B 消除首轮冷启动与跨进程频率漂移）。

- **基线资源画像**：`k_block<kIQ3S, 8>` 为 **64 regs/thread、20,752 B shared/block**（受寄存器文件限制最多 **4 blocks/SM = 32 warps = 50% occupancy**）。本地 FFN 基线耗时同进程约 **12.55 ms**（跨进程冷/热频率漂移下在 12.5~13.6 ms 间波动，必须看同进程相邻 A/B）。
- **证伪的结构改动**：
  1. **模板化 `kT=6` + `s_x` 双缓冲（每超块 1 次 barrier 替代 2 次）+ 只写 6 列激活（省掉 10 列零填充写）**：寄存器从 64 涨到 **79**（occupancy 掉到 3 blocks/SM），本地 FFN **12.81 ms vs 基线 12.56 ms（慢 ~2%）**。
  2. **去掉 `s_x` 共享内存、直接对全局 `x` 调用 `load_matrix_sync`（sb 循环零 barrier）**：**18.77 ms（慢 ~50%）**。证明 `s_x` 的共享内存中转和广播对 Volta WMMA 极重要，不能省。
  3. **强行拉高 occupancy（`__launch_bounds__(256, MinB)` 把寄存器压到 48 / 40，并叠加 `s_x`/`s_c` 共享内存把 smem 降到 16.7 KB）**：同进程 `prod` 13.05 ms vs `minb5_un` **13.03 ms**、`minb6_un` **13.06 ms**（差异 <0.3%，属噪声）。证明当前 `k_block` **不吃 occupancy、不吃 barrier 数量**（即使压到 40 寄存器产生 local spill 也同速），真正瓶颈是 `decode16` 内的 **随机 8B `LDS.64` 码表查表（bank 冲突重放）与半精度缩放乘加链**（每超块每 warp 64 次 `LDS.64` 查表）。
- **唯一稳定正收益的融合结构：异构 Kind 的“同输入多乘积单发射”融合（NInfer `jobs_kernel`/乘积共享思路在混精 GGUF 上的推广）**
  - **现状浪费**：目标 GGUF 是混精（GSQ-RCO），52 层中 **`gate` 与 `up` 的 `tiles70` Kind 相同的只有约 11 层**，其余 **约 41/52 层在 `ffn_tp_shard_compute` 中拆成两次独立 `tiles70::block` 发射**（`glimmer_engine.cu:5888~5898`）。每次单独 `N=9984` 只有 78 个 CTA（warps=8），按 `target_blocks=160` 公式会算出 **`splits=2`** → 每层多做 2 次 `cudaMemsetAsync` + 全部输出的 `atomicAdd`，且对端/本端两个独立网格尾部各自波次不齐。`wq` 与 `wgate` 更是只有 **2/52 层同 Kind**。
  - **POC 设计**：`k_pair<KA, KB, W>` 把 `gate` 与 `up` 的 16 行 tile 映射到同一次发射的连续 CTA 区间（`[0, bA)` 跑 Kind A，`[bA, nblocks)` 跑 Kind B），块内只有一个 Kind，**零 warp 分歧**；共享同一份输入 `x` 和加载节奏。合并后 `nblocks = 156`（warps=8），`target=160` 时公式自动给出 **`splits=1`**（免 memset、免 `atomicAdd`、全 K 单 CTA 累加）。
  - **实测结果（同进程 ABBA）**：
    - 52 层本地 FFN 全套（gate/up 融合 + down）：基线 **12.549 / 12.558 ms**，不强制 `MinB` 的 `k_pair` **12.206~12.217 ms**（净省 **0.34~0.35 ms/轮**）；加 `__launch_bounds__(256, 4)` 的版本在另一轮相邻对比中为 **12.346~12.372 ms vs 12.540~12.549 ms**（净省 **~0.19 ms/轮**）。综合预期净省 **0.2~0.35 ms/轮本地 FFN**，约占整轮 verify（26.6 ms）的 **0.7%~1.3%**，端到端 code 预计提升 **~1~1.5 t/s** 量级——**是真实但温和的收益，不是数量级突破**。
    - `wq + wgate` 异构融合 POC（52 层 `perm + wq + wgate`）：基线 **4.89 ms**（与线上图内拆解一致），`mix` 在 `splits=3` 时最好 **4.743 ms**（省 ~0.15 ms），`splits=2` 反而 5.08 ms。且少数层含 Q4_K（`wq` 2 层、`wgate` 1 层）需回退 `v70`，优先级低，建议暂不做。
  - **若要把 FFN `gate+up` 异构融合落进生产，注意工程化要点（避免屎山和编译爆炸）**：
    - POC 用 10×10 模板实例化编译了 197s；**生产绝不能按 100 对 Kind 组合实例化模板**。应写成**单个运行时入口 kernel `k_mix2`**，内部按 block 所属段做一次 `switch (kind)` 调用 10 个 `body<KC>`（共 10 个实例化，且不同 Kind 可复用同一份带 `if constexpr` 的循环骨架），共享内存中 `s_c` 与 `s_x` 在循环结束后安全复用（最后一次 `__syncthreads` 后再覆盖），`s_t` 按块内唯一 Kind 的表大小加载，以控制单 kernel 的 `numRegs` 不高于 64。
    - 接口建议新增 `tiles70::block_hetero2(kind_a, w_a, y_a, n_a, kind_b, w_b, y_b, n_b, x, n_in, T, s, target_blocks, warps, dev)`：当 `kind_a != kind_b` 且均为合法 `tiles70` Kind、`n_a == n_b` 时走单发射，否则回退现有 `block`。在 `ffn_tp_shard_compute` 中以环境变量 `GLIMMER_HETERO_FFN`（默认先 0 或先小流量 A/B 后定默认）接入，要求数值与现有 `nseg=2` 路径在 `splits=1` 下逐位一致（`splits=1` 时各输出元素只有一个 CTA 写全 K 累加，与单矩阵 `splits=1` 的累加顺序完全一致 → 输出应与基线 bit-exact，可用 short/code 全文本零分叉验证！）。

#### 0.14.5 后续可挖方向的优先级排序（基于实测 roofline，不夸口）

当前一轮 verify 约 **26.6 ms**（`qkv` ~6.0 ms，`attn` ~2.55 ms，`wo` ~2.7 ms，`ffn` ~14.3 ms，其中本地 FFN GEMM ~12.5 ms），草稿图 ~4.5 ms（LM 头已达 ~620 GB/s 接近格式实际带宽上限）。decode GEMM 的权重字节量本身极小（本地 FFN 原始权重 ~80 MB/层/卡，按 HBM 实测 889 GB/s 理论流式读只需 ~90 µs/层，而实际花了 ~240 µs/层 ≈ 330~400 GB/s），差距全部花在 i-quant 解码与码表查表上。

1. **（低投入、已具备一切代码条件）FFN `gate+up` 异构单发射融合**：如上 0.14.4 所述，预期每轮 verify 省 **0.2~0.35 ms**（code +1~1.5 t/s），正确性容易做到 bit-exact，适合作为下一个干净的小步迭代。
2. **（中等投入、唯一直指已证实瓶颈的微内核方向）减少 `decode16` 随机查表的字节宽度与 bank 冲突**：`kIQ3S`/`kIQ3XXS` 当前每 4 个权重做一次 8 字节 `uint2` 随机 LDS 查表（只用到 `half2` 网格低位，表占 2 KB / 4 KB，8B 粒度只能落在一半 bank 对上）。可尝试改为 **4 字节 `uint32` 表存打包半精度或存原始 8-bit 网格行 + 位运算/`prmt` 展开**做离线微基准对比（注意此前 `__ldg` 全局表已证伪，必须保持共享内存表 + 本进程交错 A/B）。若能把 `decode16` 的 LDS 指令数减半且控制寄存器不超 64，本地 FFN 才有 10%~20%（省 1.2~2.5 ms/轮、code +4~8 t/s）的想象空间；先离线 POC，不达标不进引擎。
3. **（非 GEMM、低成本实验）64K 长上下文重测 `--draft-min-prob`**：NInfer 官方数据 `draft-min-p 0.7` 在 64K 上下文对全卡吞吐为正收益（均值 +8.4%），而我们在 4K 短上下文实测 `--draft-min-prob` 0.2/0.35/0.5 变慢（短上下文 verify 便宜、截断草稿反而丢接受长度）。两者机制不矛盾：**64K 下目标 verify（尤其长 KV 注意力与 KV 读取）变贵，砍掉低置信草稿才划算**。现成参数 `GlimmerOptions::draft_min_prob` / `--draft-min-prob` 已在生产二进制里，长上下文场景可单独测 cutoff 0.35/0.5 或让 cutoff 随上下文长度自适应（先实测再定，不改默认）。
4. **Prefill 维持现状**：NInfer 在 Volta 上宽 prompt 同样是“反量化到 FP16 → cuBLAS GEMM”（我们已在用这条路线，且 prefill 分块 1536、双卡 FFN TP）。我们 32K pp ~2464 t/s 已显著高于 NInfer-all V100 单卡公布的 1000~1060 t/s，不建议再为 prefill 做高风险结构改动。
5. **不要走的路**（本轮再次确认）：在 V100 上引入 `q8_1 + __dp4a` 软件整数向量核替代 `k_block`；去掉 `s_x` 共享内存直读全局激活；强行压寄存器换 occupancy；Full TP 多层多同步；NVFP4 路线（本机 IQ3_XXS 质量与速度已是最佳组合，且 NInfer-all 的 V100 NVFP4 路径更慢）。

**调研来源链接（均已于本轮实际读取核实）**：
- `https://iamwavecut.github.io/ninfer-all/docs/gguf.html`（GGUF `q8_1` 激活、向量核/`mul_mat_q` 分档与 V100 16 列 IQ3_XXS 504→450 µs 数据、15 草稿 `--no-draft-probes` 表）
- `https://raw.githubusercontent.com/iamwavecut/ninfer-all/master/docs/performance/tesla-v100-2026-10.md`（Volta 整数仅在 CUDA core 上算、IQ3_S/IQ3_XXS 485–550 GB/s 解码瓶颈定性）
- `https://raw.githubusercontent.com/iamwavecut/ninfer-all/master/src/ops/linear/gguf/ggml_bridge_vec.cuh`（`vec_rows`、`Decoder<IQ3_XXS>` 解码与 `__dp4a` 调用结构）
- `https://raw.githubusercontent.com/iamwavecut/ninfer-all/master/src/runtime/engine/device_profiles.json`（`nvidia-tesla-v100-pcie-16gb-sm70` 路由表）
- `https://raw.githubusercontent.com/iamwavecut/ninfer-all/master/docs/maintainer/tensor-parallelism.md`（Muse Glimmer TP 切分与每层 2 次跨卡交换）
- `https://raw.githubusercontent.com/geoffwatts/ninfer-v100/master/README.md`（219 t/s 高接受率合成负载免责声明、NVFP4 QPN 预打包与 FP16 TC 路线说明）
- 本机文件：`F:\NInfer-Windows-V100X2-0.1.3\使用说明.txt`、`LICENSE`（Apache-2.0）、`NOTICE`（列明 geoffwatts / tuxKOH / wamansou / ww485000 来源链）。

### 0.15 `tiles70::block_hetero2`：混精 `gate+up` 异构单发射融合上线（v6.1，2026-12-27 05:20）

- **动机**：GSQ-RCO 目标 GGUF 是混精格式，52 层中 `gate` 与 `up` 的 `tiles70::Kind` 相同的只有约 11 层，其余约 41 层原先在 `ffn_tp_shard_compute` 里拆成两次 `tiles70::block` 发射（每次 78 个 CTA、按 `target_blocks=160` 公式算出 `splits=2`，每层多做 2 次 `cudaMemsetAsync` + 全部输出 `atomicAdd`）。这是 0.14.4 节 POC 中唯一稳定正收益的 GEMM 结构方向。
- **生产实现（干净、只编 2 个 kernel 模板）**：
  - 接口 `tiles70::block_hetero2(ka, wa, ya, na, kb, wb, yb, nb, x, n_in, T, s, target_blocks, warps, dev)` 加在 `glimmer_tiles70.hpp/.cu`。
  - 内部只有 `k_hetero2<4>` 与 `k_hetero2<8>` 两个 `__global__` 模板（`warps_in == 16` 或非 `tiles70` 合法 Kind 时回退原 `block()`），kernel 内按 block 所属矩阵段做一次 `switch(kind)` 调用 `hetero2_body<KC, kWarps>`（`if constexpr` 只给该 Kind 的表做 `stage_table`，每个 CTA 只加载自己 Kind 的码表）。块内单一 Kind、零 warp 分歧；`b_split = ceil(tilesA / warps)`，合并后 CTA 数翻倍使 `splits` 通常为 **1**（免清零、免 `atomicAdd`、全 K 单 CTA 顺序累加）。`s_c` 在最后一次 `__syncthreads()` 后安全覆盖 `s_x`，静态 smem 仅 **16,656 B**。
  - **离线微基准**（`tp_work/bench_rt.py`，真实 52 层本地半分片权重，T=6，同进程 ABBA）：本地 FFN **12.56 ms → 11.91~11.92 ms（每轮省 ~0.63 ms，约 5%）**；且 52 层 FFN 输出与基线 **`max_abs = 0.0, max_rel = 0.0`（bit-exact）**。
  - **接入开关**：源码默认关闭（`GLIMMER_HETERO_FFN=1` 开启，符合仓库 AGENTS.md“新特性 opt-in”约定），分别接入 `ffn_tp_shard_compute`（TP FFN）与非 TP Volta `gate/up` 融合分支（仅当两边 `tiles_kind > 0` 且不同、均非 Q4_K/Q6_K 且 `n_in % 256 == 0`）。生产配置 `strata-glimmer.json` 的 `env` 中已写入 `"GLIMMER_HETERO_FFN": "1"`，`.bat` 启动自动生效。
- **cleanroom 检查**：`python tools/check_no_ggml.py --sources` 通过（0 problem）；链接后二进制 `check_no_mmq.py` 与 `check_no_ggml.py` 均 `rc=0 bytes CLEAN`。
- **端到端 ABBA 验证**（同一新二进制在 8086 上跑 `off1 → on1 → on2 → off2`，`tp_work/hetero_win_runs/verdict.json`）：

  | 指标 | `GLIMMER_HETERO_FFN=0`（off1/off2 汇总） | `GLIMMER_HETERO_FFN=1`（on1/on2 汇总） | 变化 |
  |---|---|---|---|
  | code tps（各 6 样本汇总中位） | `[88.1, 88.4, 88.5, 88.5, 88.6, 88.6]`，中位 **88.5** | `[89.4, 89.4, 89.5, 89.5, 89.5, 89.5]`，中位 **89.5** | **+1.0 t/s（+1.13%）** |
  | short tps 中位 | **80.5**（80.5~80.6） | **81.4**（81.3~81.6） | **+0.9 t/s** |
  | `connections.py` 定点编辑 tps 均值 | **232.35** | **234.60** | **+2.25 t/s** |
  | 16K dec tps 中位 | **233.1** | **235.6** | **+2.5 t/s** |
  | U+FFFD 数量 | 0 | 0 | 一致 |
  | 与 live v6 贪心文本 `first_diff` | `-1`（全部 6 篇逐字相同） | **`-1`（全部 6 篇逐字相同，100% 一致）** | **零质量/轨迹分叉** |

- **8083 固化后实测**：配置写入后重启 8083，健康 200，code 256 tok 实测 `89.4 / 89.3 / 89.3 t/s`，short 81.3 t/s，1024-token 长代码输出 **99.3 t/s**（4,159 字符、0 U+FFFD、`finish=length`）。`.bat` 直接启动即可完整复现 v6.1。
- 备份：融合前 v6 二进制与配置备份在 `tp_work/hetero_win_runs/strata-glimmer.pre_hetero.exe` 与 `strata-glimmer.json.bak`（另 `tp_work/strata-glimmer.v6_clean.exe` 也仍在）。若需关闭，把 `strata-glimmer.json` 的 `GLIMMER_HETERO_FFN` 改为 `"0"` 重启即可，无需回滚二进制。

### 0.16 64K 长上下文重测 `--draft-min-prob`：全档单调变慢，正式证伪（2026-12-27 05:35）

- **测试方法**（`tp_work/run_cutoff64k_window.py`，结果 `tp_work/cutoff64k_runs/all_summary.json`）：8086 上起 5 次独立服务按 `0 → 0.35 → 0.5 → 0.7 → 0` 顺序夹逼测试，全部保持生产环境一致（`GLIMMER_TP_FFN=1`、`GLIMMER_SUFFIX_WIDE=0`、`GLIMMER_HETERO_FFN=1`、`--draft-k 5`、`--kv fp16`），仅改 `--draft-min-prob` CLI 参数。每轮测两类 64K 负载（历史同口径 64K 总结 `prompt_n=64,281`，以及自建的非重复编号实验记录 64K 问答），各跑 3 次，用第 2、3 次前缀缓存命中（`prompt_n=1`）测纯 64K 深度 decode，每次 192 / 256 个贪心 token。
- **实测结果**（缓存命中 decode tok/s 均值）：

  | `--draft-min-prob` | 64K 总结 dec（第2/3次） | 相对基线 | 64K 非重复问答 dec（第2/3次） | 相对基线 | 草稿 接受/提出（run1） | 埋针命中 |
  |---|---|---|---|---|---|---|
  | **0（关闭，基线 a / b）** | **100.9 / 101.0** | — | **93.75 / 93.65** | — | 191 / 479 | 全中 |
  | 0.35 | 98.4（97.5, 99.3） | **-2.4%** | 88.15（88.1, 88.2） | **-6.0%** | 186 / 369 | 全中 |
  | 0.5 | 95.5（95.6, 95.4） | **-5.3%** | 84.0（84.0, 84.0） | **-10.4%** | 182 / 353 | 全中 |
  | 0.7 | 87.5（87.5, 87.5） | **-13.3%** | 81.9（81.9, 81.9） | **-12.6%** | 180 / 341 | 全中 |

  首尾两次 `cutoff=0` 基线几乎完全重合（问答 93.75 / 93.65 t/s，总结 ~101 t/s），排除频率漂移；cutoff 越大越慢，单调且稳定。质量上埋针仍全部答对（截断只减少草稿提案、不改变验证判据），纯粹是吞吐变差。
- **机制解释（为什么 NInfer 报告正收益而我们正反）**：代码确认截断后 `draft_ids.size()` 变成 `W`，双卡图按 `mg_graph_taps[W]` 确实重放更小宽度图（`glimmer_engine.cu:10906~10922, 7632`）。但从接受数看，cutoff=0.5 把提出草稿数砍掉 26%（479→353）时，**被接受的草稿只少了 4.7%（191→182）**，说明砍掉的大多是本来就会被拒的尾部草稿——然而端到端反而慢了 10.4%。根本原因有两点：
  1. **我们的 `k_block` 是 16 行 WMMA 权重块解码结构**：权重解码与 `mma_sync` 对固定的 16 列 tile 执行，与有效列数 `T` 无关（多出的列只是 `s_x` 补零），**把 W 从 6 缩到 2~3 几乎省不了 FFN/QKV GEMM 时间**；相反 NInfer 的 `q8_1 + DP4A` 向量核每多一列就要多做一组点积，列数减少能直接省下目标计算量，所以 cutoff 在 NInfer 的长上下文下能赢。NInfer-all 文档“i-quant 每多一列都要多花算术”也侧面印证了其列成本随 T 线性增长的结构差异。
  2. **`filter_draft_by_prob` 自身带每轮额外 GPU→CPU 往返**（`glimmer_engine.cu:8518~8531`：D2H 拷 `d_df_probs` + `cudaStreamSynchronize` + CPU while 截断，调用前还有一次 `cudaStreamSynchronize(tw.stream)`），叠加 `W` 变小后每轮可提交 token 上限 `W` 收紧、轮数变多，雪上加霜。
- **结论与配置状态**：`--draft-min-prob` 在我们的 Volta `k_block` 引擎上短上下文（4K 级）和 64K 长上下文均明确证伪，**保持默认 `0` 关闭，生产 `strata-glimmer.json` 未做任何改动**（脚本结束已由 `finally` 恢复 8083 并确认 200 在线）。除非未来目标 GEMM 换成列数敏感的结构，否则不再重试 cutoff 路线。

### 0.17 `k_block` / `hetero2_body` 的 `s_x` 部分列写入优化上线（v6.2），窄 4B 码表证伪（2026-12-27 05:45）

- **本轮测试对象**：0.14.5 列出的“减少 `decode16` 随机查表 LDS 宽度”与 `s_x` 激活暂存精简两个离线微内核方向（离线脚本 `tp_work/bench_narrowtab.py`、`bench_purek3.py`，均在 GPU1 真实权重上跑，ABBA 交错）。
- **证伪 1：4 字节窄表 + 移位展开替代 8B `uint2` 表**（仅测 `kIQ3XXS`/`kIQ3S`）：
  - 做法：表项只存原始 `uint32 g = grid[ix]`（IQ3XXS 表 2KB→1KB、IQ3S 表 4KB→2KB），在 `decode16` 内用 `ex=(g<<4)&0x03F003F0`、`ey=(g>>4)&0x03F003F0` 展开成 `half2`（数学上与原表完全 bit-exact，实测 52L `max_abs=0`）。
  - 结果：寄存器同为 64、smem 略降，但**纯 `kIQ3S` 矩阵 10 连发耗时 `nb32` 为 0.812~0.932 ms，基线 `base` 为 0.780~0.894 ms（稳定慢 ~4%）**，纯 `kIQ3XXS` 仅持平，52L 混精 FFN `nb` 12.66 ms vs 基线 12.56 ms（略慢 0.1 ms）。原因：V100 的 `LDS.64` 本身效率不差，额外 16 条整数移位/掩码指令加长了关键路径，得不偿失。**未进生产代码**（离线 POC 源码仅存于 `tp_work/`）。
- **采纳：循环内只写 `ncols` 列激活、补零列在循环外只清零一次（`psx`）**：
  - 原 `k_block` 在每个超块循环里都执行 `for (i = tid; i < 512; ...)` 写满全部 16 列 `s_x`（`col < ncols` 三目选择，T=6 时其中 10 列每轮重复写 `0`）。改为在进入超块循环前把 `col >= ncols` 的列一次性清零，循环内只遍历 `i < ncols * 32` 直接写真实激活。`s_x` 在每次 `mma_sync` 读到的内容与原实现 100% 相同（**严格 bit-exact**），寄存器仍为 **64**、smem 仍为 **20,752 B**、双屏障结构不变。
  - 同时应用到 `glimmer_tiles70.cu` 的 `k_block` 和 `hetero2_body`（覆盖 FFN down、`wq`/`wgate`/`wo`、`wkv` 以及已上线的异构 `gate+up` 路径），代码层无条件生效（无新增运行时分支、无新增 env）。
  - 离线微基准：`psx` 纯 `kIQ3S`/`kIQ3XXS` 10 连发均稳定快于基线 ~1.2%；52L FFN ABBA 两轮 `psx` 为 12.447~12.461 ms vs 基线 12.581~12.627 ms（省 **~0.14 ms/轮本地 FFN**）。
  - **端到端新旧二进制 ABBA**（`tp_work/run_psx_window.py`，`old=v6.1 exe`、`new=v6.2+psx exe`，8086 上 `old1→new1→new2→old2`，生产参数与 `GLIMMER_HETERO_FFN=1` 完全一致）：
    - code（`max_tokens=384`，每轮 4 次共 8 样本/臂）：`old` 全部落在 **`[101.4, 101.6, 101.6, 101.7, 101.7, 101.7, 101.7, 101.8]`**（中位 **101.7**），`new` 全部落在 **`[102.0, 102.0, 102.0, 102.1, 102.1, 102.1, 102.1, 102.2]`**（中位 **102.1**）——**8 对 8 零重叠，+0.4 t/s（+0.4%）**。（注：384 tok 窗口比 256 tok 窗口总 tps 高，是因为生成轨迹后段进入代码正文的草稿接受率更高，两版本差异必须看同窗口对比的 101.7→102.1。）
    - short 中位 81.6 → 81.7 t/s；`edit` 234.9~235.0 持平；16K dec 在双方共同的 219~237 波动带内持平；`fffd = 0`。
    - **`new` 与 `old` 全部 14 个文本 `first_diff = -1`（100% 逐字一致）**。cleanroom 最终二进制 `check_no_mmq.py` 与 `check_no_ggml.py` 均 `bytes CLEAN`。
  - **8083 生产确认**：已保留 v6.2 二进制上线（v6.1 旧 exe 备份在 `tp_work/strata-glimmer.v61.exe`，配置无需任何变化）。8083 预热后实测 code(256 tok) **89.7 / 89.8 / 89.8 t/s**，code(384 tok) **102.0 / 102.0 t/s**，健康 200。

### 0.18 收官验收：v6.2 定稿（2026-12-27 05:50）

- **收官回归（直接打线上 8083 正在运行的 v6.2，不停服）**：`python tp_work/regress_v6.py`，明细 `tp_work/v6_regress_results.json`（脚本此前 `r.pop("pass")` 丢字段的 bug 已修复，本次顶层 `ALL PASS = True`）：

  | 测试项 | 结果 | v6.2 实测 |
  |---|---|---|
  | 贪心中文分布式说明（1200 tok） | PASS | **68.6 t/s**，0 U+FFFD |
  | 贪心 Python LRU+TTL 代码（1200 tok） | PASS | **106.5 t/s**，0 U+FFFD |
  | 贪心 Softmax 梯度推导（1200 tok） | PASS | **98.2 t/s**，0 U+FFFD |
  | `temperature=0.7` 采样 ×2（各 512 tok） | PASS | **83.8 / 83.8 t/s**，0 U+FFFD |
  | 32K 埋针（33,412 prompt tok，密码 `739184`） | PASS | 精确命中，`pp=2460.9 t/s`，`dec=102.2 t/s` |
  | 同 prompt 前缀缓存命中复测 | PASS | wall **16.76s → 3.24s（5.17×）**，命中密码 |
  | `connections.py` 两处定点编辑 | PASS | 两处全中，**233.9 t/s**（草稿 1354/1811） |
  | 服务日志增量与健康 | PASS | 新增 `native ERR`/`exhausted`/`Traceback` = **0**，`/v1/models` = 200 |

- **源码与线上二进制一致性**：`ninja -C build-glimmer70 -n strata-glimmer.exe` 输出 **`ninja: no work to do.`**，即当前运行的 exe 与当前仓库源码完全同步，没有未链接的临时探针或离线 POC 残留。`glimmer_tiles70.cu` 中本轮唯一保留的新增改动为 `block_hetero2`（v6.1）与 `psx`（v6.2），以及此前默认开启的权重精度直方图与 opt-in 的 `GLIMMER_GRAPH_NODE_AUDIT=1` 图审计。
- **cleanroom**：`python tools/check_no_ggml.py --sources`（0 problem）；最终二进制 `check_no_mmq.py` 与 `check_no_ggml.py` 均 `bytes CLEAN`（rc=0）。
- **最终生产启动方式与配置快照**：当前 8083 就是由 `E:\strata-v100\run_glimmer_service.bat` 启动的（`.bat` 调 `terminal/serve/server.py --engine strata --config E:\strata-v100\strata-glimmer.json --port 8083`），双击/命令行运行该 `.bat` 即完整复现收官版本。`strata-glimmer.json` 关键配置：
  - `args` 核心项：`--gpus 2 --split-layer 25 --host-selector 1 --suffix 1 --draft-k 5 --ctx 524288 --kv fp16 --kv-swa auto --parallel 1 --prefill-chunk 1536`（`--draft-min-prob` 不存在/默认 0，模型为 `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` + `dflash-...-Q4_K.gguf`）。
  - `env`：`{"GLIMMER_TP_FFN": "1", "GLIMMER_SUFFIX_WIDE": "0", "GLIMMER_HETERO_FFN": "1"}`。
- **收官性能总览（同环境对比最初干净基线）**：code decode 由基线 ~58.0 提升至 **~89.7~89.8 t/s**（384-token 代码段 ~102 t/s，定点编辑 ~234 t/s），short 由 ~52.9 提升至 **~81.7 t/s**，16K decode 由 ~109 提升至 **~230~236 t/s**，32K prefill **~2460 t/s**。相对 NInfer-all 官方 V100 成绩与质量对比见 0.14 节。
- **备份与回退位置**（全部在 `E:\strata-v100\tp_work\`）：
  - `strata-glimmer.v61.exe`：v6.1 二进制（只关掉 `psx` 用）；`strata-glimmer.v6_clean.exe`：v6 二进制（异构融合前）。最新生产二进制就是 `build-glimmer70/strata-glimmer.exe`（v6.2），如需额外备份可手动复制。
  - `hetero_win_runs/strata-glimmer.json.bak`：v6.1 之前的配置备份。日常调整只需改 `strata-glimmer.json` 的 `env`（例如 `GLIMMER_HETERO_FFN` 设 `"0"`）后重启 `.bat`，不必替换 exe。
- **后续维护切记（本任务反复踩过并写入 0.12 的教训）**：Profiling 必须全层扫描禁止只打印第 0 层；加载时保留权重精度直方图输出；`.dec-diag` 文件格式损坏问题见 0.12；跨卡 `%globaltimer` 不同步（差 ~519.89 ms）只能同卡同流求差；权重微基准禁用常数 memset 或规则字节填充，必须用真实权重 + 同进程交错 ABBA；同一文件禁止并行多个 Edit，补丁用独立 `.py` 脚本写盘执行；`nvidia-smi` 在本机不可用，查空闲显存用 `tp_work/gpu_free.py`。

---

> 以下为第一轮历史文档存档。其中第 1、3、4、5 节的“基线 52.6 tok/s / 接受率 35% / qwen4 占满显存阻塞 / 临时目录脚本路径”均已过时或被证伪，请以上面第 0 节为准；第 2 节中的分片几何、TP 原语坑与代码位置仍有参考价值（部分行号已随本轮修改偏移，按函数名检索即可）。

## 1. 任务背景

## 1. 任务背景

- 硬件：2× Tesla V100-SXM2-16GB（NVLink，sm_70），CUDA 12.8
- 模型：Muse-Glimmer-1.5-30B IQ3_XXS（GGUF）+ DFlash-2 draft（Q4_K），端口 8083 生产服务 / 8086 测试
- 硬约束：
  - 质量无损（ULP 级数值差异可接受，int8 KV 可接受）
  - qwen4 服务绝不能杀；停服测试前必须请示
- 参考基线（strata-glimmer 引擎自身，draft-k 8）：
  | 场景 | 速度 |
  |---|---|
  | short256 decode | ~52.6 tok/s |
  | 11.5k decode | ~49.6 tok/s |
  | 200k decode | ~30.5 tok/s |
- 环节耗时分解（dec-diag，每轮 target verify）：
  - draft：6.45 ms
  - target verify：45.92 ms（FFN 25.6 / qkv 8.5 / attn 2.8 / wo 3.1 / logits 1.47）≈ 52.96 ms
  - 接受率 ~35%（K8，每轮约 2.78 token 被接受）
- 参考对象：NInfer-V100-Duo 对同一模型单 V100 K4 draft 达 code 59.4 / summary 38.3 tok/s，接受率 83%（笔记：`C:\Users\Administrator\AppData\Local\Temp\ninfer-glimmer.md`）

## 2. 已完成工作（按顺序）

### 2.1 测量与瓶颈定位
- 用引擎 dec-diag 逐环节计时，确认 **target verify 占 87%**，其中 **FFN 占 56%**（25.6/45.92 ms）。
- V100 单卡算力/带宽不足以吃满 30B 模型 → 结论：decode 提速的核心杠杆是 **双卡张量并行（TP）**，其次 draft 接受率调优。

### 2.2 TP 基础设施（t1/t2，已完成）
- 实现 `glimmer_tp.cu/hpp`：双向 two-sided all-reduce 原语。
- 独立基准验证 bad=0，P2P 可用，fold 开销 ~1.87 ms/轮。
- 理论收益：FFN+投影全部双卡并行 → decode 52.6 → 预期 ~68-85 tok/s。
- 关键坑（已修复并记录）：
  - `two_sided_all_reduce` 的 out 不能与同设备 part 别名（pull 会先摧毁 partial）→ 用独立 tp_branch/tp_sum 缓冲规避
  - `tiles70::block/dequant/kernel launch` 不做 cudaSetDevice，调用方必须切到流所属设备
  - `run_qkv_sequential` 的 x_f16 fmt 标志跨 TP sequential 路径不可信 → 改为无条件转换（防上一层 stale 数据）
  - down shard 输入必须 compact `[T][shard]`（strided 输入需走 `ffn_shard_gemm_ld` 的 x_col0 路径）

### 2.3 FFN TP POC（t3/t4，已完成）
- 分片方案：gate/up 按输出维行分片（n_ff/2=9984，tiles70 packed tile-major 连续字节区间）；down 按输入维 `shrink_cols` 分片。
- decode：双卡并发 shard compute（各自 swiglu 本地）+ down partial all-reduce；prefill/batched：owner 本地顺序跑两 shard（零跨卡流量，chunk 级 pipeline 重叠保留）。
- 环境变量：`GLIMMER_TP_FFN=1`（仅 FFN TP）。
- 独立验证（`test_ffn_tp_shard.cu`）：几何 bit-exact；GPU 数值 max|Δ|/max|y| = 4.6e-06（ULP 级）；重跑确定性 0.0。

### 2.4 全模型投影 TP（t6，已完成并编译通过）
- 分片方案（`GLIMMER_TP=1`，含 FFN TP）：
  - wq/wgate 行分片 2048（q_dim/2，head 对齐）
  - wk/wv 行分片 128（kv_dim/2；**TP 下禁用 stacked wkv**）
  - wo 输入维 shrink_cols（superblock 8+8）
  - KV pool / attention 核 / draft / LM head / norm 向量不动（全量在 owner 设备）
- decode（T≤16，solo）：双卡并发投影分片 → peer 拉取 → owner 组装完整 q/k/v/gate → attention 原样 → wo 分片 + all-reduce → FFN TP + all-reduce。每层 ~1.4 MB peer 传输 + 2 次 all-reduce。
- prefill/batched/分页：owner 本地顺序分片（`ffn_shard_gemm_ld` strided cuBLAS，wo beta 0/1 累加）。
- 回退安全：任一层分片失败 → 该层回退整矩阵 owner 加载；全失败 → `tp_full=false`。
- 显存估算：TP 后 GPU0 ~6GB+KV / GPU1 ~8.5GB+KV+draft（比现在 8.4/11.9 更均衡）。
- 关键代码位置（`engine/src/glimmer/`）：
  - `glimmer_model.hpp`：`load_attn_tp`（L504）/ `load_ffn_tp`（L414）
  - `glimmer_engine.cu`：`run_qkv_tp_decode`（L5657）/ `run_wo_tp_decode`（L5702）/ `run_qkv_sequential`（L5759）/ `run_wo_sequential`（L5784）/ `run_ffn_tp`（L5495）/ `k_tp_assemble_qkv` / `k_tp_split2`

### 2.5 代码审计（用户要求"审计你的代码"，已完成）
- 发现并修复 2 个真 bug：
  1. 三函数设备上下文错配（tiles70 调用未切设备）
  2. `run_qkv_sequential` stale x_f16（条件转换改无条件）
- 其余逐项核验通过：分片几何、all-reduce 别名规则、同步链（event 顺序）、路由（decode/prefill/batched 分流）、回退路径、析构（14 scratch + 8 event 释放）。
- 修复后重编译通过。

### 2.6 停机预验证 test_tp_attn.cu（t8，已完成，0 失败）
- Stage 1（host，bit-exact）：生产维度 H=6656/q_dim=4096/kv_dim=256 下 q/gate/k/v 行分片 + wo shrink_cols 全部与"切片后重新 pack"参考逐字节一致。
- Stage 2（GPU）：引擎的 `k_tp_assemble_qkv` / `k_tp_split2` 逐字拷贝，合成数据验证列切分与半交错组装精确。
- 结果：`ALL ATTN TP CHECKS PASSED (0 failures)`
- 产物：`%TEMP%\test_tp_attn.cu` / `build_tp_attn.bat` / `test_tp_attn.exe`（qwen4 在跑时也可执行，显存 <10MB）

### 2.7 末层 skip 路径 kv_only 优化（t9，已完成并编译）
- `run_qkv_sequential` 增加 `kv_only` 参数；末层非 logit、非 tap 的 prefill 分块（L6649 调用点）跳过 q/gate 的 4 次白算 GEMM。
- 安全性核验：decode verify 恒带 logits、draft 不走该路径、`break` 后无下游读取 q/gate。
- 引擎重编译通过：`build-glimmer70\strata-glimmer.exe`（22:57:47）。

### 2.8 A/B 测试准备（t7 前置，已完成）
- 脚本：`C:\Users\Administrator\AppData\Local\Temp\run_tp_ab.ps1`
  - 三组：baseline（无 env）/ `GLIMMER_TP_FFN=1` / `GLIMMER_TP=1`
  - 每组：short256 decode ×3 取中位 + 接受率、16k prefill、贪心（temp=0）文本 first-diff 一致性对比
  - 安全：开头检查 GPU 空闲 ≥13000 MiB（不足直接退出）；只杀自己启动的 python/strata-glimmer 进程，绝不碰 strata.exe/strata-vision.exe
  - 新增参数（语法校验通过）：`-Config <json>` 切配置、`-Tag <s>` 隔离输出目录/请求文件
  - 日志/文本存 `%TEMP%\tp-ab\`（或 `tp-ab-<Tag>\`）
- draft-k 调优配置：`E:\strata-v100\strata-glimmer-k4.json`（draft-k 8→4，其余与主配置一致，端口 8086）

## 3. 当前阻塞与恢复步骤

**阻塞**：qwen4 服务占 GPU（free 3299/1501 MiB），TP A/B 需要 ≥13GB 空闲。用户手动处理停服。

**恢复执行序列**（qwen4 停止后）：

1. 确认空闲：`nvidia-smi --query-gpu=memory.free --format=csv,noheader`（两卡均需 ≥13000 MiB）
2. 三组 TP A/B（预计数十分钟，可后台）：
   ```powershell
   & "$env:TEMP\run_tp_ab.ps1"
   ```
3. 解读结果：
   - 期望 full_tp 组 short256 decode 52.6 → ~68-75 tok/s；ffn_tp 组介于中间
   - 贪心文本应 IDENTICAL 或极靠后发散（wo/down 累加序 ULP 级差异）
   - 若发散靠前 / 服务未就绪 / 死锁：看 `%TEMP%\tp-ab\srv-*.log.err`
   - 若 TP 日志缺失：stderr 应出现 `full TP enabled: q_shard=2048 kv_shard=128` 或 `TP scratch ready`
4. draft-k 调优对比（在最优 TP 配置下）：
   ```powershell
   & "$env:TEMP\run_tp_ab.ps1" -Config E:\strata-v100\strata-glimmer-k4.json -Tag k4
   ```
   对比 K4 vs K8 接受率与实际吞吐（当前 K8 接受率 ~35%，NInfer K4 83%——接受率上升可能让窄 verify 更划算）。
5. A/B 通过后：把胜出配置（env + draft-k）固化进 `strata-glimmer.json` 并重启生产服务（需请示）。

## 4. 后续优化候选（按目标"优化再优化"继续）

| 候选 | 依据 | 预期 |
|---|---|---|
| draft-k 4 vs 8 vs 其他 | 接受率 35% vs NInfer 83%；verify 宽度 45.92ms 含 T 相关性 | 吞吐可能 +10-30% |
| prefill 顺序分片 GEMM tile 调优 | `ffn_shard_gemm_ld` max_tile_rows 按 32MiB panel 推算 | 16k/200k prefill 提速 |
| qkv TP decode 的 all-reduce 与 attention 重叠 | 当前串行：投影→组装→attention→wo | 每层省 ~0.5-1ms |
| KV int8 化（200k 场景） | 用户已允许 int8 KV | 长上下文 decode 30.5 tok/s 有提升空间 |
| draft/target 共调度（NInfer 思路） | NInfer 160 tok/s 的核心之一 | 大改，最后考虑 |

## 5. 关键环境与产物索引

| 项 | 路径/值 |
|---|---|
| 引擎二进制 | `E:\strata-v100\src\Strata-main\build-glimmer70\strata-glimmer.exe`（22:57:47 最新） |
| 引擎源码 | `E:\strata-v100\src\Strata-main\engine\src\glimmer\glimmer_engine.cu` 等 |
| 构建命令 | `powershell -NoProfile -ExecutionPolicy Bypass -Command "& 'E:\strata-v100\build-engine.bat' glimmer 2>&1 \| Select-String -Pattern 'error\|fatal' \| Select-Object -First 10; Write-Output BUILD_CHECK_DONE"`（PS5 勿用 `&&`/`$LASTEXITCODE`） |
| 生产配置 | `E:\strata-v100\strata-glimmer.json`（draft-k 8, ctx 524288, split-layer 25, kv fp16, port 8083） |
| K4 变体配置 | `E:\strata-v100\strata-glimmer-k4.json`（port 8086） |
| A/B 脚本 | `C:\Users\Administrator\AppData\Local\Temp\run_tp_ab.ps1`（-Config/-Tag/-With200k） |
| 独立验证 | `%TEMP%\test_ffn_tp_shard.cu`（FFN 分片）、`%TEMP%\test_tp_attn.cu`（attention 分片+组装） |
| python/server | `C:\Users\Administrator\AppData\Local\Strata\terminal\0.1.79\python\python.exe` / `...\terminal\serve\server.py` |
| TP 开关 | `GLIMMER_TP_FFN=1`（仅 FFN）/ `GLIMMER_TP=1`（全模型投影+FFN），默认全关 |
| NInfer 参考笔记 | `C:\Users\Administrator\AppData\Local\Temp\ninfer-glimmer.md` |
| 项目记忆 | `c:\Users\Administrator\.trae-cn\memory\projects\-e-strata-v100--p2-7755f3c537922b84e75e\project_memory.md`（含全部 TP 段落与坑记录） |

## 6. 风险与注意事项（交接必读）

1. **绝不动 qwen4**：strata.exe / strata-vision.exe / 关联 python 进程是生产服务；A/B 脚本已内置只杀自启进程的防护，不要绕过。
2. **停服测试前必须请示用户**（历史约定）。
3. **贪心一致性判读**：temp=0 下 baseline vs TP 文本若在前 20 字符内发散，说明有真 bug（不是 ULP），需查 srv 日志；靠后发散（几百字符后）属累加序正常现象。
4. **TP 下 kv_stacked 自动禁用**：`load_attn_tp` 成功时 wk/wv 分离加载，`kv_stacked` 判断依赖 `lw.wkv.d_ptr`，TP 路径下为 null——已验证，勿重复"修复"。
5. **设备纪律**：任何 tiles70 调用前必须 `cudaSetDevice` 到流所属设备（引擎内已统一处理，新代码要遵守）。
6. **显存**：TP full 模式加载时 host 侧要完整 pack 再分片，峰值内存略高但 GPU 侧更省；若 OOM 检查 split-layer 与 draft 设备放置（`GLIMMER_DRAFT_DEVICE` 可选）。
7. **构建缓存**：build-glimmer70 用 ninja 增量构建；若遇到诡异的链接错误，删除 build.ninja 重跑构建命令即可（构建脚本会自动 re-configure）。

---

### 收官清理说明（2026-12-27）
已清理全部优化过程文件：删除 `tp_work/`（微基准、权重转储、POC、中间 exe 备份、ABBA 运行目录）、实验配置（k4 / tp-k5 / nvfp4 / bak-k8）、NVFP4 测试模型（可用 `dl-glimmer-models.ps1` 重新下载）及历史诊断日志。上文 0.14~0.18 节引用的 `tp_work/` 路径为实验历史记录。
当前生产最终态仅需：
- 启动入口：只保留 **`start-glimmer.bat`**（一键启动并打开浏览器，端口 8083）；停止用 `stop-services.bat`。如需后台不弹浏览器运行，执行 `runtime\python\python.exe launch.py glimmer`（日志在 `logs/strata-glimmer.log`）。（旧 `run_glimmer_service.bat`、`run_glimmer.bat` 已删除。）
- 配置：`strata-glimmer.json`
- 二进制与源码：`src/Strata-main/build-glimmer70/strata-glimmer.exe` + `src/Strata-main`（cleanroom 校验脚本在 `src/Strata-main/tools/`）
- 模型三件套（`models/`）：`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`、`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`、`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`


---

### 0.19 Prefill 专项调研与待验证实验（2026-12-27，硬件 Code 10 阻塞待冷启动）

> **状态（后续已定稿）**：本节为过程记录。驱动已通过 `pnputil` 热绑定 INF 恢复（见本节第 5 小节与根目录 `fix_v100_driver.bat`）；P1 反量化重叠已证伪并撤回源码、`_plab/` 已删除；真正落地的 200K/64K prefill 优化见下文新增的 **0.20 节**（线上 8083 运行的是本节之后编译的干净 v6.2 + `kVLoad` 引擎）。

#### 1. 硬件事件与恢复方法（重要，非代码问题）
- 8083 在 2026-12-27 05:55 正常完成一次 4933-token 对话（78 tok/s）后被关闭（`glimmer-run.log` 无报错）。13:33 重新用 `run_glimmer_service.bat` 启动失败：引擎报 `cudaGetDeviceCount: no CUDA-capable device is detected`。
- Windows PnP 状态：两张 Tesla V100 均为 `Status=Error, ProblemCode=10 (CM_PROB_FAILED_START)`，`ProblemStatus=0xC000009A`（`STATUS_INSUFFICIENT_RESOURCES`），`cuInit` 返回 `100 (CUDA_ERROR_NO_DEVICE)`。
- 尝试过 `pnputil /restart-device`、`Disable/Enable-PnpDevice`、`/scan-devices`：其中 `0030` 曾短暂恢复 OK，随后两次操作又双双回到 Code 10，部分操作在驱动内挂死。**结论：SXM2 8654 链路热重枚举已不稳定，必须冷复位硬件。**
- **正确恢复姿势**：Windows「开始菜单 → 重启」（重启一定走完整内核冷启动）或「彻底关机并拔掉电源/关排插 10~20 秒再开机」（让 SXM2 底板电容放电）。**注意**：Win10/11 默认开启“快速启动”，普通“关机再开机”可能是混合休眠（hybrid boot），不一定复位 PCIe 设备。
- 当前文件状态：
  - `strata-glimmer.json` **未改动**（仍是 v6.2 生产参数，env 无新增项）。
  - 原版 v6.2 二进制已备份到 **`E:\strata-v100\_plab\strata-glimmer.v6_2_final.exe`**（原 `tp_work` 备份已在收官清理时删除）。
  - `build-glimmer70\strata-glimmer.exe` 当前为 **含 P1 补丁的二进制**（`ninja` 编译链接通过，`check_no_ggml.py` 0 问题，`check_no_mmq.py` CLEAN）；**`.deq-async` 标记不存在时 P1 走 slot 0 + `w.stream` 原路径，与 v6.2 逐指令一致**。
  - 调研脚本与离线数据放在 `E:\strata-v100\_plab\`（测完收官时可整个清理）。

#### 2. 本地代码核查发现的真实结构（全部核对源码，非猜测）
- **模型几何**：52 层 dense，H=6656，FFN=19968，Q 头 32 / KV 头 2（GQA 16:1，D=128），词表 202048。RCO 混精：FFN 主力 IQ2_S/IQ3_XXS/IQ3_S/Q2_K/Q3_K 等 tiles70 packed 格式（`owner mats packed=208 unpacked=0`，208 = 52 层 × 4 个属主投影 `wq, wgate, wo, wkv`）；`wkv` 为 stacked Q8_0（N=512，`kv_stacked=true`）。权重全部 `tiles70::dequant_f16` 反量化到 FP16 panel + `cublasGemmEx`（`CUDA_R_32F` 输出，`CUBLAS_COMPUTE_32F`）。
- **`w.deq_stream` 默认是 nullptr！**（`glimmer_engine.cu` L3022~3039）：Volta 上只有启动时存在标记文件 **`E:\strata-v100\.deq-async`** 才创建 `deq_stream` 和事件。旧注释称“早期 11.5k prefill 实测慢 ~75ms”故默认关。因此线上 8083 所有 `project_inner` 的 `deq_async = (w.deq_stream != nullptr && T > 16)` **全部为 false**，Q/KV/gate/wo 的反量化也都在 `w.stream` 上同步串行！
- **FFN TP prefill 路径完全无反量化重叠**（`run_ffn_shard_sequential` → `ffn_shard_gemm_ld`，L5983~6044）：
  - 每层 owner 顺序执行 `gate[s]`、`up[s]`（s=0,1），SwiGLU 后再 `down[s]`（s=0,1）共 6 个 shard 矩阵 GEMM，全部单 panel（硬编码 `w.tile_deq_buf` 槽位 0）、`w.stream` 上反量化与 cuBLAS 严格串行。
  - 每个 shard 矩阵 K=6656、N=9984（或 down K=9984、N=6656），256 MiB panel 可单 tile 装下，反量化写出 FP16 panel 约 **126.7 MiB/矩阵**；cuBLAS 调用为 `m=N, n=T(=1536), k=K`。每层 FFN GEMM 总 FLOPs = **1224.9 GFLOPs**（占单层线性 GEMM 1486.6 GFLOPs 的 **82.4%**）。
  - 分片显存位置：`ffn_tp_gate/up/down[s].device = s`（分片 s 固定放在 GPU s 的显存），owner 跑另一个分片时，`k_dequant` 在 owner 卡上执行、通过 UVA 跨 NVLink 读 peer 显存权重（GGUF 口径平均每层远端读 **72.1 MB**，25 层每 chunk 每方向约 **1.8 GB** NVLink 读流量）。此前已证伪的方向勿重试：远端分片先 DMA 到本地 staging 再反量化（2390→2303）；Full TP（含 QKV/WO 每层 3 次同步）16K prefill 2005 vs 2396。
- **双卡流水线负载不均（理论账）**：
  - `split_layer=25`：GPU0 跑 L0..24（19 SWA + 6 全局层 [3,7,11,15,19,23]）；GPU1 跑 L25..51（20 SWA + **7 全局层** [27,31,35,39,43,47,51]）。52 层 SWA pattern 为 `SSSG` 循环（75% 层 SWA 窗口 2048）。
  - 按 chunk=1536 估算：GPU0 线性 37.16 TF + 注意力（32K 处）约 4.60 TF ≈ **41.8 TF/chunk**；GPU1 线性 40.14 TF + 注意力约 5.26 TF ≈ **45.4 TF/chunk**，且 **draft 模型在 GPU1 上**（`pick_draft_device` 两卡 SM/频率相同时返回 `tail_dev=1`）。
  - 草稿 prefill 实际代码（`ingest_draft_taps_body` L8130）只算 `df_fc` 大投影（taps 5H→H，约 0.68 TF/chunk）+ 5 层 draft 的 `wk/wv`（各 N=1024，填草稿 KV，约 1.05 TF/chunk）+ rope/norm，合计约 **1.7 TF/chunk**（不是全量 draft FFN prefill），也在 GPU1 的 `ws[1].stream` 上串行排在 27 层 suffix 之后。GPU1 末尾还有最后一 chunk 的 `lm_head` 与 `taps` 跨卡拷贝。理论上 **GPU1 每 chunk 比 GPU0 重约 12%~15%**。
  - 矛盾点待查：历史实测 `--split-layer 27`（给 GPU0 加 2 层）反而更慢（64K pp 2227.5 vs 2332）。原因未明（可能是 CPU 提交顺序：流水线循环里每个 chunk 先 `submit_suffix(i-1)`（含 `ingest_draft_taps`）后 `submit_prefix(i)`，CPU 发射耗时 `cpu_suf+cpu_taps` 会推迟 GPU0 下一 chunk 入队，或 tap 层跨流事件依赖）。**必须先用 `.pipe-diag` 看 `cpu_submit_ms` 与 GPU `layers_sum` 实测再下结论（遵循教训 1：全 52 层扫描，禁止只看单层）。**
- **反量化/注意力硬件约束**：V100（sm_70）只有 FP16-in/FP32-acc Tensor Core（单卡 SXM2 标称 125 TFLOPS，HBM2 900 GB/s，L2 6MB），**无** `ldmatrix`、无 `m16n8k16`、无 `cp.async`、无 BF16/FP8/INT8 Tensor Core，也**无硬件 DP4A**（DP4A 在 sm_70 上软展开，之前已证伪）。`k_prefill_attention70`（`glimmer_prefill70.cuh`）每 CTA 8 个 token × 2 KV 头（grid `(T/8, 2)`），softmax 后 `P` 写回 `s_p` 再 `wmma::load_matrix_sync` 读回，K/V 也全靠非 `ldmatrix` 的 fragment load -> **LDS 压力重**。外部 Volta FA2 优化（Split-D、FA-V100 D128 原生 CUTLASS）在 D=128 上典型 TFLOPS 约 **42~55 TF**（对照 125 TF 峰值），在 32K 深度以下注意力占 prefill 比例仍小（~10%），但 **13 个全局层在 64K/128K 深上下文是注意力大头**。

#### 3. 外部调研对标（关键来源与可借鉴结论）
1. **NInfer Volta（`drcain1`/`opastorello` fork，README 公开数据）**：
   - 宽 prefill 路线同样是**反量化成 FP16 → Tensor Core GEMM**（`prepared_cutlass.cuh`：`cublasGemmEx` 用 `CUBLAS_GEMM_DEFAULT_TENSOR_OP` / `ALGO3` / `ALGO13`；CUTLASS `VoltaGemm` `128×128×32` / `128×256×32` 报 **~85.4 TFLOPS** on V100；`hc` 投影提到**给 cuBLAS 仅 1 MiB scratch workspace 解锁 tall-K Split-K，省 38%**）。
   - 其注意力 `volta_prefill`：8-warp `128 rows/CTA`、`Bc=64` K/V overlay、**P 用寄存器 shuffle 而不走 SMEM 往返** -> 报 **~55 TFLOPS**。
   - 我们当前 32K prefill ~2460 t/s 对应 GPU 端线性 GEMM 有效算力约 **60 TFLOPS/卡**（250 TF 双卡标称的 ~48%），离 Volta CUTLASS 同形状 ~85 TFLOPS 水平还有约 30% 的 GEMM/流水空间（前提是实测证明 dequant 或 epilogue 吃掉了差额）。
2. **NInfer Duo（`plus1998/NInfer-V100-Duo`，`docs/performance.md`）**：同为 **2×V100-SXM2-16G**（NVLink）TP2，Qwen3.8-27B NVFP4 的 prefill 为 **1020~1147 t/s**（chunk 1024→4096/5120 提升约 11~12%，8192/16384 反而变慢；大 M 采用瞬态 FP16 物化权重再 TC GEMM）。我们 ~2460 t/s 已是同硬件 NInfer Duo 的 2.2 倍以上，基线本身很强，增量优化应设现实预期（合理目标 **10%~25%**，而非翻倍）。
3. **`huangserva/ninfer-v100-tpx`**：重调 Volta flash prompt attention（8 warp、每批 64 key、K/V 每次读入减半），131K 深度下 1024-token 注意力从 **119 ms → 88.4 ms（省 ~26%）**。说明 Volta flash tile 参数（每批 key 数、K/V 加载步长、单 CTA warp 组织）调优对长上下文注意力确有两位数收益，但须用真实 prompt 实测而非理论猜。该仓库 README 还记录 NVLink 显存信箱 all-reduce（小消息 40KB 7.8 µs）与 CUDA Graph 捕获注意事项（属 decode 范畴）。
4. **Split-D 内核（`taskeee/ninfer-v100-splitd-kernel` / `fishlikeX/sm70-attn`）**：宣传的 **+36~41% prefill 只发生在 19.6万~24万 token 极深上下文 + head_dim=256**；8.3万深度新旧内核 prefill 一模一样（847.8 vs 848.1）。作者还实测证伪：`ncols 32→64` 因 SMEM 超 48KB 掉到 1 CTA/SM 慢 18%，`Q_in_reg=true` 慢 5.5 倍。我们的模型 D=128 且 75% 层 SWA=2048，**不适合直接照搬 Split-D**。
5. **`zhinianqin/flash-attention-v100` 与 `1Cat-vLLM` SM70 D128 原生 CUTLASS 路线**：D=128 采用 `Q64/K64`（或 QK 64×64 / PV 64×128）、128 线程、约 26 KiB SMEM、全 FP32 寄存器驻留 O（O 不重复写读 SMEM），实测 D128 N=12K 约 **42~45 TFLOPS**（比通用 flash 内核快 2.35 倍，但仍远低于纯 GEMM 85 TFLOPS）。印证 Volta attention 上限受指令发射/LSU 约束，优先做 GEMM 流水重叠与配置负载均衡性价比更高。

#### 4. 已备好的实验（冷启动恢复显卡后按顺序执行）

**一键脚本**：`python E:/strata-v100/_plab/post_reboot_eval.py`（可只跑指定项：`python ... post_reboot_eval.py base_v62 p1_ffn_deqasync`）。
- 自带 GPU `cuInit` 双卡检查，不健康直接退出；测试服务跑在 **8085**，临时 config 写在 `_plab/`，**不改 `strata-glimmer.json`**；每个服务独立进程树，结束时按 PID 树 + 新增 `strata-glimmer.exe` PID 集合精确清理（不碰其他生产进程）。
- 每个配置测 32K 冷前缀 ×3（唯一随机伪词 prompt 防缓存命中，记录 `prompt_per_second`/`prompt_ms`/wall 与 `cached_tokens`）+ 64K ×1，并用 `.pipe-diag` 输出**全 52 层** `qkv/attn/wo/ffn`、GPU0 prefix vs GPU1 suffix、CPU 提交耗时与 `taps` 耗时汇总。

脚本内置矩阵（隔离变量）：
1. `base_v62`：备份的 v6.2 原 exe，无标记文件 -> 干净基线 + 全层瓶颈分布（先回答 FFN vs 注意力 vs CPU 发射 vs 双卡不平衡各占多少）。
2. `v62_deqasync`：v6.2 原 exe + 启动标记 `E:\strata-v100\.deq-async` -> **纯配置零代码**测现有非 FFN 投影（`project_inner`）异步反量化在当前模型上的净收益（验证早期“慢 75ms”结论是否已过时）。
3. `p1_ffn_deqasync`：当前 `build-glimmer70` 的 P1 exe + `.deq-async` -> 与 #2 对比即得 **P1（FFN 6 个 shard 矩阵接入 `deq_stream` 双缓冲重叠）** 的独立净收益。P1 开启时仅把 `dequant_f16` 放到 `deq_stream`、换用双槽 panel，GEMM 参数与数学顺序完全不变，**理论上也应保持 bit-exact**（需用贪心输出 first-diff 验证）。
4. `chunk1024` / `chunk1280`：v6.2 纯配置微调 chunk（历史上只测过 1536 与 2048，未测更小 chunk 对双卡流水均衡和尾块气泡的改善）。
5. `draft_on_gpu0`：env `GLIMMER_DRAFT_DEVICE=0`（纯环境变量，把 draft KV ingest 从偏重 GPU1 挪到 GPU0；若启动 OOM 会安全报错，不影响后续项）。

**后续二阶代码候选（视第 0 步 `.pipe-diag` 占比决定，单独 env opt-in、单独 A/B）**：
- **cuBLAS Volta GEMM 算法/tile 匹配**：针对 FFN shard 两个固定 GEMM 形状（`m=9984,n=1536,k=6656` 与 `m=6656,n=1536,k=9984`）离线扫描 cuBLASLt heuristics / algo（参考 NInfer Volta 85 TFLOPS 的 `128×256×32` 与 1 MiB workspace Split-K 结论），与默认 `CUBLAS_GEMM_DEFAULT_TENSOR_OP` 做同进程 ABBA。不改数值路径时 bit-exact（改 split-K 累加顺序则 ULP 级差异，需查贪心发散位置）。
- **FFN gate/up 直接 FP16 输出 + half2 SwiGLU**：复用 `w.ffn_g/w.ffn_u` 现有 FP32 缓冲的显存 reinterpret 为 half（无需新分配显存），消掉当前每层约 **0.8 GB** 的 `FP32 gate/up 写出 → FP32 SwiGLU 读写 → f32_to_f16` HBM 往返（理论省 ~0.7 ms/层，25 层约 17 ms/chunk，约 2~3%）；代价是 SwiGLU 输入从 FP32 提前舍入到 FP16，需做贪心一致性与长文埋针质量验收。down 仍保持 FP32 `beta` 累加进 `w.branch`。
- **深上下文全局层注意力**：若 `.pipe-diag` 显示 64K+ 时 13 个全局层 `attn` 占比显著（>20%），参考 `flash-attention-v100` / NInfer `volta_prefill` 做 D=128 Volta kernel 微调（优先 P 寄存器复用或减少 SMEM fragment load 指令数、`kKeys`/warp 分工调参），所有新 kernel 必须 `STACK:0 LOCAL:0` 并用全层输出对齐校验。32K 以下不建议优先碰 attention。

**收官清理提醒**：验证完成定稿后，删除 `_plab/`（含测试 exe 备份、日志、临时脚本），移除根目录可能残留的 `.deq-async`/`.pipe-diag`/`pipe-diag.txt` 标记与产物，并用最终定稿 env/参数重启 `run_glimmer_service.bat` 到 8083 跑回归。


#### 5. 真机实测矩阵结果（2026-12-27 14:20，已完成；结论：prefill 重叠/调参方向证伪，v6.2 基线保持不动）

**显卡恢复过程补充（重要运维教训）**：用户于 14:00 冷启动重启后，两张 V100 在系统里变成**未绑定驱动的裸设备“3D 视频控制器”**（`Class=""`、`INF=""`，不在 `Display` 类），所以 CUDA 仍报无设备。用 `pnputil /add-driver <DriverStore 里 nv_dispwi.inf 完整路径> /install` + `/scan-devices` 后**无需再重启即恢复两张 `Display / Status=OK / Drv=32.0.15.8253`**。已在根目录留下可双击的 **`fix_v100_driver.bat` + `fix_v100_driver.ps1`**（自动请求管理员权限、自动找最新 `nv_dispwi.inf`、轮询设备状态并实测 `cuInit`）。注意：**Win PowerShell 5.1 运行含中文的 `.ps1` 必须存为带 BOM 的 UTF-8**，否则按 GBK 误读会报语法错误；`.bat` 内提示用 ASCII 最稳。
另注：本次测试中 Kimi 后台 Python 运行时同步（14:10 替换 `daimon-bundle\runtime\python\cpython-3.12` 目录）曾把正在运行的后台测试脚本无声杀掉，后续跑长时间脚本改用 Strata 自带稳定 Python（`C:\Users\Administrator\AppData\Local\Strata\terminal\0.1.79\python\python.exe`，纯标准库脚本均可直接跑）。

**测试方法**：独立测试服务跑在 8085（临时 config，不改生产 `strata-glimmer.json`），每组全新加载模型后跑相同固定种子的伪词冷前缀 prompt（约 30.6K token 与约 61.5K token，除首 token 前缀外 `cached_tokens=0`），32K 跑 3 次取中位数（同组波动 <0.1%），并开 `.pipe-diag` 记录全 52 层分项。

| 配置 | 32K prefill t/s（中位） | vs 基线 | 64K prefill t/s | 结论 |
|---|---:|---:|---:|---|
| **base_v62（生产原样）** | **2478.5**（2479.3 / 2477.8 / 2487.0 等三次极稳） | — | **2356.7** | 最优基线 |
| `.deq-async` 标记（v6.2 原 exe，`project_inner` 非 FFN 异步反量化） | 2462.2 | **-0.66%** | 2344.4 | 证伪：比早期注释“慢 75ms”轻，但仍净变慢 |
| P1（FFN 6 shard 矩阵也接 `deq_stream` 双缓冲）+ `.deq-async` | 2461.8 | 比 #2 差 0.00%（比基线 -0.67%） | 2341.3 | **P1 证伪**：FFN 异步反量化零收益（反量化与 GEMM 跨流重叠抵消不了事件/SM 争用），代码已从 `glimmer_engine.cu` 撤回并干净重编 |
| `--prefill-chunk 1024` | 2350.4 | **-5.17%** | 2203.9 | 证伪：chunk 变小 GEMM 效率与流水边界开销变差 |
| `--prefill-chunk 1280` | 2472.2 | -0.26% | 2345.9 | 不如 1536，chunk 甜点位确认为 1536（2048 历史亦证伪） |
| `GLIMMER_DRAFT_DEVICE=0`（draft 挪到 GPU0） | 启动后首请求 engine 崩溃，HTTP 503 | — | — | 代码 bug：`FAIL cudaEventRecord(ev_tap_done.get(), w.stream): invalid resource handle`（`ev_tap_done` 创建在 `draft_device` 上，draft 换卡后跨设备句柄非法）。**禁用 `GLIMMER_DRAFT_DEVICE=0`** |

**全 52 层稳态瓶颈画像（base_v62，30K 上下文窗口每 1536 chunk）**：
- **FFN**：**16.39 ms/层**（GPU0 25 层合计 ~410 ms），有效算力（含反量化 + cuBLAS GEMM + SwiGLU + norm）已达 **~74.7 TFLOPS/卡**；`wo` 投影 1.03 ms/层（含反量化 ~81 TFLOPS），`qkv+gate` 2.44 ms/层（~73 TFLOPS）。说明 dequant+GEMM 流水本身已接近 Volta 实用 GEMM 上限（NInfer Volta 纯 FP16 CUTLASS 报告 ~85.4 TFLOPS），因此重叠反量化几乎无肉可挖。
- **注意力层间异质性极强**（再次验证全层 Profiling 必要性）：SWA 层 `attn` 仅 **1.41 ms/层**，每 4 层一个的全局层（`L%4==3`）`attn` 为 **9.01 ms/层**（6.4 倍）。13 个全局层在 30K 处合计约 **110 ms/chunk（占总时间 ~11%）**，折算注意力算力约 ~50 TFLOPS（接近外部 Volta FA D128 的 42~55 TFLOPS 实用带）。
- **流水线**：非末尾 chunk 最后一层 L51 只写 KV（跳过 attention/wo/FFN），所以 GPU1 活跃全算层是 L25..50（20 SWA + 6 G），比 GPU0（19 SWA + 6 G）恰好多一个 SWA 层；稳态 GPU0 每 chunk ~578 ms、GPU1 ~596 ms，实测 21 chunk 平均周期 594 ms -> **双卡 chunk 流水效率已 ~97%**。`split_layer` 25/26 只是把多出的那一个 SWA 层换张卡（39 个 SWA 层无法整除 2），27 会把两个 SWA 压给同一侧，故调 `split_layer` 无空间。`cpu_suf` ~587 ms 是 CPU 被 WDDM 发射队列反压阻塞的表象，非 CPU 计算瓶颈。

**最终判断与剩余唯一值得考虑的方向**：
- **≤32K prefill 在当前架构上已基本榨干（~2480 t/s）**，维持 `--prefill-chunk 1536`、`--split-layer 25`、不开 `.deq-async`，源码与线上二进制均为干净 v6.2（已恢复，8083 实测 32K **2482.5 t/s** 正常）。
- 若未来要继续攻 prefill，唯一有物理空间的是 **64K~256K 长上下文下 13 个全局层的 prefill 注意力**（64K 处全局层 attn 估算占单 chunk ~30%，128K 更高）：方向是减少 Volta `wmma` fragment 的 SMEM 往返（如寄存器 shuffle P、调优每批 key 数/warp 组织），现实目标 64K+ prefill +8~15%（对应 32K 仅 +2~3%）。需作为独立专项、带数值等价测试再做，本次未动。
- 清理记录：`_plab/` 临时调研目录已删除；生产仅保留根目录 `fix_v100_driver.bat` / `fix_v100_driver.ps1` 运维脚本与 v6.2 原样二进制/配置。
---

### 0.20 200K 长上下文 Prefill 瓶颈定位与全局注意力 SHFLP 上线（v6.3，2026-12-27）

#### 1. 背景与结论速览
- 用户日常喂 **200K 级上下文**做长程代码库 debug 与量化策略优化，重点从 ≤64K 转向 **200K 冷 prefill**。v6.2 基线在 219,569 token 真实仓库 C++ 源码冷 prompt 上实测 `prompt_ms=123,915.5`（**1770.8 t/s**），相比 32K 的 ~2480 t/s 掉约 28.5%。
- 根因定位：随上下文加深，每 chunk 的 FFN 与线性投影耗时恒定，**唯一增长大头是 13 个全局层（`L%4==3`）的 prefill 注意力**；SWA 层（窗口 2048）与跨卡流水基本不受影响。
- 最终落地 **v6.3 = v6.2 + `k_prefill_attention70` 的 `kVLoad` 实现**（自定义 fragment 向量加载 + P 寄存器 shuffle 替代 SMEM 往返 + `ex2.approx.ftz`）。22.74 万 token 冷 prefill ABBA 吞吐 **+3.83%**，同 prompt 200K 三埋针输出与基线 **100% 逐字一致**。

#### 2. 200K 基线分段瓶颈画像（v6.2 原注意力，`.pipe-diag` 全 52 层实测，chunk=1536 稳态）
模型几何：52 层 dense，`sw_pattern=SSSG`（39 个 SWA 层窗口 2048 带 RoPE + 13 个全局层 `l%4==3`，无 RoPE、`sw_win=0`、`kv_cap=0`）。GPU0 跑 L0..24（19 SWA + 6 全局层），GPU1 非末 chunk 跳过 L51 主计算后同样活跃 6 个全局层，双卡 chunk 流水均衡。

| 深度带（平均位置） | 单 chunk 周期 | 边际吞吐 | 非注意力线性合计（GPU0 qkv+wo+ffn） | 单全局层 `attn`（每 1536 chunk） |
|---|---:|---:|---:|---:|
| 0–30K（14.7K） | 589 ms | 2608 t/s | ~496 ms | 7.9 ms |
| 30–64K（47.0K） | 683 ms | 2249 t/s | ~496 ms | 23.6 ms |
| 64–96K（80.0K） | 778 ms | 1975 t/s | ~496 ms | 39.8 ms |
| 96–128K（112K） | 872 ms | 1762 t/s | ~496 ms | 55.5 ms |
| 128–160K（145K） | 965 ms | 1592 t/s | ~496 ms | 71.2 ms |
| 160–192K（176K） | 1050 ms | 1463 t/s | ~496 ms | 86.3 ms |
| 192K+（204.4K） | **1133 ms** | **1356 t/s** | **~496 ms（不变）** | **99.5 ms** |

- 在 204K 处，GPU0 每 chunk `attn` 合计约 **623 ms**（SWA 26 ms + 6 个全局层 597 ms），占前缀总时间 1119 ms 的 **56%**；非注意力线性部分稳定在 **~496 ms**（FFN 有效算力仍 ~74.7 TFLOPS/卡，已接近 Volta dequant+GEMM 实用上限，不随上下文增长）。
- 结论：**200K prefill 要提速，唯一有物理空间的就是全局层注意力 kernel 本身**；FFN 反量化重叠、chunk 调参、跨卡分工在此深度均非瓶颈。

#### 3. Volta 硬件与外部调研结论（含实测探针）
1. **WMMA 封装本身能吃满 Volta 张量核寄存器峰值**：本机 CUDA 12.8 `sm_70` 上 `nvcuda::wmma::mma_sync(16,16,16)` 生成 Volta 原生 `wmma.mma.sync.aligned.row.col.m16n16k16`。自写探针实测纯寄存器 WMMA 峰值 **105.4~106.3 TFLOPS**（1 CTA/SM，4~16 个累加器均如此；V100 标称张量峰值 112~125 TF）。手写 `m8n8k4` 内联 PTX 在本机 ptxas 报操作数向量宽度不匹配（`ai-bond/flash-attention-v100` 的 `utils/docs/volta.md` 亦指出 Volta `nvcuda::wmma` 只走 `m16n16k16` 封装）——**WMMA 路径可行，无需裸写 m8n8k4**。
2. **瓶颈在 SMEM/L1 数据通路而非张量核**：在 QK 同构循环（每迭代 8 组 `matrix_a` + 32 次 B fragment 加载 + 32 次 WMMA）中，标准 `wmma::load_matrix_sync` 只有 **64.35 TFLOPS**，换成自定义向量加载后升至 **75.11 TFLOPS**（+16.7%）。
3. **HBM/L2 带宽与 occupancy 路线均证伪**：
   - **L2 常驻探针**：把全局取数下标映射为 `t & 8191`（KV 工作集缩到 4 MiB，稳态全命中 6 MiB L2），完整注意力 kernel 时间仅从 85.25 → 84.80 ms（**变化 <0.6%**）——说明 200K 处全局注意力**不卡 HBM 带宽**，做 KV 排布/L2 持久化无肉。
   - **强升 occupancy**：`kWarps=4`、单缓冲、`__launch_bounds__` 压寄存器到 168/128 等变体全部更慢（最好 0.91~0.96x，压寄存器版产生 stack spill 后掉到 0.13x）。
   - 外部 NCU 交叉印证（`1Cat-vLLM-v100` `CONTROL.md` 的 FlashAttention-V100 D128 实测）：L1/shared 数据通路占用 **61.6%** 而 HBM 吞吐仅 **1.51%**，tensor pipe 约 37%；该路线同样记录“压寄存器强升 occupancy 引入 232B 栈溢出、耗时 26.4→47.7ms”并拒绝该方向。
4. **SparkAttention（arXiv:2502.12784，Volta 专用 MHA）与 NInfer `volta_prefill` 的共同启发**：`C(P)` 累加器布局 → `A` 矩阵布局的重排在 Volta 上应优先用 **寄存器 shuffle**，避免写回共享内存再加载。我们未抄任何外部代码（cleanroom），按本机实测 fragment 布局自行推导并验证了 bit-exact 的 WMMA 寄存器 shuffle 映射。

#### 4. 落地的 `kVLoad` 技术方案（cleanroom，源码默认关）
文件：`engine/src/glimmer/glimmer_prefill70.cuh` 与 `glimmer_engine.cu`。

1. **自定义 fragment 向量加载**（先用探针逐个元素打印出 CUDA 12.8 `sm_70` `wmma` fragment 真实索引，再写公式）：
   - `matrix_a, row_major`：lane `L` 持有**同一行的 16 个连续 half**，行号 `R = (L&3) + ((L>>4)&1)*4 + ((L>>2)&1)*8`。用两条 `int4`（`LDS.128`）读入 `&f.x[0]`、`&f.x[8]`（`load_a_row_vec`，用于初始 `qa` 从 `s_q` 加载；`kLd=144`、`kLdP=72` 均为 8 的倍数，行首 16B 对齐）。
   - `matrix_b, col_major`（K 矩阵 `kb`）：`col = (L&3) + ((L>>3)&1)*8 + ((L>>4)&1)*4`，从 `p + col*ldm` 读两条 `int4`（`load_b_col_vec`）。
   - `matrix_b, row_major`（V 矩阵 `vb`）：4 组 `uint2`（`LDS.64`），行 `r0=(L&3)+4g`、列 `c0=((L>>3)&1)*8 + ((L>>4)&1)*4`（`load_b_row_vec`）。
2. **P 矩阵寄存器 shuffle（`load_p_shfl`）——本方案最大增量来源**：
   - 原版每 64-key tile 把 softmax 后的 `p0,p1` 转成 half2 写入每 warp 私有的 `s_p`（16 次 `st.shared.u32`），`__syncwarp()` 后再 `load_matrix_sync(pa, ...)` 读回，结尾又一次 `__syncwarp()`。
   - Volta `accumulator` fragment 元素 `(row, col)` 精确为：`row = r0 + ((e&2)?2:0)`、`col = c0 + (e&1) + (e&4)`（其中 `r0=(L&1)+((L>>4)&1)*4+((L>>2)&1)*8`，`c0=((L>>1)&1)*2+((L>>3)&1)*8`），与目标 `matrix_a` 行 `ar` 的映射是双射。
   - 相邻目标列 `J, J+1`（`J` 偶数）对应源 lane `S` 相同、源寄存器对 `e` 连续；把 `sf` 预打包成 4 个 `uint32` half2（`h4[0..3]`），每次 shuffle `pkA=(J&4)?h4[2]:h4[0]` 与 `pkB=(J&4)?h4[3]:h4[1]` 两份候选，**在目标 lane 本地用 `(lane&2)` 二选一**。
   - **关键正确性细节**：不能在打包 `pk` 时用源 lane 自己的 `lane&2` 选寄存器对——目标行 bit1（`R&2`）在源 lane 上是未知的，初版因此错位（探针 `shfl_probe` 抓出后改为双候选 shuffle，512/512 映射全对、全核 `bit_diff=0`）。源 lane 下标公式：`S = (ar&1) | (((J>>1)&1)<<1) | (((ar>>3)&1)<<2) | (((J>>3)&1)<<3) | (((ar>>2)&1)<<4)`。
   - `kVLoad` 路径下**完全不写/读 `s_p`，并去掉两处 `__syncwarp()`**（外层 K/V 双缓冲的 `__syncthreads()` 保留不变）。共享内存尺寸 `kSmemBytes` 未改，引擎属性初始化无需变动。
3. **`ex2_ftz`**：用 `asm volatile("ex2.approx.ftz.f32")` 替代 `exp2f` 包装。在本 kernel 中可证 bit 等价：softmax 分母 `l >= 1.0`（必有自身对角元贡献 1.0），而 `exp2` 参数低于 -126 的微小量既远小于 `l` 的浮点 ULP，也远低于写入 half 前的舍入阈值（half 最小非规格数 ~5.96e-8 >> 2^-126）。实测全核输出 `diff=0`。
4. **opt-in 接入**：模板改为 `template <bool kQ8, bool kVLoad = false>`；`prefill70::vload_enabled()` 读取环境变量 `GLIMMER_PREFILL_VLOAD`（值为 `'1'` 开启，**源码默认 false**）。引擎初始化对 `<true/false, false/true>` 四个实例统一设置 92 KB 动态 SMEM 属性；Q8 KV 与 Fp16 KV 两处发射点按 `vload_enabled()` 选择模板实例（SMEM 内均为 half，故两种 KV 模式通用）。
   - **生产 4 实例资源核验**（`cudaFuncGetAttributes` 实测）：`<false,false>` 253 regs/0 stack；`<false,true>` **255 regs/0 stack**；`<true,false>` 252 regs/0 stack；`<true,true>` **254 regs/0 stack**。全部维持 1 CTA/SM，无 local memory 溢出。

#### 5. 重要方法论新教训（与 0.12 两条教训并列）
- **微基准副本的基线自带 40B 栈溢出，严重虚增了第一轮优化增益**：
  - 独立复制的测试 kernel 副本（`bench_vload3` / `bench_shuffle` 中的 `kMode=0`）编译出 **255 regs + 40B stack frame（48B spill stores / 72B spill loads）**，基线耗时被拖到 **95.7 ms**。据此测得“VLOAD 向量加载快 1.12~1.14x”。
  - 但用**生产头文件原样模板** `<false,false>`（253 regs、0 stack）按生产 nvcc 参数实测，干净基线其实是 **89.86 ms**，仅 `kVLoad` 向量加载版（无 P shuffle）为 **86.52 ms（真实只快 1.038x）**。这立刻解释了为何该阶段生产 `.pipe-diag` 全局层 `attn` 只降 3.3%（611.5→591.1 ms）、端到端 220K 只快 1.31%——**不是流水线吃掉了收益，而是微基准基线被人为拖慢了**。
  - 修正基线后，P shuffle 版（`SHFLP`）在同一生产头文件上的真实成绩为：pos=204K 全局层 **91.80 → 81.43 ms（1.127x，bit_diff=0）**，SWA 1.12 → 1.03 ms（1.092x）。SHFLP 在干净基线上是实打实的核级收益，线上 `.pipe-diag` 也印证全局层 `attn` 降了 **~9.1%**。
  - **固化规则**：① 任何 CUDA kernel 优化对比必须同时记录并报告 `numRegs` 与 `localSizeBytes`（或 ptxas 的 stack/spill 行），**对比双方都必须 `stack=0` 才有效**（spill 对基线或候选的偏袒可达 6~12%）；② 微基准副本必须用**生产头文件原模板 + 生产 nvcc 编译参数**复核一次；③ 最终以生产 `.pipe-diag` 全层分段耗时交叉确认，微基准与生产偏离 >1.5 倍时先查基线编译产物。

#### 6. 线上真机 ABBA 实测结果（同一台双 V100 + NVLink，每阶段全新启动服务清空前缀缓存）
固定同一串 prompt 跨阶段复用，每阶段每长度**只发一次**冷请求（实测 `cached_tokens=0`，无缓存命中污染）。32K/64K/220K 分别对应实际 38,871 / 68,159 / 227,414 新算 token（C++ 源码 token 密度约 2.8~3.1 字符/token，切片标注名为近似值）。测试在 8085 进行，未改生产 `args`。

| 指标 | A1（关） | B1（开 SHFLP） | B2（开 SHFLP） | A2（关） | 均值 A → 均值 B | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| 38.9K 冷 prefill t/s | 2449.91 | 2472.93 | 2470.21 | 2441.19 | 2445.6 → **2471.6** | **+1.06%** |
| 68.2K 冷 prefill t/s | 2331.53 | 2366.03 | 2365.02 | 2323.43 | 2327.5 → **2365.5** | **+1.63%** |
| 227.4K 冷 prefill `prompt_ms` | 130290.1 | 125529.6 | 125746.9 | 130607.8 | 130449.0 → **125638.2 ms** | **时间 -3.69%** |
| 227.4K 冷 prefill 吞吐 | 1745.4 | 1811.6 | 1808.5 | 1741.2 | 1742.9 → **1810.1 t/s** | **+3.83%** |

- **全层 `.pipe-diag` 归因（192K+ 深度带，6 全局层 `attn` 合计 `g6_a0`）**：A1/A2 为 **609.6 / 609.7 ms**，B1/B2 降至 **553.5 / 555.3 ms（-9.1%）**；SWA 合计 `swa_a0` 26.0 → 24.4 ms；`ffn0`（~411 ms）与 `lin0`（~86.5 ms）不变。GPU0 `p_tot` 1133.5 → 1079.5 ms、GPU1 `s_tot` 1145.3 → 1089.9 ms，与端到端 220K 提速完全对上。
- （中间过渡记录：未加 P shuffle、只加向量 fragment 加载的 VLOAD-only 版 ABBA 实测为 +0.34% / +0.45% / +1.31%，已被现包含在 `kVLoad` 内的 SHFLP 方案取代，无需单独切换。）

#### 7. 数值等价、长程质量与收官回归
- **核级**：独立夹具 `sw_win=0`（pos=200K）与 `sw_win=2048`（pos=8K）均 `bit_diff=0`、`max_abs=0.000e+00`。
- **200K 三埋针+口令检索（约 22.7 万 token 代码库中按 3% / 48% / 92% 位置埋入三条中文备注）**：A1、B1、B2、A2 四阶段 `content` 与 `reasoning` 均 **100% 逐字完全一致**，且输出内容精确为 `ALPHA=林岚/青松六号 BRAVO=陈默/白桦十二号 CHARLIE=赵敏/寒梅三号`（6/6 事实与口令全对）。在 22 万 token 深处后段 8% 位置埋针也能准确召回。
- **短文本/8K 配置贪心一致性**：4 条测试（低思考预算 `reasoning_effort=low`、temp=0）中 3 条四阶段全同；第 4 条（`short[3]`，77 字符回答）**基线自身 A1 与 A2 跨进程也在第 19 字符处分叉**（`This config is for Llama-family...` vs `...for GGUF-quantized Llama-family...`，源于部分 GEMM 分支 `splits=2` 的 FP32 `atomicAdd` 浮点累加顺序跨进程非确定），而 **B1、B2 与 A1 逐字 100% 相同**（`first_diff=-1`）——即 SHFLP 相对同配置基线未引入任何分叉，观察到的差异是基线固有的跨进程非确定性。
- **cleanroom 与构建同步**：`tools/check_no_ggml.py --sources` 0 problem；`tools/check_no_mmq.py build-glimmer70/strata-glimmer.exe` 输出 `bytes CLEAN`。`ninja -n strata-glimmer.exe` 输出 `no work to do`（源码与线上 exe 完全同步）。原 v6.2 源码/二进制在测试期间的临时备份已随临时目录一并清理，回滚无需备份文件（改 env 即可，或 `git checkout` 后重编）。
- **线上 8083 实测确认（`run_glimmer_service.bat` 启动）**：26.3s 健康通过；短代码生成正常（LRU Python 类，`reasoning_effort=low` 下 decode 120.2 t/s，decode 路径未改）；线上冷 prefill 实测 31,107 prompt token（新算 30,969，`prompt_ms=12,489.0`）为 **2479.7 t/s**，`.pipe-diag` 确认线上 SWA 层 `attn` 降到 **24.3 ms** 量级（SHFLP 已在生产生效；测后 `.pipe-diag` 与 `pipe-diag.txt` 均已清理）。`ninja -n` 与 cleanroom 在上线前复核通过。

#### 8. 生产开关、回滚与后续可挖方向
- **生产配置**：`strata-glimmer.json` 的 `env` 现为 `{"GLIMMER_TP_FFN":"1","GLIMMER_SUFFIX_WIDE":"0","GLIMMER_HETERO_FFN":"1","GLIMMER_PREFILL_VLOAD":"1"}`。源码 `vload_enabled()` 默认关，符合上游 opt-in 规则；想切回 v6.2 原注意力 kernel **无需重编译**，把 `config-templates/glimmer.json` 里该 env 改为 `"0"`（或删除）后先运行 `stop-services.bat` 再运行 `start-glimmer.bat` 即可。重编命令：`build-engine.bat glimmer`（或 `cmake --build src/Strata-main/build-glimmer70 --target strata-glimmer`）。
- **Decode 未受影响**：本改动只在 `T > 16 && gqa16_std` 的 prompt prefill 注意力分支生效，decode 图与草稿逻辑零改动。
- **若未来还想继续压 200K prefill（按预期空间排序，本次未做）**：
  1. 200K 处 `g6_a0`（6 个全局层合计）仍占 chunk 约 **554 ms**（单全局层 ~92 ms/1536 chunk，约 51 TFLOPS 有效算力，对照本机纯寄存器 WMMA 峰值 106 TF 仍有距离），瓶颈仍是每 64-key tile 的 `o[8]` 重缩放 FMA、softmax 标量指令与 V fragment 的 `LDS.64` 加载；可在 255 regs 不溢出的前提下试“V fragment 提前一批预取与 softmax 重叠”（外部 Volta D128 报告过小幅收益）。
  2. 非注意力线性部分在 200K 恒占 ~496 ms/chunk（FFN 已 ~74.7 TF/卡，难有大空间）；双卡流水效率仍 ~97%，`--prefill-chunk 1536` 甜点位保持不动。
  3. **运维提醒**：若重启后出现双卡 Code 10 或变裸“3D 视频控制器”，直接右键管理员运行根目录 `fix_v100_driver.bat`（内部调用 `fix_v100_driver.ps1`，**该 ps1 必须保留带 BOM 的 UTF-8 编码**）。跑长 Python 测试脚本用 Strata 自带 Python：`C:\Users\Administrator\AppData\Local\Strata\terminal\0.1.79\python\python.exe`（不要用会被后台同步替换的 `daimon` 运行时 Python）。
