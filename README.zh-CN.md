# Strata 双 V100 推理整合与调优方案（Muse-Glimmer v6.3 / Qwen4 engine 0.1.96）

[English](README.md) · **简体中文**（本页为早期整合说明；0.2.45 最新实测数据请以 [Strata-0245-V100调优与长上下文优化.md](Strata-0245-V100调优与长上下文优化.md) 和英文首页 [README.md](README.md) 为准）

面向 **2× Tesla V100 16GB（NVLink 底板互联 + 主机 PCIe 3.0 x8×2）** Windows 服务器的推理整合与深度调优仓库。

- **Muse-Glimmer 1.5 30B（IQ3_XXS）**：自研 Volta 引擎优化 v6.3（FFN 张量并行 + 纯 NVLink P2P 直传 + 双卡 CUDA Graph + 混精权重 Volta 打包补全 + 长上下文全局注意力 `kVLoad` 内核），支持 512K 上下文与 DFlash 投机解码。
- **Qwen4-35B-A3B（UD-IQ4_XS）**：基于官方 Strata `v0.2.44`（engine `0.1.96`）本地编译的 Volta `q4_lite` 可移植引擎（`STRATA_PORTABLE=ON`，AVX2 基线，静态 MSVC），MTP 投机解码与针对 200K 长上下文调优的冷 prefill 配置。
- 整套目录**自包含可移植**：拷到另一台双 V100 服务器后双击脚本即可运行，不需要目标机预装 Python、CUDA Toolkit 或 VC++ 运行库。

> 本仓库为**源码、配置模板、调优文档与脚本仓库**（遵循体积纪律，不含模型权重、编译好的 exe 和 Python 运行时，它们可在本机按 `迁移与使用说明.md` 一键导出为约 48 GB 的运行包）。上游 Strata 采用 MIT License（见根目录 `LICENSE`，版权归属 Niko1221 与 Strata contributors）。

## 快速开始

在自包含运行包目录下（含 `bin/`、`runtime/python/` 和模型文件时）：

| 操作 | 脚本 | 默认地址 |
|---|---|---|
| 启动 Glimmer（生产） | 双击 `start-glimmer.bat` | `http://127.0.0.1:8083` |
| 启动 Qwen4（生产） | 双击 `start-qwen4.bat`（与 Glimmer 同为 8083，切换前先停旧服务） | `http://127.0.0.1:8083` |
| 停止本目录全部模型进程 | 双击 `stop-services.bat` | — |
| 导出精简运行包（迁移到新机器） | 双击 `export-for-migration.bat` | — |
| 重新编译引擎（需 VS 2022 C++ 与 CUDA 12.x） | `build-engine.bat glimmer` 或 `build-engine.bat qwen4-portable` | — |

- **不要同时启动两套模型**：两套都会占满双卡大部分显存，先 `stop-services.bat` 停掉一套再启动另一套。
- 离线自检（不占显存）：`runtime\python\python.exe launch.py check`。
- 跨机迁移、内存/CPU 自适应规则与自包含说明：见 [迁移与使用说明.md](迁移与使用说明.md)。

### V100 驱动修复脚本提示（重要）
`fix_v100_driver.bat`（需右键管理员运行）用于 Tesla V100 掉卡变成“3D 视频控制器”或 Code 10 时的热绑定驱动。它会将 Driver Store 中最新的 `nv_dispwi.inf` 绑定到机器上的 **NVIDIA PCI 设备（`VEN_10DE`）**。**建议在纯 V100 计算节点上使用**；如果你的机器同时插有正在正常工作的 GeForce 桌面显卡，请先阅读 `fix_v100_driver.ps1` 并确认风险后再运行。

## 调优文档与复现基准
- **[TUNING.md](TUNING.md)**：双模型完整调优思路、内核与调度机理、正负收益实测表、已证伪的弯路（避免重复踩坑），以及 Volta 平台专属的经验教训。
- **[bench/bench_profile.py](bench/bench_profile.py)**：可复用的冷 prefill / decode 基准脚本（自动防缓存命中、支持 `--spawn` 隔离实例对比不同 env 与参数，测完只清理自身进程树）。
- **Glimmer 逐轮优化交接记录**：[glimmer-TP-优化总结与交接文档.md](glimmer-TP-优化总结与交接文档.md)（过程档案，部分临时测试脚本已随收官清理）。
- **Strata 0.2.45 升级与 Glimmer 长上下文调优（2026-12-30 最新）**：[Strata-0245-V100调优与长上下文优化.md](Strata-0245-V100调优与长上下文优化.md)；配套源码补丁包（基于上游 `v0.2.45`，含 v6.3 FFN TP 合并与 Decode 注意力 v2 内核）在 [patches/v100-0245/](patches/v100-0245/)。

## 核心成果速览
- **最新（Strata 0.2.45 / engine 0.1.97 + 本地补丁，2026-12-30 实测）**：Glimmer 长上下文 decode 大幅改善——32 万代码冷提示 decode 43.0 → **72.3 t/s**（+68%），32 万中文对话 decode 61.0/63.6 → **80.8/84.9 t/s**（+33~35%），16K/32K 代码任务 decode **195.8/174.3 t/s**；`--split-layer 26` 双卡流水均衡使 32 万冷 prefill 再提速 +2.7%（1551 t/s）。Qwen4 `--prefill 4096` 使 7.4K/8.1K 预填提升 +43%/+25%。详见 [Strata-0245-V100调优与长上下文优化.md](Strata-0245-V100调优与长上下文优化.md)。
- Glimmer：相对修复后的初始默认基线，short decode 52.9 → ~81.7 t/s，16K decode ~109 → ~230~236 t/s，32K prefill ~2460 t/s；v6.3 在 22.74 万 token 冷 prefill 上再提速 +3.83%（1810 t/s），输出与基线逐字一致。
- Qwen4：引擎 0.1.79 → 0.1.96 短对话 decode 提升 +8.2%；冷 prefill 在 ~2.8 万 / ~11.6 万 / ~18.8 万 tokens 分别提升 +8.1% / +4.1% / +4.5%（峰值达 ~5812 t/s），decode 速度不回退。
