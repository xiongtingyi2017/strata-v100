# Strata v0.2.45 本地 V100 优化补丁包（`v100-local-0245`）

本目录存放 2026-12-30 完成并实测通过的 Glimmer / Qwen4 双 V100（sm_70）源码改动，基线为上游官方仓库 `Niko1221/Strata` 的 tag **`v0.2.45`**（commit **`233fe3b`**，`engine 0.1.97`）。全部改动整理在本地分支 `v100-local-0245` 的最新提交 **`40c950c`** 上。

> 仓库根目录 `src/Strata-main` 当前仍是 `0.2.44`（engine `0.1.96`）的完整源码。为了不在同一个目录里混杂 0.2.44 与 0.2.45 两个版本，0.2.45 的改动以标准补丁和增量 git bundle 形式提供。请将补丁应用到**干净的上游 `v0.2.45` 源码**上，而不是直接套在 `0.2.44` 的 `src/Strata-main` 上。

## 包含内容

| 文件 | 用途 |
|---|---|
| `0001-*.patch` ~ `0005-*.patch` | `git format-patch` 标准提交序列（5 个提交：v6.3 FFN TP/NVLink/多卡图/kVLoad、CUDA 12.8 cuBLASLt MXFP8 编译守卫与 `STRATA_SPLIT_PF_PER_1K_MIB`、Codex 无 call-id 上下文兼容、MXFP8/NVFP4 CUDA 12.8 门控、Decode split-KV 注意力 v2 `k_split_attention70_v2`） |
| `strata-0.2.45-v100-local-combined.patch` | 单文件合并补丁（`git diff 233fe3b..40c950c --binary`），适合非 git 目录或一次性 `git apply` |
| `v100-local-0245-thin.bundle` | 基于 `233fe3b` 的增量 git bundle（约 63 KB），`git fetch` 后可直接 checkout 到与实测完全一致的提交 `40c950c` |

三种方式均已实测验证：应用在干净的上游 `233fe3b` 源码后，得到的 Git tree 哈希均为 **`42ee37dbf92ab62efe0e0fc16d572b66a6d8674a`**，与实测编译、压测过的源码树逐字节一致。

## 应用方法（任选其一）

### 方式 A：增量 git bundle（推荐，保留完整 git 历史，SHA 与实测一致）

```bash
git clone https://github.com/Niko1221/Strata.git strata-0245
cd strata-0245
git checkout -b v100-local-0245 v0.2.45   # 需已存在 commit 233fe3b
git fetch /path/to/v100-local-0245-thin.bundle v100-local-0245
git checkout FETCH_HEAD                   # HEAD = 40c950c00dded8e1ed4267687add9a71c3e7911b
```

### 方式 B：5 个标准提交序列（`git am`）

```bash
cd strata-0245                            # 已 checkout 到 233fe3b（v0.2.45）的干净工作区
git checkout -b v100-local-0245
git am /path/to/0001-*.patch /path/to/0002-*.patch /path/to/0003-*.patch /path/to/0004-*.patch /path/to/0005-*.patch
```

### 方式 C：单文件合并补丁（`git apply`）

```bash
cd strata-0245                            # 已 checkout 到 233fe3b（v0.2.45）的干净源码目录
git apply --check /path/to/strata-0.2.45-v100-local-combined.patch
git apply /path/to/strata-0.2.45-v100-local-combined.patch
```

## 编译参数（本次实测通过的配置）

工具链：Windows + MSVC 2022（14.44）+ CMake + Ninja + CUDA **12.8.1**，目标架构 `sm_70`。根目录 `CMakeLists.txt` 的源码路径为 `engine/`（若源码在仓库根目录的上一级，按实际目录调整 `-S`）：

Glimmer（输出 `strata-glimmer.exe`）：

```bat
cmake -S engine -B build-0245-glimmer -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_Q4S=ON ^
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_OWN_CPU_QUANT=OFF ^
  -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared ^
  -DHAS_AVX_1=1 -DHAS_AVX2_1=1 -DHAS_FMA_1=1 -DHAS_AVX512_1=0 -DHAS_AVX512_2=0 ^
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
  -DSTRATA_BUILD_GLIMMER=ON
cmake --build build-0245-glimmer --target strata-glimmer --parallel 10
```

Qwen4（输出 `strata.exe`，`q4_lite` 可移植编译）：

在 Glimmer 的 CMake 参数基础上，将 `-DSTRATA_BUILD_GLIMMER=ON` 换成：

```text
-DSTRATA_GEOMETRY=q4_lite -DSTRATA_PORTABLE=ON
```

构建目标改为 `strata`（`cmake --build build-0245-qwen4 --target strata --parallel 10`）。

编译后自检（脚本位于源码根目录 `tools/`）：

```bash
python tools/check_no_ggml.py --sources
python tools/check_no_mmq.py build-0245-glimmer/strata-glimmer.exe
python tools/check_no_mmq.py build-0245-qwen4/strata.exe
```

本次实测两个二进制均通过 `check_no_mmq.py`（`bytes CLEAN`），源码树通过 `check_no_ggml.py --sources`（0 problems）。

## 与便携 `config-templates/` 的关系

根目录 `config-templates/glimmer.json` 与 `config-templates/qwen4.json` 已更新为本轮最终参数：
- `glimmer.json` 中的 `GLIMMER_DECODE_ATTN_V2=1` **只在打了本补丁的 0.2.45 引擎中生效**；在未打补丁的旧引擎上该 env 会被忽略（自动回退到原 split 注意力核），`draft-k=7`、`split-layer=26` 等参数在旧引擎上同样合法，不会导致启动失败。
- 若引擎放在 `bin/strata-glimmer.exe`，请使用 Glimmer 补丁版二进制覆盖；Qwen4 模板的 `--prefill 4096` 在 0.2.45 实测收益最大（详见根目录调优报告）。
