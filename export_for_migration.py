"""Lean robocopy export for moving the Strata V100 bundle to another PC.

Does NOT modify or delete anything in the source folder.
Produces a ~50 GB runtime-only bundle (Glimmer + Qwen4 UD-IQ4_XS) that works
out of the box when the whole destination folder is copied to the target server.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.path.abspath(os.path.dirname(__file__)))


def main() -> int:
    dst_arg = sys.argv[1] if len(sys.argv) > 1 else input(
        "请输入目标目录完整路径（例如 D:\\strata-v100 或 \\\\NAS\\share\\strata-v100）：\n> "
    ).strip().strip('"')
    if not dst_arg:
        print("未输入目标路径，取消。")
        return 1

    src = ROOT
    dst = Path(os.path.abspath(dst_arg))
    if dst == src or src in dst.parents or dst in src.parents:
        print(f"[拒绝] 目标目录不能与源目录相同或互为父子目录：src={src}, dst={dst}")
        return 1
    if dst.exists() and any(dst.iterdir()):
        ans = input(f"目标目录 {dst} 非空，将增量覆盖更新同名文件，继续吗？(y/N): ").strip().lower()
        if ans not in ("y", "yes"):
            print("已取消。")
            return 1

    xd = [
        src / "models-pi",
        src / "engine",
        src / "downloads",
        src / "legacy",
        src / ".screenshots",
        src / "_mig",
        src / "logs",
        src / "tools",
        src / "build-qwen4-portable",
        src / "src" / "Strata-main" / "build-sm70",
        src / "src" / "Strata-main" / "build-sm70-fn",
        src / "src" / "Strata-main" / "build-glimmer70",
        src / "Strata-data" / "models" / "qwen4-35b-a3b-pi",
        src / "Strata-data" / "mtp" / "tensors",
        src / "Strata-data" / "packs" / "qwen4-35b-a3b-pi-iq4_xs",
        src / "src" / "Strata-0.2.44",
    ]
    xf = [
        src / "src" / "strata-main.zip",
        src / "src" / "strata.zip",
        src / "models" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        src / "Strata-data" / "mtp" / "mtp-q2_0.gguf",
        src / "Strata-data" / "mtp" / "rt" / "dense.bin",
        src / "Strata-data" / "mtp" / "rt" / "experts.bin",
        src / "strata-glimmer.json",
        src / "strata-qwen4.json",
        "nul",
        "*.log",
        "*.pdb",
    ]

    cmd = ["robocopy", str(src), str(dst), "/E", "/J", "/R:2", "/W:2", "/MT:16", "/NFL", "/NDL", "/NP"]
    for d in xd:
        cmd.extend(["/XD", str(d)])
    for f in xf:
        cmd.extend(["/XF", str(f)])

    print("执行精简拷贝（源目录只读不动；跳过运行时不会读取的权重与安装包/编译中间产物）...")
    r = subprocess.run(cmd)
    if r.returncode >= 8:
        print(f"[失败] robocopy 返回码 {r.returncode}（>=8 表示有复制错误）")
        return r.returncode

    (dst / "logs").mkdir(parents=True, exist_ok=True)

    # Pre-generate clean, destination-resolved configs so no stale source paths
    # from runtime-generated JSON files can ever ride along in the bundle.
    import importlib.util
    spec = importlib.util.spec_from_file_location("bundle_launch", str(dst / "launch.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for prof, port in (("glimmer", 8083), ("qwen4", 8084)):
        cfg = json.loads((dst / "config-templates" / f"{prof}.json").read_text(encoding="utf-8"))
        cfg["port"] = port
        cfg = mod.resolve_cfg_paths(cfg, prof)
        (dst / f"strata-{prof}.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    print("\n正在目标副本上运行离线自检（不启动 GPU 服务）...")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    chk = subprocess.run([str(dst / "runtime" / "python" / "python.exe"), str(dst / "launch.py"), "check"],
                         cwd=str(dst), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(chk.stdout)
    if chk.stderr:
        print(chk.stderr)
    if chk.returncode == 0:
        print(f"[完成] 精简包已就绪：{dst}\n把整个 {dst.name} 文件夹拷到目标服务器后，直接双击 start-glimmer.bat 或 start-qwen4.bat 即可。")
        return 0
    print("[注意] 文件已拷贝完成，但自检报告了缺项，请查看上方 [MISSING]/[NOT READY] 条目。")
    return chk.returncode


if __name__ == "__main__":
    sys.exit(main())
