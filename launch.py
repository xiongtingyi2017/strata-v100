"""Portable one-click launcher for the dual-V100 Strata bundle.

Usage:
    python launch.py glimmer [--port 8083] [--open]
    python launch.py qwen4   [--port 8084] [--open]
    python launch.py stop

Every run regenerates strata-<profile>.json from config-templates/<profile>.json
with absolute paths resolved from this script's current folder, adapts RAM/CPU
settings to the host, checks the NVIDIA driver via CUDA Driver API, and starts
terminal/serve/server.py with the bundled runtime/python interpreter.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

# NOTE: keep os.path.abspath (do NOT .resolve() symlinks/junctions) so the bundle
# runs from whatever directory or drive letter it was copied or linked to.
ROOT = Path(os.path.abspath(os.path.dirname(__file__)))
BUNDLED_PY = ROOT / "runtime" / "python" / "python.exe"
SERVER_PY = ROOT / "src" / "Strata-main" / "terminal" / "serve" / "server.py"
BIN_DIR = ROOT / "bin"

PATH_FLAGS = {
    "--model", "--draft", "--mmproj", "--pack", "--native", "--ple-gguf",
    "--mtp", "--mtp-draft-vocab", "--expert-profile", "--expert-cache-file",
    "--mtp-pack", "--token-file",
}

PROFILES = {
    "glimmer": {"default_port": 8083, "title": "Muse-Glimmer 1.5 30B IQ3_XXS"},
    "qwen4": {"default_port": 8084, "title": "Qwen4-35B-A3B UD-IQ4_XS"},
}


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def memory_gb() -> tuple[float, float]:
    m = MemoryStatusEx()
    m.dwLength = ctypes.sizeof(MemoryStatusEx)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPhys / (1024 ** 3), m.ullAvailPhys / (1024 ** 3)


def check_cuda() -> tuple[int, list[str]]:
    try:
        cuda = ctypes.CDLL("nvcuda.dll")
    except OSError as exc:
        return -1, [f"无法加载 nvcuda.dll（未安装 NVIDIA 驱动？）: {exc}"]
    rc = cuda.cuInit(0)
    if rc != 0:
        return rc, [f"cuInit 失败 (code={rc})"]
    cnt = ctypes.c_int(0)
    rc2 = cuda.cuDeviceGetCount(ctypes.byref(cnt))
    names = []
    for i in range(cnt.value):
        buf = ctypes.create_string_buffer(256)
        cuda.cuDeviceGetName(buf, 256, i)
        names.append(buf.value.decode("utf-8", errors="replace"))
    if rc2 != 0 or cnt.value < 2:
        return rc2 or 1, [f"CUDA 设备数量不足 (count={cnt.value}, rc={rc2})"]
    return 0, names


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def resolve_cfg_paths(cfg: dict, profile: str) -> dict:
    cfg = json.loads(json.dumps(cfg))  # deep copy

    def absp(p: str) -> str:
        p = str(p).replace("/", "\\")
        pp = Path(p)
        return str(pp if pp.is_absolute() else (ROOT / p))

    cfg["exe"] = absp(cfg["exe"])
    cfg["cwd"] = str(ROOT)
    cfg["lib_dirs"] = [str(BIN_DIR)]
    if "log" in cfg:
        cfg["log"] = absp(cfg["log"])
        Path(cfg["log"]).parent.mkdir(parents=True, exist_ok=True)
    if "tokenizer" in cfg and cfg["tokenizer"]:
        cfg["tokenizer"] = absp(cfg["tokenizer"])
    if isinstance(cfg.get("vision"), dict):
        vis = dict(cfg["vision"])
        for k in ("exe", "mmproj", "model"):
            if vis.get(k):
                vis[k] = absp(vis[k])
        cfg["vision"] = vis

    new_args = []
    args = cfg.get("args", [])
    i = 0
    while i < len(args):
        a = args[i]
        new_args.append(a)
        if a in PATH_FLAGS and i + 1 < len(args):
            new_args.append(absp(args[i + 1]))
            i += 2
            continue
        i += 1
    cfg["args"] = new_args

    if profile == "qwen4":
        total_gib, _ = memory_gb()
        # PLE in RAM (--ple-io ram) already reserves ~11 GiB of system RAM.
        # Scale the optional KV conversation RAM cache to physical RAM size.
        if total_gib >= 96:
            cache_mib, slots, min_free = 16384, 72, 3072
        elif total_gib >= 56:
            cache_mib, slots, min_free = 8192, 32, 3072
        else:
            cache_mib, slots, min_free = 3072, 12, 3072
        override = {
            "--conversation-cache-mib": str(cache_mib),
            "--conversation-cache-slots": str(slots),
            "--conversation-cache-min-free-mib": str(min_free),
        }
        out, j = [], 0
        a = cfg["args"]
        while j < len(a):
            if a[j] in override:
                out.extend([a[j], override[a[j]]])
                j += 2
            else:
                out.append(a[j])
                j += 1
        cfg["args"] = out
        cfg["env"].pop("STRATA_PREFILL_TIMING", None)
        if isinstance(cfg.get("vision"), dict):
            cfg["vision"]["threads"] = min(12, max(4, (os.cpu_count() or 8) // 2))
            cfg["vision"]["exe"] = str(BIN_DIR / "strata-vision.exe")
    return cfg


def preflight(cfg: dict, profile: str) -> list[str]:
    problems = []
    for p in (cfg["exe"], cfg.get("tokenizer")):
        if p and not Path(p).exists():
            problems.append(f"缺失运行文件: {p}")
    args = cfg.get("args", [])
    for i, a in enumerate(args):
        if a in PATH_FLAGS and i + 1 < len(args):
            p = Path(args[i + 1])
            if not p.exists():
                problems.append(f"模型/组件路径不存在 (--{a.lstrip('-')}): {p}")
    vis = cfg.get("vision")
    if isinstance(vis, dict):
        for k in ("exe", "mmproj"):
            if vis.get(k) and not Path(vis[k]).exists():
                problems.append(f"视觉组件缺失 ({k}): {vis[k]}")
    _, avail_gib = memory_gb()
    if profile == "qwen4" and avail_gib < 14.0:
        problems.append(f"当前可用物理内存仅 {avail_gib:.1f} GiB（PLE 驻留内存约需 11 GiB），请关闭其他大内存程序后重试")
    return problems


def stop_services() -> int:
    import psutil  # bundled in runtime/python (checked by launch.py check)

    bin_l = str(BIN_DIR).lower()
    py_home_l = str((ROOT / "runtime" / "python")).lower()
    launch_marker = str(ROOT / "launch.py").lower()
    self_pid = os.getpid()

    def find_targets():
        found = []
        for p in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
            try:
                pid = p.info["pid"]
                if pid == self_pid:
                    continue
                exe = (p.info.get("exe") or "").lower()
                cmdline = [s.lower() for s in (p.info.get("cmdline") or [])]
                name = (p.info.get("name") or "").lower()
                if exe and (exe.startswith(bin_l + "\\") or exe.startswith(py_home_l + "\\")):
                    found.append(p)
                elif name in ("python.exe", "pythonw.exe") and any(
                    c == launch_marker or (launch_marker in c and ("glimmer" in c or "qwen4" in c)) for c in cmdline
                ):
                    found.append(p)
            except (psutil.Error, OSError):
                continue
        return found

    total = 0
    for _ in range(8):
        procs = find_targets()
        if not procs:
            break
        for p in procs:
            try:
                print(f"Stopping PID {p.pid} ({p.name()}) ...", flush=True)
                p.kill()
                total += 1
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                pass
            except Exception as exc:
                print(f"  [warn] could not stop PID {p.pid}: {exc}", flush=True)
        try:
            _, alive = psutil.wait_procs(procs, timeout=2.0)
        except Exception:
            alive = procs
        time.sleep(0.5)
        if not [p for p in alive if p.is_running()]:
            break
    left = find_targets()
    print(f"Stopped kill actions: {total}; remaining processes: {len(left)}")
    return 0


def run_profile(profile: str, port: int, open_browser: bool, host: str | None = None) -> int:
    info = PROFILES[profile]
    os.system(f"title {info['title']} - 2x V100")

    rc, names = check_cuda()
    if rc != 0:
        print(f"[错误] 未检测到可用的双 V100 CUDA 设备（返回码 {rc}）。", flush=True)
        for msg in names:
            print("  " + msg, flush=True)
        print("  若设备管理器里显示 Code 10 或裸『3D 视频控制器』，请先右键以管理员身份运行 fix_v100_driver.bat。", flush=True)
        return 2
    print(f"[检查] 检测到 {len(names)} 张 GPU: {', '.join(names)}", flush=True)

    if port_in_use(port):
        print(f"[错误] 端口 {port} 已被占用。请先运行 stop-services.bat 停掉本目录的旧服务（或换 --port）。", flush=True)
        return 3

    tpl_path = ROOT / "config-templates" / f"{profile}.json"
    cfg = json.loads(tpl_path.read_text(encoding="utf-8"))
    cfg["port"] = port
    cfg = resolve_cfg_paths(cfg, profile)

    problems = preflight(cfg, profile)
    if problems:
        print("[错误] 启动前检查未通过：", flush=True)
        for p in problems:
            print("  - " + p, flush=True)
        return 4

    total_gib, avail_gib = memory_gb()
    print(f"[配置] 目录: {ROOT}", flush=True)
    print(f"[配置] 物理内存: 总计 {total_gib:.1f} GiB / 可用 {avail_gib:.1f} GiB; CPU 逻辑核: {os.cpu_count()}", flush=True)
    if profile == "qwen4":
        print(f"[配置] 自适应 KV 内存缓存: {[cfg['args'][i+1] for i,x in enumerate(cfg['args']) if x=='--conversation-cache-mib'][0]} MiB", flush=True)

    cfg_out = ROOT / f"strata-{profile}.json"
    cfg_out.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    py = str(BUNDLED_PY) if BUNDLED_PY.exists() else sys.executable
    cmd = [py, str(SERVER_PY), "--engine", "strata", "--config", str(cfg_out), "--port", str(port)]
    if host:
        cmd.extend(["--host", host])
    if open_browser:
        cmd.append("--open")

    env = os.environ.copy()
    env["PATH"] = str(BIN_DIR) + os.pathsep + str(BUNDLED_PY.parent) + os.pathsep + env.get("PATH", "")
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)

    print(f"[启动] 正在加载模型到端口 {port}（首次加载约需 20~60 秒，浏览器/客户端请稍候）...", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\n[退出] 收到 Ctrl+C，正在停止服务...", flush=True)
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        return 0


def check_all() -> int:
    print(f"Bundle root: {ROOT}")
    py_ok = BUNDLED_PY.exists()
    print(f"[{'OK' if py_ok else 'MISSING'}] bundled python: {BUNDLED_PY}")
    if py_ok:
        r = subprocess.run([str(BUNDLED_PY), "-I", "-c", "import jinja2, numpy, PIL, regex, yaml, requests, psutil, zstandard"],
                           capture_output=True, text=True)
        print(f"[{'OK' if r.returncode == 0 else 'FAIL'}] bundled python packages import")
    for dll in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "MSVCP140.dll"):
        ok = (BIN_DIR / dll).exists()
        print(f"[{'OK' if ok else 'MISSING'}] bin/{dll}")
    ok_drv, info = check_cuda()
    print(f"[{'OK' if ok_drv == 0 else 'FAIL'}] CUDA devices ({len(info)}): {', '.join(info)}")
    total_gib, avail_gib = memory_gb()
    print(f"RAM: total {total_gib:.1f} GiB, available {avail_gib:.1f} GiB; CPU logical cores: {os.cpu_count()}")
    all_ok = (ok_drv == 0) and py_ok
    for prof in PROFILES:
        cfg = json.loads((ROOT / "config-templates" / f"{prof}.json").read_text(encoding="utf-8"))
        cfg = resolve_cfg_paths(cfg, prof)
        probs = preflight(cfg, prof)
        if probs:
            all_ok = False
            print(f"[NOT READY] {prof}:")
            for p in probs:
                print("   - " + p)
        else:
            print(f"[READY] {prof}: exe={cfg['exe']}, model files and tokenizer verified")
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata V100 portable launcher")
    ap.add_argument("target", choices=list(PROFILES.keys()) + ["stop", "check"], help="glimmer / qwen4 / stop / check")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    ap.add_argument("--host", default=None, help="监听地址（默认 127.0.0.1；局域网开放可传 0.0.0.0）")
    args = ap.parse_args()
    if args.target == "check":
        return check_all()
    if args.target == "stop":
        return stop_services()
    port = args.port or PROFILES[args.target]["default_port"]
    return run_profile(args.target, port, args.open, args.host)


if __name__ == "__main__":
    sys.exit(main())
