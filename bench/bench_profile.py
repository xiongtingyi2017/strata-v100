#!/usr/bin/env python3
"""Reproducible cold-prefill / decode benchmark for dual-V100 Strata bundles.

Supports two usage modes:
  1. Benchmark an ALREADY RUNNING service (non-destructive, never stops anything):
       python bench/bench_profile.py --url http://127.0.0.1:8083 --profile glimmer --lengths 8192,32768

  2. Spawn an ISOLATED temporary server from config-templates/<profile>.json with custom
     environment variables or CLI argument overrides, benchmark it, and clean up its own
     process tree afterwards:
       python bench/bench_profile.py --profile qwen4 --spawn --port 8095 \
           --variant smin1024 --env STRATA_PREFILL_STREAM_MIN=1024 \
           --env STRATA_PF_R16=1 --lengths 32768,65536 --samples 3

Why random salt at position 0: prompt/KV caches only reuse prefixes, so a unique random
header guarantees cached_tokens == 0 (true cold prefill) while keeping the body identical.

Only stdlib + psutil are required (both bundled in runtime/python).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.path.abspath(Path(__file__).resolve().parent.parent))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Flags in template args that carry a filesystem path (made absolute per bundle location).
PATH_FLAGS = {
    "--model", "--draft", "--mmproj", "--pack", "--native", "--ple-gguf",
    "--mtp", "--mtp-draft-vocab", "--expert-profile", "--expert-cache-file",
    "--mtp-pack", "--token-file",
}


def http_json(url_base: str, path: str, body: dict | None = None, timeout: float = 300.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url_base.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_text_corpus() -> str:
    """Build a deterministic, natural-routing corpus from Python standard library sources.

    Real varied text (rather than repeating one word) matters for MoE benchmarks: uniform
    synthetic tokens collapse router balance and distort expert-cache hit rates.
    """
    candidates = [
        Path(sys.prefix) / "Lib",
        Path(sys.base_prefix) / "Lib",
        ROOT / "src" / "Strata-main" / "engine" / "src",
    ]
    lines: list[str] = []
    for lib in candidates:
        if lib.is_dir():
            for p in sorted(lib.rglob("*.py"))[:120]:
                try:
                    lines.extend(ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
                except OSError:
                    continue
            if len(lines) > 30000:
                break
    rng = random.Random(42)
    rng.shuffle(lines)
    text = "\n".join(lines) + "\n"
    if len(text) < 500_000:
        raise RuntimeError("Not enough source text found to build a long-context benchmark corpus")
    return text


def build_isolated_cfg(profile: str, port: int, work_dir: Path, env_over: dict, arg_over: dict, flag_add: list) -> tuple[dict, Path, dict]:
    tpl_path = ROOT / "config-templates" / f"{profile}.json"
    cfg = json.loads(tpl_path.read_text(encoding="utf-8"))
    cfg["port"] = port
    log_path = work_dir / f"bench_{profile}_{port}.engine.log"
    cfg["log"] = str(log_path)
    if isinstance(cfg.get("vision"), dict):
        # Keep benchmark VRAM clean; image prompts are not part of text prefill timing.
        cfg["vision"] = None

    def absp(p: str) -> str:
        p = str(p).replace("/", "\\")
        pp = Path(p)
        return str(pp if pp.is_absolute() else (ROOT / p))

    cfg["exe"] = absp(cfg["exe"])
    cfg["cwd"] = str(ROOT)
    cfg["lib_dirs"] = [str(ROOT / "bin")]
    if cfg.get("tokenizer"):
        cfg["tokenizer"] = absp(cfg["tokenizer"])

    args = cfg.get("args", [])
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        has_val = i + 1 < len(args) and not str(args[i + 1]).startswith("--")
        if a in arg_over:
            i += 2 if has_val else 1
            continue
        out.append(a)
        if has_val:
            out.append(absp(args[i + 1]) if a in PATH_FLAGS else args[i + 1])
            i += 2
        else:
            i += 1
    for k, v in arg_over.items():
        if v is not None:
            out.extend([k, str(v)])
    out.extend(flag_add)
    cfg["args"] = out

    env_cfg = dict(cfg.get("env") or {})
    for k, v in env_over.items():
        if v is None:
            env_cfg.pop(k, None)
        else:
            env_cfg[k] = str(v)
    cfg["env"] = env_cfg

    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / f"bench_{profile}_{port}.config.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg, cfg_path, env_cfg


def kill_own_tree(proc, psutil_mod) -> None:
    try:
        children = proc.children(recursive=True)
    except Exception:
        children = []
    for c in children:
        try:
            c.kill()
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        psutil_mod.wait_procs(children + [proc], timeout=20)
    except Exception:
        pass


def run_benchmark(args, psutil_mod) -> None:
    work_dir = ROOT / "bench" / "_bench_out"
    server_proc = None
    srv_log_f = None
    url_base = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{args.port}"

    try:
        if args.spawn:
            env_over = {}
            for kv in args.env or []:
                k, _, v = kv.partition("=")
                env_over[k] = None if v == "__UNSET__" else v
            if args.timing:
                env_over["STRATA_PREFILL_TIMING"] = "1"
                if args.profile == "glimmer":
                    env_over["GLIMMER_PROFILE"] = "1"
            arg_over = {}
            flag_add = []
            for kv in args.set_arg or []:
                k, sep, v = kv.partition("=")
                arg_over[k] = v if sep else None
            for fl in args.flag or []:
                flag_add.append(fl)

            cfg, cfg_path, env_cfg = build_isolated_cfg(args.profile, args.port, work_dir, env_over, arg_over, flag_add)
            # Spawn checks that the caller's port is free before starting.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", args.port)) == 0:
                    raise RuntimeError(f"Port {args.port} is already in use; choose a free --port or stop that service first.")

            env = os.environ.copy()
            env["PATH"] = str(ROOT / "bin") + os.pathsep + env.get("PATH", "")
            env["PYTHONIOENCODING"] = "utf-8"
            for k, v in env_cfg.items():
                env[str(k)] = str(v)

            server_py = ROOT / "src" / "Strata-main" / "terminal" / "serve" / "server.py"
            py_exe = ROOT / "runtime" / "python" / "python.exe"
            py_str = str(py_exe) if py_exe.exists() else sys.executable
            srv_log_f = open(work_dir / f"bench_{args.profile}_{args.port}.server.log", "wb")
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            server_proc = subprocess.Popen(
                [py_str, str(server_py), "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port)],
                cwd=str(ROOT), env=env, stdout=srv_log_f, stderr=subprocess.STDOUT,
                creationflags=creation,
            )
            t0 = time.time()
            while time.time() - t0 < args.ready_timeout:
                if server_proc.poll() is not None:
                    raise RuntimeError(f"Spawned server exited early (rc={server_proc.returncode}); see {work_dir}")
                try:
                    if http_json(url_base, "/v1/models", timeout=4).get("data"):
                        break
                except Exception:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError(f"Server on {url_base} not ready within {args.ready_timeout}s")
            print(f"[ready] {url_base} ready in {time.time() - t0:.1f}s", flush=True)

        models = http_json(url_base, "/v1/models", timeout=10).get("data") or []
        model_id = models[0]["id"] if models else "default"
        corpus = build_text_corpus()

        def send(prompt: str, max_tokens: int) -> tuple[dict, dict]:
            resp = http_json(url_base, "/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "reasoning_effort": "low",
                "reasoning_budget_tokens": 16,
            }, timeout=args.timeout)
            tim = resp.get("timings") or {}
            usage = resp.get("usage") or {}
            msg = resp["choices"][0]["message"]
            text_out = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            return {"tim": tim, "usage": usage, "text": text_out}, resp

        # Warmup + calibrate chars-per-token on this model's tokenizer
        cal_chars = 16000
        warm = send(corpus[:cal_chars], 1)[0]
        warm_toks = warm["usage"].get("prompt_tokens") or int(cal_chars / 3.8)
        chars_per_token = cal_chars / max(1.0, float(warm_toks))
        print(f"[calibration] chars_per_token ~ {chars_per_token:.3f}", flush=True)

        records = []
        for L in args.lengths:
            for s in range(args.samples):
                salt = f"CACHE_BUSTER {args.variant} L{L} sample{s} {random.Random(L * 1009 + s).random():.12f}\n\n"
                approx_chars = int(L * chars_per_token) - len(salt)
                prompt = salt + corpus[:max(200, approx_chars)]
                t_req = time.time()
                r = send(prompt, args.max_tokens)[0]
                wall_s = time.time() - t_req
                usage, tim = r["usage"], r["tim"]
                p_toks = usage.get("prompt_tokens", 0)
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                # Small cached prefix (~100-200 tokens) is normal: chat template wrapper precedes our salt.
                if cached > 512:
                    print(f"  [warn] {cached} prefix tokens reused (possible cache hit inside body?)", flush=True)
                rec = {
                    "variant": args.variant,
                    "target_len": L,
                    "prompt_tokens": p_toks,
                    "cached_tokens": cached,
                    "uncached_tokens": p_toks - cached,
                    "prompt_ms": tim.get("prompt_ms"),
                    "prompt_tps": tim.get("prompt_per_second"),
                    "decode_tps": tim.get("predicted_per_second"),
                    "decode_tokens": tim.get("predicted_n"),
                    "wall_s": round(wall_s, 3),
                    "sample": s,
                }
                records.append(rec)
                print(f"  [{args.variant}] target={L} tok={p_toks} cached={cached} "
                      f"prefill={rec['prompt_tps']} t/s ({rec['prompt_ms']} ms) decode={rec['decode_tps']} t/s", flush=True)

        # Summary medians per target length
        summary = []
        for L in args.lengths:
            xs = [r for r in records if r["target_len"] == L]
            row = {
                "target_len": L,
                "median_prompt_tokens": int(statistics.median(r["prompt_tokens"] for r in xs)),
                "max_cached_tokens": max(r["cached_tokens"] for r in xs),
                "median_prefill_tps": round(statistics.median(r["prompt_tps"] for r in xs if r["prompt_tps"]), 2),
                "median_prompt_ms": round(statistics.median(r["prompt_ms"] for r in xs if r["prompt_ms"] is not None), 1),
                "median_decode_tps": round(statistics.median(r["decode_tps"] for r in xs if r["decode_tps"]), 2) if any(r["decode_tps"] for r in xs) else None,
            }
            summary.append(row)
        print("\n=== SUMMARY (medians) ===")
        for row in summary:
            print(json.dumps(row, ensure_ascii=False))

        out_path = Path(args.out) if args.out else (work_dir / "results.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"meta": {"variant": args.variant, "profile": args.profile, "url": url_base,
                                         "env_over": args.env or [], "set_arg": args.set_arg or []},
                                "summary": summary, "runs": records,
                                "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
        print(f"[saved] appended to {out_path}")
    finally:
        if server_proc is not None:
            kill_own_tree(server_proc, psutil_mod)
            if srv_log_f is not None:
                srv_log_f.close()
            print("[cleanup] temporary server process tree terminated", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cold-prefill / decode benchmark for Strata (Glimmer & Qwen4)")
    ap.add_argument("--profile", choices=["glimmer", "qwen4"], default="glimmer",
                    help="Profile used for template/config when --spawn is given (or metadata label)")
    ap.add_argument("--url", default=None, help="Base URL of a running server (default: http://127.0.0.1:<port>)")
    ap.add_argument("--port", type=int, default=8095, help="Port for --url or --spawn")
    ap.add_argument("--spawn", action="store_true",
                    help="Launch an isolated server from config-templates/<profile>.json and stop only its tree at the end")
    ap.add_argument("--variant", default="run", help="Label recorded with results")
    ap.add_argument("--lengths", default="8192,32768,65536", help="Comma-separated target prompt token lengths")
    ap.add_argument("--samples", type=int, default=3, help="Samples per length (medians reported)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Generated tokens per sample for decode measurement")
    ap.add_argument("--env", action="append", help="KEY=VAL env override (repeatable; __UNSET__ removes a key; --spawn only)")
    ap.add_argument("--set-arg", action="append", help="FLAG=VALUE engine arg override (repeatable; --spawn only)")
    ap.add_argument("--flag", action="append", help="Extra boolean flag appended to engine args (repeatable; --spawn only)")
    ap.add_argument("--timing", action="store_true", help="Enable engine prefill timing envs when spawning")
    ap.add_argument("--ready-timeout", type=float, default=240.0)
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--out", default=None, help="Output JSONL path (default: bench/_bench_out/results.jsonl)")
    args = ap.parse_args()
    args.lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    try:
        import psutil
    except ImportError as exc:
        raise SystemExit("psutil is required (bundled in runtime/python; or pip install psutil)") from exc

    run_benchmark(args, psutil)


if __name__ == "__main__":
    main()
