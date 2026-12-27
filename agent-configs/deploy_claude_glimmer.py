#!/usr/bin/env python3
"""Deploy local Strata Glimmer gateway into Claude Desktop (3P) and Claude Code settings.

Idempotent and stdlib-only. Safe to run repeatedly:
- Keeps the DPAPI-sealed gateway key (`__sealed__:...`) when the gateway URL is unchanged.
- Reuses the active entry in configLibrary/_meta.json instead of piling up new entries.
- Merges ~/.claude/settings.json without dropping unrelated keys.
- Never kills or closes running Claude processes (restart the app manually if it is running).

Usage:
  python deploy_claude_glimmer.py              # full deploy (sets effort default to xhigh)
  python deploy_claude_glimmer.py --keep-effort # keep user's chosen effort values
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import uuid
from pathlib import Path

GATEWAY_URL = "http://127.0.0.1:8083"
ROUTE_MODEL = "claude-sonnet-5"  # Claude Desktop picker requires a Claude-* route; Strata ignores the name.
UUID_RE = re.compile(r"^[a-f0-9-]{36}$")


def _load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    return default


def _save_json(path: Path, data) -> bool:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    old = path.read_text(encoding="utf-8") if path.exists() else None
    if old is not None and _try_json_eq(old, text):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if old is not None:
        shutil.copy2(path, path.with_name(path.name + ".strata-bak"))
    path.write_text(text, encoding="utf-8")
    return True


def _try_json_eq(a: str, b: str) -> bool:
    try:
        return json.loads(a) == json.loads(b)
    except Exception:
        return False


def deploy_settings(home: Path, keep_effort: bool) -> None:
    sp = home / ".claude" / "settings.json"
    s = _load_json(sp, {})
    s["model"] = ROUTE_MODEL
    if not keep_effort:
        s["effortLevel"] = "xhigh"
    env = s.get("env") if isinstance(s.get("env"), dict) else {}
    env.update({
        "ANTHROPIC_BASE_URL": GATEWAY_URL,
        "ANTHROPIC_MODEL": ROUTE_MODEL,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": ROUTE_MODEL,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": ROUTE_MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ROUTE_MODEL,
        "ANTHROPIC_SMALL_FAST_MODEL": ROUTE_MODEL,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
        "DISABLE_PROMPT_CACHING": "1",
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    })
    if "CLAUDE_CODE_GIT_BASH_PATH" not in env:
        for cand in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"):
            if Path(cand).exists():
                env["CLAUDE_CODE_GIT_BASH_PATH"] = cand
                break
    s["env"] = env
    _save_json(sp, s)


def deploy_3p(localappdata: Path, keep_effort: bool) -> None:
    data_dir = localappdata / "Claude-3p"
    lib = data_dir / "configLibrary"
    lib.mkdir(parents=True, exist_ok=True)
    meta_p = lib / "_meta.json"
    meta = _load_json(meta_p, {})
    entries = meta.get("entries") if isinstance(meta.get("entries"), list) else []
    entries = [e for e in entries if isinstance(e, dict) and UUID_RE.match(str(e.get("id", "")))]

    applied = meta.get("appliedId")
    target_id = None
    if isinstance(applied, str) and UUID_RE.match(applied) and (lib / f"{applied}.json").exists():
        target_id = applied
    else:
        # Prefer an existing gateway profile already pointing at our base URL, else create one.
        for e in entries:
            p = lib / f"{e['id']}.json"
            cfg = _load_json(p, {})
            if cfg.get("inferenceGatewayBaseUrl", "").rstrip("/") == GATEWAY_URL:
                target_id = e["id"]
                break
    if target_id is None:
        target_id = str(uuid.uuid4())
        entries.append({"id": target_id, "name": "Glimmer Local"})

    cp = lib / f"{target_id}.json"
    cfg = _load_json(cp, {})

    # Update the matching entry name without losing other named profiles.
    found = False
    for e in entries:
        if e["id"] == target_id:
            e["name"] = e.get("name") or "Glimmer Local"
            found = True
    if not found:
        entries.append({"id": target_id, "name": "Glimmer Local"})

    cfg.update({
        "inferenceProvider": "gateway",
        "inferenceCredentialKind": "static",
        "inferenceGatewayBaseUrl": GATEWAY_URL,
        "inferenceGatewayAuthScheme": "bearer",
        "modelDiscoveryEnabled": False,
        "inferenceModels": [{
            "name": ROUTE_MODEL,
            "labelOverride": "Muse-Glimmer 1.5 30B",
            "maxEffort": "xhigh",
        }],
        "alwaysStartWithDefaultModel": True,
        "deploymentMode": "3p",
        "developerModeEnabled": True,
        "disableAutoUpdates": True,
        "disableEssentialTelemetry": True,
        "disableNonessentialTelemetry": True,
    })
    if not keep_effort:
        cfg["defaultModelEffort"] = "xhigh"
    elif "defaultModelEffort" not in cfg:
        cfg["defaultModelEffort"] = "xhigh"

    # Only overwrite the key with plaintext when missing or URL changed; the app seals it via DPAPI itself.
    key = cfg.get("inferenceGatewayApiKey")
    if not (isinstance(key, str) and key.startswith("__sealed__:")):
        cfg["inferenceGatewayApiKey"] = "local-glimmer"

    _save_json(cp, cfg)
    _save_json(meta_p, {"appliedId": target_id, "entries": entries})

    # Enable Developer menu in whichever userData folder already exists (never create phantom ones).
    for ud in (data_dir, localappdata / "Claude-Data" / "claude_pzs8sxrjxfjjc"):
        if ud.is_dir():
            dp = ud / "developer_settings.json"
            d = _load_json(dp, {})
            d["allowDevTools"] = True
            _save_json(dp, d)


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy Strata Glimmer gateway into Claude Desktop (3P).")
    ap.add_argument("--keep-effort", action="store_true", help="do not overwrite effort defaults")
    args = ap.parse_args()

    home = Path.home()
    localappdata = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    deploy_settings(home, args.keep_effort)
    deploy_3p(localappdata, args.keep_effort)
    print(f"[claude deploy] 3P gateway -> {GATEWAY_URL}, model picker 'Muse-Glimmer 1.5 30B', settings.json ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
