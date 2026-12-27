#!/usr/bin/env python3
"""Deploy local Strata Glimmer settings into Codex Desktop (~/.codex).

Idempotent and stdlib-only. Preserves unrelated models in models.json and other
keys/sections in config.toml. Creates backups next to files only when content changes.

Usage:
  python deploy_codex_glimmer.py              # full deploy (sets default effort to xhigh)
  python deploy_codex_glimmer.py --keep-effort # refresh config but keep user's chosen effort
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

SLUG = "muse-glimmer-1.5-30b-iq3xxs"
BASE_URL = "http://127.0.0.1:8083/v1"
HERE = Path(__file__).resolve().parent


def _write_if_changed(path: Path, new_text: str, encoding: str = "utf-8") -> bool:
    old_text = path.read_text(encoding=encoding) if path.exists() else None
    if old_text == new_text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if old_text is not None:
        shutil.copy2(path, path.with_name(path.name + ".strata-bak"))
    path.write_text(new_text, encoding=encoding)
    return True


def _set_key_in_block(lines: list[str], key: str, value: str) -> list[str]:
    pat = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i, line in enumerate(lines):
        if pat.match(line):
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f"{indent}{key} = {value}"
            return lines
    insert_at = len(lines)
    while insert_at > 0 and not lines[insert_at - 1].strip():
        insert_at -= 1
    lines.insert(insert_at, f"{key} = {value}")
    return lines


def update_toml(text: str, keep_effort: bool) -> str:
    lines = text.splitlines()
    # Split into top-level block and named table blocks.
    head: list[str] = []
    tables: list[tuple[str, list[str]]] = []
    cur = head
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            cur = []
            tables.append((s, cur))
        else:
            cur.append(line)

    head = _set_key_in_block(head, "model", json.dumps(SLUG))
    head = _set_key_in_block(head, "model_provider", '"strata"')
    if not keep_effort:
        head = _set_key_in_block(head, "model_reasoning_effort", '"xhigh"')
    head = _set_key_in_block(head, "preferred_auth_method", '"apikey"')
    head = _set_key_in_block(head, "forced_login_method", '"api"')
    # model_catalog_json uses forward slashes so TOML basic string needs no escaping.
    catalog_path = str(Path.home() / ".codex" / "models.json").replace("\\", "/")
    head = _set_key_in_block(head, "model_catalog_json", json.dumps(catalog_path))

    def ensure_table(name: str, kv: list[tuple[str, str]]) -> None:
        nonlocal tables
        for idx, (hdr, body) in enumerate(tables):
            if hdr == f"[{name}]":
                for k, v in kv:
                    body = _set_key_in_block(body, k, v)
                tables[idx] = (hdr, body)
                return
        body: list[str] = []
        for k, v in kv:
            body = _set_key_in_block(body, k, v)
        tables.append((f"[{name}]", body))

    ensure_table("model_providers.strata", [
        ("name", '"Strata (local Glimmer)"'),
        ("base_url", json.dumps(BASE_URL)),
        ("wire_api", '"responses"'),
        ("experimental_bearer_token", '"strata-local"'),
    ])
    ensure_table("desktop", [
        ("enabled-reasoning-efforts", '["low", "medium", "high", "xhigh"]'),
    ])

    out = list(head)
    for hdr, body in tables:
        while out and not out[-1].strip():
            out.pop()
        out.extend(["", hdr, *body])
    return "\n".join(out).rstrip() + "\n"


def deploy_models_json(codex_dir: Path) -> None:
    mp = codex_dir / "models.json"
    existing: list[dict] = []
    doc: dict | None = None
    if mp.exists():
        doc = json.loads(mp.read_text(encoding="utf-8-sig"))
        existing = doc.get("models", []) if isinstance(doc, dict) else list(doc)

    entry = json.loads((HERE / "codex_glimmer_catalog_entry.json").read_text(encoding="utf-8"))
    # Borrow local prompt/instruction fields from an existing catalog entry so we never
    # hardcode a specific Codex build's prompt strings into the repo.
    # Prefer Glimmer's own existing prompt fields; only borrow from another local entry when missing.
    old_glimmer = next((m for m in existing if m.get("slug") == SLUG), None)
    donor = next((m for m in existing if m.get("slug") != SLUG), None)
    for field in ("base_instructions", "model_messages"):
        for src in (old_glimmer, donor):
            if src and field in src:
                entry[field] = src[field]
                break

    # Preserve user models; put Glimmer first so it is easy to pick.
    merged = [entry] + [m for m in existing if m.get("slug") != SLUG]
    new_doc = {"models": merged} if isinstance(doc, dict) or doc is None else merged
    _write_if_changed(mp, json.dumps(new_doc, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy Strata Glimmer provider into Codex Desktop config.")
    ap.add_argument("--keep-effort", action="store_true", help="do not overwrite model_reasoning_effort")
    args = ap.parse_args()

    codex_dir = Path.home() / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    cp = codex_dir / "config.toml"
    old = cp.read_text(encoding="utf-8-sig") if cp.exists() else ""
    new = update_toml(old, keep_effort=args.keep_effort)

    try:
        import tomllib
        parsed = tomllib.loads(new)
        assert parsed["model"] == SLUG
        assert parsed["model_providers"]["strata"]["base_url"] == BASE_URL
    except ImportError:
        pass

    changed = _write_if_changed(cp, new)
    deploy_models_json(codex_dir)
    print(f"[codex deploy] config.toml {'updated' if changed else 'unchanged'}, models.json ready -> {SLUG} ({BASE_URL})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
