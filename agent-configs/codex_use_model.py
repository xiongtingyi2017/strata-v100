"""Set top-level `model` in Codex Desktop's config.toml (preserves rest of file, writes UTF-8 without BOM)."""
from __future__ import annotations

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: codex_use_model.py <model_slug>")
        return 2
    slug = sys.argv[1]
    cfg = Path.home() / ".codex" / "config.toml"
    text = cfg.read_text(encoding="utf-8-sig")
    # Replace only a top-level model = "..." assignment (before the first [table] header).
    new_text, n = re.subn(r'(?m)^(model\s*=\s*")[^"]*(")', lambda m: m.group(1) + slug + m.group(2), text, count=1)
    # Safety: ensure replacement was above first table header; otherwise insert after header comment block.
    first_table = text.find("\n[")
    if first_table != -1 and new_text.find(slug) > first_table:
        pos = text.find("\n[") + 1
        new_text = text[:pos] + f'model = "{slug}"\n' + text[pos:]
    if new_text != text or n == 0:
        cfg.write_text(new_text, encoding="utf-8")
    print(f"[codex config] model = \"{slug}\" (provider stays strata -> http://127.0.0.1:8083/v1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
