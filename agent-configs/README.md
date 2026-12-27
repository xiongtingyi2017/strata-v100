# Local Glimmer Clients Deployment (Claude Desktop & Codex Desktop)

One-click configuration + launch for running **Muse-Glimmer 1.5 30B** on local Strata
(`http://127.0.0.1:8083`) inside **Claude Desktop (Code tab)** and **Codex Desktop**.

## Quick start (from repo root)

Prerequisites: Python 3.11+ (bundled `runtime\python\python.exe` or system `python`), Glimmer weights,
and the corresponding desktop app already installed.

- `start-claude-glimmer.bat`
  - Checks 8083 health and auto-starts `start-glimmer.bat` if Glimmer is not running.
  - Runs `agent-configs/deploy_claude_glimmer.py --keep-effort` (idempotent).
  - Launches Claude Desktop.
- `start-codex-glimmer.bat`
  - Checks 8083 health and auto-starts Glimmer if needed.
  - Runs `agent-configs/deploy_codex_glimmer.py --keep-effort` (idempotent).
  - Launches Codex Desktop.

## What each deploy script writes

### `deploy_codex_glimmer.py`
- `~/.codex/config.toml`:
  - Top-level `model = "muse-glimmer-1.5-30b-iq3xxs"`, `model_provider = "strata"`,
    `model_catalog_json` pointing to `~/.codex/models.json`, `model_reasoning_effort = "xhigh"`.
  - `[model_providers.strata]` with `base_url = "http://127.0.0.1:8083/v1"`, `wire_api = "responses"`.
  - `[desktop]` `enabled-reasoning-efforts` includes `low / medium / high / xhigh`.
- `~/.codex/models.json`:
  - Upserts the Glimmer entry (`apply_patch_tool_type = "freeform"`, 512K context window, xhigh levels),
    keeping all your existing model entries intact.
- Backup copies (`*.strata-bak`) are saved only when a file's content changes.

### `deploy_claude_glimmer.py`
- `%LOCALAPPDATA%\Claude-3p\configLibrary`:
  - Sets gateway (`provider = gateway`, `baseUrl = http://127.0.0.1:8083`) as `appliedId`.
  - Model picker entry: label **`Muse-Glimmer 1.5 30B`** routed through `claude-sonnet-5`
    (Claude Desktop requires a Claude model ID for custom routes; Strata ignores `model` on the wire
    and serves the resident Glimmer weights).
  - Reuses the existing active profile ID, and keeps the DPAPI-encrypted `__sealed__:...` API key
    when already sealed by the app. Plain dummy key `local-glimmer` is written on first run and the
    app seals it automatically.
- `~/.claude/settings.json`:
  - Sets model, `effortLevel` (`xhigh`), and Claude Code env guards:
    `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, `CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1`,
    `DISABLE_PROMPT_CACHING=1`, `CLAUDE_CODE_ATTRIBUTION_HEADER=0`,
    `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`.
  - Auto-detects Git Bash at `C:\Program Files\Git\bin\bash.exe` if present.

## Notes & caveats

- **Restart running apps after manual deploy**: neither Python deploy script kills running client
  processes. If Claude Desktop or Codex Desktop is already open, close and relaunch it for changed
  `config.toml` / `configLibrary` values to take effect. Use `--keep-effort` to preserve a chosen effort.
- **Claude Desktop runtime download in restricted regions**: Claude Desktop 3P downloads its embedded
  Claude Code runtime (`claude.exe`) from `downloads.claude.ai/claude-code-releases/...`, which may return
  403 by region even when MSIX downloads work. The official binaries are also published on the GCS bucket
  (`https://storage.googleapis.com/claude-code-dist-86c565f3-f756-42ad-8dfa-d59b1c096819/claude-code-releases/<ver>/win32-x64/claude.exe`,
  SHA-256 in that version's `manifest.json`). Once installed into
  `%LOCALAPPDATA%\Claude-3p\claude-code\<ver>\<checksum[:12]>\claude.exe` with `.verified` (containing the
  `.zst` checksum from the Desktop manifest) and `.payload` (`{"sha256": ..., "size": ...}`), Desktop uses it
  locally without re-downloading.
- **Single-slot KV cache**: `strata-glimmer.json` runs `--parallel 1` with 512K context. Do not interleave
  prompts from Claude and Codex on port 8083 at the same time; each switch evicts the other client's prefix
  cache and forces a full re-prefill. Run one active session at a time (and pause active Codex Goals if not used).
- **Codex Goal mode fix**: Goal mode injects a `function_call_output` with `name` but no `call_id`. Applying
  the `terminal/serve/responses.py` patch from this repo converts call-id-less outputs to labelled user context
  so Glimmer's chat template accepts them.
