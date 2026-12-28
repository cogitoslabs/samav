# Build Action

Implements the feature according to its design specification, or applies accepted build review feedback.

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read `.specs/current-feature.md`, `.specs/features/TS/TS-[feature-name].md`, and `.specs/coding-standards.md`.
3. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Build in Progress` and today's date (`YYYY-MM-DD`).
4. Ensure you are on the feature branch (create and checkout e.g. `feat/[feature-name]` if not already on it).
5. List the implementation goals from the design spec and implement them incrementally:
   - **Automation / Zero-Manual-Lookup**: automate any setup, deployment, remote configuration, or tunnel commands in `scripts/` as idempotent, cross-platform CLIs (with `--dry-run` and CLI overrides) that resolve outputs programmatically. Validate CLI arguments *before* branching into `--dry-run`.
   - **Coding & Structure Guidelines** (in addition to `.specs/coding-standards.md`):
     - Split large modules and functions early: extract shared CLI `Annotated` option aliases, directory resolvers, upstream-audit checks, and UI helpers instead of copy-pasting across modalities/modes.
     - Eliminate duplication, dead code, unused vars, and `# type: ignore` comments (narrow types cleanly).
     - Keep config/env parity across schemas (`allow_inf_nan=False` on floats), `.env` templates, `dvc.yaml`, and container/remote jobs; derive paths from config subdirs, never fall back to dry-run placeholders on live runs, and omit `SAMAV_GIT_SHA` when `"unknown"`.
     - Guard boundary inputs early (reject symlinks, `bool`-as-`int`, `NaN`/`Inf`, null Parquet keys, and `is_synthetic` mismatches before compute); return dedicated `--dry-run` plans rather than fabricated audit reports; sort explicitly.
     - Stage-verify outputs before promotion, back up and roll back the *entire* artifact set on mid-swap failure (writing the audit JSON last and checking `dvc status` *after* promotion), and have verifiers cross-check recomputed summaries and row keys.
     - Route derived numeric values through consistent precision (`float64` accumulation -> canonical cast).
     - For Streamlit UI: namespace widget keys per page, key `@st.cache_data` on `lstat()`/SHA tokens, show `st.error` on corrupt/symlinked audits (`st.info` only when absent), and clear stale banners/errors on context switch.
6. **Build-Time Testing & Self-Check** *(prevent rework before hand-off)*:
   - **Hermetic offline fixtures:** Use real-shaped local/synthetic fixtures, stub external CLIs (`wsl`/`colab`/`sky`), and skip cleanly when `.dockerignore`-excluded dirs (`infra/`) or `git` are absent in `Dockerfile.base`.
   - **Cover rework-prone cases:** Test malformed/tampered/symlinked artifacts, mid-promotion rollback, provenance/key drift, and both empty and populated/error `AppTest` UI states (keeping UI tests lightweight).
   - **Pre-handoff check:** Sync optional locked groups (`uv sync --frozen --inexact --no-install-project --group ui --group biosignal --group mlops`), run `test_cmd` + `uv run ruff format --check .` until green, and verify `git diff main...HEAD` excludes unrelated `.sdlc/` or `.agents/` edits.

> For fixing unit test failures or addressing build review comments in `.sdlc/build_review/[feature-name].md`, use the `build-rework` action (`actions/build-rework.md`).
