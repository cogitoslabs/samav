# Retest Action

Lean post-rework verification for step `08b_retest`. Re-runs only the quality gate and updates affected/previously failing rows in `.sdlc/test_results/[feature-name].md`.

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read `.sdlc/test_results/[feature-name].md` and run `git diff --name-only` (do **not** re-read full feature/design specs).
3. Run the exact quality-gate command from `.sdlc/config.json` (`test_cmd`: `uv run ruff check . && uv run mypy && uv run pytest`).
4. Update `.sdlc/test_results/[feature-name].md`:
   - Refresh the **Summary** pass/fail counts with the latest run.
   - Update only rows affected by the recent diff or previously marked `fail`.
   - Preserve a brief **Previous Failures / Rework History** note if any row changed status.
5. Report pass/fail counts and any remaining failing rows.
