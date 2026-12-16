# Test Rework Verify

1. Read `.sdlc/test_results/[feature-name].md` and inspect `git diff` for previously `fail` rows (confirm root causes were fixed, not skipped or weakened).
2. Run `uv run ruff check . && uv run mypy && uv run pytest`.
3. Update affected rows (`status`: `pass`/`fail`) and refresh the summary totals in `.sdlc/test_results/[feature-name].md` (keep existing table columns/IDs `T-*`).
4. Return a one-line verdict: `All tests verified and passing` or `Failures remain`.
