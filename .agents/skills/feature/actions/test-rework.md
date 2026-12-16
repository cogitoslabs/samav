# Test Rework

1. Read `.sdlc/test_results/[feature-name].md` and identify every row with `status: fail` (and any failing lint/type diagnostics).
2. Fix each root cause cleanly (do not skip tests, weaken assertions, or add live network calls).
3. Run `uv run ruff check . && uv run mypy && uv run pytest` until green, then give a brief summary of fixes.
