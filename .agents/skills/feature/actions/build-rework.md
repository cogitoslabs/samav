# Build Rework

1. Read `.sdlc/build_review/[feature-name].md` and `.sdlc/test_results/[feature-name].md` (whichever exist).
2. Fix any `fail` rows in `test_results` at the root cause (do not skip tests or weaken assertions).
3. For each row in `build_review` with `acceptance status: open` (or `action status: open` after verify):
   - Apply the minimal fix to code/scripts/tests and set `acceptance status` to `accepted` (or `rejected` with a brief reason).
   - Leave `action status` as `open`.
4. Keep existing table columns/IDs (`B-*`) intact.
5. Run `uv run ruff check . && uv run mypy && uv run pytest` until green, then give a brief summary.
