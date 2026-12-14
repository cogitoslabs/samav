# Test Rework Verify Action

Verifies that previously failing unit tests and quality checks are genuinely fixed and passing.

## Inputs
- Previous test results: `.sdlc/test_results/[feature-name].md`
- Feature spec & design: `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`
- Test suite under `tests/`

## Steps
1. Read `.sdlc/test_results/[feature-name].md`, `.specs/current-feature.md`, and `.specs/features/design/[feature-name].md`.
2. Identify all rows marked `fail` in `.sdlc/test_results/[feature-name].md` (and any previously failing lint/type checks).
3. Inspect the corresponding code and test changes to verify that root causes were fixed rather than masked (no skipped tests, weakened assertions, or live network calls in unit tests).
4. Re-run the full quality and test gate from `.sdlc/config.json`:
   - `uv run ruff check .`
   - `uv run mypy`
   - `uv run pytest`
5. Update `.sdlc/test_results/[feature-name].md` with the latest Markdown table:
   ```markdown
   | test # | test description | expected result | actual result | status |
   ```
   - `status`: `pass` or `fail`.
   - Include a brief summary of `ruff`, `mypy`, and `pytest` totals.
6. Provide a **Final Verdict**: `All tests verified and passing` or `Failures remain` (listing any remaining failures).
