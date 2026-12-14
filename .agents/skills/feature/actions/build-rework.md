# Build Rework Action

Reworks the feature implementation and tests to fix unit test failures reported in `.sdlc/test_results/[feature-name].md` and/or build review comments recorded in `.sdlc/build_review/[feature-name].md`.

## Inputs
- Build review feedback (if present): `.sdlc/build_review/[feature-name].md`
- Unit test results (if present): `.sdlc/test_results/[feature-name].md`
- Feature spec, design & standards: `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`, `.specs/coding-standards.md`

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`, and `.specs/coding-standards.md`.
3. **If `.sdlc/test_results/[feature-name].md` exists with `fail` rows**:
   - Inspect each failing test row and its underlying code/test root cause.
   - Fix the root cause cleanly (do not mask failures by skipping tests or weakening assertions).
4. **If `.sdlc/build_review/[feature-name].md` exists with `open` items**:
   - Evaluate each row where `acceptance status` is `open` (or `action status` remains `open` after verification) across all comments (`B-*`).
   - For accepted items:
     - Apply minimal, clean code, script, or test fixes adhering to `.specs/coding-standards.md` (functions < 20 lines, files < 200 lines, no dead code, no hardcoded values, zero manual lookups).
     - Update `acceptance status` to `accepted` in `.sdlc/build_review/[feature-name].md`.
   - For rejected items:
     - Update `acceptance status` to `rejected` (with a brief reason) in `.sdlc/build_review/[feature-name].md`.
   - Leave `action status` as `open` so `build-rework-verify` can independently verify and close each item.
   - Preserve all existing rows, comment IDs, and table columns in `.sdlc/build_review/[feature-name].md`:
     ```markdown
     | comment # | description | severity | acceptance status | action status |
     ```
5. Run the full quality and test gate from `.sdlc/config.json` and iterate until green:
   - `uv run ruff check .`
   - `uv run mypy`
   - `uv run pytest`
6. Provide a concise summary of test failures fixed, review items accepted/rejected, and quality-gate status.
