# Build Rework Verify Action

Verifies that accepted build review feedback has been properly fixed in the codebase and tests.

## Inputs
- Review feedback: `.sdlc/build_review/[feature-name].md`
- Feature spec & design: `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`
- Code & test changes on the current feature branch

## Steps
1. Read `.sdlc/build_review/[feature-name].md`, `.specs/current-feature.md`, and `.specs/features/design/[feature-name].md`.
2. Inspect the actual modified source files, scripts, and tests (e.g., via `git diff` and reading the files) — do not assume fixes are complete without verifying the code.
3. For each row where `acceptance status` is `accepted` and `action status` is `open`:
   - Confirm the root cause is fixed cleanly, adheres to `.specs/coding-standards.md`, and introduces no regressions or scope creep.
   - If verified, update `action status` to `closed` in `.sdlc/build_review/[feature-name].md`.
   - If incomplete or broken, leave `action status` as `open` and note what still needs to be fixed.
4. For each row where `acceptance status` is `rejected` and `action status` is `open`:
   - Confirm the rejection reason is sound. If acceptable, set `action status` to `closed`; otherwise leave `open` and flag it.
5. Preserve all existing rows, comment IDs (`B-*`), and table columns in `.sdlc/build_review/[feature-name].md`:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
   (Allowed values: `severity`: `high`/`med`/`low`; `acceptance status`: `open`/`accepted`/`rejected`; `action status`: `open`/`closed`.)
6. Provide a concise verification summary (counts of `closed` vs `open` items) and a **Final Verdict**: `Fixes verified` or `Open items remain`.
