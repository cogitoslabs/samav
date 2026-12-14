# Complete Action

Finalizes a verified feature: updates tracking logs, merges to `main`, resets the working file, and cleans up branches.

## Pre-Flight Checks
1. Verify all quality gates pass:
   - `uv run ruff check .`
   - `uv run mypy`
   - `uv run pytest`
2. Verify no unresolved `high`-severity `open` items remain in `.sdlc/design_review/[feature-name].md`, `.sdlc/build_review/[feature-name].md`, or `.sdlc/doc_review/[feature-name].md` (if those files exist).
3. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Completed` and today's date (`YYYY-MM-DD`).
4. **Ask for explicit user confirmation** before committing, merging, or pushing (never auto-commit without permission).

## Merge & Cleanup Steps (After Confirmation)
5. Stage all changes and commit with a conventional commit message (e.g., `feat([feature-name]): <concise summary>`).
6. Switch to `main` and merge the feature branch (do not push yet).
7. Delete the local feature branch.
8. Reset `.specs/current-feature.md`:
   - Change H1 back to `# Current Feature`
   - Clear Goals and Notes sections (keep placeholder comments)
9. Commit the reset: `chore: reset current-feature.md after completing [feature-name]`.
10. Push `main` to `origin` ONCE (single push with all changes).
11. If the feature branch was previously pushed to `origin`, delete the remote feature branch.
