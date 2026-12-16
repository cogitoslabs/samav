# Build Rework Verify

1. Read `.sdlc/build_review/[feature-name].md` and inspect `git diff` for the rework changes.
2. For each row with `action status: open`:
   - If `accepted` and the root cause is fixed cleanly: set `action status` to `closed`; otherwise leave `open` and note what's missing.
   - If `rejected` and the reason is sound: set `action status` to `closed`; otherwise leave `open` and flag it.
3. Keep existing table columns/IDs (`B-*`) intact.
4. Return counts (`closed` vs `open`) and a one-line verdict: `Fixes verified` or `Open items remain`.
