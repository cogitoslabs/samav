# Design Rework Verify

1. Read `.sdlc/design_review/[feature-name].md` and inspect only the changed sections (`git diff`) of `.specs/features/design/[feature-name].md`.
2. For each row with `action status: open`:
   - If `accepted` and the fix addresses it cleanly: set `action status` to `closed`; otherwise leave `open` and note what's missing.
   - If `rejected` and the reason is sound: set `action status` to `closed`; otherwise leave `open` and flag it.
3. Keep existing table columns/IDs (`D-*`) intact.
4. Return counts (`closed` vs `open`) and a one-line verdict: `Design verified — ready for build` or `Open items remain`.
