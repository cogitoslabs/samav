# Design Rework

1. Read `.sdlc/design_review/[feature-name].md` and only the sections of `.specs/features/design/[feature-name].md` referenced by open rows.
2. For each row with `acceptance status: open` (or `action status: open` after verify):
   - Apply the minimal fix to `.specs/features/design/[feature-name].md` and set `acceptance status` to `accepted` (or `rejected` with a brief reason).
   - Leave `action status` as `open`.
3. Keep existing table columns/IDs (`D-*`) intact.
4. Update `.guidelines/changes.md` for `[feature-name]` to `Design Updated` (`YYYY-MM-DD`) and give a brief summary.
