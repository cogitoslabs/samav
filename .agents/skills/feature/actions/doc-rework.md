# Doc Rework

1. Read `.sdlc/doc_review/[feature-name].md` and only the sections of `docs/Doc-[feature-name].md` referenced by open rows.
2. For each row with `acceptance status: open` (or `action status: open` after verify):
   - Apply the minimal fix to `docs/Doc-[feature-name].md` (add/update a `scripts/` helper if a manual-lookup gap was flagged) and set `acceptance status` to `accepted` (or `rejected` with a brief reason).
   - Leave `action status` as `open`.
3. Keep existing table columns/IDs (`DOC-*`) intact and give a brief summary.
