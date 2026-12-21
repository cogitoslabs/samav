# Doc Rework Verify

1. Read `.sdlc/doc_review/[feature-name].md` and inspect `git diff docs/Doc-[feature-name].md`.
2. For each row with `action status: open`:
   - If `accepted` and the fix addresses it accurately: set `action status` to `closed`; otherwise leave `open` and note what's missing.
   - If `rejected` and the reason is sound: set `action status` to `closed`; otherwise leave `open` and flag it.
3. Keep existing table columns/IDs (`DOC-*`) intact.
4. Return counts (`closed` vs `open`) and a one-line verdict: `Docs verified — ready to complete` or `Open items remain`.
