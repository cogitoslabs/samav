# Doc Rework Verify Action

Verifies that accepted documentation review feedback has been properly incorporated into `docs/[feature-name].md`.

## Inputs
- Review feedback: `.sdlc/doc_review/[feature-name].md`
- Updated documentation: `docs/[feature-name].md`
- Feature spec, design, and implemented code/scripts (`src/`, `scripts/`, `tests/`)

## Steps
1. Read `.sdlc/doc_review/[feature-name].md` and `docs/[feature-name].md`.
2. Inspect every row in the Markdown review table:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
3. For each item where `acceptance status` is `accepted` and `action status` is `open`:
   - Verify `docs/[feature-name].md` completely and accurately addresses the comment (cross-checking paths, commands, tables, and Zero-Manual-Lookup compliance against the codebase).
   - If verified, update `action status` to `closed` in `.sdlc/doc_review/[feature-name].md`.
   - If incomplete or inaccurate, leave `action status` as `open` and note what still needs to be fixed.
4. For each item where `acceptance status` is `rejected` and `action status` is `open`:
   - Confirm a clear, valid justification is provided. If justified, set `action status` to `closed`; otherwise leave `open` and flag it.
5. Preserve all existing rows, comment IDs (`DOC-*`), and table columns in `.sdlc/doc_review/[feature-name].md` (allowed values: `severity`: `high`/`med`/`low`; `acceptance status`: `open`/`accepted`/`rejected`; `action status`: `open`/`closed`).
6. Provide a concise verification summary (counts of `closed` vs `open` items) and a **Final Verdict**: `Docs verified — ready to complete` or `Open items remain`.
