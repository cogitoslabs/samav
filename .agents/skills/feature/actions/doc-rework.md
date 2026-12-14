# Doc Rework Action

Updates feature documentation in `docs/[feature-name].md` to address review comments recorded in `.sdlc/doc_review/[feature-name].md`.

## Inputs
- Review feedback: `.sdlc/doc_review/[feature-name].md`
- Documentation: `docs/[feature-name].md`
- Feature spec, design, and implemented code/scripts (`src/`, `scripts/`, `tests/`) for verification

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read `.sdlc/doc_review/[feature-name].md` and `docs/[feature-name].md`.
3. For each row in `.sdlc/doc_review/[feature-name].md` where `acceptance status` is `open` (or `action status` remains `open`):
   - Evaluate the comment against `docs/[feature-name].md`, the actual codebase, and the documentation standards (clarity, glossary, Zero-Manual-Lookup automation, section ordering).
   - If valid:
     - Update `docs/[feature-name].md` to fully resolve the comment (and add/update a `scripts/` CLI helper first if a manual-lookup gap was identified).
     - Update `acceptance status` to `accepted` in `.sdlc/doc_review/[feature-name].md`.
   - If not applicable or out of scope:
     - Update `acceptance status` to `rejected` (with a brief reason) in `.sdlc/doc_review/[feature-name].md`.
   - Leave `action status` as `open` so `doc-rework-verify` can independently verify and close each item.
4. Preserve all existing rows, comment IDs (`DOC-*`), and table columns in `.sdlc/doc_review/[feature-name].md`:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
   (Allowed values: `severity`: `high`/`med`/`low`; `acceptance status`: `open`/`accepted`/`rejected`; `action status`: `open`/`closed`.)
5. Re-read `docs/[feature-name].md` to verify all paths, commands, tables, and links are accurate and cleanly formatted.
6. Provide a concise summary of applied doc changes, rejected items (with reasons), and items ready for `doc-rework-verify`.
