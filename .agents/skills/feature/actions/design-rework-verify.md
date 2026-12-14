# Design Rework Verify Action

Verifies that accepted design review feedback has been properly incorporated into the feature design specification.

## Inputs
- Review feedback: `.sdlc/design_review/[feature-name].md`
- Updated design spec: `.specs/features/design/[feature-name].md`
- Feature spec: `.specs/current-feature.md`

## Steps
1. Read `.sdlc/design_review/[feature-name].md`, `.specs/current-feature.md`, and `.specs/features/design/[feature-name].md`.
2. Inspect every row in the Markdown review table:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
3. For each item where `acceptance status` is `accepted` and `action status` is `open`:
   - Verify the updated design spec completely and accurately addresses the comment without introducing contradictions, overengineering, or manual-lookup gaps.
   - If verified, update `action status` to `closed` in `.sdlc/design_review/[feature-name].md`.
   - If incomplete or unaddressed, keep `action status` as `open` and add a brief note on what is still missing.
4. For each item where `acceptance status` is `rejected` and `action status` is `open`:
   - Confirm a clear, valid justification is provided.
   - If justified, update `action status` to `closed`; if a `high`-severity issue was rejected without adequate justification, leave `action status` as `open` and flag it.
5. Preserve all existing rows and table columns in `.sdlc/design_review/[feature-name].md` (allowed values: `severity`: `high`/`med`/`low`; `acceptance status`: `open`/`accepted`/`rejected`; `action status`: `open`/`closed`).
6. Provide a concise verification summary (counts of `closed` vs `open` items) and a **Final Verdict**: `Design verified — ready for build` or `Open items remain`.
