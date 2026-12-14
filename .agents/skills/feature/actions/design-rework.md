# Design Rework Action

Updates the feature design specification to address review comments recorded in `.sdlc/design_review/[feature-name].md`.

## Inputs
- Review feedback: `.sdlc/design_review/[feature-name].md`
- Design spec: `.specs/features/design/[feature-name].md`
- Feature spec & core context: `.specs/current-feature.md`, `.specs/Architecture Specification - Phase 1.md`, `.specs/Implementation Plan - Phase 1.md`, `.specs/coding-standards.md`

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read `.sdlc/design_review/[feature-name].md`, `.specs/features/design/[feature-name].md`, and `.specs/current-feature.md`.
3. For each row in `.sdlc/design_review/[feature-name].md` where `acceptance status` is `open` (or `action status` is still `open` after verification):
   - Evaluate the comment against the feature goals, architecture, and simplicity/zero-manual-lookup principles.
   - If valid:
     - Update `.specs/features/design/[feature-name].md` to fully address the comment without introducing overengineering or scope creep.
     - Update `acceptance status` to `accepted` in `.sdlc/design_review/[feature-name].md`.
   - If not applicable or out of scope:
     - Update `acceptance status` to `rejected` (with a brief reason) in `.sdlc/design_review/[feature-name].md`.
   - Leave `action status` as `open` so `design-rework-verify` can independently verify and close each item.
4. Preserve all existing rows, comment IDs (`D-*`), and table columns in `.sdlc/design_review/[feature-name].md`:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
   (Allowed values: `severity`: `high`/`med`/`low`; `acceptance status`: `open`/`accepted`/`rejected`; `action status`: `open`/`closed`.)
5. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Design Updated` and today's date (`YYYY-MM-DD`).
6. Provide a concise summary of accepted updates, rejected comments (with reasons), and items ready for `design-rework-verify`.
