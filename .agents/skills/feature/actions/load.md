# Load Action

Loads a feature specification into the active working file and initializes project context.

## Steps
1. Read only the core project documentation paths you need (prefer `.sdlc/load_feature.py [feature-name]` for deterministic zero-token loading):
   - `.specs/Solution Specificaiton.md` (relevant sections only)
   - `.specs/Phase 1 Implementation Plan.md`
   - `.specs/coding-standards.md`
   - `.guidelines/changes.md`
2. Locate the feature specification at `.specs/features/specs/[feature-name].md`. If the file does not exist, stop and report the missing spec path.
3. Copy the full contents of the feature specification into `.specs/current-feature.md`.
4. Update `.guidelines/changes.md`: add or update the row for `[feature-name]` with `Status` set to `Loaded` and today's date (`YYYY-MM-DD`).
