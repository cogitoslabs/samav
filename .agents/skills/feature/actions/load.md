# Load Action

Loads a feature specification into the active working file and initializes project context.

## Steps
1. Read the core project documentation under `.specs/` and `.guidelines/`:
   - `.specs/Architecture Specification - Phase 1.md`
   - `.specs/Implementation Plan - Phase 1.md`
   - `.specs/coding-standards.md`
   - `.guidelines/changes.md`
2. Locate the feature specification at `.specs/features/[feature-name].md`. If the file does not exist, stop and report the missing spec path.
3. Copy the full contents of the feature specification into `.specs/current-feature.md`.
4. Update `.guidelines/changes.md`: add or update the row for `[feature-name]` with `Status` set to `Loaded` and today's date (`YYYY-MM-DD`).
