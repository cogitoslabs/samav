# Build Review Action

Reviews all code and test changes for the feature and records structured feedback in `.sdlc/build_review/[feature-name].md`.

## Inputs
- `.specs/current-feature.md`
- `.specs/features/design/[feature-name].md`
- `.specs/coding-standards.md`
- Code, script, and test changes on the current feature branch (inspect via `git diff` against `main` and by reading modified/new files)

## Steps
1. Read `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`, and `.specs/coding-standards.md`.
2. Inspect all code, script, config, and test changes made for this feature.
3. Evaluate the implementation against:
   - **Goals, Scope & Branch Hygiene:** All goals/acceptance criteria met; no scope creep; no unrelated working-tree or commit changes bundled on the branch.
   - **Data Integrity, Resilience & Edge Cases:** Empty/wrong-shaped/wrapped inputs fail safely without overwriting valid data; explicit sorting (no order assumptions); fallback chains isolate single-item failures and preserve healthy caches; cooldowns/locks apply to failed attempts too; derived values preserve precision; non-retryable errors and teardown races handled cleanly; boundary checks reject invalid subtypes (e.g., `bool` as `int`).
   - **UI Rendering & State *(if applicable)*:** No prose escaping inside code spans; clean labels/punctuation when metadata is missing; no stale errors, banners, or headers after selection/context changes.
   - **Coding Standards, Typing & Simplicity:** Focused files/functions (flag oversized units); no duplicated logic/defaults, dead code, no-op wrappers, or avoidable `# type: ignore` comments.
   - **Config Parity & Automation:** Single source of truth across settings, env templates, and deploy/container configs; dynamic outputs automated via `scripts/` CLIs that validate args before `--dry-run`.
   - **Performance & Test Quality:** No redundant I/O, double-parsing, or unbounded work; offline tests assert warnings/contracts explicitly without flaky tight wall-clock bounds.
4. Write review feedback to `.sdlc/build_review/[feature-name].md` (create the directory if needed) as a Markdown table using the exact schema from `.sdlc/config.json`:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
   - Number comments `B-1`, `B-2`, ... (if appending to an existing file, preserve existing rows and continue numbering).
   - `severity`: `high`, `med`, or `low`.
   - `acceptance status`: `open`.
   - `action status`: `open`.
5. Include a **Final Verdict**: `Ready to complete` (no `high`/`med` issues) or `Needs changes`.
