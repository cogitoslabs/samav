# Build Action

Implements the feature according to its design specification, or applies accepted build review feedback.

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`, and `.specs/coding-standards.md`.
3. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Build in Progress` and today's date (`YYYY-MM-DD`).
4. Ensure you are on the feature branch (create and checkout e.g. `feat/[feature-name]` if not already on it).
5. List the implementation goals from the design spec and implement them incrementally:
   - **Automation / Zero-Manual-Lookup**: automate any setup, deployment, remote configuration, or tunnel commands in `scripts/` as idempotent, cross-platform CLIs (with `--dry-run` and CLI overrides) that resolve outputs programmatically. Validate CLI arguments *before* branching into `--dry-run`.
   - **Coding & Structure Guidelines** (in addition to `.specs/coding-standards.md`):
     - Split large modules and functions early: extract pure helpers, formatting, and parsing into focused units rather than letting a single file/function grow past the standard targets.
     - Eliminate duplication (shared defaults, parsers, test setup, and constants); never leave dead code, unused imports/vars, no-op wrappers, or avoidable `# type: ignore` comments (narrow types cleanly instead).
     - Keep config/env parity across settings, `.env` templates, and container/deploy configs; derive subsets from config rather than hardcoding fallbacks.
     - Guard boundary inputs explicitly (e.g., reject booleans as ints, nested wrapper objects as records, empty/wrong-shaped payloads from overwriting valid state); sort explicitly rather than assuming input order.
     - Keep failure paths resilient: record rate-limit/cooldown timestamps on *all* attempts (success or failure), preserve healthy caches/degraded paths when optional refreshes or fallback candidates fail, catch non-retryable client errors cleanly, and suppress expected teardown races on background callbacks.
     - Route all derived numeric values through the same precision/quantization helper used for direct values.
     - For rendered UI: never apply prose escaping inside code spans, omit empty/dangling separators for missing optional values, and clear/refresh stale errors and headers whenever selection or context changes.
6. **Build-Time Testing & Self-Check** *(prevent rework before hand-off)*:
   - **Real-shaped offline fixtures:** Replay local fixtures matching real nesting, keys, omitted/`null` fields, and units — never invent idealized shapes from memory; zero live network calls.
   - **Cover the rework-prone cases:** Add tests for empty/wrong-shaped/wrapped payloads, reversed or tied ordering, malformed fallback candidates, missing optional fields, error paths, and (when multi-layer) one offline end-to-end chain through the real layers.
   - **Assert contracts & rendered output:** Explicitly assert exact outputs, emitted warnings/codes, and *rendered* UI text (not just helper return values or incidental branch coverage). Avoid flaky tight wall-clock assertions.
   - **Pre-handoff check:** Run the full quality-gate command from `.sdlc/config.json` (`test_cmd`) until green, and verify `git status`/`git diff` contains only files in scope for this feature.

> For fixing unit test failures or addressing build review comments in `.sdlc/build_review/[feature-name].md`, use the `build-rework` action (`actions/build-rework.md`).
