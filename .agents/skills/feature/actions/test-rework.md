# Test Rework Action

Fixes failing automated tests and quality-gate errors reported in `.sdlc/test_results/[feature-name].md`.

## Inputs
- Test results: `.sdlc/test_results/[feature-name].md`
- Feature spec, design & standards: `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`, `.specs/coding-standards.md`
- Source code and tests under `src/` and `tests/`
- `.sdlc/config.json` (`test_cmd`)

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Read the test results, feature spec, design spec, and coding standards.
3. Identify every row with `status` = `fail` and any failing linter, type-checker, or test diagnostics.
4. Fix each root cause cleanly:
   - Never mask failures by skipping tests, weakening assertions, loosening bounds to hide bugs, or adding live network calls.
   - Keep changes minimal and compliant with `.specs/coding-standards.md`.
5. Run the exact quality-gate command from `.sdlc/config.json` (`test_cmd`) and iterate until green.
6. Provide a concise summary of fixed failures (and note any test-description updates) ready for `test-rework-verify`.
