# Test Action

Audits automated test coverage for the feature, runs the project quality gate, and records structured results in `.sdlc/test_results/[feature-name].md`.

## Inputs
- `.specs/current-feature.md`
- `.specs/features/design/[feature-name].md`
- Existing tests and fixtures under `tests/`
- `.sdlc/config.json` (`test_cmd` quality gate)

## Steps
1. Read the feature spec, design spec, and existing tests to verify every acceptance criterion, edge case, error path, and coverage target has direct assertions without duplication.
2. **Verify Fixtures Once (outside the automated test suite, when external APIs or formats change):**
   - Confirm endpoints, parameters, and response shapes against official docs or a sanitized one-time capture saved under `tests/fixtures/` (preserving real nesting, keys, `null`/omitted fields, and units).
   - Always include a **Fixture & Network Isolation** line in the report recording what was verified (or stating no external APIs/fixtures were added).
3. **Fill Any Test Gaps (100% offline, zero live network calls):**
   - Add missing offline tests for uncovered acceptance criteria, negative/ordering variants, rendered UI output, or end-to-end layer chaining using local fixtures/stubs.
4. Run the exact quality-gate command from `.sdlc/config.json` (`test_cmd`).
5. Write the test results to `.sdlc/test_results/[feature-name].md` (create the directory if needed):
   - **Summary:** exact gate command results (pass/fail counts, duration, and coverage if configured) plus the **Fixture & Network Isolation** note.
   - **Results Table** (one focused row per scenario/criterion — avoid bundling unrelated checks into mega-rows):
     ```markdown
     | test # | test description | expected result | actual result | status |
     ```
     Number rows `T-1`, `T-2`, ... with `status` set to `pass` or `fail`.
   - On re-test, update the table and keep a brief **Previous Failures / Rework History** note (instead of erasing what failed).
6. Clearly report any failing rows so `test-rework` can address them.
