# Design Action

Creates or updates the detailed design specification for the current feature.

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md` (e.g., `story_id` or H1 heading).
2. Read `.specs/current-feature.md`, `.specs/coding-standards.md`, `.guidelines/changes.md`, the relevant sections of `.specs/Solution Specificaiton.md` and `.specs/Phase 1 Implementation Plan.md` (search by heading/story ID rather than reading the entire file), **and live repo state**:
   - Affected modules, config files, env templates, and existing test fixtures.
   - Architecture/boundary tests and strict lint/type-check configuration.
   - Pipeline/CI config so verification commands are copied verbatim.
   - Installed framework/library signatures for any non-trivial API or widget behavior.
3. Write or update the detailed design specification in `.specs/features/TS/TS-[feature-name].md`:
   - **Verify External Contracts:** Confirm third-party APIs, file formats, headers, units, and library behavior against real samples (record provenance). Mark anything unverified as **“build-time spike required”** with an explicit degraded/fallback mode.
   - **Explicit Data Contracts:** Enumerate persisted/API/output schemas (exact keys, types, units, nullability, tie-breaking/ranking rules, and date/scope semantics). Re-validate inputs on public entry points and add contract/drift tests whenever one layer mirrors another’s constants or schemas.
   - **Simplicity & Reuse:** Keep abstractions minimal; reuse existing shared helpers and patterns; avoid speculative options or duplicated logic. Record intentional spec deviations, scope additions, and cross-story hand-offs in a Decision Table.
   - **Module Boundaries & Strict Typing:** Respect existing package/layer isolation rules (and list any boundary-test updates). Specify exact signatures/protocols that pass strict type checking without ignores.
   - **Cloud-Provider Independence:** Keep external services and vendor SDKs behind thin adapters/interfaces.
   - **Configuration Discipline:** Keep one source of truth for defaults/bounds (`allow_inf_nan=False` on floats; verify `MAX_RUN_PARAMS` and `max_bundle_bytes` headroom), register disjoint `dvc.yaml` `outs:` (with `--skip-cloud --skip-dvc`) plus `.gitignore` entries for every syncable mode/encoder, and ensure optional secrets degrade cleanly.
   - **Concurrency, Idempotency & Bounds:** Match live `pipeline_lock(..., warnings=...)`, verify staged outputs via `(candidate_report, artifact_paths)` before promotion, back up the full output set with the audit JSON written last as commit marker (cleaning staging/locks in `finally:`), return dedicated `--dry-run` plan models (never fabricated reports), and bound every collection, file size, memory path, and timeout.
   - **Security & Defensive Validation:** Validate untrusted inputs, symlinks, path containment, and upstream provenance/row-key/summary parity *before* persisting or passing verifiers (including `is_synthetic` match); guard against injection, pickle/code execution, secret leaks, and `bool`-as-`int` / `NaN` / `Inf` edge cases.
   - **UI State Lifecycle *(if applicable)*:** Namespace widget keys per page; key `@st.cache_data` on `lstat()`/SHA tokens; render `st.error` on corrupt/symlinked audits (`st.info` only when absent); clear stale banners/errors on context switch without resetting unrelated user toggles.
   - **Zero-Manual-Lookup Check:** Any step depending on dynamic infra outputs or remote `.env` files MUST specify an idempotent, cross-platform `scripts/` CLI (`--dry-run` + overrides) resolving values automatically.
   - **Testability & Verification:** Specify offline tests using upstream synthetic resolvers, hermetic `--data-dir` CI dry-runs, and the exact CI quality-gate command.
4. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Design Completed` and today's date (`YYYY-MM-DD`).

> For updating the design based on review comments in `.sdlc/design_review/[feature-name].md`, use the `design-rework` action (`actions/design-rework.md`).
