# Design Action

Creates or updates the detailed design specification for the current feature.

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md` (e.g., `story_id` or H1 heading).
2. Read `.specs/current-feature.md`, `.specs/coding-standards.md`, `.guidelines/changes.md`, the relevant sections of `.specs/Solution Specificaiton.md` and `.specs/Phase 1 Implementation Plan.md` (search by heading/story ID rather than reading the entire file), **and live repo state**:
   - Affected modules, config files, env templates, and existing test fixtures.
   - Architecture/boundary tests and strict lint/type-check configuration.
   - Pipeline/CI config so verification commands are copied verbatim.
   - Installed framework/library signatures for any non-trivial API or widget behavior.
3. Write or update the detailed design specification in `.specs/features/design/[feature-name].md`:
   - **Verify External Contracts:** Confirm third-party APIs, file formats, headers, units, and library behavior against real samples (record provenance). Mark anything unverified as **“build-time spike required”** with an explicit degraded/fallback mode.
   - **Explicit Data Contracts:** Enumerate persisted/API/output schemas (exact keys, types, units, nullability, tie-breaking/ranking rules, and date/scope semantics). Re-validate inputs on public entry points and add contract/drift tests whenever one layer mirrors another’s constants or schemas.
   - **Simplicity & Reuse:** Keep abstractions minimal; reuse existing shared helpers and patterns; avoid speculative options or duplicated logic. Record intentional spec deviations, scope additions, and cross-story hand-offs in a Decision Table.
   - **Module Boundaries & Strict Typing:** Respect existing package/layer isolation rules (and list any boundary-test updates). Specify exact signatures/protocols that pass strict type checking without ignores.
   - **Cloud-Provider Independence:** Keep external services and vendor SDKs behind thin adapters/interfaces.
   - **Configuration Discipline:** Keep one source of truth for defaults/bounds (no duplicated constants). Document env formats for non-scalar values, reconcile client timeouts with backend work + I/O overhead, and ensure unconfigured optional secrets degrade cleanly out of the box.
   - **Concurrency, Idempotency & Bounds:** Define locking/idempotency for mutating or multi-file writes, prevent stale reads or mixed scopes on overwrite, and bound every list, scan, payload size, memory use, concurrency, and timeout.
   - **Security & Defensive Validation:** Validate untrusted inputs and upstream payloads *before* persisting to immutable storage (reject soft-errors, oversize/empty/malformed data, and off-domain URLs/redirects). Guard against injection, path/secret leaks, and numeric/encoding edge cases; escape untrusted text in rendered UI and exports.
   - **UI State Lifecycle *(if applicable)*:** Separate durable state from widget state; initialize state before reading; process actions before rendering dependent output; clear stale errors, banners, and selection latches on retry, filter change, or context switch.
   - **Zero-Manual-Lookup Check:** Any provisioning, deployment, tunnel, or configuration step depending on dynamic outputs (IDs, ARNs, buckets, endpoints, remote `.env` files) MUST specify an idempotent, cross-platform CLI script under `scripts/` (with `--dry-run` and CLI overrides) that resolves values programmatically.
   - **Testability & Verification:** Specify offline-only tests with real-shaped fixtures (no live network in CI; inject clocks/IDs where outputs are asserted) and copy the exact quality-gate command from the project’s pipeline/CI config.
4. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Design Completed` and today's date (`YYYY-MM-DD`).

> For updating the design based on review comments in `.sdlc/design_review/[feature-name].md`, use the `design-rework` action (`actions/design-rework.md`).
