# Design Review Action

Critically reviews the feature design specification and records structured feedback for tracking and verification.

## Inputs
- Relevant sections of `.specs/Solution Specificaiton.md` and `.specs/Phase 1 Implementation Plan.md` (search by heading/story ID; avoid full file reads)
- `.specs/coding-standards.md`
- `.specs/current-feature.md`
- `.specs/features/design/[feature-name].md`

## Steps
1. Read `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`, `.specs/coding-standards.md`, and only the relevant sections of the Solution Spec / Implementation Plan.
2. Review `.specs/features/design/[feature-name].md` against:
   - **Spec Alignment & Verified Contracts:** All requirements, error paths, and edge cases covered; external APIs/formats/library behavior verified or flagged as a spike; deviations recorded in a Decision Table.
   - **Data Contracts & Drift Protection:** Persisted/API schemas, keys, units, tie-breaking, and date/scope semantics enumerated; mirrors between layers protected by contract/drift tests.
   - **Simplicity, Reuse & Modularity:** Minimal abstractions, shared helpers reused, clean boundaries consistent with existing boundary tests and strict typing.
   - **Cloud Independence & Configuration:** No vendor lock-in; single source of truth for defaults/env formats; timeouts/bounds reconciled across layers; optional secrets degrade cleanly.
   - **Zero-Manual-Lookup Check:** Dynamic outputs resolved via automated `scripts/` CLIs rather than manual copy-paste steps.
   - **Concurrency, Idempotency & Bounds:** Safe concurrent/multi-file writes, no stale leftover reads, and explicit limits on lists, sizes, memory, concurrency, and time.
   - **Security & UI State Lifecycle *(if applicable)*:** Pre-persist validation, injection/leak/SSRF/overflow guards, escaped outputs; deterministic state init, action-before-render ordering, and stale-error/latch clearing.
   - **Testability & Gates:** Offline tests using real-shaped fixtures (deterministic where needed) and exact quality-gate commands from CI/pipeline config.
3. Write all review feedback to `.sdlc/design_review/[feature-name].md` (create the directory if needed) as a Markdown table using the exact schema from `.sdlc/config.json`:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
   - Number comments `D-1`, `D-2`, ... (if appending to an existing file, preserve existing rows and continue numbering).
   - `severity`: `high`, `med`, or `low`.
   - `acceptance status`: `open`.
   - `action status`: `open`.
   - If no issues are found, state so clearly under the table.
4. Include a **Final Verdict**: `Ready for build` (no `high`/`med` issues) or `Needs changes`.
