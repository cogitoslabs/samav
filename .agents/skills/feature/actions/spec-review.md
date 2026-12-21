# Spec Review Action

Critically reviews a feature specification for gaps, revises it to address them, and writes the updated spec to `.specs/features/specs/[feature-name].md`.

## Inputs
- Raw/input feature spec: `.specs/features/backlog/[feature-name].md`
- Relevant sections of `.specs/Solution Specificaiton.md` and `.specs/Phase 1 Implementation Plan.md` (search by heading/story ID; avoid full file reads)
- `.specs/coding-standards.md`

## Steps
1. Resolve `[feature-name]` from the parsed argument. If `.specs/features/backlog/[feature-name].md` does not exist, stop and report the missing spec path.
2. Read `.specs/features/backlog/[feature-name].md`, `.specs/coding-standards.md`, and only the relevant sections of the Solution Spec / Implementation Plan.
3. Critically review the spec for gaps across:
   - **Requirements & Acceptance Criteria:** Missing, vague, or untestable requirements, edge cases, and non-goals.
   - **Inputs, Outputs & Data Contracts:** Unspecified schemas, keys, types, units, nullability, tie-breaking, or date/scope semantics.
   - **Error Paths & Degraded Modes:** Missing failure handling, soft-error/empty/malformed payload behavior, fallback paths, and retry/recovery expectations.
   - **Constraints & Bounds:** Unstated limits on lists, payload sizes, memory, concurrency, timeouts, or idempotency.
   - **Security & Validation:** Missing input validation, secret/path leak considerations, or sanitization requirements (where applicable).
   - **Architecture & Dependencies:** Misalignment with the Solution Spec, Implementation Plan, prior stories, or cloud-provider independence.
   - **Zero-Manual-Lookup Check:** Any step assuming manual copy-paste of dynamic infra IDs, ARNs, buckets, endpoints, or remote `.env` edits (must call for an idempotent CLI under `scripts/`).
   - **Testability:** Missing offline verification criteria or deterministic fixture expectations.
4. Revise the spec to close all identified gaps while preserving its original intent and scope:
   - Incorporate clarifications, missing edge cases, contracts, constraints, and acceptance criteria directly into the spec structure.
   - Do not invent unconfirmed product decisions—record genuine ambiguities in an explicit **Open Questions / Assumptions** section.
   - Keep the original `.specs/features/backlog/[feature-name].md` unchanged.
5. Save the revised spec to `.specs/features/specs/[feature-name].md` (create the directory if it does not exist).
6. Summarize the gaps found, revisions applied, and any remaining open questions/assumptions.
