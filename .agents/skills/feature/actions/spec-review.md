# Spec Review Action

Critically reviews a feature specification for gaps, revises it to address them, and writes the updated spec to `.specs/features/FS/FS-[feature-name].md`. Also looks at Solution Specs to see if any enhancements can be done given the features implemented till now and learning from them.

## Inputs
- Raw/input feature spec: `.specs/features/backlog/[feature-name].md`
- Relevant sections of `.specs/Solution Specificaiton.md` and `.specs/Phase 1 Implementation Plan.md` (search by heading/story ID; avoid full file reads)
- `.specs/coding-standards.md`

## Steps
1. Resolve `[feature-name]` from the parsed argument. If `.specs/features/backlog/[feature-name].md` does not exist, stop and report the missing spec path.
2. Read `.specs/features/backlog/[feature-name].md`, `.specs/coding-standards.md`, relevant Solution Spec / Implementation Plan sections, and live upstream schemas, `dvc.yaml`, `.gitignore`, and `pyproject.toml`.
3. Critically review the spec for gaps across:
   - **Requirements & Acceptance Criteria:** Missing, vague, or untestable requirements, `--synthetic`/strict-full counts, edge cases, and non-goals.
   - **Inputs, Outputs & Data Contracts:** Unspecified Arrow/Pydantic schemas, exact live upstream audit field names, multi-modality path depth, nullability, tie-breaking, or units.
   - **Error Paths & Degraded Modes:** Missing failure handling, empty/malformed payload behavior, fallback paths, and atomic staging/cache-staleness recovery.
   - **Constraints & Bounds:** Unstated file/collection/timeout limits, `MAX_RUN_PARAMS` / `max_bundle_bytes` ceilings, or lock/idempotency rules.
   - **Security & Validation:** Missing symlink/traversal guards, pinned 40-char SHAs, `.safetensors`-only loading, or secret hygiene.
   - **Architecture & Dependencies:** Misalignment with Solution Spec, prior stories, disjoint `dvc.yaml` `outs:` + `.gitignore` coverage, or torch/scipy-free CPU CI boundaries.
   - **Zero-Manual-Lookup Check:** Any step assuming manual copy-paste of dynamic infra IDs, ARNs, buckets, endpoints, or remote `.env` edits (must call for an idempotent CLI under `scripts/`).
   - **Testability:** Missing offline verification criteria or deterministic fixture expectations.
4. Revise the spec to close all identified gaps while preserving its original intent and scope:
   - Incorporate clarifications, missing edge cases, contracts, constraints, and acceptance criteria directly into the spec structure.
   - **Contention & Ambiguity Escalation:** Do not guess or invent unconfirmed product decisions. For any contention or ambiguity, defer the decision to the human by recording the options/trade-offs in an explicit **Open Questions / Assumptions** section in the spec and marking its review log row as `decision deferred to human`. The pipeline **must stop for human review and approval** whenever any row is marked `decision deferred to human`.
   - Keep the original `.specs/features/backlog/[feature-name].md` unchanged.
5. Save the revised spec to `.specs/features/FS/FS-[feature-name].md` (create the directory if it does not exist).
6. Write the spec review log to `.sdlc/spec_review/[feature-name].md` (create the directory if it does not exist) as a Markdown table:
   ```markdown
   | comment # | description | severity | status |
   ```
   - Number comments `SPEC-1`, `SPEC-2`, ... (if the file already exists for an additional review pass, preserve existing rows and continue numbering).
   - `severity`: `high`, `med`, or `low`.
   - `status`: `spec revised` or `decision deferred to human`.
   - Include a **Final Verdict**: `Ready to proceed` (no `decision deferred to human` rows) or `Paused — human review and approval required`.
   - Also record a brief note reminding reviewers that any contention or ambiguity is deferred to a human and stops the pipeline until approved.
7. Summarize the gaps found, revisions applied, and any items marked `decision deferred to human` requiring human approval.
8. Review `.specs/Solution Specificaiton.md` against implementation learnings so far; without modifying it, log candidate enhancements for human approval.

