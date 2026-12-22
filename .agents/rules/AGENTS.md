---
trigger: always_on
---

## Specs & Guidelines Files

- `.specs/Solution Specificaiton.md` (read relevant sections only; avoid full re-reads)
- `.specs/Phase 1 Implementation Plan.md`
- `.specs/coding-standards.md`
- `.specs/features/backlog/` (raw/input specs), `.specs/features/FS/` (reviewed functional specs, `FS-<feature>.md`) & `.specs/features/TS/` (technical specs, `TS-<feature>.md`)
- `.specs/current-feature.md` & `.guidelines/changes.md`

## Core Rules

- Never assume; verify against live code, configs, and `.specs/coding-standards.md`.
- Be concise and direct. Never delete files without clarification.
- Make minimal changes; preserve existing patterns; don't refactor unrelated code or add unrequested features.
- Ask before committing; use conventional commit messages without "Generated With Claude". Do not commit until build/tests pass.
- If stuck after 2-3 attempts, stop and explain the issue or ask for clarification.
- **Zero-Manual-Lookup Rule:** Never require developers to manually look up, copy-paste, or substitute dynamic infra IDs, ARNs, buckets, endpoints, or passwords, or edit `.env` on remote hosts. Provide idempotent, cross-platform Python CLIs under `scripts/` (with CLI overrides and `--dry-run`) that resolve values automatically from Terraform outputs, Hydra configs, or cloud APIs.
- For the full feature lifecycle workflow, use `/feature` (`.agents/skills/feature/SKILL.md`).
