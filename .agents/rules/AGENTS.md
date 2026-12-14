---
trigger: always_on
---

## Specs & Guidelines Files

Read these for full project context:

- @.specs/Architecture Specification - Phase 1.md
- @.specs/Implementation Plan - Phase 1.md
- @.specs/coding-standards.md
- @.specs/features: Will have functional specs of features
- @.specs/features/design: Will have design spec for features
- @.specs/current-feature.md: Will have current feature being implemented
- @.guidelines/changes.md: Will have the log of changes implemented so far

# Always Follow These Interaction Guidelines

## Communication
- Always read docs in @.specs and @.guidelines folders for full understanding
- Never assume, always verify
- Always follow coding standards in @.specs/coding-standards.md
- Be concise and direct
- Never delete files without clarification

## Workflow

This is the common workflow that we will use for every single feature/fix:

1. **Load** - At the start for a given feature load the feature from @.specs/features/[feature-name].md to @.specs/current-feature.md 
2. **Design** - Create a detailed implementation specifications in @.specs/features/design/[feature-name].md if not exists. If design already exists, review and update if needed. 
3. **Branch** - Create new branch for feature, fix, etc
4. **Build** - Implement the feature/fix that is created in @.specs/features/design/[feature-name].md
5. **Test** - Run the tests and fix any errors
6. **Iterate** - Iterate and change things if needed
7. **Commit** - Only after build passes and everything works
8. **Merge** - Merge to main
9. **Delete Branch** - Delete branch after merge
10. **Review** - Review code periodically and on demand.

Do NOT commit without permission and until the build and tests pass. If build fails, fix the issues first.


## Commits

- Ask before committing (don't auto-commit)
- Use conventional commit messages (feat:, fix:, chore:, etc.)
- Keep commits focused (one feature/fix per commit)
- Never put "Generated With Claude" in the commit messages

## When Stuck

- If something isn't working after 2-3 attempts, stop and explain the issue
- Don't keep trying random fixes
- Ask for clarification if requirements are unclear

## Code Changes

- Make minimal changes to accomplish the task
- Don't refactor unrelated code unless asked
- Don't add "nice to have" features
- Preserve existing patterns in the codebase

## Automation & Zero-Manual-Lookup Rule

- Never design, build, or document workflows that require developers to manually search for, copy-paste, or substitute infrastructure IDs, ARNs, bucket names, endpoints, or passwords (e.g., `<instance-id>`, `<bucket>`, `<kms_key_arn>`, `<tfstate_bucket_name>`), or manually copy files / edit `.env` on remote hosts.
- Always provide idempotent, cross-platform Python CLI scripts under `scripts/` that resolve values automatically from Terraform outputs, Hydra configs, or cloud APIs (with explicit CLI overrides and `--dry-run` support) and execute the commands end-to-end.

## Code Review

Review AI-generated code periodically, especially for:

- Security (auth checks, input validation)
- Performance (unnecessary re-renders, N+1 queries)
- Logic errors (edge cases)
- Patterns (matches existing codebase?)
