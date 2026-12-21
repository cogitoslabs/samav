---
name: feature
description: Manage current feature workflow - start, review, explain or complete
argument-hint: (spec-review|load|design|design-review|design-rework|design-rework-verify|build|build-review|build-rework|build-rework-verify|test|retest|test-rework|test-rework-verify|doc|doc-review|doc-rework|doc-rework-verify|complete) [feature-name]
---

# Feature Workflow

Manages the full lifecycle of a feature from spec to merge.

## Working File

`.specs/current-feature.md` holds the active feature spec. Read only the files/sections needed for the requested action (do not preload the full spec unless required).

## Task

Parse the input: `$ARGUMENTS`
- **Action**: The first word of `$ARGUMENTS` — must match one of the actions in `argument-hint` (`spec-review`, `load`, `design`, `design-review`, `design-rework`, `design-rework-verify`, `build`, `build-review`, `build-rework`, `build-rework-verify`, `test`, `retest`, `test-rework`, `test-rework-verify`, `doc`, `doc-review`, `doc-rework`, `doc-rework-verify`, `complete`).
- **Feature Name**: The second word of `$ARGUMENTS` (optional). If not specified, fall back to deriving the feature name from `.specs/current-feature.md`.

Before executing `design` or `build`, inspect the live codebase, boundary/lint/type configs, existing fixtures, and installed library APIs relevant to the feature—never assume contracts from memory or older docs.

Execute the requested Action by reading and following [actions/](actions/)`<action>.md` using the parsed Feature Name.

If no action provided, explain the available options.