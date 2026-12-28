---
name: retrospective
description: >-
  Runs an incremental SDLC defect retrospective across review and test logs since
  the last retrospective, categorizes defects into
  .sdlc/retrospective/defect_categorization.md, proposes token-lean Coding Agent
  skill enhancements in .sdlc/retrospective/defect_analysis.md, and pauses for
  human approval before modifying any skill files. Use when the user invokes
  /retrospective or asks to analyze review comments, categorize SDLC defects, or
  improve agent skills from past feature runs.
argument-hint: "[to-story | from-story..to-story | apply [REC-IDs|all]]"
---

# SDLC Retrospective Skill

Learns from completed SDLC review cycles so Coding Agents avoid repeating defects without bloating prompt token budgets.

## Modes (`$ARGUMENTS`)

- **Analyze Mode (default — no args, `[to-story]`, or `[from-story..to-story]`):** Categorize all review comments and test defects since the last retrospective, update `.sdlc/retrospective/defect_categorization.md` and `.sdlc/retrospective/defect_analysis.md`, and **stop for human approval** without modifying any skill, rule, or code file.
- **Apply Mode (`apply [REC-IDs|all]`):** Apply only human-approved `REC-*` edits from the latest retrospective in `.sdlc/retrospective/defect_analysis.md` and mark their status `applied (YYYY-MM-DD)`.

---

## Analyze Mode Workflow

### 1. Resolve Incremental Story Window (Token-Lean Discovery)

1. Read the top watermark in `.sdlc/retrospective/defect_categorization.md` (if it exists) to find `Covered Till Story`.
   - Default start: the story immediately after `Covered Till Story` in `.guidelines/changes.md` (or `P1-S01` if no prior retrospective exists).
   - Default end: the latest story with review artifacts under `.sdlc/` (or the explicit `[to-story]` / `[from-story..to-story]` passed in `$ARGUMENTS`).
   - If zero new stories exist in the window, report that the retrospective log is already up to date and stop.
2. Discover live module names dynamically by listing directories under `src/samav/` (do not rely on a hardcoded module list).
3. Batch-read **only** structured review/test markdown files for stories in the resolved window—**never** read raw `.sdlc/logs/*.log` transcripts:
   - `.sdlc/spec_review/<story>.md` (`SPEC-*`)
   - `.sdlc/design_review/<story>.md` (`D-*`)
   - `.sdlc/build_review/<story>.md` (`B-*`)
   - `.sdlc/test_results/<story>.md` (failed `T-*` rows, `Gaps Added`, and `Previous Failures / Rework History`)
   - `.sdlc/doc_review/<story>.md` (`DOC-*`)

### 2. Categorize & Cluster Defects

Tag every review comment or test defect across six dimensions (extend tag values sparingly only when an item genuinely cannot fit an existing tag):

- **Defect Origin:** `Spec` | `Design` | `Build` | `Test` | `Doc`
- **Defective Module:** Live `src/samav/<module>` name (e.g., `audit`, `baselines`, `cli`, `cloud`, `compute`, `config`, `data`, `embeddings`, `features`, `normalization`, `splits`, `teacher`, `tracking`, `ui`, `utils`) or repo surface (`configs`, `mlops/ci`, `infra/scripts`, `tests`, `docs`, `specs`, `cross-cutting`).
- **Defect Type:**
  - `Functional` (logic, math/precision, state transitions, edge cases)
  - `Data-Contract/Schema` (Parquet/Arrow dtypes, nullability, Pydantic models, SHA-256 provenance drift)
  - `Interface/Integration` (CLI flags, Hydra overrides, DVC/MLflow/ComputeBackend handoffs, cross-phase contracts)
  - `Concurrency/Idempotency` (locking, non-atomic multi-file staging/promotion, cache invalidation, crash cleanup)
  - `Security/Bounds` (symlinks, pickle/deserialization, missing size/count/timeout caps, `inf`/`nan` or `bool`-as-`int` guards)
  - `Architecture/Boundaries` (layer/SDK/torch-lazy isolation, oversized files/functions, duplicated helpers)
  - `Performance` (redundant casts/allocations, encoding bloat, slow loops)
  - `Usability/UI-Docs` (Streamlit session-state latches, swallowed errors vs. empty states, shell/OS parity, doc section order)
  - `Test-Coverage/Determinism` (missing offline negative/populated-UI tests, markdown table-parse breaks, flaky assertions)
- **Severity:** `high` | `med` | `low`
- **Rework Impact:** `human-pause` (halted pipeline) | `rework-loop` (triggered `*-rework` step) | `in-step-fix` (closed inside initial review/test pass)
- **Root-Cause Driver:** `Unverified-Live-Code` | `Prompt-Drift` (writer skill contradicts reviewer skill) | `Missing-Guardrail` | `Oversized-Unit/Duplication` | `Cross-Story-Assumption`

Group related items into logical pattern clusters (`PAT-01`, `PAT-02`, ...). Cross-check prior `applied` recommendations in `.sdlc/retrospective/defect_analysis.md` and mark `Repeat?` as `repeat` if a previously addressed pattern recurred, otherwise `new`.

### 3. Update `.sdlc/retrospective/defect_categorization.md`

Create `.sdlc/retrospective/` if needed. Maintain a top watermark block and append (or prepend consistently) the dated run section—never erase prior retrospective runs:

```markdown
# SDLC Defect Categorization Log

- **Last Retrospective Date:** YYYY-MM-DD
- **Covered Till Story:** <STORY_ID>

---

## Retrospective: YYYY-MM-DD (`<FROM_STORY>` .. `<TILL_STORY>`)

- **Stories Analyzed:** `<FROM_STORY>` through `<TILL_STORY>` (`N` stories)
- **Total Items:** `X` (`Spec: a`, `Design: b`, `Build: c`, `Test: d`, `Doc: e` | `high: h`, `med: m`, `low: l`)

### Logical Pattern Groupings

| Pattern | Summary | Origin(s) | Module(s) | Defect Type | Driver | Count | Impact | Repeat? | Refs |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `PAT-01` | Concise cluster title | `Design, Build` | `normalization, teacher` | `Data-Contract/Schema` | `Unverified-Live-Code` | 4 | `rework-loop` | `new` | `P1-S10:D-1, P1-S11:SPEC-4` |

### Itemized Defect Ledger

| Story | ID | Origin | Module | Defect Type | Severity | Impact | Pattern | Concise Summary (1 line) |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `P1-S10` | `B-4` | `Build` | `normalization, cli` | `Architecture/Boundaries` | `med` | `rework-loop` | `PAT-03` | Duplicated dir/audit helpers across >500-line modules |
```

### 4. Analyze & Log Recommendations in `.sdlc/retrospective/defect_analysis.md`

Read **only** the specific skill/rule files implicated by high-value patterns.

> **Single Source of Truth:** `.claude/skills/<action>/SKILL.md` delegates directly to `.agents/skills/feature/actions/<action>.md`. Always target `.agents/skills/feature/actions/<action>.md` (`spec-review.md`, `design.md`, `design-review.md`, `build.md`, `build-review.md`, `test.md`, `doc.md`, `doc-review.md`, etc.) or `.agents/rules/AGENTS.md`—never duplicate instructions into `.claude/skills/`.

#### Token-Budget & Prompt-Hygiene Rules (Mandatory)
1. **Evidence Threshold:** Only propose skill edits for patterns with `>= 2` occurrences, `high`/`med` defects causing `rework-loop`/`human-pause`, or direct writer-vs-reviewer `Prompt-Drift` (e.g., `doc.md` vs. `doc-review.md`). Skip one-off `low` nits.
2. **Automate Over Prompting (`0` Prompt Tokens):** If an invariant can be enforced deterministically via `tests/test_boundaries.py`, `tests/test_repo_hygiene.py`, or config validation, recommend adding that automated test/check instead of adding permanent prompt text.
3. **Merge, Tighten, and Prune (Near-Zero Net Token Delta):**
   - Prefer folding a `3–10` word clause into an existing bullet, reconciling drifted writer/reviewer wording, or pruning redundant/superseded text over adding new bullets.
   - No verbosity, no narrative examples, and no repetition of rules already in `.agents/rules/AGENTS.md` or `.specs/coding-standards.md`.
   - Report the exact **`Net Word Delta`** (e.g., `+6 words`, `-3 words`) for every proposed edit.

Append a dated entry to `.sdlc/retrospective/defect_analysis.md` in this exact format:

```markdown
## Retrospective Analysis — YYYY-MM-DD (Covered Till: `<TILL_STORY>`)

- **Scope:** `<FROM_STORY>` .. `<TILL_STORY>`
- **Prior Fix Effectiveness:** 1-line verdict on whether previously `applied` recommendations prevented repeats (or `N/A — initial retrospective`).

### Recommendations for Coding Agents

#### `REC-1` — `<skill-or-file-name>` (`<exact/relative/path.md>`)
- **Date of Retrospective:** YYYY-MM-DD
- **Skill(s) to Enhance:** `<exact/relative/path.md>`
- **Addresses:** `PAT-XX` (`<story>:<id>`, ...)
- **Operation & Token Cost:** `Tighten` | `Align` | `Add` | `Prune` | `Automate-in-Test` (`Net Word Delta: +N / -N words`)
- **Status:** `pending-approval`
- **Proposed Change:**
  - **Replace:** `<exact existing line/clause>` (or `Insert under <heading>:`)
  - **With:** `<exact concise replacement>`
```

### 5. Stop and Request Human Review & Approval

- **Hard Guardrail:** In Analyze Mode, **never** modify `.agents/skills/**`, `.claude/skills/**`, `.agents/rules/**`, `src/**`, or `tests/**`.
- Present a compact summary in chat:
  1. Story range analyzed and top defect patterns (counts + rework impact).
  2. A compact table of `REC-1..REC-N` (`ID | Target File | Pattern | Operation | Net Word Delta`).
  3. Ask explicitly for approval before applying any change: *"Please review `.sdlc/retrospective/defect_categorization.md` and `.sdlc/retrospective/defect_analysis.md`. Which recommendations should I apply (`all`, specific `REC-*` IDs, modifications, or `none`)?"*

---

## Apply Mode Workflow (`apply [REC-IDs|all]`)

Run **only** after explicit human approval:

1. Read the latest section of `.sdlc/retrospective/defect_analysis.md` and filter to the approved `REC-*` IDs.
2. Apply each approved edit verbatim to its target file, verifying that the actual net word delta matches the minimal proposal and introduces no duplicate rules.
3. Update each processed recommendation's `Status` in `.sdlc/retrospective/defect_analysis.md` to `applied (YYYY-MM-DD)` (or `rejected (YYYY-MM-DD)` for declined items).
4. Report the modified files and net word-count change per file. Do not commit unless explicitly instructed by the user.
