# SDLC Defect Analysis & Agent Skill Recommendations

## Retrospective Analysis — 2026-12-28 (Covered Till: `P1-S11`)

- **Scope:** `P1-S01` .. `P1-S11` (`11` stories, `289` review/test items)
- **Prior Fix Effectiveness:** `N/A — initial retrospective`

### Recommendations for Coding Agents

#### `REC-1` — `test_boundaries.py` (`tests/test_boundaries.py`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `tests/test_boundaries.py`
- **Addresses:** `PAT-04`, `PAT-07` (`P1-S08:D-9`, `P1-S08:B-7`, `P1-S09:SPEC-6`, `P1-S11:SPEC-16`)
- **Operation & Token Cost:** `Automate-in-Test` (`Net Word Delta: +0 prompt words; +34 words in tests/test_boundaries.py`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace:**
    ```python
        for src_file in sorted(src_root.rglob("*.py")):
            mods = _extract_imported_modules(src_file)
            for forbidden in (
                "scripts",
                "smoke_check",
                "docker_verify",
                "verify_tracking",
                "control_plane",
                "tests",
            ):
                assert not _has_prefix(mods, forbidden), f"{src_file} must not import {forbidden}"
    ```
  - **With:**
    ```python
        for ui_file in sorted((src_root / "ui").rglob("*.py")):
            mods = _extract_imported_modules(ui_file)
            for forbidden in (
                "samav.cli",
                "typer",
                "hydra",
                "omegaconf",
                "boto3",
                "botocore",
                "mlflow",
                "torch",
                "safetensors",
                "braindecode",
                "transformers",
            ):
                assert not _has_prefix(mods, forbidden), f"{ui_file} must not import {forbidden}"

        for src_file in sorted(src_root.rglob("*.py")):
            mods = _extract_imported_modules(src_file)
            for forbidden in (
                "scripts",
                "smoke_check",
                "docker_verify",
                "verify_tracking",
                "control_plane",
                "tests",
            ):
                assert not _has_prefix(mods, forbidden), f"{src_file} must not import {forbidden}"
    ```

#### `REC-2` — `test_repo_hygiene.py` (`tests/test_repo_hygiene.py`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `tests/test_repo_hygiene.py`
- **Addresses:** `PAT-05`, `PAT-08` (`P1-S04:D-4`, `P1-S08:D-3`, `P1-S10:SPEC-6`, `P1-S10:SPEC-10`, `P1-S11:SPEC-2`, `P1-S11:SPEC-8`)
- **Operation & Token Cost:** `Automate-in-Test` (`Net Word Delta: +0 prompt words; +100 words in tests/test_repo_hygiene.py`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace (Edit 1):**
    ```python
    import shutil
    import subprocess
    from pathlib import Path

    import pytest
    ```
  - **With (Edit 1):**
    ```python
    import shutil
    import subprocess
    from pathlib import Path, PurePosixPath

    import pytest
    import yaml
    ```
  - **Replace (Edit 2):**
    ```python
        dockerignore_lines = _non_comment_lines(REPO_ROOT / ".dockerignore")
        missing_docker = REQUIRED_DOCKERIGNORE_PATTERNS - dockerignore_lines
        assert not missing_docker, f"Missing .dockerignore patterns: {sorted(missing_docker)}"
    ```
  - **With (Edit 2):**
    ```python
        dockerignore_lines = _non_comment_lines(REPO_ROOT / ".dockerignore")
        missing_docker = REQUIRED_DOCKERIGNORE_PATTERNS - dockerignore_lines
        assert not missing_docker, f"Missing .dockerignore patterns: {sorted(missing_docker)}"

        dvc_doc = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
        out_paths: list[PurePosixPath] = []
        for stage_name, stage in dvc_doc.get("stages", {}).items():
            cmd = str(stage.get("cmd", ""))
            assert "--skip-cloud" in cmd, f"DVC stage {stage_name} missing --skip-cloud"
            if stage_name != "canonicalize_deap":
                assert "--skip-dvc" in cmd, f"DVC stage {stage_name} missing --skip-dvc"
            for raw_out in stage.get("outs", ()):
                out_path = PurePosixPath(str(raw_out).rstrip("/"))
                if len(out_path.parts) >= 2 and out_path.parts[0] == "data":
                    assert f"data/{out_path.parts[1]}/" in gitignore_lines, (
                        f"DVC output root data/{out_path.parts[1]}/ missing from .gitignore"
                    )
                for prev in out_paths:
                    assert (
                        out_path != prev
                        and prev not in out_path.parents
                        and out_path not in prev.parents
                    ), f"Overlapping DVC outs: {prev} vs {out_path}"
                out_paths.append(out_path)
    ```

#### `REC-3` — `doc.md` (`.agents/skills/feature/actions/doc.md`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `.agents/skills/feature/actions/doc.md`
- **Addresses:** `PAT-02` (`P1-S01:DOC-3`, `P1-S02:DOC-1`, `P1-S02:DOC-3`, `P1-S04:DOC-2`, `P1-S04:DOC-3`, `P1-S07:DOC-2..4`, `P1-S07:DOC-6`, `P1-S08:DOC-1..4`, `P1-S08:DOC-6..7`, `P1-S09:DOC-1`, `P1-S09:DOC-3`, `P1-S09:DOC-6`, `P1-S10:DOC-1..6`, `P1-S11:DOC-1..4`)
- **Operation & Token Cost:** `Align` (`Net Word Delta: -134 words`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace:**
    ```markdown
       - **Overview (short):** Plain-language summary before technical details. Add a compact comparison table when the feature has multiple backends, modes, or environments so OS support, auth, guardrails, and behavior are stated **once** instead of repeated everywhere.
       - **1. Initial Setup:**
         - Include a short quick-path callout if users can verify one workflow without setting up optional components (e.g., cloud tunnels or secondary backends).
         - Give exact shell/OS entry steps and one-time prerequisites when platform-specific (e.g., `wsl -d Ubuntu` vs. bare `wsl` when Docker Desktop is default, venv isolation env vars, CLI plugins). Avoid mixing OSes against the same checkout for tools with OS-specific caches (e.g., `.venv/`, `.terraform/`).
         - Summarize only parameters that truly cannot be auto-set in a compact **`Manual One-Time Settings`** table (**Setting**, **Why It Cannot Be Auto-Set**, **Where to Set / Run**).
       - **Dedicated Workflow Sections (numbered in user order):**
         - Give each major backend/workflow its own section (e.g., smoke test per backend, simple job submit per backend), leading with `--dry-run` before live commands and noting practical variations/fallbacks.
         - **Dedicated UI Section (when the feature adds/updates a UI page):** Do not bury UI usage in one line. Document launch commands, OS/mode limits, sidebar controls & defaults, main panels/KPIs/charts, action buttons & confirmation guards, and any CLI-only capabilities.
       - **Common Operations & Troubleshooting:** Day-2 commands (sync, monitor, teardown) plus a symptom → cause → fix table covering real failure modes — distinguish similar errors (e.g., connection refused vs. empty reply), call out expected warnings vs. real errors, and note buffered/quiet steps that look hung but are working.
       - **Appendix: Architecture & Reference (compact, at the bottom):** Config profiles, key paths & exact env vars (no wildcards), CLI subcommands & exit codes, brief module pointers with a link to `.sdlc/test_results/[feature-name].md`, and genuine limitations/deferred scope.
    3. **Quality & Exactness Rules:**
       - **Pre-Doc Automation Audit (Zero Manual Lookups):** Never document manual lookup/copy-paste of dynamic values or remote `.env` editing; automate via an idempotent CLI under `scripts/` (with `--dry-run` and overrides), or briefly note when an external tool requires manual setup.
       - **Runnable Commands:** Verify every example command actually runs as written (real entrypoints, no unused flags, no commands queued after a foreground blocking command in the same terminal block — split `# Terminal 1` / `# Terminal 2`). Keep shell labels (`bash` vs. `powershell`) consistent with the recommended OS workflow.
       - **No Noise or Repetition:** Omit review/audit history clutter (raw `git diff --name-only` dumps, linter version count deltas) and avoid repeating the same caveat across multiple sections.
    ```
  - **With:**
    ```markdown
       - **Overview & Glossary (short):** Plain-language summary and glossary *before* technical tables, followed by one compact mode/backend comparison table when applicable.
       - **How to Use:**
         - Open directly with `### Parameters That Cannot Be Set Automatically (Configure First)` (**Setting**, **Why It Cannot Be Auto-Set**, **Where to Set / Run**).
         - Follow with OS/shell prerequisites (combining required `uv sync --frozen` `--group`/`--extra` flags in one command so exact sync never uninstalls groups, and avoiding cross-OS `.venv`/`.terraform` sharing), then numbered workflows leading with `--dry-run` before live runs.
         - **Dedicated UI Section *(when applicable)*:** Launch commands, OS/mode limits, sidebar controls & post-switch session-state defaults, KPIs/charts, action triggers/confirmations, and CLI-only flags.
       - **Common Operations & Troubleshooting:** Day-2 commands plus a symptom → cause → fix table quoting exact source error/warning strings and noting quiet blocking steps.
       - **Appendix: Architecture & Reference:** Config profiles, paths, exact env vars (no wildcards; state local, CI, container, and remote-worker scope + non-auto-loaded `.env`), CLI flags & exit codes (`0`/`1`/`2`), complete changed-files list (`git diff --name-only` vs. base) with module pointers, and a relative link to `.sdlc/test_results/[feature-name].md`.
       - **Limitations & Known Issues:** Standalone final top-level section covering deferred scope and caveats.
    3. **Quality & Exactness Rules:**
       - **Pre-Doc Automation Audit (Zero Manual Lookups):** Never document manual lookup/copy-paste of dynamic values or remote `.env` editing; automate via an idempotent `scripts/` CLI (`--dry-run` + overrides), or note external-tool manual setup.
       - **Runnable Cross-Platform Commands:** Verify every command runs as written; split blocking foreground tunnels (`# Terminal 1` / `# Terminal 2`); pair PowerShell 5.1 (no `&&`; check `$LASTEXITCODE`) and POSIX/WSL2 `bash` blocks where shell syntax or OS support differs.
       - **No Noise or Repetition:** Omit review-log chatter and avoid repeating caveats across sections.
    ```

#### `REC-4` — `design.md` (`.agents/skills/feature/actions/design.md`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `.agents/skills/feature/actions/design.md`
- **Addresses:** `PAT-01`, `PAT-03`, `PAT-04`, `PAT-05`, `PAT-06` (`P1-S03:D-3..4`, `P1-S04:D-1..3`, `P1-S04:B-1`, `P1-S05:D-1..2`, `P1-S06:D-1..2`, `P1-S08:D-1`, `P1-S08:D-3`, `P1-S09:D-3`, `P1-S10:D-1..3`, `P1-S10:B-1..3`, `P1-S11:D-1..5`)
- **Operation & Token Cost:** `Tighten` (`Net Word Delta: -4 words`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace:**
    ```markdown
       - **Configuration Discipline:** Keep one source of truth for defaults/bounds (no duplicated constants). Document env formats for non-scalar values, reconcile client timeouts with backend work + I/O overhead, and ensure unconfigured optional secrets degrade cleanly out of the box.
       - **Concurrency, Idempotency & Bounds:** Define locking/idempotency for mutating or multi-file writes, prevent stale reads or mixed scopes on overwrite, and bound every list, scan, payload size, memory use, concurrency, and timeout.
       - **Security & Defensive Validation:** Validate untrusted inputs and upstream payloads *before* persisting to immutable storage (reject soft-errors, oversize/empty/malformed data, and off-domain URLs/redirects). Guard against injection, path/secret leaks, and numeric/encoding edge cases; escape untrusted text in rendered UI and exports.
       - **UI State Lifecycle *(if applicable)*:** Separate durable state from widget state; initialize state before reading; process actions before rendering dependent output; clear stale errors, banners, and selection latches on retry, filter change, or context switch.
       - **Zero-Manual-Lookup Check:** Any provisioning, deployment, tunnel, or configuration step depending on dynamic outputs (IDs, ARNs, buckets, endpoints, remote `.env` files) MUST specify an idempotent, cross-platform CLI script under `scripts/` (with `--dry-run` and CLI overrides) that resolves values programmatically.
       - **Testability & Verification:** Specify offline-only tests with real-shaped fixtures (no live network in CI; inject clocks/IDs where outputs are asserted) and copy the exact quality-gate command from the project’s pipeline/CI config.
    ```
  - **With:**
    ```markdown
       - **Configuration Discipline:** Keep one source of truth for defaults/bounds (`allow_inf_nan=False` on floats; verify `MAX_RUN_PARAMS` and `max_bundle_bytes` headroom), register disjoint `dvc.yaml` `outs:` (with `--skip-cloud --skip-dvc`) plus `.gitignore` entries for every syncable mode/encoder, and ensure optional secrets degrade cleanly.
       - **Concurrency, Idempotency & Bounds:** Match live `pipeline_lock(..., warnings=...)`, verify staged outputs via `(candidate_report, artifact_paths)` before promotion, back up the full output set with the audit JSON written last as commit marker (cleaning staging/locks in `finally:`), return dedicated `--dry-run` plan models (never fabricated reports), and bound every collection, file size, memory path, and timeout.
       - **Security & Defensive Validation:** Validate untrusted inputs, symlinks, path containment, and upstream provenance/row-key/summary parity *before* persisting or passing verifiers (including `is_synthetic` match); guard against injection, pickle/code execution, secret leaks, and `bool`-as-`int` / `NaN` / `Inf` edge cases.
       - **UI State Lifecycle *(if applicable)*:** Namespace widget keys per page; key `@st.cache_data` on `lstat()`/SHA tokens; render `st.error` on corrupt/symlinked audits (`st.info` only when absent); clear stale banners/errors on context switch without resetting unrelated user toggles.
       - **Zero-Manual-Lookup Check:** Any step depending on dynamic infra outputs or remote `.env` files MUST specify an idempotent, cross-platform `scripts/` CLI (`--dry-run` + overrides) resolving values automatically.
       - **Testability & Verification:** Specify offline tests using upstream synthetic resolvers, hermetic `--data-dir` CI dry-runs, and the exact CI quality-gate command.
    ```

#### `REC-5` — `build.md` (`.agents/skills/feature/actions/build.md`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `.agents/skills/feature/actions/build.md`
- **Addresses:** `PAT-01`, `PAT-03`, `PAT-04`, `PAT-05`, `PAT-06`, `PAT-07`, `PAT-08` (`P1-S01:B-1..3`, `P1-S02:B-1`, `P1-S03:B-1..4`, `P1-S04:B-1..4`, `P1-S04:B-7`, `P1-S07:B-3`, `P1-S07:B-7`, `P1-S07:B-14`, `P1-S07:B-20..21`, `P1-S08:B-3`, `P1-S08:B-6..7`, `P1-S09:B-2`, `P1-S09:B-7`, `P1-S10:B-1..4`, `P1-S10:B-6..7`, `P1-S10:B-9..10`, `P1-S11:B-1..2`, `P1-S11:B-6..8`)
- **Operation & Token Cost:** `Tighten` (`Net Word Delta: -29 words`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace:**
    ```markdown
         - Split large modules and functions early: extract pure helpers, formatting, and parsing into focused units rather than letting a single file/function grow past the standard targets.
         - Eliminate duplication (shared defaults, parsers, test setup, and constants); never leave dead code, unused imports/vars, no-op wrappers, or avoidable `# type: ignore` comments (narrow types cleanly instead).
         - Keep config/env parity across settings, `.env` templates, and container/deploy configs; derive subsets from config rather than hardcoding fallbacks.
         - Guard boundary inputs explicitly (e.g., reject booleans as ints, nested wrapper objects as records, empty/wrong-shaped payloads from overwriting valid state); sort explicitly rather than assuming input order.
         - Keep failure paths resilient: record rate-limit/cooldown timestamps on *all* attempts (success or failure), preserve healthy caches/degraded paths when optional refreshes or fallback candidates fail, catch non-retryable client errors cleanly, and suppress expected teardown races on background callbacks.
         - Route all derived numeric values through the same precision/quantization helper used for direct values.
         - For rendered UI: never apply prose escaping inside code spans, omit empty/dangling separators for missing optional values, and clear/refresh stale errors and headers whenever selection or context changes.
    6. **Build-Time Testing & Self-Check** *(prevent rework before hand-off)*:
       - **Real-shaped offline fixtures:** Replay local fixtures matching real nesting, keys, omitted/`null` fields, and units — never invent idealized shapes from memory; zero live network calls.
       - **Cover the rework-prone cases:** Add tests for empty/wrong-shaped/wrapped payloads, reversed or tied ordering, malformed fallback candidates, missing optional fields, error paths, and (when multi-layer) one offline end-to-end chain through the real layers.
       - **Assert contracts & rendered output:** Explicitly assert exact outputs, emitted warnings/codes, and *rendered* UI text (not just helper return values or incidental branch coverage). Avoid flaky tight wall-clock assertions.
       - **Pre-handoff check:** Run the full quality-gate command from `.sdlc/config.json` (`test_cmd`) until green, and verify `git status`/`git diff` contains only files in scope for this feature.
    ```
  - **With:**
    ```markdown
         - Split large modules and functions early: extract shared CLI `Annotated` option aliases, directory resolvers, upstream-audit checks, and UI helpers instead of copy-pasting across modalities/modes.
         - Eliminate duplication, dead code, unused vars, and `# type: ignore` comments (narrow types cleanly).
         - Keep config/env parity across schemas (`allow_inf_nan=False` on floats), `.env` templates, `dvc.yaml`, and container/remote jobs; derive paths from config subdirs, never fall back to dry-run placeholders on live runs, and omit `SAMAV_GIT_SHA` when `"unknown"`.
         - Guard boundary inputs early (reject symlinks, `bool`-as-`int`, `NaN`/`Inf`, null Parquet keys, and `is_synthetic` mismatches before compute); return dedicated `--dry-run` plans rather than fabricated audit reports; sort explicitly.
         - Stage-verify outputs before promotion, back up and roll back the *entire* artifact set on mid-swap failure (writing the audit JSON last and checking `dvc status` *after* promotion), and have verifiers cross-check recomputed summaries and row keys.
         - Route derived numeric values through consistent precision (`float64` accumulation -> canonical cast).
         - For Streamlit UI: namespace widget keys per page, key `@st.cache_data` on `lstat()`/SHA tokens, show `st.error` on corrupt/symlinked audits (`st.info` only when absent), and clear stale banners/errors on context switch.
    6. **Build-Time Testing & Self-Check** *(prevent rework before hand-off)*:
       - **Hermetic offline fixtures:** Use real-shaped local/synthetic fixtures, stub external CLIs (`wsl`/`colab`/`sky`), and skip cleanly when `.dockerignore`-excluded dirs (`infra/`) or `git` are absent in `Dockerfile.base`.
       - **Cover rework-prone cases:** Test malformed/tampered/symlinked artifacts, mid-promotion rollback, provenance/key drift, and both empty and populated/error `AppTest` UI states (keeping UI tests lightweight).
       - **Pre-handoff check:** Sync optional locked groups (`uv sync --frozen --inexact --no-install-project --group ui --group biosignal --group mlops`), run `test_cmd` + `uv run ruff format --check .` until green, and verify `git diff main...HEAD` excludes unrelated `.sdlc/` or `.agents/` edits.
    ```

#### `REC-6` — `test.md` (`.agents/skills/feature/actions/test.md`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `.agents/skills/feature/actions/test.md`
- **Addresses:** `PAT-08` (`P1-S07:TEST-1`, `P1-S08:TEST-1..3`, `P1-S09:TEST-1..3`, `P1-S10:TEST-1..3`, `P1-S11:TEST-1..2`)
- **Operation & Token Cost:** `Tighten` (`Net Word Delta: +29 words`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace:**
    ```markdown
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
    ```
  - **With:**
    ```markdown
    3. **Fill Any Test Gaps (100% offline, zero live network calls):**
       - Add missing offline tests for uncovered criteria, verifier/provenance drift, negative/ordering variants, and lightweight empty + populated/error `AppTest` UI states (stubbing external `wsl`/`colab`/`sky` CLIs and checking live YAML defaults / auto-logged MLflow artifacts).
    4. Ensure optional locked groups (`ui`, `biosignal`, `mlops`) are installed via `uv sync --frozen --inexact --no-install-project`, then run `test_cmd` from `.sdlc/config.json`.
    5. Write the test results to `.sdlc/test_results/[feature-name].md` (create the directory if needed):
       - **Summary:** exact gate command results (pass/fail counts, duration, and coverage if configured) plus the **Fixture & Network Isolation** note.
       - **Results Table** (one focused row per scenario; never put unescaped `|` characters inside cell text, which breaks `.sdlc/gates.py` parsing):
         ```markdown
         | test # | test description | expected result | actual result | status |
         ```
         Number rows `T-1`, `T-2`, ... with `status` set to `pass` or `fail`.
    ```

#### `REC-7` — `spec-review.md` (`.agents/skills/feature/actions/spec-review.md`)
- **Date of Retrospective:** 2026-12-28
- **Skill(s) to Enhance:** `.agents/skills/feature/actions/spec-review.md`
- **Addresses:** `PAT-03`, `PAT-05`, `PAT-06`, `PAT-08` (`P1-S08:SPEC-1..5`, `P1-S09:SPEC-1..5`, `P1-S10:SPEC-3`, `P1-S10:SPEC-6`, `P1-S10:SPEC-10..11`, `P1-S11:SPEC-2`, `P1-S11:SPEC-4..7`, `P1-S11:SPEC-11..15`)
- **Operation & Token Cost:** `Tighten` (`Net Word Delta: -14 words`)
- **Status:** `applied (2026-12-28)`
- **Proposed Change:**
  - **Replace (Edit 1):**
    ```markdown
    2. Read `.specs/features/backlog/[feature-name].md`, `.specs/coding-standards.md`, and only the relevant sections of the Solution Spec / Implementation Plan.
    3. Critically review the spec for gaps across:
       - **Requirements & Acceptance Criteria:** Missing, vague, or untestable requirements, edge cases, and non-goals.
       - **Inputs, Outputs & Data Contracts:** Unspecified schemas, keys, types, units, nullability, tie-breaking, or date/scope semantics.
       - **Error Paths & Degraded Modes:** Missing failure handling, soft-error/empty/malformed payload behavior, fallback paths, and retry/recovery expectations.
       - **Constraints & Bounds:** Unstated limits on lists, payload sizes, memory, concurrency, timeouts, or idempotency.
       - **Security & Validation:** Missing input validation, secret/path leak considerations, or sanitization requirements (where applicable).
       - **Architecture & Dependencies:** Misalignment with the Solution Spec, Implementation Plan, prior stories, or cloud-provider independence.
    ```
  - **With (Edit 1):**
    ```markdown
    2. Read `.specs/features/backlog/[feature-name].md`, `.specs/coding-standards.md`, relevant Solution Spec / Implementation Plan sections, and live upstream schemas, `dvc.yaml`, `.gitignore`, and `pyproject.toml`.
    3. Critically review the spec for gaps across:
       - **Requirements & Acceptance Criteria:** Missing, vague, or untestable requirements, `--synthetic`/strict-full counts, edge cases, and non-goals.
       - **Inputs, Outputs & Data Contracts:** Unspecified Arrow/Pydantic schemas, exact live upstream audit field names, multi-modality path depth, nullability, tie-breaking, or units.
       - **Error Paths & Degraded Modes:** Missing failure handling, empty/malformed payload behavior, fallback paths, and atomic staging/cache-staleness recovery.
       - **Constraints & Bounds:** Unstated file/collection/timeout limits, `MAX_RUN_PARAMS` / `max_bundle_bytes` ceilings, or lock/idempotency rules.
       - **Security & Validation:** Missing symlink/traversal guards, pinned 40-char SHAs, `.safetensors`-only loading, or secret hygiene.
       - **Architecture & Dependencies:** Misalignment with Solution Spec, prior stories, disjoint `dvc.yaml` `outs:` + `.gitignore` coverage, or torch/scipy-free CPU CI boundaries.
    ```
  - **Replace (Edit 2):**
    ```markdown
    8. Give the features implemented so far now, review Solution Specification to see if it can be enhanced based on learnings from the implementation so far. However, do not make any changes to Solution Specification document. Log the suggestions and ask for Human agent to review and approve.
    ```
  - **With (Edit 2):**
    ```markdown
    8. Review `.specs/Solution Specificaiton.md` against implementation learnings so far; without modifying it, log candidate enhancements for human approval.
    ```
