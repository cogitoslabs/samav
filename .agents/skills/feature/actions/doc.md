# Doc Action

Creates or updates clear, task-first, verified user documentation for the implemented feature in `docs/Doc-[feature-name].md`.

## Inputs
- `.specs/current-feature.md`
- `.specs/features/design/[feature-name].md`
- Implemented source code, configs, container/deploy files, tests, and scripts
- `.sdlc/test_results/[feature-name].md` (link to it rather than copying raw test-run logs)

## Steps
1. Read the spec, design, and actual implemented code, configs, deploy/container manifests, and scripts so every documented path, flag, env var, error code, exit code, and UI label is verified directly against source.
2. Create or update `docs/Doc-[feature-name].md` using this **task-first layout** (user workflows upfront, reference/architecture at the bottom):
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
4. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Docs Completed` and today's date (`YYYY-MM-DD`).
