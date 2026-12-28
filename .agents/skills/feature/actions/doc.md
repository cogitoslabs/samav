# Doc Action

Creates or updates clear, task-first, verified user documentation for the implemented feature in `docs/Doc-[feature-name].md`.

## Inputs
- `.specs/current-feature.md`
- `.specs/features/TS/TS-[feature-name].md`
- Implemented source code, configs, container/deploy files, tests, and scripts
- `.sdlc/test_results/[feature-name].md` (link to it rather than copying raw test-run logs)

## Steps
1. Read the spec, design, and actual implemented code, configs, deploy/container manifests, and scripts so every documented path, flag, env var, error code, exit code, and UI label is verified directly against source.
2. Create or update `docs/Doc-[feature-name].md` using this **task-first layout** (user workflows upfront, reference/architecture at the bottom):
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
4. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Docs Completed` and today's date (`YYYY-MM-DD`).
