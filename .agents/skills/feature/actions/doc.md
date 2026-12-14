# Doc Action

Creates or updates clear, verified developer documentation for the implemented feature in `docs/[feature-name].md`.

## Inputs
- `.specs/current-feature.md`
- `.specs/features/design/[feature-name].md`
- Implemented source code, configs, container/deploy files, tests, and scripts
- `.sdlc/test_results/[feature-name].md` (for reported verification counts)

## Steps
1. Read the spec, design, and actual implemented code, configs, deploy/container manifests, and scripts so every documented path, flag, env var, error code, and UI message is verified directly against source (plus `git diff --name-only` for the changed-files list).
2. Create or update `docs/[feature-name].md`:
   - **Clarity & Glossary:** Open with a plain-language explanation before technical details, plus a concise glossary of new terms/libraries.
   - **Exactness Against Code:**
     - List exact env var names (avoid wildcards), concrete local default paths (no `<placeholder>` where a default exists), and note whether each variable applies to local runs, which container/service(s) forward it, or both.
     - Quote exact UI titles, default toggle/button states, error/status codes, and on-disk path casing when they differ from API/enum inputs.
     - Use the project’s env/tool runner consistently in every command block, ensure every step mentioned in prose appears in the copy-pasteable commands, and cite test counts from `.sdlc/test_results/` (omit transient wall-clock seconds).
   - **Pre-Doc Automation Audit (Zero Manual Lookups):** Never document manual lookup/copy-paste of dynamic values or remote `.env` editing. Automate via an idempotent, cross-platform CLI under `scripts/` (with `--dry-run` and CLI overrides), or explain briefly when a tool cannot read outputs directly before showing the automated command.
   - **How to Use Section Ordering:**
     - Open with **`Parameters That Cannot Be Set Automatically (Configure First)`** as a table: **Parameter**, **Purpose**, **Why It Cannot Be Auto-Set**, **Where to Set / Update It** (exact file/service scope).
     - Follow with step-by-step local verification, usage examples, and automated CLI/deploy workflows (cross-platform commands where relevant).
   - **Limitations & Known Issues:** Keep a separate section at the end for genuine constraints, prerequisites, and deferred scope.
3. Update `.guidelines/changes.md` for `[feature-name]` with `Status` set to `Docs Completed` and today's date (`YYYY-MM-DD`).
