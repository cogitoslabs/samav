# Doc Review Action

Reviews the feature documentation for accuracy, clarity, completeness, and zero-manual-lookup compliance.

## Inputs
- Documentation: `docs/Doc-[feature-name].md`
- Feature spec & design: `.specs/current-feature.md`, `.specs/features/design/[feature-name].md`
- Implemented code, configs, and scripts (`src/`, `scripts/`, `tests/`)

## Steps
1. Read `docs/Doc-[feature-name].md`, `.specs/current-feature.md`, and `.specs/features/design/[feature-name].md`.
2. Cross-check `docs/Doc-[feature-name].md` against the actual codebase, deploy/container configs, `git diff --name-only`, and `.sdlc/test_results/[feature-name].md`:
   - **Accuracy & Exactness:** Paths, changed-files list, API routes, error/status codes, exact env var names (no wildcards), on-disk path casing, UI labels/defaults, and test counts match source (no transient wall-clock mismatches).
   - **Service / Environment Scope:** Verify every documented env var matches what local runs *and* each container/deploy service actually forward.
   - **Runnable Commands & Clarity:** Plain-language overview and glossary precede technical details; every prose step is in the copy-pasteable command block using the project's env runner; no broken notation or placeholder typos.
   - **Zero-Manual-Lookup Audit:** No instructions ask developers to look up or substitute dynamic values or manually edit remote env files where a `scripts/` CLI helper should automate it.
   - **Required Section Ordering:** `Parameters That Cannot Be Set Automatically (Configure First)` table opens "How to Use", followed by step-by-step/cross-platform workflows, ending with a separate `Limitations & Known Issues` section.
3. Write all review feedback to `.sdlc/doc_review/[feature-name].md` (create the directory if needed) as a Markdown table:
   ```markdown
   | comment # | description | severity | acceptance status | action status |
   ```
   - Number comments `DOC-1`, `DOC-2`, ... (if the file already exists for an additional review pass, preserve existing rows and continue numbering).
   - `severity`: `high`, `med`, or `low`.
   - `acceptance status`: `open`.
   - `action status`: `open`.
4. Include a **Final Verdict**: `Ready to complete` (no `high`/`med` issues) or `Needs changes`.
