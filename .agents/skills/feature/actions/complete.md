# Complete Action

Finalizes a verified feature deterministically using `.sdlc/complete_feature.py` (zero extra LLM steps).

## Usage
```bash
# Preview all steps without changing files or Git state
python .sdlc/complete_feature.py [feature-name] --dry-run

# Interactive run (runs quality gate, checks review tables, asks for confirmation)
python .sdlc/complete_feature.py [feature-name]

# Optional flags:
#   -m "feat(...): summary"   Custom commit message for pending changes
#   --no-push                 Keep commits local (skip push & remote branch delete)
#   --skip-checks             Skip re-running test_cmd (only if just verified)
#   --yes                     Skip interactive confirmation (only with user approval)
```

## Steps
1. Resolve `[feature-name]` from the parsed argument; if omitted, derive it from `.specs/current-feature.md`.
2. Run `python .sdlc/complete_feature.py [feature-name] --dry-run` first and show the planned actions to the user.
3. Ask for explicit user confirmation before running without `--dry-run` (never auto-commit, merge, or push without permission).
4. Execute `python .sdlc/complete_feature.py [feature-name] --yes` (passing `-m` / `--no-push` if requested).
