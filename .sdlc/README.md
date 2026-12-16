## How to Run It (Examples)

Invoke via the unified `samav` CLI (`uv run samav sdlc ...`, or `python .sdlc/runner.py ...` directly):

### Standard run (resumes automatically from `current_step` in `.sdlc/state/{feature}/state.json`):

```bash
uv run samav sdlc FS-01-01
```

### Test your wiring and decision gates first without running any agents:

```bash
uv run samav sdlc FS-01-01 --dry-run
```

### Start in the middle (e.g., Design is already complete):

```bash
uv run samav sdlc FS-01-01 --start-from 05_build
```

### Pause after Design for human review before Build starts:

```bash
uv run samav sdlc FS-01-01 --pause-after-design
```

### Complete design only and exit before Build:

```bash
uv run samav sdlc FS-01-01 --till-design
```

### Complete and merge the active (or specified) feature:

```bash
uv run samav sdlc --complete
```

### Ignore saved state and start over from Step 1:

```bash
uv run samav sdlc FS-01-01 --reset
```
