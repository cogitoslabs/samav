## How to Run It (Examples)

### Standard run (resumes automatically from `current_step` in `.sdlc/state/{feature}/state.json`):

```bash
python .sdlc/runner.py FS-01-01
```

### Test your wiring and decision gates first without running any agents:

```bash
python .sdlc/runner.py FS-01-01 --dry-run
```

### Start in the middle (e.g., Design is already complete):

```bash
python .sdlc/runner.py FS-01-01 --start-from 05_build
```

### Pause after Design for human review before Build starts:

```bash
python .sdlc/runner.py FS-01-01 --pause-after-design
```

### Ignore saved state and start over from Step 1:

```bash
python .sdlc/runner.py FS-01-01 --reset
```
