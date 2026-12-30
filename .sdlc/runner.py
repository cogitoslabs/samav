#!/usr/bin/env python3
"""Lean multi-agent SDLC orchestrator with deterministic decision gates & cursor resume."""

from __future__ import annotations

import argparse
import json
import operator
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict, cast

from gates import evaluate_gate

DEFAULT_CONFIG = Path(__file__).with_name("config.json")
ADDITIVE_FIELDS = frozenset({"completed_steps", "git_commits", "human_overrides"})
SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
Config = dict[str, Any]


class FeatureState(TypedDict, total=False):  # LangGraph-compatible state schema
    feature: str
    dry_run: bool
    log_dir: str
    current_step: str | None
    status: str
    visit_counts: dict[str, int]
    retry_counts: dict[str, int]
    sessions: dict[str, str]
    completed_steps: Annotated[list[str], operator.add]
    git_commits: Annotated[list[str], operator.add]
    human_overrides: Annotated[list[dict[str, str]], operator.add]


def resolve_root(config_path: Path) -> Path:
    parent = config_path.resolve().parent
    return parent.parent if parent.name == ".sdlc" else parent


def resolve_path(cfg: Config, key: str, feature: str, root: Path) -> Path:
    rel = Path(str(cfg["paths"][key]).format(feature=feature))
    return rel if rel.is_absolute() else root / rel


def _parse_stream_json_line(line: str) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Parse one agy stream-json NDJSON line into (conversation_id, text_out, usage)."""
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None, line, None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None, line, None
    if not isinstance(obj, dict):
        return None, line, None
    event = obj.get("event")
    raw_payload = obj.get(event) if isinstance(event, str) else None
    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
    conv_id = obj.get("conversation_id") or payload.get("conversation_id")
    session_id = str(conv_id) if isinstance(conv_id, str) and conv_id else None
    if event == "step_update":
        delta = payload.get("text_delta")
        return session_id, delta if isinstance(delta, str) else None, None
    if event == "result":
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        status = payload.get("status")
        if status not in (None, "SUCCESS"):
            err = payload.get("error") or payload.get("response") or stripped
            return session_id, f"{err}\n", usage
        return session_id, None, usage
    return session_id, None, None


def _stream_proc(
    proc: subprocess.Popen[str], log_file: Path, cmd: str, timeout: int,
    stream_json: bool = False,
) -> tuple[int, bool, str | None, dict[str, Any] | None]:
    timed_out = threading.Event()
    session_id: str | None = None
    usage: dict[str, Any] | None = None

    def _on_timeout() -> None:
        timed_out.set()
        proc.kill()

    timer = threading.Timer(timeout, _on_timeout)
    timer.start()
    try:
        with log_file.open("w", encoding="utf-8") as log:
            log.write(f"CMD: {cmd}\n\n--- OUTPUT ---\n")
            assert proc.stdout is not None
            for line in proc.stdout:
                if stream_json:
                    ev_sid, text_out, ev_usage = _parse_stream_json_line(line)
                    if ev_sid:
                        session_id = ev_sid
                    if ev_usage:
                        usage = ev_usage
                    if text_out:
                        sys.stdout.write(text_out)
                        sys.stdout.flush()
                        log.write(text_out)
                else:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
        return proc.wait(), timed_out.is_set(), session_id, usage
    finally:
        timer.cancel()


def run_shell(
    step_id: str, cmd: str, state: FeatureState, timeout: int, root: Path,
    visit: int, allow_nonzero: bool = False, stream_json: bool = False,
    session_key: str | None = None,
) -> tuple[int, str | None]:
    """Execute a shell command with live streaming, timeout enforcement, and per-visit logging."""
    if state.get("dry_run"):
        tag = f" [session: {session_key}]" if session_key else ""
        print(f"  [DRY-RUN] {step_id}{tag}: {cmd}")
        return 0, None
    log_file = Path(state["log_dir"]) / f"{step_id}_{visit}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print(f"  [RUN]  {step_id} (attempt #{visit}) -> {cmd}")
    with subprocess.Popen(
        cmd, shell=True, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    ) as proc:
        rc, timed_out, session_id, usage = _stream_proc(
            proc, log_file, cmd, timeout, stream_json=stream_json
        )
    elapsed = round(time.monotonic() - start, 1)
    usage_line = ""
    if usage:
        usage_line = (
            f"  [USAGE] {step_id}: in={usage.get('input_tokens', '?')} "
            f"cache_read={usage.get('cache_read_tokens', '?')} "
            f"out={usage.get('output_tokens', '?')} total={usage.get('total_tokens', '?')}"
        )
        print(f"\n{usage_line}")
    with log_file.open("a", encoding="utf-8") as log:
        if session_id:
            log.write(f"\nSESSION: {session_id}\n")
        if usage_line:
            log.write(f"{usage_line.strip()}\n")
        log.write(f"\nSTATUS: {'TIMEOUT' if timed_out else f'EXIT {rc}'} ({elapsed}s)\n")
    if timed_out:
        raise RuntimeError(f"Step '{step_id}' timed out after {timeout}s. Log: {log_file}")
    if rc != 0 and not allow_nonzero:
        raise RuntimeError(f"Step '{step_id}' failed (exit {rc}). Log: {log_file}")
    print(f"  [DONE] {step_id} (exit {rc}, {elapsed}s)")
    return rc, session_id


def git_checkpoint(message: str, state: FeatureState, cfg: Config, root: Path) -> list[str]:
    """Create a local Git commit when checkpoints are enabled and changes exist."""
    if not cfg["enable_git_checkpoints"]:
        return []
    if state.get("dry_run"):
        print(f"  [DRY-RUN GIT] commit: {message}")
        return [f"dry-run: {message}"]
    res = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                         text=True, encoding="utf-8", check=True)
    if not res.stdout.strip():
        print(f"  [GIT]  Working tree clean, skipping commit: {message}")
        return []
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-m", message], cwd=root, check=True)
    print(f"  [GIT]  Committed: {message}")
    return [message]


def _build_cmd(
    step_id: str, step: Config, feature: str, cfg: Config, state: FeatureState
) -> tuple[str, str | None, bool]:
    if "cmd" in step:
        return str(cfg[step["cmd"]]).format(feature=feature), None, False
    fmt = {
        "feature": feature, **cfg.get("formats", {}),
        **{k: str(v).format(feature=feature) for k, v in cfg["paths"].items()},
    }
    prompt = str(cfg["prompts"][step_id]).format(**fmt).replace('"', '\\"')
    agent_name = str(cfg.get("task_agents", {}).get(step_id) or step["agent"])
    template = str(cfg["agents"][agent_name])
    session_key = cfg.get("task_sessions", {}).get(step_id)
    session_id = state.get("sessions", {}).get(session_key) if session_key else None
    if session_id:
        resume_tpl = str(cfg.get("resume_flag", "--conversation {session_id}"))
        resume_arg = resume_tpl.format(session_id=session_id)
        cmd = template.format(prompt=prompt, resume_arg=resume_arg)
    else:
        clean_tpl = (
            template.replace(" {resume_arg}", "")
            .replace("{resume_arg} ", "")
            .replace("{resume_arg}", "")
        )
        cmd = clean_tpl.format(prompt=prompt)
    return cmd, (str(session_key) if session_key else None), "stream-json" in template


def _prompt_human(step_id: str, step: Config, reason: str, gate_file: Path | None) -> str:
    """Prompt the user when a verify gate still has open issues; defaults to pause if non-TTY."""
    next_pass = step.get("on_pass") or "END"
    rework = step.get("rework_step")
    print(f"\n[HUMAN DECISION REQUIRED] '{step_id}' still has open issues:\n  Reason: {reason}")
    if gate_file is not None:
        print(f"  File:   {gate_file}")
    print(f"  [a] Approve open issues and continue to '{next_pass}'")
    print("  [p] Pause now to address manually with the owner agent (resume later)")
    if rework:
        print(f"  [r] Trigger one rework pass ('{rework}') now")
    if not sys.stdin.isatty():
        print("  [NON-INTERACTIVE] Defaulting to [p] Pause.")
        return "p"
    opts = "a/p/r" if rework else "a/p"
    try:
        choice = input(f"Choice [{opts}] (default: p): ").strip().lower()
    except EOFError:
        return "p"
    if choice == "a":
        return "a"
    if choice == "r" and rework:
        return "r"
    return "p"


def _resolve_transition(
    step_id: str, step: Config, state: FeatureState, cfg: Config, root: Path, cmd_rc: int
) -> tuple[bool, str | None, str, dict[str, int], list[dict[str, str]]]:
    """Evaluate optional step gate and return (passed, next_step, status, retries, overrides)."""
    retries = dict(state.get("retry_counts", {}))
    gate = step.get("gate")
    if not gate:
        return True, step.get("next"), "running", retries, []
    if state.get("dry_run"):
        on_pass, on_fail = step.get("on_pass"), step.get("on_fail")
        print(f"  [DRY-RUN GATE] {gate['type']} -> pass: {on_pass or 'END'} | fail: {on_fail}")
        return True, on_pass, "running", retries, []
    gate_file = resolve_path(cfg, gate["file"], state["feature"], root) if "file" in gate else None
    passed, reason = evaluate_gate(gate, gate_file, cmd_rc)
    print(f"  [GATE] {step_id}: {'PASS' if passed else 'FAIL'} — {reason}")
    if passed:
        retries[step_id] = 0
        return True, step.get("on_pass"), "running", retries, []
    if step.get("on_fail") == "prompt_human":
        choice = _prompt_human(step_id, step, reason, gate_file)
        if choice == "a":
            override = [{"step": step_id, "reason": reason, "action": "approved_override"}]
            print(f"  [OVERRIDE] Human approved open issues at '{step_id}'. Continuing.")
            return True, step.get("on_pass"), "running", retries, override
        if choice == "r":
            return False, step.get("rework_step"), "running", retries, []
        return False, step_id, "paused", retries, []
    retries[step_id] = retries.get(step_id, 0) + 1
    max_retries = step.get("max_retries")
    if max_retries is not None and retries[step_id] > int(max_retries):
        if step.get("on_max_retries") == "pause_human":
            print(f"  [PAUSE] '{step_id}' exceeded max_retries ({max_retries}). "
                  "Resolve manually and re-run to resume.")
            return False, step_id, "paused", retries, []
        raise RuntimeError(f"Step '{step_id}' exceeded max_retries ({max_retries}): {reason}")
    return False, step.get("on_fail"), "running", retries, []


def run_step(step_id: str, state: FeatureState, cfg: Config, root: Path) -> dict[str, Any]:
    """Execute one graph node, evaluate its gate, and return a state update."""
    step, feature = cfg["steps"][step_id], state["feature"]
    if (dir_key := step.get("ensure_dir")) and not state.get("dry_run"):
        resolve_path(cfg, dir_key, feature, root).parent.mkdir(parents=True, exist_ok=True)
    visits = dict(state.get("visit_counts", {}))
    visits[step_id] = visits.get(step_id, 0) + 1
    cmd, session_key, stream_json = _build_cmd(step_id, step, feature, cfg, state)
    allow_nz = "cmd" in step and "gate" in step and step.get("on_fail") is not None
    rc, session_id = run_shell(
        step_id, cmd, state, cfg["timeout_sec"], root, visits[step_id],
        allow_nonzero=allow_nz, stream_json=stream_json, session_key=session_key,
    )
    passed, next_step, status, retries, overrides = _resolve_transition(
        step_id, step, state, cfg, root, rc
    )
    update: dict[str, Any] = {
        step["flag"]: passed, "completed_steps": [step_id], "visit_counts": visits,
        "retry_counts": retries, "current_step": next_step,
        "status": "completed" if next_step is None and status == "running" else status,
    }
    if session_key and session_id:
        sessions = dict(state.get("sessions", {}))
        sessions[session_key] = session_id
        update["sessions"] = sessions
        print(f"  [SESSION] {session_key} -> {session_id}")
    if overrides:
        update["human_overrides"] = overrides
    if passed and (commit_tpl := step.get("commit")):
        update["git_commits"] = git_checkpoint(commit_tpl.format(feature=feature), state, cfg, root)
    return update


def checkpoint(state: FeatureState, update: dict[str, Any], state_file: Path) -> None:
    """Merge a partial node update using additive reducers and persist state."""
    raw = cast(dict[str, Any], state)
    for key, value in update.items():
        raw[key] = [*raw.get(key, ()), *value] if key in ADDITIVE_FIELDS else value
    if not state.get("dry_run"):
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _new_state(feature: str, dry_run: bool, log_dir: Path, start_step: str) -> FeatureState:
    return {
        "feature": feature, "dry_run": dry_run, "log_dir": log_dir.as_posix(),
        "current_step": start_step, "status": "running", "visit_counts": {},
        "retry_counts": {}, "sessions": {}, "completed_steps": [], "git_commits": [],
        "human_overrides": [],
    }


def load_or_init_state(
    feature_name: str, dry_run: bool, reset: bool, start_from: str | None,
    cfg: Config, root: Path,
) -> tuple[FeatureState, Path]:
    """Load resumable cursor state from disk or initialize a fresh FeatureState."""
    feature = SLUG_RE.sub("-", feature_name).strip("-.")
    if not feature:
        raise ValueError(f"Invalid feature name: '{feature_name}'.")
    default_start = str(cfg.get("start_step") or next(iter(cfg["steps"])))
    if start_from and start_from not in cfg["steps"]:
        raise ValueError(f"Unknown --start-from step '{start_from}'. "
                         f"Valid steps: {', '.join(cfg['steps'])}")
    state_dir = resolve_path(cfg, "state_root_dir", feature, root)
    log_dir = (
        resolve_path(cfg, "log_dir", feature, root)
        if "log_dir" in cfg.get("paths", {})
        else root / ".sdlc" / "logs" / feature
    )
    state_file = state_dir / "state.json"
    if not dry_run:
        state_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    if not dry_run and state_file.exists() and not reset:
        saved = cast(FeatureState, json.loads(state_file.read_text(encoding="utf-8")))
        saved["dry_run"] = False
        saved["log_dir"] = log_dir.as_posix()
        saved.setdefault("visit_counts", {})
        saved.setdefault("retry_counts", {})
        saved.setdefault("sessions", {})
        if start_from:
            saved["current_step"] = start_from
            saved["retry_counts"][start_from] = 0
            saved["status"] = "running"
            print(f"[JUMP] Resuming '{feature}' from --start-from '{start_from}'")
        else:
            cur = saved.get("current_step")
            if saved.get("status") == "paused" and cur:
                saved["retry_counts"][cur] = 0
                saved["status"] = "running"
            print(f"[RESUME] Loaded state for '{feature}' at step '{cur}' from {state_file}")
        return saved, state_file
    return _new_state(feature, dry_run, log_dir, start_from or default_start), state_file


def _resolve_active_feature(root: Path) -> str:
    """Derive the active feature ID from .specs/current-feature.md."""
    current = root / ".specs" / "current-feature.md"
    if not current.is_file():
        raise ValueError(f"Active feature file not found: {current}")
    text = current.read_text(encoding="utf-8")
    if match := re.search(r'^story_id:\s*["\']?([A-Za-z0-9._-]+)["\']?\s*$', text, re.MULTILINE):
        return match.group(1)
    if match := re.search(r"^#\s+Feature Spec\s+([A-Za-z0-9._-]+)\b", text, re.MULTILINE):
        return match.group(1)
    raise ValueError("Could not determine active feature from .specs/current-feature.md; pass feature explicitly.")


def run_feature_complete(feature_name: str | None, dry_run: bool, config_path: Path) -> int:
    """Invoke .sdlc/complete_feature.py for the given or active feature."""
    root = resolve_root(config_path)
    feature = feature_name or _resolve_active_feature(root)
    script = Path(__file__).with_name("complete_feature.py")
    cmd = [sys.executable, str(script), feature]
    if dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd, cwd=root, check=False).returncode


def run_pipeline(
    feature_name: str, dry_run: bool = False, pause_after_design: bool = False,
    till_design: bool = False, reset: bool = False, start_from: str | None = None,
    config_path: Path = DEFAULT_CONFIG,
) -> None:
    """Execute the SDLC decision graph from current_step until completion or pause."""
    cfg: Config = json.loads(config_path.read_text(encoding="utf-8"))
    root = resolve_root(config_path)
    state, state_file = load_or_init_state(feature_name, dry_run, reset, start_from, cfg, root)
    print(f"\n=== Starting Lean SDLC Pipeline ===\nFeature: {state['feature']}")
    last_phase: str | None = None
    dry_seen: set[str] = set()
    while (step_id := state.get("current_step")) is not None:
        if dry_run and step_id in dry_seen:
            break
        dry_seen.add(step_id)
        step = cfg["steps"][step_id]
        if till_design and step.get("pause_before") == "design":
            checkpoint(state, {"status": "paused", "current_step": step_id}, state_file)
            print(f"\nDesign complete. Stopping before '{step_id}' (--till-design).")
            return
        if (
            pause_after_design and not dry_run and step.get("pause_before") == "design"
            and input("\nDesign complete. Enter to build, or 'q' to stop: ").strip().lower() == "q"
        ):
            checkpoint(state, {"status": "paused", "current_step": step_id}, state_file)
            print(f"Paused cleanly before '{step_id}'. Re-run to resume.")
            return
        if (phase := step.get("phase")) and phase != last_phase:
            print(f"\n--- {phase} ---")
            last_phase = phase
        checkpoint(state, run_step(step_id, state, cfg, root), state_file)
        if state.get("status") == "paused":
            print(f"\n=== Pipeline Paused at '{state.get('current_step')}' ===\n"
                  f"State file: {state_file}")
            return
    print(f"\n=== Pipeline Complete for '{state['feature']}' ===\n"
          f"State file: {state_file}\nLogs dir:   {state['log_dir']}")


def main() -> None:
    """CLI entrypoint."""
    p = argparse.ArgumentParser(description="Run the multi-agent SDLC pipeline for a feature.")
    p.add_argument("feature", nargs="?", help="Feature name (e.g., FS-01-01).")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to config JSON.")
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p.add_argument("--pause-after-design", action="store_true", help="Pause before Build phase.")
    p.add_argument("--till-design", action="store_true", help="Complete design and exit before Build.")
    p.add_argument("--complete", action="store_true", help="Invoke complete_feature.py for the active feature.")
    p.add_argument("--start-from", help="Start or resume from a specific step ID (e.g., 05_build).")
    p.add_argument("--reset", action="store_true", help="Ignore saved state.json and restart.")
    a = p.parse_args()
    try:
        if a.complete:
            sys.exit(run_feature_complete(a.feature, a.dry_run, a.config))
        if not a.feature:
            p.error("the following arguments are required: feature")
        run_pipeline(
            a.feature, a.dry_run, a.pause_after_design, a.till_design,
            a.reset, a.start_from, a.config,
        )
    except Exception as exc:
        print(f"\n[FAILED] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
