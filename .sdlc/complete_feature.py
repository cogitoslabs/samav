#!/usr/bin/env python3
"""Deterministic feature completion script for /feature complete (zero LLM tokens)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from gates import evaluate_gate

RESET_TEMPLATE = (
    "# Current Feature\n\n"
    "## Goals\n"
    "<!-- Feature goals will be listed here -->\n\n"
    "## Notes\n"
    "<!-- Implementation notes will be added here -->\n"
)


def _run(
    cmd: list[str] | str,
    cwd: Path,
    *,
    shell: bool = False,
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        shell=shell,
        check=check,
        text=True,
        encoding="utf-8",
        capture_output=capture,
    )


def _current_branch(root: Path) -> str:
    res = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], root, capture=True)
    return res.stdout.strip()


def _has_dirty_tree(root: Path) -> bool:
    res = _run(["git", "status", "--porcelain"], root, capture=True)
    return bool(res.stdout.strip())


def _remote_branch_exists(root: Path, branch: str) -> bool:
    res = _run(
        ["git", "ls-remote", "--heads", "origin", branch],
        root,
        check=False,
        capture=True,
    )
    return res.returncode == 0 and bool(res.stdout.strip())


def _check_review_gates(root: Path, cfg: dict[str, object], feature: str) -> list[str]:
    paths = cfg.get("paths", {})
    assert isinstance(paths, dict)
    failures: list[str] = []
    for key in ("design_review_file", "build_review_file", "doc_review_file"):
        tpl = paths.get(key)
        if not isinstance(tpl, str):
            continue
        review_path = root / tpl.format(feature=feature)
        if not review_path.exists():
            continue
        for gate_type in ("review_open", "review_unclosed"):
            ok, reason = evaluate_gate(
                {"type": gate_type, "min_severity": "high"},
                review_path,
            )
            if not ok:
                failures.append(f"{review_path.relative_to(root)} ({gate_type}): {reason}")
    return failures


def _update_changes_log(changes_path: Path, feature: str, date_str: str, *, dry_run: bool) -> None:
    if not changes_path.exists():
        print(f"WARN: {changes_path} not found; skipping change log update.")
        return
    lines = changes_path.read_text(encoding="utf-8").splitlines()
    prefix = f"| {feature} |"
    updated = False
    for idx, line in enumerate(lines):
        if line.strip().startswith(prefix):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            desc = parts[1] if len(parts) > 1 else feature
            lines[idx] = f"| {feature} | {desc} | Completed | {date_str} |"
            updated = True
            break
    if not updated:
        lines.append(f"| {feature} | {feature} | Completed | {date_str} |")

    if dry_run:
        print(f"[DRY-RUN] Would mark {feature} as Completed ({date_str}) in {changes_path}")
        return
    changes_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {changes_path.name}: {feature} -> Completed ({date_str})")


def _confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        print("Non-interactive terminal; pass --yes to confirm.", file=sys.stderr)
        return False
    try:
        answer = input(f"{prompt} [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _do_git_step(cmd: list[str], root: Path, *, dry_run: bool, check: bool = True) -> None:
    if dry_run:
        print(f"[DRY-RUN] {' '.join(cmd)}")
        return
    _run(cmd, root, check=check)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Finalize a verified SDLC feature cleanly.")
    parser.add_argument("feature", help="Feature ID (e.g. P1-S03)")
    parser.add_argument("-m", "--message", help="Commit message for remaining feature changes")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without modifying")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    parser.add_argument("--no-push", action="store_true", help="Do not push or delete remote branch")
    parser.add_argument("--skip-checks", action="store_true", help="Skip running test_cmd gate")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    cfg_path = root / ".sdlc" / "config.json"
    cfg: dict[str, object] = json.loads(cfg_path.read_text(encoding="utf-8"))
    branch = _current_branch(root)
    if branch == "main":
        print("ERROR: Already on 'main'. Checkout the feature branch first.", file=sys.stderr)
        return 1

    if not args.skip_checks:
        test_cmd = str(cfg["test_cmd"])
        if args.dry_run:
            print(f"[DRY-RUN] Quality gate: {test_cmd}")
        else:
            print(f"Running quality gate: {test_cmd}")
            res = _run(test_cmd, root, shell=True, check=False)
            if res.returncode != 0:
                print(f"ERROR: Quality gate failed (exit {res.returncode}).", file=sys.stderr)
                return res.returncode

    review_failures = _check_review_gates(root, cfg, args.feature)
    if review_failures:
        print("ERROR: Unresolved high-severity review items:", file=sys.stderr)
        for item in review_failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    date_str = dt.date.today().isoformat()
    changes_path = root / ".guidelines" / "changes.md"
    current_path = root / ".specs" / "current-feature.md"
    commit_msg = args.message or f"feat({args.feature}): complete feature"
    reset_msg = f"chore: reset current-feature.md after completing {args.feature}"

    print(f"\nPlan for completing '{args.feature}' (branch: {branch} -> main):")
    print(f"  - Mark {args.feature} as Completed ({date_str}) in .guidelines/changes.md")
    print(f"  - Commit pending changes (if any): {commit_msg!r}")
    print(f"  - Merge '{branch}' into 'main' and delete local branch '{branch}'")
    print(f"  - Reset .specs/current-feature.md and commit: {reset_msg!r}")
    if not args.no_push:
        print(f"  - Push 'main' to origin and delete remote '{branch}' if present")

    if not args.dry_run and not args.yes and not _confirm("Proceed?"):
        print("Aborted.")
        return 1

    _update_changes_log(changes_path, args.feature, date_str, dry_run=args.dry_run)

    if args.dry_run or _has_dirty_tree(root):
        _do_git_step(["git", "add", "-A"], root, dry_run=args.dry_run)
        _do_git_step(["git", "commit", "-m", commit_msg], root, dry_run=args.dry_run)

    _do_git_step(["git", "checkout", "main"], root, dry_run=args.dry_run)
    _do_git_step(["git", "merge", "--no-ff", branch, "-m", f"merge({args.feature}): merge {branch} into main"], root, dry_run=args.dry_run)
    _do_git_step(["git", "branch", "-d", branch], root, dry_run=args.dry_run)

    if args.dry_run:
        print(f"[DRY-RUN] Would reset {current_path}")
    else:
        current_path.write_text(RESET_TEMPLATE, encoding="utf-8")
    _do_git_step(["git", "add", ".specs/current-feature.md"], root, dry_run=args.dry_run)
    _do_git_step(["git", "commit", "-m", reset_msg], root, dry_run=args.dry_run)

    if not args.no_push:
        _do_git_step(["git", "push", "origin", "main"], root, dry_run=args.dry_run)
        if args.dry_run or _remote_branch_exists(root, branch):
            _do_git_step(["git", "push", "origin", "--delete", branch], root, dry_run=args.dry_run)

    print(f"Done: '{args.feature}' completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
