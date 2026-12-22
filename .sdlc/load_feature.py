#!/usr/bin/env python3
"""Deterministic feature loader for SDLC step 01_load (zero LLM tokens)."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

FRONTMATTER_TITLE_RE = re.compile(r'^title:\s*["\']?(.+?)["\']?\s*$', re.MULTILINE)
H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _extract_description(feature: str, spec_text: str) -> str:
    """Extract a short feature description from YAML frontmatter or the H1 heading."""
    raw = ""
    if match := FRONTMATTER_TITLE_RE.search(spec_text):
        raw = match.group(1).strip()
    elif match := H1_RE.search(spec_text):
        raw = match.group(1).strip()
    if not raw:
        return feature
    # Strip common prefixes like "SAMAV Feature Spec P1-S03: ..."
    if ":" in raw and feature in raw.split(":", 1)[0]:
        return raw.split(":", 1)[1].strip()
    return raw


def _update_changes_log(
    changes_path: Path,
    feature: str,
    description: str,
    date_str: str,
    *,
    dry_run: bool,
) -> None:
    """Add or update the feature row in .guidelines/changes.md with Status=Loaded."""
    new_row = f"| {feature} | {description} | Loaded | {date_str} |"
    if not changes_path.exists():
        content = (
            "# Change Log\n\n"
            "| Feature | Description | Status | Date |\n"
            "| :--- | :--- | :--- | :--- |\n"
            f"{new_row}\n"
        )
    else:
        lines = changes_path.read_text(encoding="utf-8").splitlines()
        row_prefix = f"| {feature} |"
        updated = False
        for idx, line in enumerate(lines):
            if line.strip().startswith(row_prefix):
                lines[idx] = new_row
                updated = True
                break
        if not updated:
            lines.append(new_row)
        content = "\n".join(lines) + "\n"

    if dry_run:
        print(f"[DRY-RUN] Would update {changes_path}: {new_row}")
        return
    changes_path.parent.mkdir(parents=True, exist_ok=True)
    changes_path.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load a feature spec into .specs/current-feature.md")
    parser.add_argument("feature", help="Feature ID (e.g. P1-S03)")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing files")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    spec_path = root / ".specs" / "features" / "FS" / f"FS-{args.feature}.md"
    current_path = root / ".specs" / "current-feature.md"
    changes_path = root / ".guidelines" / "changes.md"

    if not spec_path.is_file():
        print(f"ERROR: Feature spec not found: {spec_path}", file=sys.stderr)
        return 1

    spec_text = spec_path.read_text(encoding="utf-8")
    description = _extract_description(args.feature, spec_text)
    date_str = dt.date.today().isoformat()

    if args.dry_run:
        print(f"[DRY-RUN] Would copy {spec_path} -> {current_path}")
    else:
        current_path.write_text(spec_text, encoding="utf-8")
        print(f"Loaded {spec_path.relative_to(root)} -> {current_path.relative_to(root)}")

    _update_changes_log(changes_path, args.feature, description, date_str, dry_run=args.dry_run)
    print(f"Updated {changes_path.relative_to(root)} for {args.feature} (Status=Loaded, Date={date_str})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
