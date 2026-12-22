"""Deterministic gate evaluators for Markdown review/test tables and command exit codes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

SEVERITY_RANK = {"low": 1, "med": 2, "medium": 2, "high": 3}
SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
TOKEN_RE = re.compile(r"[a-z]+")


def _clean_cell(cell: str) -> str:
    return cell.strip().strip("`*").strip()


def _first_token(value: str) -> str:
    match = TOKEN_RE.search(value.lower())
    return match.group(0) if match else ""


def _split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [_clean_cell(part) for part in stripped.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(bool(SEP_CELL_RE.match(c.replace(" ", ""))) for c in cells)


def parse_markdown_tables(text: str) -> list[list[dict[str, str]]]:
    """Parse all Markdown tables in text into lists of {lowercase_header: value} dicts."""
    lines = text.splitlines()
    tables: list[list[dict[str, str]]] = []
    i = 0
    while i + 1 < len(lines):
        if "|" in lines[i] and "|" in lines[i + 1]:
            headers = [h.lower() for h in _split_row(lines[i])]
            sep = _split_row(lines[i + 1])
            if len(headers) == len(sep) and _is_separator(sep):
                rows: list[dict[str, str]] = []
                i += 2
                while i < len(lines) and "|" in lines[i]:
                    cells = _split_row(lines[i])
                    if len(cells) >= len(headers):
                        rows.append(dict(zip(headers, cells, strict=False)))
                    i += 1
                tables.append(rows)
                continue
        i += 1
    return tables


def _find_col(row: dict[str, str], *candidates: str) -> str:
    for cand in candidates:
        for key, val in row.items():
            if cand in key:
                return val
    return ""


def _matching_review_rows(
    path: Path, min_severity: str = "low", prefix: str | None = None
) -> list[dict[str, str]]:
    min_rank = SEVERITY_RANK.get(min_severity.lower(), 1)
    pfx = prefix.lower() if prefix else None
    matched: list[dict[str, str]] = []
    for table in parse_markdown_tables(path.read_text(encoding="utf-8")):
        for row in table:
            comment_id = _find_col(row, "comment")
            if pfx and not comment_id.lower().startswith(pfx):
                continue
            sev = _first_token(_find_col(row, "severity"))
            if SEVERITY_RANK.get(sev, 1) >= min_rank:
                matched.append(row)
    return matched


def _eval_review_gate(
    gate_type: str, path: Path, min_severity: str, prefix: str | None
) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Review file missing: {path}"
    rows = _matching_review_rows(path, min_severity, prefix)
    if gate_type == "review_open":
        pending = [r for r in rows if _first_token(_find_col(r, "acceptance")) == "open"]
        label = "open"
    else:
        pending = [r for r in rows if _first_token(_find_col(r, "action")) != "closed"]
        label = "unclosed"
    if pending:
        ids = ", ".join(_find_col(r, "comment") or "?" for r in pending[:5])
        return False, f"{len(pending)} {label} review item(s) >= {min_severity} ({ids})"
    return True, f"0 {label} review items >= {min_severity} (checked {len(rows)} row(s))"


def _eval_spec_deferred_gate(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, f"Spec review log missing: {path}"
    tables = parse_markdown_tables(path.read_text(encoding="utf-8"))
    rows = [r for tbl in tables for r in tbl if _find_col(r, "status")]
    deferred = [r for r in rows if "defer" in _find_col(r, "status").lower()]
    if deferred:
        ids = ", ".join(_find_col(r, "comment") or "?" for r in deferred[:5])
        return False, f"{len(deferred)} decision(s) deferred to human ({ids})"
    return True, f"0 decisions deferred to human (checked {len(rows)} row(s))"


def _eval_tests_gate(path: Path, cmd_rc: int) -> tuple[bool, str]:
    if cmd_rc != 0:
        return False, f"Command exited with code {cmd_rc}"
    if not path.exists():
        return False, f"Test results file missing: {path}"
    tables = parse_markdown_tables(path.read_text(encoding="utf-8"))
    rows = [r for tbl in tables for r in tbl if _find_col(r, "status")]
    failed = [r for r in rows if _first_token(_find_col(r, "status")) != "pass"]
    if failed:
        ids = ", ".join(_find_col(r, "test") or "?" for r in failed[:5])
        return False, f"{len(failed)} failing test(s) ({ids})"
    return True, f"All {len(rows)} recorded test(s) passed"


def evaluate_gate(
    gate: dict[str, Any], resolved_file: Path | None, cmd_rc: int = 0
) -> tuple[bool, str]:
    """Evaluate a configured step gate and return (passed, reason)."""
    gtype = str(gate["type"])
    if gtype == "cmd_exit_zero":
        return (cmd_rc == 0, "Command passed (exit 0)" if cmd_rc == 0 else f"Exit code {cmd_rc}")
    if resolved_file is None:
        raise ValueError(f"Gate '{gtype}' requires a 'file' path key.")
    if gtype in {"review_open", "review_unclosed"}:
        return _eval_review_gate(
            gtype, resolved_file, str(gate.get("min_severity", "low")), gate.get("prefix")
        )
    if gtype == "spec_deferred":
        return _eval_spec_deferred_gate(resolved_file)
    if gtype == "tests_pass":
        return _eval_tests_gate(resolved_file, cmd_rc)
    raise ValueError(f"Unknown gate type: '{gtype}'")
