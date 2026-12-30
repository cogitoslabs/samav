"""Audit per-subject DEAP EDA derivative polarity to verify Geneva s01-s22 cutoff."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(add_completion=False, help="Audit per-subject DEAP EDA polarity signs.")
_SUBJECT_RE: Final[re.Pattern[str]] = re.compile(r"^s(\d+)\.npz$")
_MAX_NPZ_BYTES: Final[int] = 200 * 1024 * 1024


def _audit_subject_file(npz_path: Path, *, max_subject_idx: int) -> dict[str, object]:
    match = _SUBJECT_RE.fullmatch(npz_path.name)
    if match is None:
        raise ValueError(f"Unexpected subject filename: {npz_path.name}")
    file_size = npz_path.stat().st_size
    if file_size > _MAX_NPZ_BYTES:
        raise ValueError(
            f"Archive {npz_path.name} exceeds max allowed size "
            f"({file_size} > {_MAX_NPZ_BYTES} bytes)"
        )
    subject_idx = int(match.group(1))
    with np.load(npz_path, allow_pickle=False) as archive:
        signals = np.asarray(archive["signals"], dtype=np.float64)
        ch_mods = [str(x).strip().lower() for x in archive["channel_modalities"].tolist()]
    eda_idxs = [i for i, mod in enumerate(ch_mods) if mod == "eda"]
    if len(eda_idxs) != 1:
        raise ValueError(f"Expected 1 EDA channel in {npz_path.name}, got {len(eda_idxs)}")
    eda = signals[:, eda_idxs[0], :]
    if eda.size == 0 or not bool(np.all(np.isfinite(eda))):
        raise ValueError(f"Non-finite or empty EDA signal in {npz_path.name}")
    diffs = np.diff(eda, axis=-1)
    if diffs.size == 0 or not bool(np.all(np.isfinite(diffs))):
        raise ValueError(f"Empty or non-finite EDA derivative array in {npz_path.name}")
    mean_val = float(np.mean(eda))
    std_val = float(np.std(eda))
    p05 = float(np.percentile(diffs, 5))
    p95 = float(np.percentile(diffs, 95))
    skew_num = float(np.mean((diffs - np.mean(diffs)) ** 3))
    diff_std = float(np.std(diffs))
    diff_skew = skew_num / (diff_std**3) if diff_std > 1e-12 else 0.0
    pos_neg_tail_ratio = abs(p95) / max(abs(p05), 1e-12)
    return {
        "subject_id": npz_path.stem,
        "subject_idx": subject_idx,
        "in_geneva_range": 1 <= subject_idx <= max_subject_idx,
        "mean": mean_val,
        "std": std_val,
        "diff_p05": p05,
        "diff_p95": p95,
        "diff_skew": diff_skew,
        "tail_ratio_pos_over_neg": pos_neg_tail_ratio,
        "inferred_polarity": "resistance_inverted" if diff_skew < 0.0 else "conductance_upward",
    }


@app.command()
def main(
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="DEAP processed directory containing signals/s*.npz."),
    ] = Path("data/processed/deap"),
    max_subject_idx: Annotated[
        int,
        typer.Option("--max-subject-idx", min=1, max=512, help="Geneva upper subject index."),
    ] = 22,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print audit plan without reading .npz waveforms."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Inspect per-subject DEAP EDA derivative skew and tail asymmetry."""
    signals_dir = data_dir / "signals"
    if signals_dir.is_symlink():
        typer.echo(f"Error: refusing symlink signals directory: {signals_dir}", err=True)
        raise typer.Exit(code=1)

    if dry_run:
        plan = {
            "dry_run": True,
            "signals_dir": str(signals_dir.resolve()),
            "max_subject_idx": max_subject_idx,
            "exists": signals_dir.is_dir(),
        }
        if output_format == "json":
            typer.echo(json.dumps(plan, indent=2))
        else:
            typer.echo(
                f"[dry-run] Would audit EDA polarity in {plan['signals_dir']} "
                f"(max_subject_idx={max_subject_idx}, exists={plan['exists']})"
            )
        return

    if not signals_dir.is_dir():
        typer.echo(f"Error: signals directory not found: {signals_dir}", err=True)
        raise typer.Exit(code=1)

    def _subject_sort_key(path: Path) -> int:
        match = _SUBJECT_RE.fullmatch(path.name)
        return int(match.group(1)) if match is not None else -1

    npz_files = sorted(
        (p for p in signals_dir.iterdir() if p.is_file() and _SUBJECT_RE.fullmatch(p.name)),
        key=_subject_sort_key,
    )
    if not npz_files:
        typer.echo(f"Error: no s<NN>.npz files found in {signals_dir}", err=True)
        raise typer.Exit(code=1)

    rows: list[dict[str, object]] = []
    for path in npz_files:
        if path.is_symlink():
            typer.echo(f"Error: refusing symlink signal archive: {path}", err=True)
            raise typer.Exit(code=1)
        rows.append(_audit_subject_file(path, max_subject_idx=max_subject_idx))

    payload = {
        "signals_dir": str(signals_dir.resolve()),
        "max_subject_idx": max_subject_idx,
        "subject_count": len(rows),
        "subjects": rows,
    }
    if output_format == "json":
        typer.echo(json.dumps(payload, indent=2))
        return

    console = Console()
    table = Table(title=f"DEAP EDA Polarity Audit (max_subject_idx={max_subject_idx})")
    table.add_column("Subject")
    table.add_column("Geneva")
    table.add_column("Std", justify="right")
    table.add_column("Diff Skew", justify="right")
    table.add_column("p95 / |p05|", justify="right")
    table.add_column("Inferred Polarity")
    for row in rows:
        raw_std = row["std"]
        raw_skew = row["diff_skew"]
        raw_ratio = row["tail_ratio_pos_over_neg"]
        std_val = (
            float(raw_std)
            if isinstance(raw_std, (int, float)) and not isinstance(raw_std, bool)
            else 0.0
        )
        skew_val = (
            float(raw_skew)
            if isinstance(raw_skew, (int, float)) and not isinstance(raw_skew, bool)
            else 0.0
        )
        ratio_val = (
            float(raw_ratio)
            if isinstance(raw_ratio, (int, float)) and not isinstance(raw_ratio, bool)
            else 0.0
        )
        table.add_row(
            str(row["subject_id"]),
            "yes" if row["in_geneva_range"] else "no",
            f"{std_val:.3g}",
            f"{skew_val:.3f}",
            f"{ratio_val:.3f}",
            str(row["inferred_polarity"]),
        )
    console.print(table)


if __name__ == "__main__":
    app()
