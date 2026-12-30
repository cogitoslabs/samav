"""Non-recursively trim truncated OpenNeuro DENS (ds003751) .set/.fdt/events.tsv files.

OpenNeuro ds003751 (v1.0.0-v1.0.6) ships 31/40 subjects with truncated .fdt buffers.
This script aligns each recoverable subject's .set header, .fdt byte length, and
_events.tsv rows to the physically present complete float32 frames (avail_t), and
optionally removes stimulus trials that appear in fewer than --min-subjects-per-stimulus
subjects (required by SAMAV's LOSO concordance verifier).

Uses atomic temp-file replacement (os.replace) so hard-linked cache inodes are never
mutated in place.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat, savemat

from samav.config.loader import ConfigLoadRequest, load_config
from samav.data.adapters.dens import _canonical_event_stem, _parse_beh_tsv

_CHUNK_BYTES = 4 * 1024 * 1024


def _trim_file_atomic(src: Path, target_bytes: int) -> None:
    tmp = src.with_name(f"{src.name}.recover.tmp")
    try:
        with src.open("rb") as fin, tmp.open("wb") as fout:
            remaining = target_bytes
            while remaining > 0:
                chunk = fin.read(min(_CHUNK_BYTES, remaining))
                if not chunk:
                    msg = f"Unexpected EOF while trimming {src} to {target_bytes} bytes"
                    raise RuntimeError(msg)
                fout.write(chunk)
                remaining -= len(chunk)
        os.replace(tmp, src)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _rewrite_set_atomic(set_path: Path, avail_t: int) -> tuple[int, int]:
    mat = loadmat(str(set_path), squeeze_me=False, struct_as_record=True)
    if "EEG" not in mat:
        msg = f"Unexpected .set structure (missing 'EEG' key) in {set_path}"
        raise RuntimeError(msg)
    eeg = mat["EEG"][0, 0]
    srate = float(eeg["srate"].item())
    eeg["pnts"] = np.array([[avail_t]], dtype=eeg["pnts"].dtype)
    eeg["xmax"] = np.array([[(avail_t - 1) / srate]], dtype=np.float64)
    if "times" in eeg.dtype.names and eeg["times"].size > avail_t:
        eeg["times"] = eeg["times"][:, :avail_t]

    ev_kept = 0
    ev_orig = 0
    if "event" in eeg.dtype.names and eeg["event"].size > 0:
        ev = eeg["event"]
        ev_orig = int(ev.shape[1])
        keep_mask = [float(ev[0, i]["latency"].item()) <= float(avail_t) for i in range(ev_orig)]
        eeg["event"] = ev[:, keep_mask]
        ev_kept = int(sum(keep_mask))

    if "urevent" in eeg.dtype.names and eeg["urevent"].size > 0:
        uev = eeg["urevent"]
        u_orig = int(uev.shape[1])
        u_mask = [float(uev[0, i]["latency"].item()) <= float(avail_t) for i in range(u_orig)]
        eeg["urevent"] = uev[:, u_mask]

    tmp = set_path.with_name(f"{set_path.name}.recover.tmp")
    try:
        savemat(str(tmp), {"EEG": mat["EEG"]}, do_compression=False)
        os.replace(tmp, set_path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return ev_kept, ev_orig


def _rewrite_events_tsv_atomic(
    events_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    tmp = events_path.with_name(f"{events_path.name}.recover.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, events_path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _inspect_subject_header(set_path: Path) -> tuple[int, int]:
    mat = loadmat(str(set_path), squeeze_me=False, struct_as_record=True)
    if "EEG" not in mat:
        msg = f"Unexpected .set structure (missing 'EEG' key) in {set_path}"
        raise RuntimeError(msg)
    eeg = mat["EEG"][0, 0]
    return int(eeg["nbchan"].item()), int(eeg["pnts"].item())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/dens"),
        help="Path to raw DENS BIDS directory.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("configs"),
        help="Path to Hydra configs directory.",
    )
    parser.add_argument(
        "--min-subjects-per-stimulus",
        type=int,
        default=2,
        help="Drop aligned stimulus trials appearing in fewer than this many subjects.",
    )
    parser.add_argument(
        "--drop-trial",
        action="append",
        default=[],
        help="Explicitly drop a trial as <bids_subject_id>:<stimulus_stem> (repeatable).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write a JSON recovery summary.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report planned changes without modifying any files.",
    )
    args = parser.parse_args()

    cfg = load_config(
        ConfigLoadRequest(config_dir=args.config_dir, overrides=("dataset=dens",))
    ).dataset
    if cfg is None:
        print("ERROR: dataset=dens config did not resolve a DatasetConfig", file=sys.stderr)
        return 1
    raw_dir: Path = args.raw_dir
    if not raw_dir.is_dir():
        print(f"ERROR: raw_dir not found: {raw_dir}", file=sys.stderr)
        return 1

    raw_sr = cfg.raw_sample_rate_hz or cfg.sample_rate_hz
    trial_raw_samples = cfg.trial_sec * raw_sr
    min_rest_samples = math.ceil((cfg.resting_baseline_min_sec or 0.0) * raw_sr)
    configured_excluded = set(cfg.excluded_subjects)
    explicit_drops: set[tuple[str, str]] = set()
    for spec in args.drop_trial:
        if ":" not in spec:
            print(
                f"ERROR: invalid --drop-trial value {spec!r} (expected subject:stem)",
                file=sys.stderr,
            )
            return 1
        sub_id, stem = spec.split(":", 1)
        explicit_drops.add((sub_id.strip(), stem.strip()))

    subjects_info: dict[str, dict[str, Any]] = {}
    unrecoverable: dict[str, str] = {}
    stim_subjects: Counter[str] = Counter()

    for sub in sorted(raw_dir.glob("sub-*")):
        if not sub.is_dir() or sub.name in configured_excluded:
            continue
        sid = sub.name
        eeg_dir = sub / "eeg"
        beh_dir = sub / "beh"
        set_matches = list(eeg_dir.glob("*.set")) if eeg_dir.is_dir() else []
        fdt_matches = list(eeg_dir.glob("*.fdt")) if eeg_dir.is_dir() else []
        ev_matches = list(eeg_dir.glob("*events.tsv")) if eeg_dir.is_dir() else []
        beh_matches = list(beh_dir.glob("*beh.tsv")) if beh_dir.is_dir() else []
        if not (set_matches and fdt_matches and ev_matches and beh_matches):
            unrecoverable[sid] = "missing_required_files"
            continue

        set_path, fdt_path, ev_path, beh_path = (
            set_matches[0],
            fdt_matches[0],
            ev_matches[0],
            beh_matches[0],
        )
        n_ch, orig_pnts = _inspect_subject_header(set_path)
        fdt_bytes = fdt_path.stat().st_size
        avail_t = min(orig_pnts, fdt_bytes // (n_ch * 4))
        target_fdt_bytes = avail_t * n_ch * 4
        needs_signal_trim = (avail_t != orig_pnts) or (fdt_bytes != target_fdt_bytes)

        ratings = _parse_beh_tsv(beh_path, cfg)
        with ev_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = list(reader.fieldnames or [])
            all_rows = list(reader)

        kept_rows: list[dict[str, str]] = []
        base_s: int | None = None
        base_e: int | None = None
        seen_stems: set[str] = set()
        aligned_stems: list[str] = []

        for row in all_rows:
            onset = round(float(row["onset"]))
            if not (0 <= onset < avail_t):
                continue
            kept_rows.append(row)
            tt = row["trial_type"].strip().lower()
            if tt == "base" and base_s is None:
                base_s = onset
            elif tt == "bend" and base_e is None:
                base_e = onset
            elif tt == "stm":
                if onset + trial_raw_samples > avail_t:
                    continue
                stem = _canonical_event_stem(row.get("label", ""))
                if (sid, stem) in explicit_drops:
                    kept_rows.pop()
                    continue
                if stem in ratings and stem not in seen_stems:
                    seen_stems.add(stem)
                    aligned_stems.append(stem)

        if (
            base_s is None
            or base_e is None
            or base_e <= base_s
            or (base_e - base_s) < min_rest_samples
        ):
            unrecoverable[sid] = f"invalid_or_truncated_baseline(avail_t={avail_t})"
            continue
        if not aligned_stems:
            unrecoverable[sid] = f"no_complete_trials(avail_t={avail_t})"
            continue

        for stem in aligned_stems:
            stim_subjects[stem] += 1

        subjects_info[sid] = {
            "set_path": set_path,
            "fdt_path": fdt_path,
            "ev_path": ev_path,
            "n_ch": n_ch,
            "orig_pnts": orig_pnts,
            "avail_t": avail_t,
            "orig_fdt_bytes": fdt_bytes,
            "target_fdt_bytes": target_fdt_bytes,
            "needs_signal_trim": needs_signal_trim,
            "fieldnames": fieldnames,
            "orig_ev_rows": len(all_rows),
            "kept_rows": kept_rows,
            "aligned_stems": aligned_stems,
        }

    # Drop stimulus trials appearing in fewer than min_subjects_per_stimulus subjects.
    rare_stems = {
        stem for stem, count in stim_subjects.items() if count < args.min_subjects_per_stimulus
    }
    dropped_rare: list[dict[str, str]] = []
    final_subjects: dict[str, dict[str, Any]] = {}
    final_stim_subjects: Counter[str] = Counter()

    for sid, info in sorted(subjects_info.items()):
        filtered_rows = []
        for row in info["kept_rows"]:
            if row["trial_type"].strip().lower() == "stm":
                stem = _canonical_event_stem(row.get("label", ""))
                if stem in rare_stems:
                    dropped_rare.append(
                        {"subject": sid, "stimulus_stem": stem, "label": row.get("label", "")}
                    )
                    continue
            filtered_rows.append(row)
        final_stems = [s for s in info["aligned_stems"] if s not in rare_stems]
        if not final_stems:
            unrecoverable[sid] = "no_trials_after_rare_stimulus_filter"
            continue
        info["final_rows"] = filtered_rows
        info["final_stems"] = final_stems
        info["needs_events_rewrite"] = len(filtered_rows) != info["orig_ev_rows"]
        final_subjects[sid] = info
        for s in final_stems:
            final_stim_subjects[s] += 1

    actions: list[dict[str, Any]] = []
    for sid, info in sorted(final_subjects.items()):
        if not (info["needs_signal_trim"] or info["needs_events_rewrite"]):
            continue
        action: dict[str, Any] = {
            "subject": sid,
            "orig_pnts": info["orig_pnts"],
            "avail_t": info["avail_t"],
            "orig_fdt_bytes": info["orig_fdt_bytes"],
            "target_fdt_bytes": info["target_fdt_bytes"],
            "orig_events_rows": info["orig_ev_rows"],
            "kept_events_rows": len(info["final_rows"]),
            "trials": len(info["final_stems"]),
        }
        if not args.dry_run:
            if info["needs_signal_trim"]:
                _trim_file_atomic(info["fdt_path"], info["target_fdt_bytes"])
                ev_kept, ev_orig = _rewrite_set_atomic(info["set_path"], info["avail_t"])
                action["set_events_kept"] = f"{ev_kept}/{ev_orig}"
            if info["needs_events_rewrite"]:
                _rewrite_events_tsv_atomic(info["ev_path"], info["fieldnames"], info["final_rows"])
        actions.append(action)

    trial_counts = [len(info["final_stems"]) for info in final_subjects.values()]
    summary = {
        "dry_run": args.dry_run,
        "retained_subjects": len(final_subjects),
        "unrecoverable_subjects": dict(sorted(unrecoverable.items())),
        "excluded_subjects_combined": sorted(configured_excluded | set(unrecoverable.keys())),
        "min_trials_per_subject": min(trial_counts) if trial_counts else 0,
        "max_trials_per_subject": max(trial_counts) if trial_counts else 0,
        "total_trials": sum(trial_counts),
        "expected_windows": sum(trial_counts) * 4,
        "unique_stimuli": len(final_stim_subjects),
        "min_subjects_per_stimulus": (
            min(final_stim_subjects.values()) if final_stim_subjects else 0
        ),
        "dropped_rare_trials": dropped_rare,
        "modified_subjects_count": len(actions),
        "modified_subjects": actions,
    }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
