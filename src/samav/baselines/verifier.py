"""Read-only verification of frozen classical baseline OOF predictions and summary metrics."""

import math
from collections import defaultdict
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from samav.baselines.schemas import (
    BASELINE_MODELS,
    BASELINE_PROTOCOLS,
    BASELINE_TARGETS,
    OOF_COLUMNS,
    BaselineSummary,
    BaselineVerificationResult,
    SubjectModelScore,
)
from samav.baselines.trainer import target_label_from_manifest_row
from samav.config.schema import (
    BaselineModelName,
    BaselinesConfig,
    BaselineTarget,
    SplitProtocol,
    SplitsConfig,
)
from samav.data.verifier import check_dvc_status
from samav.errors import BaselineError, LeakageError
from samav.splits.verifier import (
    MANIFEST_VERIFY_COLUMNS,
    compute_file_sha256,
    compute_split_sha256,
    load_manifest_for_splits,
)

OOF_FILENAME: Final[str] = "oof_predictions.parquet"
BASELINE_SUMMARY_FILENAME: Final[str] = "baseline_summary.json"
_EMPTY_SHA256: Final[str] = "0" * 64
_METRIC_ATOL: Final[float] = 1e-9

OOF_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("fold_id", pa.int64(), nullable=False),
        pa.field("window_id", pa.int64(), nullable=False),
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("y_true", pa.int64(), nullable=False),
        pa.field("y_prob", pa.float64(), nullable=False),
        pa.field("y_pred", pa.int64(), nullable=False),
    ]
)


def _check_regular_file(path: Path, *, max_bytes: int, label: str) -> str | None:
    if path.is_symlink():
        return f"Refusing symlink {label}: {path}"
    if not path.is_file():
        return f"Missing {label}: {path}"
    size = path.stat().st_size
    if size > max_bytes:
        return f"{label} ({size} bytes) exceeds max allowed ({max_bytes} bytes)"
    return None


def _load_oof_table(oof_path: Path, *, max_bytes: int) -> tuple[pa.Table | None, str | None]:
    err = _check_regular_file(oof_path, max_bytes=max_bytes, label=OOF_FILENAME)
    if err is not None:
        return None, err
    try:
        table = pq.read_table(oof_path)
    except (OSError, pa.ArrowInvalid) as exc:
        return None, f"Failed to read {OOF_FILENAME}: {exc}"
    if tuple(table.column_names) != OOF_COLUMNS:
        return None, f"{OOF_FILENAME} columns {tuple(table.column_names)} != expected {OOF_COLUMNS}"
    for col in OOF_COLUMNS:
        if table.column(col).null_count > 0:
            return None, f"{OOF_FILENAME} column {col!r} contains null values"
    return table, None


def verify_baselines_dir(
    processed_dir: Path,
    splits_dir: Path,
    baselines_dir: Path,
    baselines_cfg: BaselinesConfig,
    splits_cfg: SplitsConfig,
    *,
    dataset: str,
    is_synthetic: bool,
    check_dvc: bool = True,
) -> BaselineVerificationResult:
    """Verify baseline_summary.json, oof_predictions.parquet, and split/manifest alignment."""
    errors: list[str] = []
    warnings: list[str] = []

    if baselines_dir.is_symlink():
        errors.append(f"Refusing symlink baselines_dir: {baselines_dir}")
        return BaselineVerificationResult(
            dataset=dataset,
            is_synthetic=is_synthetic,
            passed=False,
            oof_sha256=_EMPTY_SHA256,
            entry_count=0,
            oof_row_count=0,
            dvc_status="skipped",
            errors=tuple(errors),
        )

    summary_path = baselines_dir / BASELINE_SUMMARY_FILENAME
    oof_path = baselines_dir / OOF_FILENAME

    sum_err = _check_regular_file(
        summary_path,
        max_bytes=baselines_cfg.max_summary_json_bytes,
        label=BASELINE_SUMMARY_FILENAME,
    )
    if sum_err is not None:
        errors.append(sum_err)

    oof_table, oof_err = _load_oof_table(oof_path, max_bytes=baselines_cfg.max_artifact_file_bytes)
    if oof_err is not None:
        errors.append(oof_err)

    summary: BaselineSummary | None = None
    if sum_err is None:
        try:
            summary = BaselineSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            errors.append(f"Invalid {BASELINE_SUMMARY_FILENAME}: {exc}")

    oof_sha256 = (
        compute_file_sha256(oof_path)
        if oof_table is not None and not oof_path.is_symlink()
        else _EMPTY_SHA256
    )

    if summary is not None:
        if summary.dataset != dataset:
            errors.append(f"Summary dataset {summary.dataset!r} != {dataset!r}")
        if summary.is_synthetic != is_synthetic:
            errors.append(f"Summary is_synthetic {summary.is_synthetic} != {is_synthetic}")
        if oof_table is not None and summary.oof_sha256 != oof_sha256:
            errors.append(f"oof_sha256 mismatch: summary={summary.oof_sha256}, actual={oof_sha256}")

    manifest_map: dict[int, tuple[str, int, int, str]] = {}
    if not errors:
        try:
            manifest_table, manifest_sha = load_manifest_for_splits(
                processed_dir,
                columns=MANIFEST_VERIFY_COLUMNS,
                max_manifest_bytes=splits_cfg.max_manifest_bytes,
            )
            if summary is not None and summary.manifest_sha256 != manifest_sha:
                errors.append(
                    f"manifest_sha256 mismatch: summary={summary.manifest_sha256}, "
                    f"actual={manifest_sha}"
                )
            wids = manifest_table.column("window_id").to_pylist()
            subs = manifest_table.column("subject_id").to_pylist()
            vals = manifest_table.column("valence_bin").to_pylist()
            aros = manifest_table.column("arousal_bin").to_pylist()
            quads = manifest_table.column("quadrant").to_pylist()
            for wid, sub, val, aro, quad in zip(wids, subs, vals, aros, quads, strict=True):
                manifest_map[int(wid)] = (str(sub), int(val), int(aro), str(quad))
        except LeakageError as exc:
            errors.append(f"Manifest validation failed: {exc}")

    expected_test_pairs: dict[SplitProtocol, set[tuple[int, int]]] = {}
    if not errors:
        for proto in BASELINE_PROTOCOLS:
            split_path = splits_dir / f"{proto}.parquet"
            sp_err = _check_regular_file(
                split_path,
                max_bytes=splits_cfg.max_split_parquet_bytes,
                label=f"{proto}.parquet",
            )
            if sp_err is not None:
                errors.append(sp_err)
                continue
            split_tbl = pq.read_table(split_path)
            live_split_sha = compute_split_sha256(split_tbl)
            if (
                summary is not None
                and summary.split_sha256_by_protocol.get(proto) != live_split_sha
            ):
                errors.append(
                    f"Split SHA-256 mismatch for {proto}: "
                    f"summary={summary.split_sha256_by_protocol.get(proto)}, live={live_split_sha}"
                )
            fids = split_tbl.column("fold_id").to_pylist()
            swids = split_tbl.column("window_id").to_pylist()
            sroles = split_tbl.column("role").to_pylist()
            expected_test_pairs[proto] = {
                (int(fid), int(wid))
                for fid, wid, role in zip(fids, swids, sroles, strict=True)
                if role == "test"
            }

    if not errors and oof_table is not None and summary is not None:
        _verify_oof_rows_and_metrics(
            oof_table=oof_table,
            summary=summary,
            manifest_map=manifest_map,
            expected_test_pairs=expected_test_pairs,
            errors=errors,
        )

    if check_dvc and not is_synthetic:
        dvc_status, _dvc_detail = check_dvc_status(
            baselines_dir,
            timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
        )
    else:
        dvc_status = "skipped"

    passed = len(errors) == 0 and (summary is not None and summary.passed)
    return BaselineVerificationResult(
        dataset=dataset,
        is_synthetic=is_synthetic,
        passed=passed,
        oof_sha256=oof_sha256,
        entry_count=len(summary.entries) if summary is not None else 0,
        oof_row_count=oof_table.num_rows if oof_table is not None else 0,
        dvc_status=dvc_status,
        summary=summary,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _verify_oof_rows_and_metrics(
    *,
    oof_table: pa.Table,
    summary: BaselineSummary,
    manifest_map: dict[int, tuple[str, int, int, str]],
    expected_test_pairs: dict[SplitProtocol, set[tuple[int, int]]],
    errors: list[str],
) -> None:
    """Validate OOF row uniqueness, alignment with splits/manifest, and exact metric parity."""
    protocols = oof_table.column("protocol").to_pylist()
    models = oof_table.column("model_name").to_pylist()
    targets = oof_table.column("target").to_pylist()
    fold_ids = oof_table.column("fold_id").to_pylist()
    window_ids = oof_table.column("window_id").to_pylist()
    subject_ids = oof_table.column("subject_id").to_pylist()
    y_trues = oof_table.column("y_true").to_pylist()
    y_probs = oof_table.column("y_prob").to_pylist()
    y_preds = oof_table.column("y_pred").to_pylist()

    grouped: dict[
        tuple[SplitProtocol, BaselineModelName, BaselineTarget],
        list[tuple[int, int, int, float, int]],
    ] = defaultdict(list)
    seen_keys: set[tuple[str, str, str, int, int]] = set()

    for proto, model, tgt, fid_raw, wid_raw, sub, yt_raw, yp_raw, ypred_raw in zip(
        protocols,
        models,
        targets,
        fold_ids,
        window_ids,
        subject_ids,
        y_trues,
        y_probs,
        y_preds,
        strict=True,
    ):
        if (
            proto not in BASELINE_PROTOCOLS
            or model not in BASELINE_MODELS
            or tgt not in BASELINE_TARGETS
        ):
            errors.append(f"Invalid OOF key ({proto}, {model}, {tgt})")
            return
        fid = int(fid_raw)
        wid = int(wid_raw)
        key = (proto, model, tgt, fid, wid)
        if key in seen_keys:
            errors.append(f"Duplicate OOF key {key}")
            return
        seen_keys.add(key)

        yp = float(yp_raw)
        if not math.isfinite(yp) or yp < 0.0 or yp > 1.0:
            errors.append(f"Invalid y_prob {yp} at {key}")
            return
        yt = int(yt_raw)
        ypred = int(ypred_raw)
        expected_pred = 1 if yp >= 0.5 else 0
        if ypred != expected_pred:
            errors.append(f"y_pred {ypred} != expected {expected_pred} for y_prob={yp} at {key}")
            return

        if wid not in manifest_map:
            errors.append(f"OOF window_id {wid} missing from manifest.parquet")
            return
        m_sub, m_val, m_aro, m_quad = manifest_map[wid]
        if sub != m_sub:
            errors.append(f"OOF subject_id {sub!r} != manifest {m_sub!r} at window_id={wid}")
            return
        expected_y = target_label_from_manifest_row(tgt, m_val, m_aro, m_quad)
        if yt != expected_y:
            errors.append(f"OOF y_true {yt} != manifest label {expected_y} at {key}")
            return

        grouped[(proto, model, tgt)].append((fid, wid, yt, yp, ypred))

    expected_combos = {
        (p, m, t) for p in BASELINE_PROTOCOLS for m in BASELINE_MODELS for t in BASELINE_TARGETS
    }
    if set(grouped.keys()) != expected_combos:
        missing = sorted(expected_combos - set(grouped.keys()))
        errors.append(f"OOF predictions missing combinations: {missing[:5]}")
        return

    entry_map = {(e.protocol, e.model_name, e.target): e for e in summary.entries}
    if set(entry_map.keys()) != expected_combos or len(summary.entries) != len(expected_combos):
        errors.append(
            f"Summary entries must contain exact 27 combinations, got {len(summary.entries)}"
        )
        return

    for combo in sorted(expected_combos):
        proto, _model, _tgt = combo
        rows = grouped[combo]
        actual_pairs = {(r[0], r[1]) for r in rows}
        if actual_pairs != expected_test_pairs[proto]:
            errors.append(
                f"OOF (fold_id, window_id) mismatch against {proto}.parquet test rows for {combo}"
            )
            return

        y_t = np.array([r[2] for r in rows], dtype=np.int64)
        y_p = np.array([r[3] for r in rows], dtype=np.float64)
        y_pr = np.array([r[4] for r in rows], dtype=np.int64)
        if np.unique(y_t).size < 2:
            errors.append(f"Pooled OOF y_true has only 1 class for {combo}")
            return

        entry = entry_map[combo]
        bal_acc = float(balanced_accuracy_score(y_t, y_pr))
        mf1 = float(f1_score(y_t, y_pr, average="macro", zero_division=0))
        auc = float(roc_auc_score(y_t, y_p))
        cm = confusion_matrix(y_t, y_pr, labels=[0, 1])

        if (
            abs(entry.balanced_accuracy - bal_acc) > _METRIC_ATOL
            or abs(entry.macro_f1 - mf1) > _METRIC_ATOL
            or abs(entry.auroc - auc) > _METRIC_ATOL
            or entry.confusion_matrix.tn != int(cm[0, 0])
            or entry.confusion_matrix.fp != int(cm[0, 1])
            or entry.confusion_matrix.fn != int(cm[1, 0])
            or entry.confusion_matrix.tp != int(cm[1, 1])
        ):
            errors.append(f"Summary metrics do not match recomputed OOF metrics for {combo}")
            return


def compute_per_subject_scores(
    oof_path: Path,
    *,
    protocol: SplitProtocol,
    target: BaselineTarget,
    max_bytes: int,
) -> list[SubjectModelScore]:
    """Compute per-subject Balanced Accuracy (with single-class fallback) for UI boxplots."""
    table, err = _load_oof_table(oof_path, max_bytes=max_bytes)
    if err is not None or table is None:
        raise BaselineError(err or f"Unable to load {oof_path}")

    filtered = table.filter(
        pa.compute.and_(
            pa.compute.equal(table["protocol"], protocol),
            pa.compute.equal(table["target"], target),
        )
    )
    models = filtered.column("model_name").to_pylist()
    subjects = filtered.column("subject_id").to_pylist()
    y_trues = filtered.column("y_true").to_pylist()
    y_preds = filtered.column("y_pred").to_pylist()

    grouped: dict[tuple[BaselineModelName, str], list[tuple[int, int]]] = defaultdict(list)
    for model, sub, yt, ypred in zip(models, subjects, y_trues, y_preds, strict=True):
        if model in BASELINE_MODELS:
            grouped[(model, str(sub))].append((int(yt), int(ypred)))

    scores: list[SubjectModelScore] = []
    for (model_name, subject_id), pairs in sorted(grouped.items()):
        yt_arr = np.array([p[0] for p in pairs], dtype=np.int64)
        yp_arr = np.array([p[1] for p in pairs], dtype=np.int64)
        if np.unique(yt_arr).size < 2:
            score = float(np.mean(yp_arr == yt_arr))
            single_class = True
        else:
            score = float(balanced_accuracy_score(yt_arr, yp_arr))
            single_class = False
        scores.append(
            SubjectModelScore(
                protocol=protocol,
                target=target,
                model_name=model_name,
                subject_id=subject_id,
                n_samples=len(pairs),
                balanced_accuracy=score,
                single_class=single_class,
            )
        )
    return scores
