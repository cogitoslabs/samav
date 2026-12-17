"""Orchestrated Track A vs. Track B leakage audit pipeline and read-only verifier."""

import os
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from samav.audit.leaky_split import generate_leaky_track_a_split
from samav.audit.probe import PROBE_MANIFEST_COLUMNS, evaluate_track_probe, extract_probe_dataset
from samav.audit.schemas import (
    AuditVerificationResult,
    TargetTrackComparison,
    TrackABReport,
)
from samav.config.schema import SAFE_IDENTIFIER_PATTERN, AuditConfig, SamavConfig, SplitsConfig
from samav.data.verifier import utc_now_iso
from samav.errors import AuditError, LeakageError, SplitGenerationError
from samav.splits.pipeline import resolve_split_roots, resolve_splits_config
from samav.splits.schemas import SPLIT_COLUMNS
from samav.splits.verifier import (
    assert_no_leakage,
    compute_split_sha256,
    load_manifest_for_splits,
)
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

_LEAK_MESSAGE_MARKERS: tuple[str, ...] = (
    "trial integrity violated",
    "leak",
    "duplicate window_id",
)


class AuditPipelineRequest(BaseModel):
    """Validated inputs for running the Track A vs. Track B leakage audit pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    data_dir: Path | None = None
    processed_dir: Path | None = None
    splits_dir: Path | None = None
    audits_dir: Path | None = None
    synthetic: bool = False
    skip_cloud: bool = False
    dry_run: bool = False


class AuditPipelineResult(BaseModel):
    """Structured result returned by run_track_ab_audit_pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    processed_dir: Path
    splits_dir: Path
    audits_dir: Path
    report_path: Path
    report: TrackABReport | None = None
    dry_run: bool = False
    mlflow_run_id: str | None = None


def resolve_audit_config(config: SamavConfig) -> AuditConfig:
    """Resolve required AuditConfig from SamavConfig."""
    if config.audit is None:
        msg = "SamavConfig.audit is required for leakage audit execution"
        raise AuditError(msg)
    return config.audit


def _resolve_splits_cfg(config: SamavConfig) -> SplitsConfig:
    try:
        return resolve_splits_config(config)
    except SplitGenerationError as exc:
        raise AuditError(str(exc)) from exc


def resolve_audit_roots(
    *,
    config: SamavConfig,
    dataset: str,
    synthetic: bool,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    audits_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve canonical processed_dir, splits_dir, and audits_dir for real or synthetic scope."""
    audit_cfg = resolve_audit_config(config)
    splits_cfg = _resolve_splits_cfg(config)
    resolved_processed, resolved_splits = resolve_split_roots(
        config=config,
        splits_cfg=splits_cfg,
        dataset=dataset,
        synthetic=synthetic,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
    )
    if audits_dir is not None:
        resolved_audits = audits_dir
    else:
        base_data_dir = data_dir if data_dir is not None else config.paths.data_dir
        subdir = audit_cfg.synthetic_audits_subdir if synthetic else audit_cfg.audits_subdir
        resolved_audits = base_data_dir / subdir / dataset
    return resolved_processed, resolved_splits, resolved_audits


def _reject_symlink(path: Path, *, label: str) -> None:
    if path.is_symlink():
        msg = f"Refusing symlink {label}: {path}"
        raise AuditError(msg)


def _effective_max_manifest_bytes(config: SamavConfig, splits_cfg: SplitsConfig) -> int:
    if config.dataset is not None:
        return config.dataset.max_manifest_bytes
    return splits_cfg.max_manifest_bytes


def _validate_track_b_table(track_b_table: pa.Table, manifest_table: pa.Table) -> int:
    missing_cols = [col for col in SPLIT_COLUMNS if col not in track_b_table.column_names]
    if missing_cols:
        msg = f"bi_disjoint.parquet missing required columns: {missing_cols}"
        raise AuditError(msg)
    for col in SPLIT_COLUMNS:
        if track_b_table.column(col).null_count > 0:
            msg = f"bi_disjoint.parquet column {col!r} contains null values"
            raise AuditError(msg)
    if track_b_table.num_rows == 0:
        msg = "bi_disjoint.parquet is empty"
        raise AuditError(msg)

    manifest_wids = {int(w) for w in manifest_table.column("window_id").to_pylist()}
    fold_ids = track_b_table.column("fold_id").to_pylist()
    window_ids = track_b_table.column("window_id").to_pylist()
    roles = track_b_table.column("role").to_pylist()

    fold_roles: dict[int, set[str]] = defaultdict(set)
    for fold_id, wid, role in zip(fold_ids, window_ids, roles, strict=True):
        w_int = int(wid)
        if w_int not in manifest_wids:
            msg = f"bi_disjoint.parquet references unknown window_id {w_int}"
            raise AuditError(msg)
        fold_roles[int(fold_id)].add(str(role))

    has_train_and_test = any("train" in rset and "test" in rset for rset in fold_roles.values())
    if not has_train_and_test:
        msg = "bi_disjoint.parquet has no fold with both non-empty train and test roles"
        raise AuditError(msg)

    return len(fold_roles)


def _atomic_write_json(target_path: Path, payload: str, *, max_bytes: int) -> None:
    encoded = payload.encode("utf-8")
    if len(encoded) > max_bytes:
        msg = (
            f"Serialized report ({len(encoded)} bytes) exceeds max_report_json_bytes ({max_bytes})"
        )
        raise AuditError(msg)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(encoded)
        os.replace(tmp_path, target_path)
    finally:
        with suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()


def _log_audit_to_mlflow(
    config: SamavConfig,
    audit_cfg: AuditConfig,
    report: TrackABReport,
    report_path: Path,
    *,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    if config.tracking is None:
        return None
    audit_tracking = config.tracking.model_copy(
        update={"experiment_name": audit_cfg.mlflow_experiment_name}
    )
    tags: dict[str, str] = {
        "story_id": "P1-S05",
        "dataset": report.dataset,
        "bi_disjoint_split_sha256": report.bi_disjoint_split_sha256,
        "manifest_sha256": report.manifest_sha256,
        "passed": str(report.passed).lower(),
    }
    request = TrackedRunRequest(
        config=config,
        tracking=audit_tracking,
        run_name=f"audit-track-ab-{report.dataset}",
        tags=tags,
    )
    metrics: dict[str, float] = {
        "track_a_valence_accuracy": report.valence.track_a.accuracy,
        "track_a_valence_macro_f1": report.valence.track_a.macro_f1,
        "track_a_valence_auroc": report.valence.track_a.auroc,
        "track_b_valence_accuracy": report.valence.track_b.accuracy,
        "track_b_valence_macro_f1": report.valence.track_b.macro_f1,
        "track_b_valence_auroc": report.valence.track_b.auroc,
        "track_a_arousal_accuracy": report.arousal.track_a.accuracy,
        "track_a_arousal_macro_f1": report.arousal.track_a.macro_f1,
        "track_a_arousal_auroc": report.arousal.track_a.auroc,
        "track_b_arousal_accuracy": report.arousal.track_b.accuracy,
        "track_b_arousal_macro_f1": report.arousal.track_b.macro_f1,
        "track_b_arousal_auroc": report.arousal.track_b.auroc,
        "delta_accuracy_valence": report.delta_accuracy_valence,
        "delta_auroc_valence": report.delta_auroc_valence,
        "delta_accuracy_arousal": report.delta_accuracy_arousal,
        "delta_auroc_arousal": report.delta_auroc_arousal,
    }
    with mlflow_run(request, backend=tracking_backend) as ctx:
        ctx.log_metrics(metrics)
        ctx.log_artifact(report_path, artifact_path="audit")
        return ctx.summary.run_id


def run_track_ab_audit_pipeline(
    request: AuditPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
    clock: Callable[[], str] | None = None,
) -> AuditPipelineResult:
    """Execute Track A vs. Track B leakage gate + CPU probe audit and persist report."""
    audit_cfg = resolve_audit_config(request.config)
    splits_cfg = _resolve_splits_cfg(request.config)
    processed_dir, splits_dir, audits_dir = resolve_audit_roots(
        config=request.config,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        audits_dir=request.audits_dir,
    )
    report_path = audits_dir / "track_ab_report.json"
    bi_disjoint_path = splits_dir / "bi_disjoint.parquet"

    _reject_symlink(processed_dir, label="processed_dir")
    _reject_symlink(splits_dir, label="splits_dir")
    _reject_symlink(audits_dir, label="audits_dir")
    _reject_symlink(bi_disjoint_path, label="bi_disjoint.parquet")

    warnings: list[str] = []
    lock_path = audits_dir.parent / f".{request.dataset}.audit.lock"
    with pipeline_lock(
        lock_path,
        timeout_seconds=audit_cfg.lock_timeout_seconds,
        stale_ttl_seconds=audit_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
        error_cls=AuditError,
    ):
        try:
            manifest_table, manifest_sha256 = load_manifest_for_splits(
                processed_dir,
                columns=PROBE_MANIFEST_COLUMNS,
                max_manifest_bytes=_effective_max_manifest_bytes(request.config, splits_cfg),
            )
        except LeakageError as exc:
            raise AuditError(str(exc)) from exc

        if not bi_disjoint_path.is_file():
            msg = f"Missing bi_disjoint.parquet at {bi_disjoint_path}"
            raise AuditError(msg)
        file_bytes = bi_disjoint_path.stat().st_size
        if file_bytes > splits_cfg.max_split_parquet_bytes:
            msg = (
                f"bi_disjoint.parquet ({file_bytes} bytes) exceeds "
                f"max_split_parquet_bytes ({splits_cfg.max_split_parquet_bytes})"
            )
            raise AuditError(msg)
        try:
            track_b_table = pq.read_table(bi_disjoint_path)
        except (OSError, pa.ArrowException, ValueError) as exc:
            msg = f"Failed reading bi_disjoint.parquet at {bi_disjoint_path}: {exc}"
            raise AuditError(msg) from exc

        track_b_num_folds = _validate_track_b_table(track_b_table, manifest_table)

        if request.dry_run:
            return AuditPipelineResult(
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                audits_dir=audits_dir,
                report_path=report_path,
                report=None,
                dry_run=True,
                mlflow_run_id=None,
            )

        track_a_table = generate_leaky_track_a_split(
            manifest_table,
            num_folds=audit_cfg.track_a_folds,
            seed=audit_cfg.seed,
        )

        errors: list[str] = []

        track_a_gate_caught_leak = False
        track_a_gate_reason: str | None = None
        try:
            assert_no_leakage(
                manifest_table,
                track_a_table,
                "bi_disjoint",
                require_both_classes=False,
            )
        except LeakageError as exc:
            reason = str(exc)
            lowered = reason.lower()
            if not any(marker in lowered for marker in _LEAK_MESSAGE_MARKERS):
                msg = f"Track A failed leakage gate for non-leak structural reason: {reason}"
                raise AuditError(msg) from exc
            track_a_gate_caught_leak = True
            track_a_gate_reason = reason
        else:
            errors.append("Track A (leaky window split) unexpectedly passed assert_no_leakage")

        track_b_gate_passed = False
        track_b_gate_reason: str | None = None
        try:
            summary = assert_no_leakage(
                manifest_table,
                track_b_table,
                "bi_disjoint",
                require_both_classes=splits_cfg.require_both_classes,
                file_bytes=file_bytes,
            )
        except LeakageError as exc:
            track_b_gate_passed = False
            track_b_gate_reason = str(exc)
            bi_disjoint_split_sha256 = compute_split_sha256(track_b_table)
            errors.append(f"Track B failed assert_no_leakage: {track_b_gate_reason}")
        else:
            track_b_gate_passed = True
            track_b_gate_reason = None
            bi_disjoint_split_sha256 = summary.split_sha256
            track_b_num_folds = summary.num_folds

        probe_dataset = extract_probe_dataset(processed_dir, manifest_table, audit_cfg)
        track_a_val = evaluate_track_probe(
            probe_dataset, track_a_table, target="valence_bin", audit_cfg=audit_cfg
        )
        track_b_val = evaluate_track_probe(
            probe_dataset, track_b_table, target="valence_bin", audit_cfg=audit_cfg
        )
        track_a_aro = evaluate_track_probe(
            probe_dataset, track_a_table, target="arousal_bin", audit_cfg=audit_cfg
        )
        track_b_aro = evaluate_track_probe(
            probe_dataset, track_b_table, target="arousal_bin", audit_cfg=audit_cfg
        )

        delta_acc_val = track_a_val.accuracy - track_b_val.accuracy
        delta_auroc_val = track_a_val.auroc - track_b_val.auroc
        delta_acc_aro = track_a_aro.accuracy - track_b_aro.accuracy
        delta_auroc_aro = track_a_aro.auroc - track_b_aro.auroc

        leakage_inflation_detected = (
            delta_acc_val > audit_cfg.min_inflation_delta_acc
            or delta_acc_aro > audit_cfg.min_inflation_delta_acc
        )
        if not leakage_inflation_detected:
            warnings.append(
                "Leakage inflation delta did not exceed "
                f"min_inflation_delta_acc={audit_cfg.min_inflation_delta_acc}"
            )

        passed = (
            track_a_gate_caught_leak
            and track_b_gate_passed
            and leakage_inflation_detected
            and not errors
        )

        timestamp = clock() if clock is not None else utc_now_iso()
        report = TrackABReport(
            dataset=request.dataset,
            is_synthetic=request.synthetic,
            generated_at_utc=timestamp,
            git_sha=get_git_sha(),
            config_hash=hash_config(request.config),
            seed=audit_cfg.seed,
            manifest_sha256=manifest_sha256,
            bi_disjoint_split_sha256=bi_disjoint_split_sha256,
            track_a_num_folds=audit_cfg.track_a_folds,
            track_b_num_folds=track_b_num_folds,
            n_features=probe_dataset.n_features,
            track_a_gate_caught_leak=track_a_gate_caught_leak,
            track_a_gate_reason=track_a_gate_reason,
            track_b_gate_passed=track_b_gate_passed,
            track_b_gate_reason=track_b_gate_reason,
            valence=TargetTrackComparison(track_a=track_a_val, track_b=track_b_val),
            arousal=TargetTrackComparison(track_a=track_a_aro, track_b=track_b_aro),
            delta_accuracy_valence=delta_acc_val,
            delta_auroc_valence=delta_auroc_val,
            delta_accuracy_arousal=delta_acc_aro,
            delta_auroc_arousal=delta_auroc_aro,
            min_inflation_delta_acc=audit_cfg.min_inflation_delta_acc,
            leakage_inflation_detected=leakage_inflation_detected,
            passed=passed,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

        _atomic_write_json(
            report_path,
            report.model_dump_json(indent=2),
            max_bytes=audit_cfg.max_report_json_bytes,
        )

        mlflow_run_id: str | None = None
        if not request.skip_cloud and not request.synthetic and request.config.tracking is not None:
            mlflow_run_id = _log_audit_to_mlflow(
                request.config,
                audit_cfg,
                report,
                report_path,
                tracking_backend=tracking_backend,
            )

        return AuditPipelineResult(
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            audits_dir=audits_dir,
            report_path=report_path,
            report=report,
            dry_run=False,
            mlflow_run_id=mlflow_run_id,
        )


def verify_track_ab_report(
    *,
    config: SamavConfig,
    dataset: str,
    data_dir: Path | None = None,
    splits_dir: Path | None = None,
    audits_dir: Path | None = None,
    synthetic: bool = False,
) -> AuditVerificationResult:
    """Read-only verification of track_ab_report.json against schema, math, and live split SHA."""
    audit_cfg = resolve_audit_config(config)
    splits_cfg = _resolve_splits_cfg(config)
    _, resolved_splits, resolved_audits = resolve_audit_roots(
        config=config,
        dataset=dataset,
        synthetic=synthetic,
        data_dir=data_dir,
        splits_dir=splits_dir,
        audits_dir=audits_dir,
    )
    report_path = resolved_audits / "track_ab_report.json"
    bi_disjoint_path = resolved_splits / "bi_disjoint.parquet"

    errors: list[str] = []
    warnings: list[str] = []
    report: TrackABReport | None = None
    live_sha: str | None = None

    if resolved_audits.is_symlink():
        errors.append(f"Refusing symlink audits_dir: {resolved_audits}")
    if report_path.is_symlink():
        errors.append(f"Refusing symlink track_ab_report.json: {report_path}")
    elif not report_path.is_file():
        errors.append(f"Missing track_ab_report.json at {report_path}")
    else:
        report_bytes = report_path.stat().st_size
        if report_bytes > audit_cfg.max_report_json_bytes:
            errors.append(
                f"track_ab_report.json ({report_bytes} bytes) exceeds "
                f"max_report_json_bytes ({audit_cfg.max_report_json_bytes})"
            )
        else:
            try:
                raw_json = report_path.read_text(encoding="utf-8")
                report = TrackABReport.model_validate_json(raw_json)
            except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
                errors.append(f"Invalid track_ab_report.json: {exc}")

    if resolved_splits.is_symlink():
        errors.append(f"Refusing symlink splits_dir: {resolved_splits}")
    elif bi_disjoint_path.is_symlink():
        errors.append(f"Refusing symlink bi_disjoint.parquet: {bi_disjoint_path}")
    elif bi_disjoint_path.is_file():
        split_bytes = bi_disjoint_path.stat().st_size
        if split_bytes > splits_cfg.max_split_parquet_bytes:
            errors.append(
                f"bi_disjoint.parquet ({split_bytes} bytes) exceeds "
                f"max_split_parquet_bytes ({splits_cfg.max_split_parquet_bytes})"
            )
        else:
            try:
                table = pq.read_table(bi_disjoint_path)
            except (OSError, pa.ArrowException, ValueError) as exc:
                errors.append(f"Failed reading bi_disjoint.parquet: {exc}")
            else:
                missing_cols = [c for c in SPLIT_COLUMNS if c not in table.column_names]
                if missing_cols:
                    errors.append(f"bi_disjoint.parquet missing columns: {missing_cols}")
                else:
                    live_sha = compute_split_sha256(table)
                    if report is not None and live_sha != report.bi_disjoint_split_sha256:
                        errors.append(
                            "bi_disjoint.parquet SHA-256 mismatch: "
                            f"report={report.bi_disjoint_split_sha256}, live={live_sha}"
                        )
    else:
        warnings.append(
            f"bi_disjoint.parquet not found at {bi_disjoint_path}; "
            "verified report standalone without live split SHA check"
        )

    if report is not None:
        if not report.track_a_gate_caught_leak:
            errors.append("Report indicates Track A gate did not catch leakage")
        if not report.track_b_gate_passed:
            errors.append("Report indicates Track B gate did not pass")
        if not report.leakage_inflation_detected:
            errors.append("Report indicates leakage inflation was not detected")
        if not report.passed:
            errors.append("Report passed flag is False")
        if report.errors:
            errors.extend(report.errors)

    return AuditVerificationResult(
        report_path=report_path,
        bi_disjoint_path=bi_disjoint_path,
        passed=report is not None and not errors,
        report=report,
        live_bi_disjoint_sha256=live_sha,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
