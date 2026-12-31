"""Pure-Python/NumPy/PyArrow Gate 1 Go/No-Go & @champion freeze engine (P1-S17).

Layer isolation: zero imports from torch, safetensors, scipy, sklearn, pandas, mlflow,
boto3, streamlit, plotly, hydra, omegaconf, typer, samav.teacher, samav.normalization,
or samav.embeddings.
"""

import contextlib
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from samav.compute.runtime import atomic_write_json, read_bounded_json, utc_now_iso
from samav.config.schema import (
    Gate1CandidateModeChoice,
    SamavConfig,
    StrictPath,
    TeacherTrainerName,
    TrackingConfig,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import ComputeError, EvaluationError, SamavError, TrackingError
from samav.eval._gate1_lineage import (
    Gate1Paths,
    LoadedUpstreamAudits,
    build_gate1_checks,
    check_gate1_dir_hierarchy,
    compute_bundle_status,
    compute_gate1_config_hash,
    load_upstream_audits,
    resolve_gate1_paths,
    verify_and_collect_frozen_bundle,
    verify_cross_story_lineage,
)
from samav.eval._io import check_regular_bounded_file
from samav.eval.schemas import (
    CHAMPION_MANIFEST_FILENAME,
    GATE1_EXPECTED_FILES,
    GATE1_REPORT_FILENAME,
    ChampionTeacherManifest,
    FreezeBundleStatus,
    Gate1DryRunPlan,
    Gate1Report,
    Gate1VerificationResult,
    gate1_lock_path,
)
from samav.splits.verifier import compute_file_sha256
from samav.tracking.mlflow_client import (
    TrackedRunRequest,
    TrackingBackend,
    mlflow_run,
    register_champion_teacher,
)
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

logger = logging.getLogger(__name__)

_SKIP_CLOUD_FREEZE_WARNING: Final[str] = (
    "--freeze requested with skip_cloud=True; local bundle written without "
    "MLflow @champion registration"
)
_BUNDLE_ARTIFACT_SUBPATH: Final[str] = "champion_bundle"
_TMP_PREFIX: Final[str] = ".tmp_gate1_"
_BAK_PREFIX: Final[str] = ".bak_gate1_"

__all__ = [
    "Gate1ArtifactPaths",
    "Gate1Paths",
    "Gate1PipelineRequest",
    "compute_gate1_config_hash",
    "evaluate_gate1_dir",
    "plan_gate1_dry_run",
    "resolve_gate1_paths",
    "run_gate1_pipeline",
    "verify_gate1",
]


class Gate1PipelineRequest(BaseModel):
    """Validated inputs governing a P1-S17 Gate 1 evaluation, freeze, or verification run."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    candidate_mode: Gate1CandidateModeChoice | None = None
    expected_trainer: TeacherTrainerName | None = None
    freeze: bool = False
    # Inspected by CLI layer to control exit code when gate1_overall_passed is False.
    allow_diagnostic_freeze: bool = False
    synthetic: bool = False
    # Accepted for TS §4.1/§6 contract parity; Gate 1 always enforces strict upstream integrity.
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: StrictPath | None = None
    deap_data_dir: StrictPath | None = None
    dens_data_dir: StrictPath | None = None
    transfer_dir: StrictPath | None = None
    registry_dir: StrictPath | None = None
    repo_path: StrictPath | None = None


@dataclass(frozen=True, slots=True)
class Gate1ArtifactPaths:
    """Explicit file paths allowing evaluate_gate1_dir() to validate staged or live outputs."""

    manifest_path: Path
    report_path: Path | None = None


def _resolve_lock_settings(config: SamavConfig) -> tuple[int, int]:
    if config.normalization is not None:
        return (
            config.normalization.lock_timeout_seconds,
            config.normalization.stale_lock_ttl_seconds,
        )
    if config.splits is not None:
        return (config.splits.lock_timeout_seconds, config.splits.stale_lock_ttl_seconds)
    return (30, 600)


def _sweep_stale_gate1_dirs(
    *,
    registry_dir: Path,
    stale_ttl_seconds: int,
    warnings: list[str],
) -> None:
    parent = registry_dir.parent
    if not parent.is_dir() or parent.is_symlink():
        return
    now = time.time()
    for entry in parent.iterdir():
        if not entry.name.startswith((_TMP_PREFIX, _BAK_PREFIX)):
            continue
        if entry.is_symlink():
            continue
        try:
            age = now - entry.stat().st_mtime
            if age > stale_ttl_seconds:
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=False)
                else:
                    entry.unlink()
                warnings.append(f"Removed stale Gate 1 crash-residue entry: {entry.name}")
        except OSError as exc:
            warnings.append(f"Failed removing stale Gate 1 entry {entry.name}: {exc}")


def _build_gate1_mlflow_metrics(
    *,
    report: Gate1Report,
    frozen_checkpoint_count: int,
) -> dict[str, float]:
    mean_auroc = float(report.candidate_mean_primary_metric_by_mode[report.selected_champion_mode])
    return {
        "g1.overall_passed": 1.0 if report.gate1_overall_passed else 0.0,
        "g1.lineage_passed": 1.0 if report.lineage_parity_passed else 0.0,
        "g1.req_passed": float(report.required_checks_passed),
        "g1.req_total": float(report.required_checks_total),
        "g1.deap_auroc_mean": mean_auroc,
        "g1.frozen_ckpts": float(frozen_checkpoint_count),
    }


def _atomic_swap_registry_dir(
    *,
    staging_dir: Path,
    registry_dir: Path,
    backup_dir: Path,
) -> None:
    had_live = registry_dir.exists()
    if had_live:
        os.replace(registry_dir, backup_dir)
    try:
        os.replace(staging_dir, registry_dir)
    except OSError:
        if had_live and backup_dir.exists() and not registry_dir.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_dir, registry_dir)
        raise
    else:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _atomic_rewrite_report(
    *,
    registry_dir: Path,
    report_path: Path,
    report: Gate1Report,
) -> None:
    tmp_path = (
        registry_dir.parent / f"{_TMP_PREFIX}report_{os.getpid()}_{uuid.uuid4().hex[:8]}.json"
    )
    try:
        atomic_write_json(tmp_path, report)
        os.replace(tmp_path, report_path)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def plan_gate1_dry_run(request: Gate1PipelineRequest) -> Gate1DryRunPlan:
    """Validate all upstream Phase 1 audits and return a side-effect-free Gate 1 dry-run plan."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig.eval is required for Gate 1"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    paths = resolve_gate1_paths(
        config=cfg,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        deap_data_dir=request.deap_data_dir,
        dens_data_dir=request.dens_data_dir,
        transfer_dir=request.transfer_dir,
        registry_dir=request.registry_dir,
    )
    loaded = load_upstream_audits(
        paths=paths,
        eval_cfg=eval_cfg,
        candidate_mode=request.candidate_mode,
        expected_trainer=request.expected_trainer,
        synthetic=request.synthetic,
    )
    lineage_ok, lineage_errors, _deap_sha, _dens_sha = verify_cross_story_lineage(
        loaded=loaded,
        expected_trainer=request.expected_trainer,
    )
    _checks, _req_passed, _req_total, overall_ok = build_gate1_checks(
        paths=paths,
        eval_cfg=eval_cfg,
        loaded=loaded,
        lineage_passed=lineage_ok,
        lineage_errors=lineage_errors,
    )
    champ_t = loaded.deap_teacher_audits[loaded.selected_mode][0]
    would_status: FreezeBundleStatus = compute_bundle_status(
        gate1_overall_passed=overall_ok,
        is_synthetic=request.synthetic,
        passed=True,
    )
    warnings = list(loaded.warnings)
    if request.freeze and request.skip_cloud and not request.synthetic:
        warnings.append(_SKIP_CLOUD_FREEZE_WARNING)
    return Gate1DryRunPlan(
        selection_mode_requested=loaded.selection_mode_requested,
        selected_champion_mode=loaded.selected_mode,
        selection_reason=loaded.selection_reason,
        is_synthetic=request.synthetic,
        trainer=loaded.trainer,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
        upstream_audits_found=loaded.upstream_audits_found,
        expected_frozen_checkpoints=len(champ_t.fold_records) * 2,
        would_pass_gate1=overall_ok,
        would_freeze_status=would_status,
        would_register_mlflow_champion=(
            request.freeze and not request.skip_cloud and would_status == "champion"
        ),
        warnings=tuple(warnings),
    )


def evaluate_gate1_dir(
    *,
    paths: Gate1Paths,
    config: SamavConfig,
    candidate_mode: Gate1CandidateModeChoice | None = None,
    expected_trainer: TeacherTrainerName | None = None,
    synthetic: bool = False,
    strict_full: bool = False,
    check_dvc: bool = True,
    candidate_report: Gate1Report | None = None,
    candidate_manifest: ChampionTeacherManifest | None = None,
    artifact_paths: Gate1ArtifactPaths | None = None,
) -> Gate1VerificationResult:
    """Execute read-only 4-gate verification on a live or staged Gate 1 freeze bundle."""
    _ = strict_full
    if config.eval is None:
        msg = "SamavConfig.eval is required for Gate 1 verification"
        raise EvaluationError(msg)
    eval_cfg = config.eval
    errors: list[str] = []
    warnings: list[str] = []
    is_staged = artifact_paths is not None

    manifest_path = (
        artifact_paths.manifest_path if artifact_paths is not None else paths.manifest_path
    )
    report_path = (
        artifact_paths.report_path
        if artifact_paths is not None and artifact_paths.report_path is not None
        else paths.report_path
    )

    # Gate 1: Structure, Hygiene & Schema
    if not is_staged:
        try:
            check_gate1_dir_hierarchy(paths.registry_dir)
        except EvaluationError as exc:
            errors.append(f"Gate 1 {exc}")
            return Gate1VerificationResult(
                passed=False,
                registry_dir=paths.registry_dir,
                is_synthetic=synthetic,
                verified_checkpoint_count=0,
                verified_artifact_count=0,
                dvc_status="skipped",
                errors=tuple(errors),
            )
        if not paths.registry_dir.is_dir():
            errors.append(f"Gate 1 missing registry_dir: {paths.registry_dir}")
            return Gate1VerificationResult(
                passed=False,
                registry_dir=paths.registry_dir,
                is_synthetic=synthetic,
                verified_checkpoint_count=0,
                verified_artifact_count=0,
                dvc_status="skipped",
                errors=tuple(errors),
            )
        entries = {p.name for p in paths.registry_dir.iterdir()}
        unexpected = sorted(entries - GATE1_EXPECTED_FILES)
        missing = sorted(GATE1_EXPECTED_FILES - entries)
        if unexpected:
            errors.append(f"Gate 1 unexpected orphan files in registry_dir: {unexpected}")
        if missing:
            errors.append(f"Gate 1 missing required files in registry_dir: {missing}")
        if errors:
            return Gate1VerificationResult(
                passed=False,
                registry_dir=paths.registry_dir,
                is_synthetic=synthetic,
                verified_checkpoint_count=0,
                verified_artifact_count=0,
                dvc_status="skipped",
                errors=tuple(errors),
            )

    manifest_obj: ChampionTeacherManifest | None = candidate_manifest
    report_obj: Gate1Report | None = candidate_report
    manifest_disk_sha: str | None = None
    try:
        check_regular_bounded_file(
            manifest_path,
            max_bytes=eval_cfg.gate1_max_manifest_json_bytes,
            label=CHAMPION_MANIFEST_FILENAME,
        )
        manifest_disk_sha = compute_file_sha256(manifest_path)
        if manifest_obj is None:
            manifest_obj = read_bounded_json(
                manifest_path,
                ChampionTeacherManifest,
                max_bytes=eval_cfg.gate1_max_manifest_json_bytes,
            )
    except (EvaluationError, ComputeError, ValidationError) as exc:
        errors.append(f"Gate 1 invalid {CHAMPION_MANIFEST_FILENAME}: {exc}")

    try:
        check_regular_bounded_file(
            report_path,
            max_bytes=eval_cfg.gate1_max_manifest_json_bytes,
            label=GATE1_REPORT_FILENAME,
        )
        if report_obj is None:
            report_obj = read_bounded_json(
                report_path,
                Gate1Report,
                max_bytes=eval_cfg.gate1_max_manifest_json_bytes,
            )
    except (EvaluationError, ComputeError, ValidationError) as exc:
        errors.append(f"Gate 1 invalid {GATE1_REPORT_FILENAME}: {exc}")

    if manifest_obj is None or report_obj is None or manifest_disk_sha is None:
        return Gate1VerificationResult(
            passed=False,
            registry_dir=paths.registry_dir,
            is_synthetic=synthetic,
            verified_checkpoint_count=0,
            verified_artifact_count=0,
            dvc_status="skipped",
            report=report_obj,
            manifest=manifest_obj,
            errors=tuple(errors),
        )

    if report_obj.champion_manifest_sha256 != manifest_disk_sha:
        errors.append(
            f"Gate 1 champion_manifest_sha256 mismatch: "
            f"report={report_obj.champion_manifest_sha256[:12]} != disk={manifest_disk_sha[:12]}"
        )
    if report_obj.is_synthetic != synthetic or manifest_obj.is_synthetic != synthetic:
        errors.append(
            f"Gate 1 is_synthetic mismatch: expected {synthetic}, "
            f"report={report_obj.is_synthetic}, manifest={manifest_obj.is_synthetic}"
        )
    if not is_staged and not report_obj.passed:
        errors.append("Gate 1 persisted report has passed=False")

    # Gate 2 & Gate 3: Config, Selection, Verdict & Cross-Story Lineage Parity
    loaded: LoadedUpstreamAudits | None = None
    effective_mode: Gate1CandidateModeChoice | None = (
        candidate_mode if candidate_mode is not None else report_obj.selection_mode_requested
    )
    if candidate_mode is not None and report_obj.selection_mode_requested != candidate_mode:
        warnings.append(
            f"Verifying bundle requested with {report_obj.selection_mode_requested!r} "
            f"against candidate_mode={candidate_mode!r}"
        )
    try:
        loaded = load_upstream_audits(
            paths=paths,
            eval_cfg=eval_cfg,
            candidate_mode=effective_mode,
            expected_trainer=expected_trainer,
            synthetic=synthetic,
        )
        expected_gate1_hash = compute_gate1_config_hash(eval_cfg)
        if report_obj.gate1_config_hash != expected_gate1_hash:
            errors.append(
                f"Gate 2 gate1_config_hash mismatch: "
                f"{report_obj.gate1_config_hash[:12]} != {expected_gate1_hash[:12]}"
            )
        if report_obj.selected_champion_mode != loaded.selected_mode:
            errors.append(
                f"Gate 2 selected_champion_mode mismatch: "
                f"{report_obj.selected_champion_mode!r} != {loaded.selected_mode!r}"
            )
        if manifest_obj.champion_mode != report_obj.selected_champion_mode:
            errors.append(
                f"Gate 2 manifest.champion_mode ({manifest_obj.champion_mode!r}) != "
                f"report.selected_champion_mode ({report_obj.selected_champion_mode!r})"
            )
        if manifest_obj.status != report_obj.status:
            errors.append(
                f"Gate 2 manifest.status ({manifest_obj.status!r}) != "
                f"report.status ({report_obj.status!r})"
            )
        if manifest_obj.selection_mode_requested != report_obj.selection_mode_requested:
            errors.append(
                "Gate 2 manifest.selection_mode_requested "
                f"({manifest_obj.selection_mode_requested!r}) != "
                f"report.selection_mode_requested ({report_obj.selection_mode_requested!r})"
            )
        if manifest_obj.gate1_config_hash != expected_gate1_hash:
            errors.append(
                "Gate 2 manifest.gate1_config_hash mismatch: "
                f"{manifest_obj.gate1_config_hash[:12]} != {expected_gate1_hash[:12]}"
            )
        if manifest_obj.config_hash != report_obj.config_hash:
            errors.append(
                "Gate 2 manifest.config_hash mismatch vs report.config_hash: "
                f"{manifest_obj.config_hash[:12]} != {report_obj.config_hash[:12]}"
            )
        if report_obj.trainer != loaded.trainer:
            errors.append(
                f"Gate 2 report.trainer ({report_obj.trainer!r}) != "
                f"loaded trainer ({loaded.trainer!r})"
            )
        expected_means = {m: b.mean_primary_metric for m, b in loaded.candidates.items()}
        if report_obj.candidate_mean_primary_metric_by_mode != expected_means:
            errors.append(
                "Gate 2 report.candidate_mean_primary_metric_by_mode mismatch vs live upstream"
            )
        expected_gates = {m: b.deap_gate_passed for m, b in loaded.candidates.items()}
        if report_obj.candidate_deap_gate_passed_by_mode != expected_gates:
            errors.append(
                "Gate 2 report.candidate_deap_gate_passed_by_mode mismatch vs live upstream"
            )

        lineage_ok, lineage_errors, deap_sha, dens_sha = verify_cross_story_lineage(
            loaded=loaded,
            expected_trainer=expected_trainer,
        )
        if report_obj.lineage_parity_passed != lineage_ok:
            errors.append(
                f"Gate 3 lineage_parity_passed mismatch: "
                f"{report_obj.lineage_parity_passed} != {lineage_ok}"
            )
        if report_obj.lineage_errors != lineage_errors:
            errors.append("Gate 3 lineage_errors mismatch vs live upstream audits")
        if report_obj.deap_manifest_sha256 != deap_sha:
            errors.append("Gate 3 deap_manifest_sha256 mismatch")
        if report_obj.dens_manifest_sha256 != dens_sha:
            errors.append("Gate 3 dens_manifest_sha256 mismatch")

        checks, req_passed, req_total, overall_ok = build_gate1_checks(
            paths=paths,
            eval_cfg=eval_cfg,
            loaded=loaded,
            lineage_passed=lineage_ok,
            lineage_errors=lineage_errors,
        )
        if report_obj.checks != checks:
            errors.append("Gate 2 checks tuple mismatch vs live upstream recomputation")
        if report_obj.required_checks_passed != req_passed:
            errors.append(
                f"Gate 2 required_checks_passed mismatch: "
                f"{report_obj.required_checks_passed} != {req_passed}"
            )
        if report_obj.required_checks_total != req_total:
            errors.append(
                f"Gate 2 required_checks_total mismatch: "
                f"{report_obj.required_checks_total} != {req_total}"
            )
        if report_obj.gate1_overall_passed != overall_ok:
            errors.append(
                f"Gate 2 gate1_overall_passed mismatch: "
                f"{report_obj.gate1_overall_passed} != {overall_ok}"
            )
        if report_obj.mlflow_alias == "champion" and report_obj.status != "champion":
            errors.append("Gate 2 forbidden mlflow_alias='champion' on non-champion bundle")
    except EvaluationError as exc:
        errors.append(f"Gate 2/3 verification error: {exc}")

    # Gate 4: Deep Frozen Phase 2 Bundle Integrity
    verified_ckpts = 0
    verified_artifacts = 0
    if loaded is not None:
        champ_t, champ_t_path, champ_t_sha = loaded.deap_teacher_audits[loaded.selected_mode]
        try:
            frozen = verify_and_collect_frozen_bundle(
                paths=paths,
                eval_cfg=eval_cfg,
                champion_audit=champ_t,
                champion_audit_path=champ_t_path,
                champion_audit_sha=champ_t_sha,
            )
            verified_ckpts = frozen.verified_checkpoint_count
            verified_artifacts = frozen.verified_artifact_count
            if manifest_obj.manifest_sha256 != frozen.manifest_sha256:
                errors.append("Gate 4 manifest.manifest_sha256 mismatch")
            if manifest_obj.split_rel_paths_by_protocol != frozen.split_rel_paths_by_protocol:
                errors.append("Gate 4 manifest.split_rel_paths_by_protocol mismatch")
            if manifest_obj.split_sha256_by_protocol != frozen.split_sha256_by_protocol:
                errors.append("Gate 4 manifest.split_sha256_by_protocol mismatch")
            if manifest_obj.teacher_audit_rel_path != frozen.teacher_audit_rel_path:
                errors.append("Gate 4 manifest.teacher_audit_rel_path mismatch")
            if manifest_obj.teacher_audit_sha256 != frozen.teacher_audit_sha256:
                errors.append("Gate 4 manifest.teacher_audit_sha256 mismatch")
            if manifest_obj.oof_predictions_rel_path != frozen.oof_predictions_rel_path:
                errors.append("Gate 4 manifest.oof_predictions_rel_path mismatch")
            if manifest_obj.oof_predictions_sha256 != frozen.oof_predictions_sha256:
                errors.append("Gate 4 manifest.oof_predictions_sha256 mismatch")
            if manifest_obj.teacher_latents_rel_path != frozen.teacher_latents_rel_path:
                errors.append("Gate 4 manifest.teacher_latents_rel_path mismatch")
            if manifest_obj.teacher_latents_sha256 != frozen.teacher_latents_sha256:
                errors.append("Gate 4 manifest.teacher_latents_sha256 mismatch")
            if manifest_obj.modality_records != frozen.modality_records:
                errors.append("Gate 4 manifest.modality_records mismatch")
            if manifest_obj.fold_checkpoints != frozen.fold_checkpoints:
                errors.append("Gate 4 manifest.fold_checkpoints mismatch")
            for field_name, actual_val, expected_val in (
                ("model_name", manifest_obj.model_name, champ_t.model_name),
                ("trainer", manifest_obj.trainer, champ_t.trainer),
                ("modalities", manifest_obj.modalities, champ_t.modalities),
                ("latent_dim", manifest_obj.latent_dim, champ_t.latent_dim),
                ("proj_dim", manifest_obj.proj_dim, champ_t.proj_dim),
                ("param_count", manifest_obj.param_count, champ_t.param_count),
                ("n_subjects", manifest_obj.n_subjects, champ_t.n_subjects),
                ("n_windows", manifest_obj.n_windows, champ_t.n_windows),
                ("seed", manifest_obj.seed, champ_t.seed),
                (
                    "teacher_config_hash",
                    manifest_obj.teacher_config_hash,
                    champ_t.teacher_config_hash,
                ),
                ("window_ids_sha256", manifest_obj.window_ids_sha256, champ_t.window_ids_sha256),
            ):
                if actual_val != expected_val:
                    errors.append(
                        f"Gate 4 manifest.{field_name} mismatch: {actual_val!r} != {expected_val!r}"
                    )
        except EvaluationError as exc:
            errors.append(f"Gate 4 frozen bundle integrity error: {exc}")

    dvc_status: DvcStatus = "skipped"
    if check_dvc and not is_staged:
        timeout = config.splits.dvc_status_timeout_seconds if config.splits is not None else 15
        dvc_status, dvc_warn = check_dvc_status(paths.registry_dir, timeout_seconds=timeout)
        if dvc_warn:
            warnings.append(dvc_warn)

    return Gate1VerificationResult(
        passed=len(errors) == 0,
        registry_dir=paths.registry_dir,
        is_synthetic=synthetic,
        selected_champion_mode=report_obj.selected_champion_mode,
        status=report_obj.status,
        gate1_overall_passed=report_obj.gate1_overall_passed,
        verified_checkpoint_count=verified_ckpts,
        verified_artifact_count=verified_artifacts,
        dvc_status=dvc_status,
        report=report_obj,
        manifest=manifest_obj,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def verify_gate1(
    *,
    config: SamavConfig,
    candidate_mode: Gate1CandidateModeChoice | None = None,
    expected_trainer: TeacherTrainerName | None = None,
    synthetic: bool = False,
    strict_full: bool = False,
    check_dvc: bool = True,
    data_dir: Path | None = None,
    deap_data_dir: Path | None = None,
    dens_data_dir: Path | None = None,
    transfer_dir: Path | None = None,
    registry_dir: Path | None = None,
) -> Gate1VerificationResult:
    """Public read-only 4-gate verifier resolving paths from config and overrides."""
    paths = resolve_gate1_paths(
        config=config,
        synthetic=synthetic,
        data_dir=data_dir,
        deap_data_dir=deap_data_dir,
        dens_data_dir=dens_data_dir,
        transfer_dir=transfer_dir,
        registry_dir=registry_dir,
    )
    return evaluate_gate1_dir(
        paths=paths,
        config=config,
        candidate_mode=candidate_mode,
        expected_trainer=expected_trainer,
        synthetic=synthetic,
        strict_full=strict_full,
        check_dvc=check_dvc,
    )


def _tracking_override_for_eval(config: SamavConfig) -> TrackingConfig | None:
    if config.tracking is None or config.eval is None:
        return None
    return config.tracking.model_copy(
        update={"experiment_name": config.eval.mlflow_experiment_name}
    )


def _run_mlflow_phase2_and_3(
    *,
    request: Gate1PipelineRequest,
    paths: Gate1Paths,
    report: Gate1Report,
    frozen_checkpoint_count: int,
    tracking_backend: TrackingBackend | None,
    run_name: str,
) -> Gate1Report:
    """Phase 2 (tracking run + version creation) & Phase 3 (@champion alias bind last)."""
    cfg = request.config
    if cfg.eval is None:
        return report
    eval_cfg = cfg.eval
    should_promote = (
        request.freeze and report.status == "champion" and report.mlflow_alias != "champion"
    )
    if request.skip_cloud:
        return report

    tracking_override = _tracking_override_for_eval(cfg)
    if tracking_override is None and tracking_backend is None:
        if should_promote:
            msg = "Cannot promote @champion: TrackingConfig is missing"
            raise TrackingError(msg)
        return report.model_copy(
            update={"warnings": (*report.warnings, "MLflow skipped: TrackingConfig is missing")}
        )

    tags: dict[str, str] = {
        "stage": "gate1_freeze",
        "champion_mode": report.selected_champion_mode,
        "is_synthetic": str(request.synthetic).lower(),
        "bundle_status": report.status,
    }
    metrics = _build_gate1_mlflow_metrics(
        report=report,
        frozen_checkpoint_count=frozen_checkpoint_count,
    )
    req = TrackedRunRequest(
        config=cfg,
        tracking=tracking_override,
        run_name=run_name,
        tags=tags,
        repo_path=request.repo_path,
        config_hash_override=report.config_hash,
    )

    try:
        with mlflow_run(req, backend=tracking_backend) as handle:
            handle.log_metrics(metrics)
            handle.log_artifact(paths.manifest_path, artifact_path=_BUNDLE_ARTIFACT_SUBPATH)
            updated = report.model_copy(update={"mlflow_run_id": handle.summary.run_id})
            if should_promote:
                # Clear stale offline-freeze warning once promoted to @champion.
                cleaned_warnings = tuple(
                    w for w in updated.warnings if w != _SKIP_CLOUD_FREEZE_WARNING
                )
                # Guarded helper validates inputs BEFORE creating version, then binds alias LAST.
                promo = register_champion_teacher(
                    handle=handle,
                    model_name=eval_cfg.gate1_mlflow_model_name,
                    artifact_subpath=_BUNDLE_ARTIFACT_SUBPATH,
                    is_synthetic=request.synthetic,
                    gate1_overall_passed=report.gate1_overall_passed,
                    bundle_status=report.status,
                    tags=tags,
                    description=(
                        f"SAMAV Phase 1 Teacher ({report.selected_champion_mode}, "
                        f"manifest={report.champion_manifest_sha256[:12]})"
                    ),
                )
                updated = updated.model_copy(
                    update={
                        "mlflow_model_name": promo.model_name,
                        "mlflow_model_version": promo.version,
                        "mlflow_alias": promo.alias,
                        "warnings": cleaned_warnings,
                    }
                )
            _atomic_rewrite_report(
                registry_dir=paths.registry_dir,
                report_path=paths.report_path,
                report=updated,
            )
            recheck = evaluate_gate1_dir(
                paths=paths,
                config=cfg,
                candidate_mode=report.selection_mode_requested,
                expected_trainer=request.expected_trainer,
                synthetic=request.synthetic,
                strict_full=request.strict_full,
                check_dvc=False,
            )
            if not recheck.passed:
                msg = f"Post-MLflow report rewrite failed 4-gate verify: {recheck.errors}"
                raise EvaluationError(msg)
            handle.log_artifact(paths.report_path, artifact_path=_BUNDLE_ARTIFACT_SUBPATH)
            return updated
    except SamavError as exc:
        if should_promote:
            raise
        warn_msg = f"MLflow tracking skipped/failed (non-fatal): {exc}"
        logger.warning("%s", warn_msg)
        updated = report.model_copy(update={"warnings": (*report.warnings, warn_msg)})
        _atomic_rewrite_report(
            registry_dir=paths.registry_dir,
            report_path=paths.report_path,
            report=updated,
        )
        return updated


def run_gate1_pipeline(
    request: Gate1PipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> Gate1Report:
    """Execute Gate 1 aggregation, 3-phase commit-before-alias freeze, and verification."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig.eval is required for Gate 1"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    paths = resolve_gate1_paths(
        config=cfg,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        deap_data_dir=request.deap_data_dir,
        dens_data_dir=request.dens_data_dir,
        transfer_dir=request.transfer_dir,
        registry_dir=request.registry_dir,
    )
    check_gate1_dir_hierarchy(paths.registry_dir)
    paths.registry_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_timeout, stale_ttl = _resolve_lock_settings(cfg)
    lock_warnings: list[str] = []
    start_time = time.perf_counter()

    with pipeline_lock(
        gate1_lock_path(paths.registry_dir),
        timeout_seconds=lock_timeout,
        stale_ttl_seconds=stale_ttl,
        warnings=lock_warnings,
        error_cls=EvaluationError,
    ):
        _sweep_stale_gate1_dirs(
            registry_dir=paths.registry_dir,
            stale_ttl_seconds=stale_ttl,
            warnings=lock_warnings,
        )
        loaded = load_upstream_audits(
            paths=paths,
            eval_cfg=eval_cfg,
            candidate_mode=request.candidate_mode,
            expected_trainer=request.expected_trainer,
            synthetic=request.synthetic,
        )
        g1_cfg_hash = compute_gate1_config_hash(eval_cfg)
        all_warnings: list[str] = [*loaded.warnings, *lock_warnings]
        if request.freeze and request.skip_cloud and not request.synthetic:
            all_warnings.append(_SKIP_CLOUD_FREEZE_WARNING)

        # Staleness-proof cache hit check
        if not request.force and paths.report_path.is_file() and paths.manifest_path.is_file():
            cached = evaluate_gate1_dir(
                paths=paths,
                config=cfg,
                candidate_mode=loaded.selection_mode_requested,
                expected_trainer=request.expected_trainer,
                synthetic=request.synthetic,
                strict_full=request.strict_full,
                check_dvc=False,
            )
            if (
                cached.passed
                and cached.report is not None
                and cached.manifest is not None
                and cached.report.gate1_config_hash == g1_cfg_hash
                and cached.report.selection_mode_requested == loaded.selection_mode_requested
                and cached.report.selected_champion_mode == loaded.selected_mode
            ):
                cached_report = cached.report.model_copy(
                    update={
                        "cache_hit": True,
                        "warnings": tuple(dict.fromkeys((*cached.report.warnings, *all_warnings))),
                    }
                )
                if (
                    request.freeze
                    and cached_report.status == "champion"
                    and cached_report.mlflow_alias != "champion"
                    and not request.skip_cloud
                    and not request.synthetic
                ):
                    cached_report = _run_mlflow_phase2_and_3(
                        request=request,
                        paths=paths,
                        report=cached_report,
                        frozen_checkpoint_count=len(cached.manifest.fold_checkpoints) * 2,
                        tracking_backend=tracking_backend,
                        run_name=f"gate1-promote-{cached_report.selected_champion_mode}",
                    )
                if not request.skip_dvc:
                    timeout = (
                        cfg.splits.dvc_status_timeout_seconds if cfg.splits is not None else 15
                    )
                    dvc_stat, dvc_warn = check_dvc_status(
                        paths.registry_dir, timeout_seconds=timeout
                    )
                    cached_warns = (
                        (*cached_report.warnings, dvc_warn) if dvc_warn else cached_report.warnings
                    )
                    cached_report = cached_report.model_copy(
                        update={
                            "dvc_status": dvc_stat,
                            "warnings": cached_warns,
                        }
                    )
                return cached_report

        # Phase 1: Stage, 4-gate verify, and atomically swap local bundle
        lineage_ok, lineage_errors, deap_manifest_sha, dens_manifest_sha = (
            verify_cross_story_lineage(
                loaded=loaded,
                expected_trainer=request.expected_trainer,
            )
        )
        champ_t, champ_t_path, champ_t_sha = loaded.deap_teacher_audits[loaded.selected_mode]
        frozen = verify_and_collect_frozen_bundle(
            paths=paths,
            eval_cfg=eval_cfg,
            champion_audit=champ_t,
            champion_audit_path=champ_t_path,
            champion_audit_sha=champ_t_sha,
        )
        checks, req_passed, req_total, overall_ok = build_gate1_checks(
            paths=paths,
            eval_cfg=eval_cfg,
            loaded=loaded,
            lineage_passed=lineage_ok,
            lineage_errors=lineage_errors,
        )
        bundle_status = compute_bundle_status(
            gate1_overall_passed=overall_ok,
            is_synthetic=request.synthetic,
            passed=True,
        )
        now_utc = utc_now_iso()
        git_sha = get_git_sha(request.repo_path)
        cfg_hash = hash_config(cfg)

        candidate_manifest = ChampionTeacherManifest(
            champion_mode=loaded.selected_mode,
            model_name=champ_t.model_name,
            trainer=champ_t.trainer,
            is_synthetic=request.synthetic,
            status=bundle_status,
            selection_mode_requested=loaded.selection_mode_requested,
            selection_reason=loaded.selection_reason,
            modalities=champ_t.modalities,
            latent_dim=champ_t.latent_dim,
            proj_dim=champ_t.proj_dim,
            param_count=champ_t.param_count,
            n_subjects=champ_t.n_subjects,
            n_windows=champ_t.n_windows,
            seed=champ_t.seed,
            teacher_config_hash=champ_t.teacher_config_hash,
            window_ids_sha256=champ_t.window_ids_sha256,
            manifest_rel_path=frozen.manifest_rel_path,
            manifest_sha256=frozen.manifest_sha256,
            split_rel_paths_by_protocol=frozen.split_rel_paths_by_protocol,
            split_sha256_by_protocol=frozen.split_sha256_by_protocol,
            teacher_audit_rel_path=frozen.teacher_audit_rel_path,
            teacher_audit_sha256=frozen.teacher_audit_sha256,
            oof_predictions_rel_path=frozen.oof_predictions_rel_path,
            oof_predictions_sha256=frozen.oof_predictions_sha256,
            teacher_latents_rel_path=frozen.teacher_latents_rel_path,
            teacher_latents_sha256=frozen.teacher_latents_sha256,
            modality_records=frozen.modality_records,
            fold_checkpoints=frozen.fold_checkpoints,
            generated_at_utc=now_utc,
            git_sha=git_sha,
            config_hash=cfg_hash,
            gate1_config_hash=g1_cfg_hash,
        )

        token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        staging_dir = paths.registry_dir.parent / f"{_TMP_PREFIX}{token}"
        backup_dir = paths.registry_dir.parent / f"{_BAK_PREFIX}{token}"
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            staged_manifest = staging_dir / CHAMPION_MANIFEST_FILENAME
            staged_report = staging_dir / GATE1_REPORT_FILENAME
            atomic_write_json(staged_manifest, candidate_manifest)
            manifest_disk_sha = compute_file_sha256(staged_manifest)

            elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
            candidate_report = Gate1Report(
                selection_mode_requested=loaded.selection_mode_requested,
                selected_champion_mode=loaded.selected_mode,
                selection_reason=loaded.selection_reason,
                candidate_mean_primary_metric_by_mode={
                    m: b.mean_primary_metric for m, b in loaded.candidates.items()
                },
                candidate_deap_gate_passed_by_mode={
                    m: b.deap_gate_passed for m, b in loaded.candidates.items()
                },
                marginal_eda_lift_summary=(
                    loaded.candidates["full_multimodal"].marginal_eda_lift_summary
                    if "full_multimodal" in loaded.candidates
                    else None
                ),
                is_synthetic=request.synthetic,
                trainer=loaded.trainer,
                status=bundle_status,
                checks=checks,
                required_checks_passed=req_passed,
                required_checks_total=req_total,
                gate1_overall_passed=overall_ok,
                lineage_parity_passed=lineage_ok,
                lineage_errors=lineage_errors,
                champion_manifest_sha256=manifest_disk_sha,
                deap_manifest_sha256=deap_manifest_sha,
                dens_manifest_sha256=dens_manifest_sha,
                generated_at_utc=now_utc,
                git_sha=git_sha,
                config_hash=cfg_hash,
                gate1_config_hash=g1_cfg_hash,
                cache_hit=False,
                elapsed_sec=elapsed_sec,
                dvc_status="skipped",
                passed=True,
                errors=(),
                warnings=tuple(all_warnings),
            )
            atomic_write_json(staged_report, candidate_report)

            staged_ver = evaluate_gate1_dir(
                paths=paths,
                config=cfg,
                candidate_mode=loaded.selection_mode_requested,
                expected_trainer=request.expected_trainer,
                synthetic=request.synthetic,
                strict_full=request.strict_full,
                check_dvc=False,
                candidate_report=candidate_report,
                candidate_manifest=candidate_manifest,
                artifact_paths=Gate1ArtifactPaths(
                    manifest_path=staged_manifest,
                    report_path=staged_report,
                ),
            )
            if not staged_ver.passed:
                msg = f"Staged Gate 1 bundle failed 4-gate verification: {staged_ver.errors}"
                raise EvaluationError(msg)

            _atomic_swap_registry_dir(
                staging_dir=staging_dir,
                registry_dir=paths.registry_dir,
                backup_dir=backup_dir,
            )
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        # Check DVC status after Phase 1 swap & BEFORE MLflow upload so disk and MLflow match.
        if not request.skip_dvc:
            timeout = cfg.splits.dvc_status_timeout_seconds if cfg.splits is not None else 15
            dvc_stat, dvc_warn = check_dvc_status(paths.registry_dir, timeout_seconds=timeout)
            dvc_warns = (
                (*candidate_report.warnings, dvc_warn) if dvc_warn else candidate_report.warnings
            )
            candidate_report = candidate_report.model_copy(
                update={
                    "dvc_status": dvc_stat,
                    "warnings": dvc_warns,
                }
            )
            _atomic_rewrite_report(
                registry_dir=paths.registry_dir,
                report_path=paths.report_path,
                report=candidate_report,
            )

        # Phase 2 & 3: MLflow tracking run + guarded version creation + @champion alias bind LAST
        final_report = _run_mlflow_phase2_and_3(
            request=request,
            paths=paths,
            report=candidate_report,
            frozen_checkpoint_count=frozen.verified_checkpoint_count,
            tracking_backend=tracking_backend,
            run_name=f"gate1-{loaded.selected_mode}",
        )

        return final_report
