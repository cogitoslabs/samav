"""Pure-Python/NumPy/PyArrow lineage, candidate selection, and bundle checks for P1-S17.

Layer isolation: zero imports from torch, safetensors, scipy, sklearn, pandas, mlflow,
boto3, streamlit, plotly, hydra, omegaconf, typer, samav.teacher, samav.normalization,
or samav.embeddings.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import BaseModel, ValidationError

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    EvalCandidateMode,
    EvalConfig,
    Gate1CandidateModeChoice,
    Modality,
    SamavConfig,
    SplitProtocol,
    TeacherTrainerName,
)
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    BOOTSTRAP_ARROW_SCHEMA,
    TEACHER_AUDIT_FILENAME,
    check_not_symlink_dir,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
    validate_arrow_schema_strict,
)
from samav.eval._safetensors_infer import (
    expected_teacher_tensor_shapes,
    read_verified_f32_safetensors,
)
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CHAMPION_MANIFEST_FILENAME,
    DENS_NO_EDA_CAVEAT,
    EVAL_AUDIT_FILENAME,
    EVAL_PROTOCOLS,
    GATE1_REPORT_FILENAME,
    IDENTITY_PROBE_AUDIT_FILENAME,
    TRANSFER_AUDIT_FILENAME,
    BootstrapComparisonResult,
    EvalAuditReport,
    FreezeBundleStatus,
    FrozenFoldCheckpointRecord,
    FrozenModalityRecord,
    Gate1CheckItem,
    IdentityProbeAuditReport,
    TransferAuditReport,
    UpstreamChampionTeacherAudit,
)
from samav.splits.verifier import compute_file_sha256, compute_split_sha256

_MAX_LINEAGE_ERRORS: Final[int] = 64
_OOF_FILENAME: Final[str] = "oof_predictions.parquet"
_LATENTS_FILENAME: Final[str] = "teacher_latents.parquet"
_CENTERED_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings_centered.parquet"
_RAW_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings.parquet"
_FOLD_STATS_FILENAME: Final[str] = "fold_stats.parquet"
_NORM_AUDIT_FILENAME: Final[str] = "normalization_audit.json"
_DEAP_DATASET: Final[str] = "deap"
_DENS_DATASET: Final[str] = "dens"
_TRANSFER_PAIR: Final[str] = "deap_to_dens"
_GATE1_EVAL_CONFIG_KEYS: Final[tuple[str, ...]] = (
    "primary_metric",
    "bootstrap_gating_targets",
    "gating_checkpoints",
    "concordance_enabled",
    "concordance_metric",
    "concordance_min_delta",
    "concordance_gating_targets",
    "concordance_aggregation",
    "concordance_require_ci_low_positive",
    "metric_verify_atol",
)


@dataclass(frozen=True, slots=True)
class Gate1Paths:
    """Resolved multi-root filesystem paths for Gate 1 aggregation and verification."""

    deap_data_dir: Path
    dens_data_dir: Path
    deap_processed_dir: Path
    deap_splits_dir: Path
    deap_normalized_root: Path
    deap_embeddings_root: Path
    deap_teacher_root: Path
    deap_eval_multimodal_dir: Path
    deap_eval_full_multimodal_dir: Path
    deap_identity_probe_dir: Path
    dens_eval_multimodal_dir: Path
    dens_identity_probe_dir: Path
    transfer_dir: Path
    registry_dir: Path

    @property
    def manifest_path(self) -> Path:
        return self.registry_dir / CHAMPION_MANIFEST_FILENAME

    @property
    def report_path(self) -> Path:
        return self.registry_dir / GATE1_REPORT_FILENAME

    @property
    def deap_manifest_path(self) -> Path:
        return self.deap_processed_dir / "manifest.parquet"


@dataclass(frozen=True, slots=True)
class CandidateEvalBundle:
    """Loaded DEAP eval audit + R1.2-parity metrics for one candidate mode."""

    mode: EvalCandidateMode
    report: EvalAuditReport
    audit_path: Path
    audit_sha256: str
    deap_gate_passed: bool
    mean_primary_metric: float
    r12_passed_count: int
    r12_total_count: int
    marginal_eda_lift_summary: str | None


@dataclass(frozen=True, slots=True)
class LoadedUpstreamAudits:
    """All validated upstream audit JSONs and selected candidate context for Gate 1."""

    selection_mode_requested: Gate1CandidateModeChoice
    selected_mode: EvalCandidateMode
    selection_reason: str
    candidates: dict[EvalCandidateMode, CandidateEvalBundle]
    deap_teacher_audits: dict[str, tuple[UpstreamChampionTeacherAudit, Path, str]]
    deap_id_probe: tuple[IdentityProbeAuditReport, Path, str] | None
    dens_eval: tuple[EvalAuditReport, Path, str] | None
    dens_id_probe: tuple[IdentityProbeAuditReport, Path, str] | None
    transfer_audit: tuple[TransferAuditReport, Path, str] | None
    trainer: TeacherTrainerName
    upstream_audits_found: dict[str, bool]
    upstream_audit_sha256s: dict[str, str]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FrozenBundleVerification:
    """Verified Phase 2 manifest components and counts anchored to deap_data_dir."""

    manifest_rel_path: str
    manifest_sha256: str
    split_rel_paths_by_protocol: dict[SplitProtocol, str]
    split_sha256_by_protocol: dict[SplitProtocol, str]
    teacher_audit_rel_path: str
    teacher_audit_sha256: str
    oof_predictions_rel_path: str
    oof_predictions_sha256: str
    teacher_latents_rel_path: str
    teacher_latents_sha256: str
    modality_records: dict[Modality, FrozenModalityRecord]
    fold_checkpoints: tuple[FrozenFoldCheckpointRecord, ...]
    verified_checkpoint_count: int
    verified_artifact_count: int


def compute_gate1_config_hash(eval_cfg: EvalConfig) -> str:
    """Return canonical SHA-256 hex digest of Gate 1 policy and evaluation parity fields."""
    dumped = eval_cfg.model_dump(mode="json")
    payload_dict: dict[str, Any] = {k: v for k, v in dumped.items() if k.startswith("gate1_")}
    for key in _GATE1_EVAL_CONFIG_KEYS:
        payload_dict[key] = dumped[key]
    payload = json.dumps(payload_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def check_gate1_dir_hierarchy(registry_dir: Path) -> None:
    """Reject symlinks on registry_dir or its immediate parent before locking or writing."""
    check_not_symlink_dir(registry_dir.parent, label="registry_dir parent")
    check_not_symlink_dir(registry_dir, label="registry_dir")


def resolve_gate1_paths(
    *,
    config: SamavConfig,
    synthetic: bool = False,
    data_dir: Path | None = None,
    deap_data_dir: Path | None = None,
    dens_data_dir: Path | None = None,
    transfer_dir: Path | None = None,
    registry_dir: Path | None = None,
) -> Gate1Paths:
    """Resolve multi-root Gate 1 upstream and registry directories from config and overrides."""
    if config.eval is None:
        msg = "SamavConfig.eval is required for Gate 1"
        raise EvaluationError(msg)
    eval_cfg = config.eval
    base_data = data_dir if data_dir is not None else config.paths.data_dir
    deap_base = deap_data_dir if deap_data_dir is not None else base_data
    dens_base = dens_data_dir if dens_data_dir is not None else base_data

    eval_sub = eval_cfg.synthetic_eval_subdir if synthetic else eval_cfg.eval_subdir
    transfer_sub = eval_cfg.synthetic_transfer_subdir if synthetic else eval_cfg.transfer_subdir
    probe_sub = eval_cfg.synthetic_probe_subdir if synthetic else eval_cfg.probe_subdir
    gate1_sub = eval_cfg.synthetic_gate1_subdir if synthetic else eval_cfg.gate1_subdir

    processed_sub = (
        config.dataset.synthetic_processed_subdir
        if config.dataset is not None and synthetic
        else (
            config.dataset.processed_subdir
            if config.dataset is not None
            else ("synthetic/processed" if synthetic else "processed")
        )
    )
    splits_sub = (
        config.splits.synthetic_splits_subdir
        if config.splits is not None and synthetic
        else (
            config.splits.splits_subdir
            if config.splits is not None
            else ("synthetic/splits" if synthetic else "splits")
        )
    )
    norm_sub = (
        config.normalization.synthetic_normalized_subdir
        if config.normalization is not None and synthetic
        else (
            config.normalization.normalized_subdir
            if config.normalization is not None
            else ("synthetic/normalized" if synthetic else "normalized")
        )
    )
    emb_sub = (
        config.embeddings.synthetic_embeddings_subdir
        if config.embeddings is not None and synthetic
        else (
            config.embeddings.embeddings_subdir
            if config.embeddings is not None
            else ("synthetic/embeddings" if synthetic else "embeddings")
        )
    )
    teacher_sub = (
        config.teacher.synthetic_teacher_subdir
        if config.teacher is not None and synthetic
        else (
            config.teacher.teacher_subdir
            if config.teacher is not None
            else ("synthetic/teacher" if synthetic else "teacher")
        )
    )

    out_transfer = (
        transfer_dir if transfer_dir is not None else base_data / transfer_sub / _TRANSFER_PAIR
    )
    out_registry = registry_dir if registry_dir is not None else base_data / gate1_sub

    deap_processed_dir = (
        deap_base / processed_sub
        if Path(processed_sub).name == _DEAP_DATASET
        else deap_base / processed_sub / _DEAP_DATASET
    )

    return Gate1Paths(
        deap_data_dir=deap_base,
        dens_data_dir=dens_base,
        deap_processed_dir=deap_processed_dir,
        deap_splits_dir=deap_base / splits_sub / _DEAP_DATASET,
        deap_normalized_root=deap_base / norm_sub / _DEAP_DATASET,
        deap_embeddings_root=deap_base / emb_sub / _DEAP_DATASET,
        deap_teacher_root=deap_base / teacher_sub / _DEAP_DATASET,
        deap_eval_multimodal_dir=deap_base / eval_sub / _DEAP_DATASET / "multimodal",
        deap_eval_full_multimodal_dir=deap_base / eval_sub / _DEAP_DATASET / "full_multimodal",
        deap_identity_probe_dir=deap_base / probe_sub / _DEAP_DATASET,
        dens_eval_multimodal_dir=dens_base / eval_sub / _DENS_DATASET / "multimodal",
        dens_identity_probe_dir=dens_base / probe_sub / _DENS_DATASET,
        transfer_dir=out_transfer,
        registry_dir=out_registry,
    )


def _check_no_symlink_chain(path: Path, *, stop_at: Path, label: str) -> None:
    if path.is_symlink():
        msg = f"Refusing symlink for {label}: {path}"
        raise EvaluationError(msg)
    stop_resolved = stop_at.resolve()
    for parent in path.parents:
        if parent.is_symlink():
            msg = f"Refusing symlink parent in {label}: {parent}"
            raise EvaluationError(msg)
        if parent.resolve() == stop_resolved:
            break


def _rel_posix_under(path: Path, root: Path, *, label: str) -> str:
    _check_no_symlink_chain(path, stop_at=root, label=label)
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        msg = f"{label} escapes trusted root {root}: {path}"
        raise EvaluationError(msg) from exc
    return rel


def _safe_optional_rel_posix(path: Path, root: Path) -> str | None:
    try:
        if path.is_symlink():
            return None
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def _read_audit_and_sha[T: BaseModel](
    path: Path,
    model_cls: type[T],
    *,
    max_bytes: int,
    label: str,
) -> tuple[T, str]:
    check_regular_bounded_file(path, max_bytes=max_bytes, label=label)
    try:
        parsed = read_bounded_json(path, model_cls, max_bytes=max_bytes)
    except (ComputeError, ValidationError) as exc:
        msg = f"Failed reading/validating {label} ({path}): {exc}"
        raise EvaluationError(msg) from exc
    return parsed, compute_file_sha256(path)


def _verify_eval_report_cfg_parity(
    report: EvalAuditReport,
    eval_cfg: EvalConfig,
    *,
    label: str,
) -> None:
    pairs: list[tuple[str, Any, Any]] = [
        ("primary_metric", report.primary_metric, eval_cfg.primary_metric),
        (
            "bootstrap_gating_targets",
            report.bootstrap_gating_targets,
            eval_cfg.bootstrap_gating_targets,
        ),
        ("gating_checkpoints", report.gating_checkpoints, eval_cfg.gating_checkpoints),
        ("concordance_enabled", report.concordance_enabled, eval_cfg.concordance_enabled),
        ("concordance_metric", report.concordance_metric, eval_cfg.concordance_metric),
        ("concordance_min_delta", report.concordance_min_delta, eval_cfg.concordance_min_delta),
        (
            "concordance_gating_targets",
            report.concordance_gating_targets,
            eval_cfg.concordance_gating_targets,
        ),
        (
            "concordance_aggregation",
            report.concordance_aggregation,
            eval_cfg.concordance_aggregation,
        ),
        (
            "concordance_require_ci_low_positive",
            report.concordance_require_ci_low_positive,
            eval_cfg.concordance_require_ci_low_positive,
        ),
    ]
    for field_name, actual, expected in pairs:
        if actual != expected:
            msg = (
                f"{label} config mismatch on {field_name}: "
                f"report={actual!r} != active_cfg={expected!r}"
            )
            raise EvaluationError(msg)


def _compute_mean_gated_primary_metric(
    *,
    rows: tuple[BootstrapComparisonResult, ...],
    candidate_model: str,
    eval_cfg: EvalConfig,
    label: str,
) -> float:
    expected_cells = (
        len(EVAL_PROTOCOLS)
        * len(eval_cfg.gating_checkpoints)
        * len(eval_cfg.bootstrap_gating_targets)
    )
    scores_by_cell: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        if (
            row.candidate_model == candidate_model
            and row.metric == eval_cfg.primary_metric
            and row.checkpoint_type in eval_cfg.gating_checkpoints
            and row.target in eval_cfg.bootstrap_gating_targets
        ):
            cell_key: tuple[str, str, str] = (row.protocol, row.checkpoint_type, row.target)
            scores_by_cell.setdefault(cell_key, []).append(float(row.candidate_score))

    if len(scores_by_cell) != expected_cells:
        msg = (
            f"{label} expected {expected_cells} unique gated primary cells, "
            f"got {len(scores_by_cell)}"
        )
        raise EvaluationError(msg)

    cell_means: list[float] = []
    for key in sorted(scores_by_cell):
        vals = scores_by_cell[key]
        ref = vals[0]
        for other in vals[1:]:
            if abs(other - ref) > eval_cfg.metric_verify_atol:
                msg = (
                    f"{label} inconsistent candidate_score across references at {key}: "
                    f"{other} vs {ref} (atol={eval_cfg.metric_verify_atol})"
                )
                raise EvaluationError(msg)
        cell_means.append(ref)
    return float(np.mean(np.asarray(cell_means, dtype=np.float64)))


def _format_marginal_eda_lift(
    *,
    rows: tuple[BootstrapComparisonResult, ...],
    eval_cfg: EvalConfig,
) -> str | None:
    expected_cells = (
        len(EVAL_PROTOCOLS)
        * len(eval_cfg.gating_checkpoints)
        * len(eval_cfg.bootstrap_gating_targets)
    )
    h2h = [
        r
        for r in rows
        if r.candidate_model == "full_multimodal_teacher"
        and r.reference_model == "multimodal_teacher"
        and r.metric == eval_cfg.primary_metric
        and r.checkpoint_type in eval_cfg.gating_checkpoints
        and r.target in eval_cfg.bootstrap_gating_targets
    ]
    if len(h2h) != expected_cells:
        return None
    ci_pos = sum(1 for r in h2h if r.passed)
    mean_delta = float(np.mean(np.asarray([r.delta_obs for r in h2h], dtype=np.float64)))
    parts = [f"vs multimodal: {ci_pos}/{expected_cells} CI>0", f"mean delta={mean_delta:+.4f}"]
    for target in eval_cfg.bootstrap_gating_targets:
        t_deltas = [r.delta_obs for r in h2h if r.target == target]
        if t_deltas:
            t_mean = float(np.mean(np.asarray(t_deltas, dtype=np.float64)))
            parts.append(f"{target} mean={t_mean:+.4f}")
    return ", ".join(parts)


def _load_deap_candidate_eval(
    *,
    eval_dir: Path,
    mode: EvalCandidateMode,
    eval_cfg: EvalConfig,
    synthetic: bool,
) -> CandidateEvalBundle:
    check_not_symlink_dir(eval_dir.parent, label=f"deap/{mode} eval parent")
    check_not_symlink_dir(eval_dir, label=f"deap/{mode} eval_dir")
    audit_path = eval_dir / EVAL_AUDIT_FILENAME
    boot_path = eval_dir / BOOTSTRAP_FILENAME
    label = f"deap/{mode} eval"

    report, audit_sha = _read_audit_and_sha(
        audit_path,
        EvalAuditReport,
        max_bytes=eval_cfg.max_audit_json_bytes,
        label=f"{label} audit",
    )
    if not report.passed:
        msg = f"{label} integrity check failed (passed=False): {audit_path}"
        raise EvaluationError(msg)
    if report.dataset != _DEAP_DATASET:
        msg = f"{label} dataset mismatch: expected {_DEAP_DATASET!r}, got {report.dataset!r}"
        raise EvaluationError(msg)
    if report.candidate_mode != mode:
        msg = f"{label} candidate_mode mismatch: expected {mode!r}, got {report.candidate_mode!r}"
        raise EvaluationError(msg)
    if report.is_synthetic != synthetic:
        msg = f"{label} is_synthetic mismatch: expected {synthetic}, got {report.is_synthetic}"
        raise EvaluationError(msg)
    _verify_eval_report_cfg_parity(report, eval_cfg, label=label)

    boot_table, boot_sha = read_bounded_eval_parquet_and_sha256(
        boot_path,
        max_bytes=eval_cfg.max_parquet_bytes,
        label=f"{label} bootstrap parquet",
    )
    if boot_sha != report.bootstrap_parquet_sha256:
        msg = (
            f"{label} bootstrap_parquet_sha256 mismatch: "
            f"disk={boot_sha[:12]} != report={report.bootstrap_parquet_sha256[:12]}"
        )
        raise EvaluationError(msg)
    validate_arrow_schema_strict(
        boot_table,
        BOOTSTRAP_ARROW_SCHEMA,
        label=f"{label} bootstrap parquet",
    )
    if boot_table.num_rows != report.bootstrap_row_count:
        msg = (
            f"{label} bootstrap row count mismatch: "
            f"disk={boot_table.num_rows} != report={report.bootstrap_row_count}"
        )
        raise EvaluationError(msg)

    try:
        boot_rows = tuple(
            BootstrapComparisonResult.model_validate(r) for r in boot_table.to_pylist()
        )
    except ValidationError as exc:
        msg = f"{label} bootstrap row schema error: {exc}"
        raise EvaluationError(msg) from exc

    mean_primary = _compute_mean_gated_primary_metric(
        rows=boot_rows,
        candidate_model=report.candidate_model,
        eval_cfg=eval_cfg,
        label=label,
    )

    r12_ref_models = {"eeg_only_teacher", eval_cfg.reference_classical_model}
    expected_cells = (
        len(EVAL_PROTOCOLS)
        * len(eval_cfg.gating_checkpoints)
        * len(eval_cfg.bootstrap_gating_targets)
    )
    expected_r12_slices = expected_cells * len(r12_ref_models)
    r12_rows = [
        r
        for r in boot_rows
        if r.candidate_model == report.candidate_model
        and r.metric == eval_cfg.primary_metric
        and r.checkpoint_type in eval_cfg.gating_checkpoints
        and r.target in eval_cfg.bootstrap_gating_targets
        and r.reference_model in r12_ref_models
    ]
    if len(r12_rows) != expected_r12_slices:
        msg = (
            f"{label} expected {expected_r12_slices} R1.2-reference bootstrap slices, "
            f"got {len(r12_rows)}"
        )
        raise EvaluationError(msg)
    r12_passed_count = sum(1 for r in r12_rows if r.passed)
    r12_boot_ok = r12_passed_count == expected_r12_slices

    marginal_summary: str | None = None
    if mode == "full_multimodal":
        marginal_summary = _format_marginal_eda_lift(rows=boot_rows, eval_cfg=eval_cfg)
        deap_gate_ok = (
            (r12_boot_ok and report.gate1_concordance_passed)
            if eval_cfg.gate1_deap_use_r12_equiv_for_full_mm
            else report.gate1_overall_passed
        )
    else:
        recomputed_mm_ok = r12_boot_ok and report.gate1_concordance_passed
        if report.gate1_overall_passed != recomputed_mm_ok:
            msg = (
                f"{label} gate1_overall_passed ({report.gate1_overall_passed}) mismatches "
                f"recomputed R1.2 bootstrap & concordance verdict ({recomputed_mm_ok})"
            )
            raise EvaluationError(msg)
        deap_gate_ok = recomputed_mm_ok

    return CandidateEvalBundle(
        mode=mode,
        report=report,
        audit_path=audit_path,
        audit_sha256=audit_sha,
        deap_gate_passed=deap_gate_ok,
        mean_primary_metric=mean_primary,
        r12_passed_count=r12_passed_count,
        r12_total_count=expected_r12_slices,
        marginal_eda_lift_summary=marginal_summary,
    )


def _select_champion_candidate(
    *,
    requested: Gate1CandidateModeChoice,
    candidates: Mapping[EvalCandidateMode, CandidateEvalBundle],
    atol: float,
) -> tuple[EvalCandidateMode, str]:
    if requested == "multimodal":
        if "multimodal" not in candidates:
            msg = "Requested candidate_mode='multimodal' but DEAP multimodal eval is missing"
            raise EvaluationError(msg)
        return ("multimodal", "explicit_candidate_mode_multimodal")

    if requested == "full_multimodal":
        if "full_multimodal" not in candidates:
            msg = (
                "Requested candidate_mode='full_multimodal' "
                "but DEAP full_multimodal eval is missing"
            )
            raise EvaluationError(msg)
        return ("full_multimodal", "explicit_candidate_mode_full_multimodal")

    has_mm = "multimodal" in candidates
    has_fmm = "full_multimodal" in candidates
    if has_mm and not has_fmm:
        return ("multimodal", "auto_fallback_full_multimodal_absent")
    if has_fmm and not has_mm:
        return ("full_multimodal", "auto_only_full_multimodal_present")
    if not has_mm and not has_fmm:
        msg = "No DEAP candidate eval artifacts found (neither multimodal nor full_multimodal)"
        raise EvaluationError(msg)

    mm = candidates["multimodal"]
    fmm = candidates["full_multimodal"]
    if fmm.deap_gate_passed and not mm.deap_gate_passed:
        return (
            "full_multimodal",
            "auto_full_multimodal_passed_deap_gate_while_multimodal_failed",
        )
    if mm.deap_gate_passed and not fmm.deap_gate_passed:
        return (
            "multimodal",
            "auto_multimodal_passed_deap_gate_while_full_multimodal_failed",
        )
    diff = fmm.mean_primary_metric - mm.mean_primary_metric
    if diff > atol:
        return (
            "full_multimodal",
            f"auto_full_multimodal_higher_mean_primary_metric_delta_{diff:+.6f}",
        )
    return (
        "multimodal",
        f"auto_parsimonious_tie_or_higher_multimodal_delta_{diff:+.6f}",
    )


def load_upstream_audits(
    *,
    paths: Gate1Paths,
    eval_cfg: EvalConfig,
    candidate_mode: Gate1CandidateModeChoice | None,
    expected_trainer: TeacherTrainerName | None,
    synthetic: bool,
) -> LoadedUpstreamAudits:
    """Load and validate all upstream Phase 1 audits with tamper-safe presence checks."""
    requested: Gate1CandidateModeChoice = (
        candidate_mode if candidate_mode is not None else eval_cfg.gate1_candidate_mode
    )
    warnings: list[str] = []
    found: dict[str, bool] = {}
    audit_shas: dict[str, str] = {}
    candidates: dict[EvalCandidateMode, CandidateEvalBundle] = {}

    mm_dir = paths.deap_eval_multimodal_dir
    fmm_dir = paths.deap_eval_full_multimodal_dir
    if fmm_dir.is_symlink():
        msg = f"Refusing symlink directory for deap/full_multimodal eval_dir: {fmm_dir}"
        raise EvaluationError(msg)
    if mm_dir.is_symlink():
        msg = f"Refusing symlink directory for deap/multimodal eval_dir: {mm_dir}"
        raise EvaluationError(msg)

    mm_exists = mm_dir.exists()
    fmm_exists = fmm_dir.exists()
    found["deap_eval_multimodal"] = mm_exists and (mm_dir / EVAL_AUDIT_FILENAME).is_file()
    found["deap_eval_full_multimodal"] = fmm_exists and (fmm_dir / EVAL_AUDIT_FILENAME).is_file()

    if requested in ("auto", "multimodal"):
        if not mm_exists:
            if eval_cfg.gate1_require_deap_eval or requested == "multimodal":
                msg = f"Missing required DEAP multimodal eval directory: {mm_dir}"
                raise EvaluationError(msg)
        else:
            mm_bundle = _load_deap_candidate_eval(
                eval_dir=mm_dir,
                mode="multimodal",
                eval_cfg=eval_cfg,
                synthetic=synthetic,
            )
            candidates["multimodal"] = mm_bundle
            audit_shas["deap_eval_multimodal"] = mm_bundle.audit_sha256

    if requested == "full_multimodal":
        if not fmm_exists:
            msg = f"Missing required DEAP full_multimodal eval directory: {fmm_dir}"
            raise EvaluationError(msg)
        fmm_bundle = _load_deap_candidate_eval(
            eval_dir=fmm_dir,
            mode="full_multimodal",
            eval_cfg=eval_cfg,
            synthetic=synthetic,
        )
        candidates["full_multimodal"] = fmm_bundle
        audit_shas["deap_eval_full_multimodal"] = fmm_bundle.audit_sha256
    elif requested == "auto" and fmm_exists:
        # Tamper-safe: if full_multimodal directory is present on disk, corrupt/failed MUST raise.
        fmm_bundle = _load_deap_candidate_eval(
            eval_dir=fmm_dir,
            mode="full_multimodal",
            eval_cfg=eval_cfg,
            synthetic=synthetic,
        )
        candidates["full_multimodal"] = fmm_bundle
        audit_shas["deap_eval_full_multimodal"] = fmm_bundle.audit_sha256

    selected_mode, selection_reason = _select_champion_candidate(
        requested=requested,
        candidates=candidates,
        atol=eval_cfg.metric_verify_atol,
    )

    required_teacher_modes: list[str] = ["eeg_only", "multimodal"]
    if selected_mode == "full_multimodal":
        required_teacher_modes.append("full_multimodal")

    deap_teacher_audits: dict[str, tuple[UpstreamChampionTeacherAudit, Path, str]] = {}
    for t_mode in required_teacher_modes:
        t_dir = paths.deap_teacher_root / t_mode
        check_not_symlink_dir(t_dir.parent, label=f"deap teacher parent ({t_mode})")
        check_not_symlink_dir(t_dir, label=f"deap teacher_dir ({t_mode})")
        t_audit_path = t_dir / TEACHER_AUDIT_FILENAME
        t_audit, t_sha = _read_audit_and_sha(
            t_audit_path,
            UpstreamChampionTeacherAudit,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"deap/{t_mode} teacher_audit",
        )
        if not t_audit.passed:
            msg = f"deap/{t_mode} teacher_audit integrity failed (passed=False): {t_audit_path}"
            raise EvaluationError(msg)
        if t_audit.dataset != _DEAP_DATASET:
            msg = f"deap/{t_mode} teacher dataset mismatch: got {t_audit.dataset!r}"
            raise EvaluationError(msg)
        if t_audit.mode != t_mode:
            msg = f"deap/{t_mode} teacher mode mismatch: got {t_audit.mode!r}"
            raise EvaluationError(msg)
        if t_audit.is_synthetic != synthetic:
            msg = (
                f"deap/{t_mode} teacher is_synthetic mismatch: "
                f"expected {synthetic}, got {t_audit.is_synthetic}"
            )
            raise EvaluationError(msg)
        deap_teacher_audits[t_mode] = (t_audit, t_audit_path, t_sha)
        audit_shas[f"deap_teacher_{t_mode}"] = t_sha

    champ_trainer = deap_teacher_audits[selected_mode][0].trainer
    if expected_trainer is not None and champ_trainer != expected_trainer:
        msg = (
            f"Trainer mismatch for deap/{selected_mode}: "
            f"expected {expected_trainer!r}, got {champ_trainer!r}"
        )
        raise EvaluationError(msg)

    # DENS Native Eval (optional or required per config)
    dens_eval_path = paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME
    found["dens_native_eval"] = (
        not paths.dens_eval_multimodal_dir.is_symlink() and dens_eval_path.is_file()
    )
    dens_eval: tuple[EvalAuditReport, Path, str] | None = None
    if eval_cfg.gate1_audit_dens_native:
        if paths.dens_eval_multimodal_dir.is_symlink():
            msg = f"Refusing symlink directory for dens eval_dir: {paths.dens_eval_multimodal_dir}"
            raise EvaluationError(msg)
        if dens_eval_path.exists() or dens_eval_path.is_symlink():
            d_report, d_sha = _read_audit_and_sha(
                dens_eval_path,
                EvalAuditReport,
                max_bytes=eval_cfg.max_audit_json_bytes,
                label="dens/multimodal eval_audit",
            )
            if not d_report.passed:
                msg = f"dens/multimodal eval integrity failed (passed=False): {dens_eval_path}"
                raise EvaluationError(msg)
            if d_report.dataset != _DENS_DATASET:
                msg = f"dens/multimodal eval dataset mismatch: got {d_report.dataset!r}"
                raise EvaluationError(msg)
            if d_report.candidate_mode != "multimodal":
                msg = (
                    "dens/multimodal eval candidate_mode mismatch: "
                    f"expected 'multimodal', got {d_report.candidate_mode!r}"
                )
                raise EvaluationError(msg)
            if d_report.is_synthetic != synthetic:
                msg = (
                    f"dens/multimodal eval is_synthetic mismatch: "
                    f"expected {synthetic}, got {d_report.is_synthetic}"
                )
                raise EvaluationError(msg)
            dens_eval = (d_report, dens_eval_path, d_sha)
            audit_shas["dens_native_eval"] = d_sha
        elif eval_cfg.gate1_require_dens_native:
            msg = f"Missing required DENS native eval audit: {dens_eval_path}"
            raise EvaluationError(msg)

    # Zero-shot DEAP -> DENS Transfer
    transfer_path = paths.transfer_dir / TRANSFER_AUDIT_FILENAME
    found["deap_to_dens_transfer"] = not paths.transfer_dir.is_symlink() and transfer_path.is_file()
    transfer_audit: tuple[TransferAuditReport, Path, str] | None = None
    if paths.transfer_dir.is_symlink():
        msg = f"Refusing symlink directory for transfer_dir: {paths.transfer_dir}"
        raise EvaluationError(msg)
    if transfer_path.exists() or transfer_path.is_symlink():
        tr_report, tr_sha = _read_audit_and_sha(
            transfer_path,
            TransferAuditReport,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label="deap_to_dens transfer_audit",
        )
        if not tr_report.passed:
            msg = f"deap_to_dens transfer integrity failed (passed=False): {transfer_path}"
            raise EvaluationError(msg)
        if tr_report.is_synthetic != synthetic:
            msg = (
                f"deap_to_dens transfer is_synthetic mismatch: "
                f"expected {synthetic}, got {tr_report.is_synthetic}"
            )
            raise EvaluationError(msg)
        transfer_audit = (tr_report, transfer_path, tr_sha)
        audit_shas["deap_to_dens_transfer"] = tr_sha
    elif eval_cfg.gate1_require_transfer:
        msg = f"Missing required DEAP -> DENS transfer audit: {transfer_path}"
        raise EvaluationError(msg)

    # DEAP & DENS Identity Probes
    deap_id_probe: tuple[IdentityProbeAuditReport, Path, str] | None = None
    deap_idp_path = paths.deap_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
    found["deap_identity_probe"] = (
        not paths.deap_identity_probe_dir.is_symlink() and deap_idp_path.is_file()
    )
    if paths.deap_identity_probe_dir.is_symlink():
        msg = (
            "Refusing symlink directory for deap identity_probe_dir: "
            f"{paths.deap_identity_probe_dir}"
        )
        raise EvaluationError(msg)
    if deap_idp_path.exists() or deap_idp_path.is_symlink():
        dp_report, dp_sha = _read_audit_and_sha(
            deap_idp_path,
            IdentityProbeAuditReport,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label="deap identity_probe_audit",
        )
        if not dp_report.passed:
            msg = f"deap identity_probe integrity failed (passed=False): {deap_idp_path}"
            raise EvaluationError(msg)
        if dp_report.dataset != _DEAP_DATASET:
            msg = f"deap identity_probe dataset mismatch: got {dp_report.dataset!r}"
            raise EvaluationError(msg)
        if dp_report.is_synthetic != synthetic:
            msg = (
                f"deap identity_probe is_synthetic mismatch: "
                f"expected {synthetic}, got {dp_report.is_synthetic}"
            )
            raise EvaluationError(msg)
        deap_id_probe = (dp_report, deap_idp_path, dp_sha)
        audit_shas["deap_identity_probe"] = dp_sha
    elif eval_cfg.gate1_require_identity_probe:
        msg = f"Missing required DEAP identity_probe audit: {deap_idp_path}"
        raise EvaluationError(msg)

    dens_id_probe: tuple[IdentityProbeAuditReport, Path, str] | None = None
    dens_idp_path = paths.dens_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
    found["dens_identity_probe"] = (
        not paths.dens_identity_probe_dir.is_symlink() and dens_idp_path.is_file()
    )
    if paths.dens_identity_probe_dir.is_symlink():
        msg = (
            "Refusing symlink directory for dens identity_probe_dir: "
            f"{paths.dens_identity_probe_dir}"
        )
        raise EvaluationError(msg)
    if dens_idp_path.exists() or dens_idp_path.is_symlink():
        dsp_report, dsp_sha = _read_audit_and_sha(
            dens_idp_path,
            IdentityProbeAuditReport,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label="dens identity_probe_audit",
        )
        if not dsp_report.passed:
            msg = f"dens identity_probe integrity failed (passed=False): {dens_idp_path}"
            raise EvaluationError(msg)
        if dsp_report.dataset != _DENS_DATASET:
            msg = f"dens identity_probe dataset mismatch: got {dsp_report.dataset!r}"
            raise EvaluationError(msg)
        if dsp_report.is_synthetic != synthetic:
            msg = (
                f"dens identity_probe is_synthetic mismatch: "
                f"expected {synthetic}, got {dsp_report.is_synthetic}"
            )
            raise EvaluationError(msg)
        dens_id_probe = (dsp_report, dens_idp_path, dsp_sha)
        audit_shas["dens_identity_probe"] = dsp_sha
    elif eval_cfg.gate1_require_identity_probe:
        msg = f"Missing required DENS identity_probe audit: {dens_idp_path}"
        raise EvaluationError(msg)

    return LoadedUpstreamAudits(
        selection_mode_requested=requested,
        selected_mode=selected_mode,
        selection_reason=selection_reason,
        candidates=candidates,
        deap_teacher_audits=deap_teacher_audits,
        deap_id_probe=deap_id_probe,
        dens_eval=dens_eval,
        dens_id_probe=dens_id_probe,
        transfer_audit=transfer_audit,
        trainer=champ_trainer,
        upstream_audits_found=found,
        upstream_audit_sha256s=audit_shas,
        warnings=tuple(warnings),
    )


def _cap_lineage_errors(errors: list[str]) -> tuple[str, ...]:
    if len(errors) <= _MAX_LINEAGE_ERRORS:
        return tuple(errors)
    overflow = len(errors) - (_MAX_LINEAGE_ERRORS - 1)
    return (*errors[: _MAX_LINEAGE_ERRORS - 1], f"... (+{overflow} more lineage errors)")


def _check_digest_eq(
    errors: list[str],
    *,
    label: str,
    actual: str | None,
    expected: str,
) -> None:
    if actual != expected:
        act_str = actual[:12] if actual is not None else "MISSING"
        errors.append(f"{label}: {act_str} != {expected[:12]}")


def verify_cross_story_lineage(
    *,
    loaded: LoadedUpstreamAudits,
    expected_trainer: TeacherTrainerName | None,
) -> tuple[bool, tuple[str, ...], str, str | None]:
    """Verify exact field-level DEAP and DENS cross-story SHA-256 lineage parity."""
    errors: list[str] = []
    mode = loaded.selected_mode
    champ_bundle = loaded.candidates[mode]
    deap_eval = champ_bundle.report
    champ_t, _champ_t_path, champ_t_sha = loaded.deap_teacher_audits[mode]
    mm_t, _mm_t_path, mm_t_sha = loaded.deap_teacher_audits["multimodal"]
    eeg_t, _eeg_t_path, eeg_t_sha = loaded.deap_teacher_audits["eeg_only"]

    # 1. Global trainer parity
    trainer_ref = champ_t.trainer
    if expected_trainer is not None and trainer_ref != expected_trainer:
        errors.append(
            f"trainer mismatch: champion={trainer_ref!r} != expected={expected_trainer!r}"
        )
    for label, other_trainer in (
        ("deap_teacher_multimodal.trainer", mm_t.trainer),
        ("deap_teacher_eeg_only.trainer", eeg_t.trainer),
    ):
        if other_trainer != trainer_ref:
            errors.append(f"{label}: {other_trainer!r} != {trainer_ref!r}")
    if loaded.deap_id_probe is not None and loaded.deap_id_probe[0].trainer != trainer_ref:
        errors.append(
            f"deap_id_probe.trainer: {loaded.deap_id_probe[0].trainer!r} != {trainer_ref!r}"
        )
    if loaded.transfer_audit is not None and loaded.transfer_audit[0].trainer != trainer_ref:
        errors.append(
            f"transfer_audit.trainer: {loaded.transfer_audit[0].trainer!r} != {trainer_ref!r}"
        )
    if loaded.dens_id_probe is not None and loaded.dens_id_probe[0].trainer != trainer_ref:
        errors.append(
            f"dens_id_probe.trainer: {loaded.dens_id_probe[0].trainer!r} != {trainer_ref!r}"
        )

    # 2. DEAP intra-dataset lineage
    deap_manifest_sha = champ_t.manifest_sha256
    _check_digest_eq(
        errors,
        label="deap_teacher_multimodal.manifest_sha256",
        actual=mm_t.manifest_sha256,
        expected=deap_manifest_sha,
    )
    _check_digest_eq(
        errors,
        label="deap_teacher_eeg_only.manifest_sha256",
        actual=eeg_t.manifest_sha256,
        expected=deap_manifest_sha,
    )
    _check_digest_eq(
        errors,
        label="deap_eval.manifest_sha256",
        actual=deap_eval.manifest_sha256,
        expected=deap_manifest_sha,
    )

    deap_splits = champ_t.split_sha256_by_protocol
    if mm_t.split_sha256_by_protocol != deap_splits:
        errors.append("deap_teacher_multimodal.split_sha256_by_protocol drift")
    if eeg_t.split_sha256_by_protocol != deap_splits:
        errors.append("deap_teacher_eeg_only.split_sha256_by_protocol drift")
    if deap_eval.split_sha256_by_protocol != deap_splits:
        errors.append("deap_eval.split_sha256_by_protocol drift")

    _check_digest_eq(
        errors,
        label="deap_eval.candidate_teacher_audit_sha256",
        actual=deap_eval.candidate_teacher_audit_sha256,
        expected=champ_t_sha,
    )
    _check_digest_eq(
        errors,
        label="deap_eval.reference_teacher_audit_sha256_by_mode[eeg_only]",
        actual=deap_eval.reference_teacher_audit_sha256_by_mode.get("eeg_only"),
        expected=eeg_t_sha,
    )
    _check_digest_eq(
        errors,
        label="deap_eval.candidate_oof_sha256",
        actual=deap_eval.candidate_oof_sha256,
        expected=champ_t.oof_sha256,
    )

    if mode == "full_multimodal":
        _check_digest_eq(
            errors,
            label="deap_eval.reference_teacher_audit_sha256_by_mode[multimodal]",
            actual=deap_eval.reference_teacher_audit_sha256_by_mode.get("multimodal"),
            expected=mm_t_sha,
        )
        for mod in ("eeg", "ppg"):
            c_prov = champ_t.modality_provenance.get(mod)
            m_prov = mm_t.modality_provenance.get(mod)
            if c_prov is None or m_prov is None:
                errors.append(f"deap full_multimodal vs multimodal missing modality {mod!r}")
                continue
            for attr in (
                "encoder_name",
                "embedding_dim",
                "encoder_config_hash",
                "input_parquet_sha256",
                "fold_stats_sha256",
                "norm_audit_config_hash",
            ):
                cv = getattr(c_prov, attr)
                mv = getattr(m_prov, attr)
                if cv != mv:
                    errors.append(f"deap shared modality[{mod}].{attr}: {cv!r} != {mv!r}")

    if loaded.deap_id_probe is not None:
        dp = loaded.deap_id_probe[0]
        _check_digest_eq(
            errors,
            label="deap_id_probe.manifest_sha256",
            actual=dp.manifest_sha256,
            expected=deap_manifest_sha,
        )
        if dp.split_sha256_by_protocol != deap_splits:
            errors.append("deap_id_probe.split_sha256_by_protocol drift")
        _check_digest_eq(
            errors,
            label=f"deap_id_probe.teacher_audit_sha256_by_mode[{mode}]",
            actual=dp.teacher_audit_sha256_by_mode.get(mode),
            expected=champ_t_sha,
        )
        _check_digest_eq(
            errors,
            label="deap_id_probe.teacher_audit_sha256_by_mode[eeg_only]",
            actual=dp.teacher_audit_sha256_by_mode.get("eeg_only"),
            expected=eeg_t_sha,
        )
        _check_digest_eq(
            errors,
            label=f"deap_id_probe.teacher_latents_sha256_by_mode[{mode}]",
            actual=dp.teacher_latents_sha256_by_mode.get(mode),
            expected=champ_t.latents_sha256,
        )
        if mode == "full_multimodal":
            _check_digest_eq(
                errors,
                label="deap_id_probe.teacher_audit_sha256_by_mode[multimodal]",
                actual=dp.teacher_audit_sha256_by_mode.get("multimodal"),
                expected=mm_t_sha,
            )

    # 3. DEAP -> DENS Transfer bridge parity
    dens_manifests: dict[str, str] = {}
    if loaded.transfer_audit is not None:
        tr = loaded.transfer_audit[0]
        if tr.source_dataset != _DEAP_DATASET:
            errors.append(f"transfer_audit.source_dataset: {tr.source_dataset!r} != 'deap'")
        if tr.target_dataset != _DENS_DATASET:
            errors.append(f"transfer_audit.target_dataset: {tr.target_dataset!r} != 'dens'")
        _check_digest_eq(
            errors,
            label="transfer_audit.source_manifest_sha256",
            actual=tr.source_manifest_sha256,
            expected=deap_manifest_sha,
        )
        _check_digest_eq(
            errors,
            label="transfer_audit.source_teacher_audit_sha256_by_mode[multimodal]",
            actual=tr.source_teacher_audit_sha256_by_mode.get("multimodal"),
            expected=mm_t_sha,
        )
        _check_digest_eq(
            errors,
            label="transfer_audit.source_teacher_audit_sha256_by_mode[eeg_only]",
            actual=tr.source_teacher_audit_sha256_by_mode.get("eeg_only"),
            expected=eeg_t_sha,
        )
        for bridge_mod in ("eeg", "ppg"):
            b_mod: Modality = "eeg" if bridge_mod == "eeg" else "ppg"
            tr_mod = tr.modality_parity.get(b_mod)
            ch_mod = champ_t.modality_provenance.get(b_mod)
            if tr_mod is None or ch_mod is None:
                errors.append(f"transfer_audit.modality_parity missing modality {b_mod!r}")
                continue
            if tr_mod.encoder_name != ch_mod.encoder_name:
                errors.append(
                    f"transfer modality[{b_mod}].encoder_name: "
                    f"{tr_mod.encoder_name!r} != {ch_mod.encoder_name!r}"
                )
            if tr_mod.embedding_dim != ch_mod.embedding_dim:
                errors.append(
                    f"transfer modality[{b_mod}].embedding_dim: "
                    f"{tr_mod.embedding_dim} != {ch_mod.embedding_dim}"
                )
            _check_digest_eq(
                errors,
                label=f"transfer modality[{b_mod}].encoder_config_hash",
                actual=tr_mod.encoder_config_hash,
                expected=ch_mod.encoder_config_hash,
            )
            _check_digest_eq(
                errors,
                label=f"transfer modality[{b_mod}].source_fold_stats_sha256",
                actual=tr_mod.source_fold_stats_sha256,
                expected=ch_mod.fold_stats_sha256,
            )
        dens_manifests["transfer_audit"] = tr.target_manifest_sha256

    # 4. DENS cross-story parity
    if loaded.dens_eval is not None:
        dens_manifests["dens_eval"] = loaded.dens_eval[0].manifest_sha256
    if loaded.dens_id_probe is not None:
        dens_manifests["dens_id_probe"] = loaded.dens_id_probe[0].manifest_sha256

    dens_manifest_sha: str | None = None
    if dens_manifests:
        unique_dens_shas = set(dens_manifests.values())
        dens_manifest_sha = next(iter(dens_manifests.values()))
        if len(unique_dens_shas) > 1:
            detail = ", ".join(f"{k}={v[:12]}" for k, v in sorted(dens_manifests.items()))
            errors.append(f"DENS manifest_sha256 drift: {detail}")

    if loaded.dens_eval is not None and loaded.dens_id_probe is not None:
        de = loaded.dens_eval[0]
        di = loaded.dens_id_probe[0]
        if de.split_sha256_by_protocol != di.split_sha256_by_protocol:
            errors.append("dens_eval vs dens_id_probe split_sha256_by_protocol drift")
        _check_digest_eq(
            errors,
            label="dens_eval.candidate_teacher_audit vs dens_id_probe[multimodal]",
            actual=di.teacher_audit_sha256_by_mode.get("multimodal"),
            expected=de.candidate_teacher_audit_sha256,
        )
        _check_digest_eq(
            errors,
            label="dens_eval.reference_teacher_audit[eeg_only] vs dens_id_probe[eeg_only]",
            actual=di.teacher_audit_sha256_by_mode.get("eeg_only"),
            expected=de.reference_teacher_audit_sha256_by_mode.get("eeg_only", ""),
        )

    if loaded.transfer_audit is not None and loaded.dens_id_probe is not None:
        tr = loaded.transfer_audit[0]
        di = loaded.dens_id_probe[0]
        for dens_mod in ("eeg", "ppg"):
            d_mod: Modality = "eeg" if dens_mod == "eeg" else "ppg"
            tr_m = tr.modality_parity.get(d_mod)
            di_m = di.modality_provenance.get(d_mod)
            if tr_m is not None and di_m is not None and tr_m.encoder_name == di_m.encoder_name:
                _check_digest_eq(
                    errors,
                    label=f"dens transfer vs id_probe embedding_audit_sha256[{d_mod}]",
                    actual=tr.target_embedding_audit_sha256_by_modality.get(d_mod),
                    expected=di_m.embedding_audit_sha256,
                )

    capped = _cap_lineage_errors(errors)
    return (len(errors) == 0, capped, deap_manifest_sha, dens_manifest_sha)


def _charge_bytes(current: int, added: int, *, budget: int, label: str) -> int:
    updated = current + added
    if updated > budget:
        msg = (
            f"Cumulative Gate 1 verification byte budget exceeded at {label}: "
            f"{updated} > {budget} bytes"
        )
        raise EvaluationError(msg)
    return updated


def verify_and_collect_frozen_bundle(
    *,
    paths: Gate1Paths,
    eval_cfg: EvalConfig,
    champion_audit: UpstreamChampionTeacherAudit,
    champion_audit_path: Path,
    champion_audit_sha: str,
) -> FrozenBundleVerification:
    """Deep-verify every Phase 2 artifact and .safetensors checkpoint referenced by champion."""
    n_ckpts = len(champion_audit.fold_records) * 2
    if n_ckpts > eval_cfg.gate1_max_referenced_checkpoints:
        msg = (
            f"Referenced checkpoint count ({n_ckpts}) exceeds "
            f"gate1_max_referenced_checkpoints ({eval_cfg.gate1_max_referenced_checkpoints})"
        )
        raise EvaluationError(msg)

    n_parquets = 1 + len(EVAL_PROTOCOLS) + 2 + 2 * len(champion_audit.modalities)
    n_audits = 1 + len(champion_audit.modalities)
    byte_budget = (
        eval_cfg.gate1_max_referenced_checkpoints * eval_cfg.transfer_max_checkpoint_bytes
        + n_parquets * eval_cfg.max_parquet_bytes
        + n_audits * eval_cfg.max_audit_json_bytes
    )
    bytes_used = 0
    artifact_count = 0

    def _verify_file_sha(path: Path, expected_sha: str, *, max_bytes: int, label: str) -> str:
        nonlocal bytes_used, artifact_count
        rel_path = _rel_posix_under(path, paths.deap_data_dir, label=label)
        size = check_regular_bounded_file(path, max_bytes=max_bytes, label=label)
        bytes_used = _charge_bytes(bytes_used, size, budget=byte_budget, label=label)
        actual_sha = compute_file_sha256(path)
        if actual_sha != expected_sha:
            msg = (
                f"Frozen artifact SHA-256 mismatch for {label} ({path}): "
                f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )
            raise EvaluationError(msg)
        artifact_count += 1
        return rel_path

    manifest_rel = _verify_file_sha(
        paths.deap_manifest_path,
        champion_audit.manifest_sha256,
        max_bytes=eval_cfg.max_parquet_bytes,
        label="deap manifest.parquet",
    )

    split_cols = ("protocol", "fold_id", "window_id", "role")
    split_rel_paths: dict[SplitProtocol, str] = {}
    split_shas: dict[SplitProtocol, str] = {}
    for proto in EVAL_PROTOCOLS:
        expected_split_sha = champion_audit.split_sha256_by_protocol.get(proto)
        if expected_split_sha is None:
            msg = f"Champion teacher_audit missing split_sha256 for protocol {proto!r}"
            raise EvaluationError(msg)
        sp_path = paths.deap_splits_dir / f"{proto}.parquet"
        label = f"deap splits/{proto}.parquet"
        rel_path = _rel_posix_under(sp_path, paths.deap_data_dir, label=label)
        size = check_regular_bounded_file(
            sp_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=label,
        )
        bytes_used = _charge_bytes(bytes_used, size, budget=byte_budget, label=label)
        split_table, _ = read_bounded_eval_parquet_and_sha256(
            sp_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=label,
            columns=split_cols,
        )
        try:
            actual_split_sha = compute_split_sha256(split_table)
        except (KeyError, ValueError) as exc:
            msg = f"Invalid split table for {label} ({sp_path}): {exc}"
            raise EvaluationError(msg) from exc
        if actual_split_sha != expected_split_sha:
            msg = (
                f"Frozen artifact SHA-256 mismatch for {label} ({sp_path}): "
                f"expected {expected_split_sha[:12]}, got {actual_split_sha[:12]}"
            )
            raise EvaluationError(msg)
        artifact_count += 1
        split_rel_paths[proto] = rel_path
        split_shas[proto] = expected_split_sha

    teacher_dir = champion_audit_path.parent
    teacher_audit_rel = _verify_file_sha(
        champion_audit_path,
        champion_audit_sha,
        max_bytes=eval_cfg.max_audit_json_bytes,
        label=f"deap/{champion_audit.mode}/teacher_audit.json",
    )
    oof_rel = _verify_file_sha(
        teacher_dir / _OOF_FILENAME,
        champion_audit.oof_sha256,
        max_bytes=eval_cfg.max_parquet_bytes,
        label=f"deap/{champion_audit.mode}/{_OOF_FILENAME}",
    )
    latents_rel = _verify_file_sha(
        teacher_dir / _LATENTS_FILENAME,
        champion_audit.latents_sha256,
        max_bytes=eval_cfg.max_parquet_bytes,
        label=f"deap/{champion_audit.mode}/{_LATENTS_FILENAME}",
    )

    modality_records: dict[Modality, FrozenModalityRecord] = {}
    modality_dims: dict[Modality, int] = {}
    for mod in champion_audit.modalities:
        prov = champion_audit.modality_provenance.get(mod)
        if prov is None:
            msg = f"Champion teacher_audit missing modality_provenance for {mod!r}"
            raise EvaluationError(msg)
        modality_dims[mod] = prov.embedding_dim
        norm_dir = paths.deap_normalized_root / mod / prov.encoder_name
        emb_dir = paths.deap_embeddings_root / mod / prov.encoder_name
        input_path = (
            norm_dir / _CENTERED_EMBEDDINGS_FILENAME
            if prov.apply_subject_baseline_centering
            else emb_dir / _RAW_EMBEDDINGS_FILENAME
        )
        input_rel = _verify_file_sha(
            input_path,
            prov.input_parquet_sha256,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=f"deap input embeddings ({mod}/{prov.encoder_name})",
        )
        fold_stats_path = norm_dir / _FOLD_STATS_FILENAME
        fold_stats_rel = _verify_file_sha(
            fold_stats_path,
            prov.fold_stats_sha256,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=f"deap fold_stats ({mod}/{prov.encoder_name})",
        )
        norm_audit_path = norm_dir / _NORM_AUDIT_FILENAME
        norm_audit_label = f"deap normalization_audit ({mod}/{prov.encoder_name})"
        norm_audit_rel = _rel_posix_under(
            norm_audit_path,
            paths.deap_data_dir,
            label=norm_audit_label,
        )
        norm_audit_size = check_regular_bounded_file(
            norm_audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=norm_audit_label,
        )
        bytes_used = _charge_bytes(
            bytes_used,
            norm_audit_size,
            budget=byte_budget,
            label=norm_audit_label,
        )
        norm_audit_sha = compute_file_sha256(norm_audit_path)
        artifact_count += 1

        modality_records[mod] = FrozenModalityRecord(
            modality=mod,
            encoder_name=prov.encoder_name,
            embedding_dim=prov.embedding_dim,
            encoder_config_hash=prov.encoder_config_hash,
            norm_audit_config_hash=prov.norm_audit_config_hash,
            apply_subject_baseline_centering=prov.apply_subject_baseline_centering,
            apply_fold_local_zscore=prov.apply_fold_local_zscore,
            fold_calibration_subset=prov.fold_calibration_subset,
            input_parquet_rel_path=input_rel,
            input_parquet_sha256=prov.input_parquet_sha256,
            fold_stats_rel_path=fold_stats_rel,
            fold_stats_sha256=prov.fold_stats_sha256,
            normalization_audit_rel_path=norm_audit_rel,
            normalization_audit_sha256=norm_audit_sha,
        )

    expected_shapes = expected_teacher_tensor_shapes(
        champion_audit.modalities,
        modality_dims,
        proj_dim=champion_audit.proj_dim,
        latent_dim=champion_audit.latent_dim,
    )

    sorted_folds = sorted(champion_audit.fold_records, key=lambda r: (r.protocol, r.fold_id))
    frozen_folds: list[FrozenFoldCheckpointRecord] = []
    ckpt_count = 0
    for rec in sorted_folds:
        vk_path = teacher_dir / rec.vk_checkpoint_rel_path
        fin_path = teacher_dir / rec.final_checkpoint_rel_path
        rel_by_tag: dict[str, str] = {}
        for tag, ckpt_path, expected_sha in (
            ("vk", vk_path, rec.vk_checkpoint_sha256),
            ("final", fin_path, rec.final_checkpoint_sha256),
        ):
            ckpt_label = f"{rec.protocol}/fold_{rec.fold_id}/{tag}.safetensors"
            rel_by_tag[tag] = _rel_posix_under(
                ckpt_path,
                paths.deap_data_dir,
                label=ckpt_label,
            )
            if not ckpt_path.name.endswith(".safetensors"):
                msg = (
                    f"Refusing non-.safetensors checkpoint for "
                    f"{rec.protocol}/fold_{rec.fold_id} {tag}: {ckpt_path}"
                )
                raise EvaluationError(msg)
            ckpt_size = check_regular_bounded_file(
                ckpt_path,
                max_bytes=eval_cfg.transfer_max_checkpoint_bytes,
                label=ckpt_label,
            )
            bytes_used = _charge_bytes(
                bytes_used,
                ckpt_size,
                budget=byte_budget,
                label=ckpt_label,
            )
            read_verified_f32_safetensors(
                ckpt_path,
                expected_sha256=expected_sha,
                max_bytes=eval_cfg.transfer_max_checkpoint_bytes,
                expected_shapes=expected_shapes,
                trusted_root=paths.deap_data_dir,
            )
            ckpt_count += 1
            artifact_count += 1

        vk_rel = rel_by_tag["vk"]
        fin_rel = rel_by_tag["final"]
        frozen_folds.append(
            FrozenFoldCheckpointRecord(
                protocol=rec.protocol,
                fold_id=rec.fold_id,
                fold_seed=rec.fold_seed,
                n_train_windows=rec.n_train_windows,
                n_val_windows=rec.n_val_windows,
                n_test_windows=rec.n_test_windows,
                vk_epoch=rec.vk_epoch,
                final_epoch=rec.final_epoch,
                pos_weight_valence=rec.pos_weight_valence,
                pos_weight_arousal=rec.pos_weight_arousal,
                vk_checkpoint_rel_path=vk_rel,
                vk_checkpoint_sha256=rec.vk_checkpoint_sha256,
                final_checkpoint_rel_path=fin_rel,
                final_checkpoint_sha256=rec.final_checkpoint_sha256,
            )
        )

    return FrozenBundleVerification(
        manifest_rel_path=manifest_rel,
        manifest_sha256=champion_audit.manifest_sha256,
        split_rel_paths_by_protocol=split_rel_paths,
        split_sha256_by_protocol=split_shas,
        teacher_audit_rel_path=teacher_audit_rel,
        teacher_audit_sha256=champion_audit_sha,
        oof_predictions_rel_path=oof_rel,
        oof_predictions_sha256=champion_audit.oof_sha256,
        teacher_latents_rel_path=latents_rel,
        teacher_latents_sha256=champion_audit.latents_sha256,
        modality_records=modality_records,
        fold_checkpoints=tuple(frozen_folds),
        verified_checkpoint_count=ckpt_count,
        verified_artifact_count=artifact_count,
    )


def build_gate1_checks(
    *,
    paths: Gate1Paths,
    eval_cfg: EvalConfig,
    loaded: LoadedUpstreamAudits,
    lineage_passed: bool,
    lineage_errors: tuple[str, ...],
) -> tuple[tuple[Gate1CheckItem, ...], int, int, bool]:
    """Assemble the 6 canonical Gate1CheckItem records and compute Gate 1 overall verdict."""
    champ = loaded.candidates[loaded.selected_mode]
    fmm_caveat: tuple[str, ...] = (
        (DENS_NO_EDA_CAVEAT,) if loaded.selected_mode == "full_multimodal" else ()
    )

    deap_detail = (
        f"mode={champ.mode}, r12_boot={champ.r12_passed_count}/{champ.r12_total_count}, "
        f"conc_ok={champ.report.gate1_concordance_passed}, "
        f"mean_{eval_cfg.primary_metric}={champ.mean_primary_metric:.4f}"
    )
    deap_item = Gate1CheckItem(
        name="deap_primary_eval",
        required=eval_cfg.gate1_require_deap_eval,
        evaluated=True,
        integrity_passed=champ.report.passed,
        passed=champ.deap_gate_passed,
        summary_metric=champ.mean_primary_metric,
        detail=deap_detail,
        caveats=(),
        source_audit_rel_path=_safe_optional_rel_posix(champ.audit_path, paths.deap_data_dir),
        source_audit_sha256=champ.audit_sha256,
    )

    if loaded.dens_eval is not None:
        dr, dpath, dsha = loaded.dens_eval
        dens_detail = (
            f"boot={dr.gate1_summary.bootstrap_checks_passed}/"
            f"{dr.gate1_summary.bootstrap_checks_total}, "
            f"conc={dr.gate1_summary.concordance_checks_passed}/"
            f"{dr.gate1_summary.concordance_checks_total}, "
            f"overall={dr.gate1_overall_passed}"
        )
        dens_item = Gate1CheckItem(
            name="dens_native_eval",
            required=eval_cfg.gate1_require_dens_native,
            evaluated=True,
            integrity_passed=dr.passed,
            passed=dr.gate1_overall_passed,
            summary_metric=dr.gate1_summary.min_bootstrap_ci_low,
            detail=dens_detail,
            caveats=fmm_caveat,
            source_audit_rel_path=_safe_optional_rel_posix(dpath, paths.dens_data_dir),
            source_audit_sha256=dsha,
        )
    else:
        dens_item = Gate1CheckItem(
            name="dens_native_eval",
            required=eval_cfg.gate1_require_dens_native,
            evaluated=False,
            integrity_passed=True,
            passed=not eval_cfg.gate1_require_dens_native,
            summary_metric=None,
            detail="DENS native eval audit absent (optional diagnostic)",
            caveats=fmm_caveat,
        )

    if loaded.transfer_audit is not None:
        tr, tr_path, tr_sha = loaded.transfer_audit
        tr_detail = (
            f"vs_chance={tr.gate_summary.vs_chance_checks_passed}/"
            f"{tr.gate_summary.vs_chance_checks_total}, "
            f"vs_eeg={tr.gate_summary.vs_eeg_only_checks_passed}/"
            f"{tr.gate_summary.vs_eeg_only_checks_total}, "
            f"overall={tr.transfer_overall_passed}"
        )
        tr_caveats = tuple(dict.fromkeys((*tr.target_dataset_caveats, *fmm_caveat)))
        transfer_item = Gate1CheckItem(
            name="deap_to_dens_transfer",
            required=eval_cfg.gate1_require_transfer,
            evaluated=True,
            integrity_passed=tr.passed,
            passed=tr.transfer_overall_passed,
            summary_metric=tr.gate_summary.min_vs_chance_ci_low,
            detail=tr_detail,
            caveats=tr_caveats[:16],
            source_audit_rel_path=_safe_optional_rel_posix(tr_path, paths.dens_data_dir),
            source_audit_sha256=tr_sha,
        )
    else:
        transfer_item = Gate1CheckItem(
            name="deap_to_dens_transfer",
            required=eval_cfg.gate1_require_transfer,
            evaluated=False,
            integrity_passed=True,
            passed=not eval_cfg.gate1_require_transfer,
            summary_metric=None,
            detail="DEAP -> DENS transfer audit absent",
            caveats=fmm_caveat,
        )

    if loaded.deap_id_probe is not None:
        dp, dp_path, dp_sha = loaded.deap_id_probe
        dp_detail = (
            f"supp={dp.summary.suppression_checks_passed}/{dp.summary.suppression_checks_total}, "
            f"cap={dp.summary.below_cap_checks_passed}/{dp.summary.below_cap_checks_total}, "
            f"overall={dp.identity_probe_overall_passed}"
        )
        deap_idp_item = Gate1CheckItem(
            name="deap_identity_probe",
            required=eval_cfg.gate1_require_identity_probe,
            evaluated=True,
            integrity_passed=dp.passed,
            passed=dp.identity_probe_overall_passed,
            summary_metric=dp.summary.worst_gated_suppression_vs_raw_eeg,
            detail=dp_detail,
            caveats=(),
            source_audit_rel_path=_safe_optional_rel_posix(dp_path, paths.deap_data_dir),
            source_audit_sha256=dp_sha,
        )
    else:
        deap_idp_item = Gate1CheckItem(
            name="deap_identity_probe",
            required=eval_cfg.gate1_require_identity_probe,
            evaluated=False,
            integrity_passed=True,
            passed=not eval_cfg.gate1_require_identity_probe,
            summary_metric=None,
            detail="DEAP identity probe audit absent",
            caveats=(),
        )

    if loaded.dens_id_probe is not None:
        dsp, dsp_path, dsp_sha = loaded.dens_id_probe
        dsp_detail = (
            f"supp={dsp.summary.suppression_checks_passed}/{dsp.summary.suppression_checks_total}, "
            f"cap={dsp.summary.below_cap_checks_passed}/{dsp.summary.below_cap_checks_total}, "
            f"overall={dsp.identity_probe_overall_passed}"
        )
        dens_idp_item = Gate1CheckItem(
            name="dens_identity_probe",
            required=eval_cfg.gate1_require_identity_probe,
            evaluated=True,
            integrity_passed=dsp.passed,
            passed=dsp.identity_probe_overall_passed,
            summary_metric=dsp.summary.worst_gated_suppression_vs_raw_eeg,
            detail=dsp_detail,
            caveats=fmm_caveat,
            source_audit_rel_path=_safe_optional_rel_posix(dsp_path, paths.dens_data_dir),
            source_audit_sha256=dsp_sha,
        )
    else:
        dens_idp_item = Gate1CheckItem(
            name="dens_identity_probe",
            required=eval_cfg.gate1_require_identity_probe,
            evaluated=False,
            integrity_passed=True,
            passed=not eval_cfg.gate1_require_identity_probe,
            summary_metric=None,
            detail="DENS identity probe audit absent",
            caveats=fmm_caveat,
        )

    lineage_item = Gate1CheckItem(
        name="cross_story_lineage_parity",
        required=True,
        evaluated=True,
        integrity_passed=lineage_passed,
        passed=lineage_passed,
        summary_metric=1.0 if lineage_passed else 0.0,
        detail=(
            "All DEAP & DENS cross-story SHA-256 lineage checks passed"
            if lineage_passed
            else f"{len(lineage_errors)} lineage mismatch(es): {lineage_errors[0][:240]}"
        ),
        caveats=(),
    )

    checks: tuple[Gate1CheckItem, ...] = (
        deap_item,
        dens_item,
        transfer_item,
        deap_idp_item,
        dens_idp_item,
        lineage_item,
    )
    req_total = sum(1 for c in checks if c.required)
    req_passed = sum(1 for c in checks if c.required and c.passed)
    overall_passed = lineage_passed and req_passed == req_total
    return (checks, req_passed, req_total, overall_passed)


def compute_bundle_status(
    *,
    gate1_overall_passed: bool,
    is_synthetic: bool,
    passed: bool,
) -> FreezeBundleStatus:
    """Return canonical bundle status enforcing synthetic & failed-gate guardrails."""
    return (
        "champion" if (gate1_overall_passed and not is_synthetic and passed) else "diagnostic_only"
    )
