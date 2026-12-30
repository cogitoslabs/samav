"""Read-only 5-gate verifier for P1-S11 multimodal & EEG-only teacher artifacts."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    BaselineTarget,
    CheckpointType,
    EncoderName,
    Modality,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
    TeacherConfig,
)
from samav.data.verifier import check_dvc_status
from samav.embeddings.verifier import compute_file_sha256, read_bounded_parquet
from samav.errors import ComputeError, EmbeddingError, TeacherError
from samav.teacher._metrics import (
    compute_binary_classification_metrics,
    compute_latent_median_dim_std,
    derive_stress_prob_f64,
    select_vk_epoch_sequential,
    sigmoid_f64,
)
from samav.teacher._safetensors_io import (
    expected_checkpoint_tensor_shapes,
    inspect_safetensors_header,
    read_f32_safetensors,
)
from samav.teacher.data_loader import (
    LoadedTeacherInputs,
    load_teacher_inputs,
    resolve_teacher_context,
)
from samav.teacher.schemas import (
    ACTIVE_LATENT_ROLES,
    CHECKPOINT_TYPES,
    CHECKPOINTS_DIRNAME,
    FINAL_CHECKPOINT_FILENAME,
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    OOF_FILENAME,
    TEACHER_AUDIT_FILENAME,
    TEACHER_TARGETS,
    VK_CHECKPOINT_FILENAME,
    CheckpointMetricSummary,
    TeacherAuditReport,
    TeacherVerificationResult,
)

_METRIC_ATOL: Final[float] = 1e-9
_PROB_LOGIT_ATOL: Final[float] = 1e-6


@dataclass(frozen=True)
class TeacherArtifactPaths:
    """File/directory locations evaluated by evaluate_teacher_dir() (live or staged)."""

    checkpoints_dir: Path
    oof_path: Path
    latents_path: Path
    history_path: Path
    audit_path: Path | None = None


def compute_teacher_config_hash(teacher_cfg: TeacherConfig) -> str:
    """Compute canonical SHA-256 digest of TeacherConfig for staleness-proof cache hits."""
    payload = json.dumps(
        teacher_cfg.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_oof_arrow_schema() -> pa.Schema:
    """Build explicit non-nullable PyArrow schema for oof_predictions.parquet (P1-S06 aligned)."""
    return pa.schema(
        [
            pa.field("protocol", pa.string(), nullable=False),
            pa.field("model_name", pa.string(), nullable=False),
            pa.field("checkpoint_type", pa.string(), nullable=False),
            pa.field("target", pa.string(), nullable=False),
            pa.field("fold_id", pa.int64(), nullable=False),
            pa.field("window_id", pa.int64(), nullable=False),
            pa.field("subject_id", pa.string(), nullable=False),
            pa.field("y_true", pa.int64(), nullable=False),
            pa.field("y_prob", pa.float64(), nullable=False),
            pa.field("y_pred", pa.int64(), nullable=False),
        ]
    )


def build_latents_arrow_schema(latent_dim: int) -> pa.Schema:
    """Build explicit non-nullable PyArrow schema for active-role teacher_latents.parquet."""
    return pa.schema(
        [
            pa.field("protocol", pa.string(), nullable=False),
            pa.field("fold_id", pa.int64(), nullable=False),
            pa.field("checkpoint_type", pa.string(), nullable=False),
            pa.field("role", pa.string(), nullable=False),
            pa.field("window_id", pa.int64(), nullable=False),
            pa.field("subject_id", pa.string(), nullable=False),
            pa.field("logit_valence", pa.float32(), nullable=False),
            pa.field("logit_arousal", pa.float32(), nullable=False),
            *(pa.field(f"lt_{d}", pa.float32(), nullable=False) for d in range(latent_dim)),
        ]
    )


def build_history_arrow_schema() -> pa.Schema:
    """Build explicit non-nullable PyArrow schema for training_history.parquet."""
    return pa.schema(
        [
            pa.field("protocol", pa.string(), nullable=False),
            pa.field("fold_id", pa.int64(), nullable=False),
            pa.field("epoch", pa.int32(), nullable=False),
            pa.field("train_loss", pa.float64(), nullable=False),
            pa.field("val_loss", pa.float64(), nullable=False),
            pa.field("val_auroc_valence", pa.float64(), nullable=False),
            pa.field("val_auroc_arousal", pa.float64(), nullable=False),
            pa.field("val_auroc_mean", pa.float64(), nullable=False),
        ]
    )


def _validate_arrow_schema(table: pa.Table, expected: pa.Schema, *, label: str) -> list[str]:
    errors: list[str] = []
    if tuple(table.schema.names) != tuple(expected.names):
        errors.append(
            f"{label} column mismatch: got {len(table.schema.names)} cols "
            f"({table.schema.names[:8]}), expected {len(expected.names)} cols "
            f"({expected.names[:8]})"
        )
        return errors
    for field in expected:
        actual = table.schema.field(field.name)
        if actual.type != field.type:
            errors.append(
                f"{label} column {field.name!r} type {actual.type} != expected {field.type}"
            )
        if actual.nullable:
            errors.append(f"{label} column {field.name!r} must be nullable=False")
        nulls = int(table.column(field.name).null_count)
        if nulls > 0:
            errors.append(f"{label} column {field.name!r} contains {nulls} null value(s)")
    return errors


def _validate_provenance_gate(
    *,
    report: TeacherAuditReport,
    inputs: LoadedTeacherInputs,
    teacher_cfg: TeacherConfig,
    artifact_paths: TeacherArtifactPaths,
    dataset: str,
    synthetic: bool,
    errors: list[str],
) -> tuple[pa.Table | None, pa.Table | None, pa.Table | None]:
    if report.dataset != dataset:
        errors.append(f"Audit dataset {report.dataset!r} != expected {dataset!r}")
    if report.mode != teacher_cfg.mode:
        errors.append(f"Audit mode {report.mode!r} != expected {teacher_cfg.mode!r}")
    if report.model_name != teacher_cfg.model_name:
        errors.append(
            f"Audit model_name {report.model_name!r} != expected {teacher_cfg.model_name!r}"
        )
    if report.modalities != teacher_cfg.modalities:
        errors.append(
            f"Audit modalities {report.modalities!r} != expected {teacher_cfg.modalities!r}"
        )
    if report.is_synthetic != synthetic:
        errors.append(f"Audit is_synthetic={report.is_synthetic} != expected {synthetic}")
    if report.n_subjects != inputs.n_subjects or report.n_windows != inputs.n_windows:
        errors.append(
            f"Audit counts ({report.n_subjects} subj, {report.n_windows} win) != "
            f"live ({inputs.n_subjects} subj, {inputs.n_windows} win)"
        )
    if report.manifest_sha256 != inputs.manifest_sha256:
        errors.append("Audit manifest_sha256 does not match live manifest.parquet")
    if report.window_ids_sha256 != inputs.window_ids_sha256:
        errors.append("Audit window_ids_sha256 does not match live manifest window IDs")
    if report.split_sha256_by_protocol != inputs.split_sha256_by_protocol:
        errors.append("Audit split_sha256_by_protocol does not match live split tables")

    for modality in teacher_cfg.modalities:
        live_prov = inputs.modality_inputs[modality].provenance
        audit_prov = report.modality_provenance.get(modality)
        if audit_prov != live_prov:
            errors.append(f"Upstream P1-S10 provenance drift for modality={modality!r}")

    loaded: dict[str, pa.Table | None] = {"oof": None, "latents": None, "history": None}
    for key, path, exp_sha, schema in (
        ("oof", artifact_paths.oof_path, report.oof_sha256, build_oof_arrow_schema()),
        (
            "latents",
            artifact_paths.latents_path,
            report.latents_sha256,
            build_latents_arrow_schema(report.latent_dim),
        ),
        (
            "history",
            artifact_paths.history_path,
            report.history_sha256,
            build_history_arrow_schema(),
        ),
    ):
        if path.is_symlink():
            errors.append(f"Refusing symlink artifact: {path}")
            continue
        try:
            tbl = read_bounded_parquet(
                path,
                max_bytes=teacher_cfg.max_parquet_bytes,
                label=path.name,
            )
        except EmbeddingError as exc:
            errors.append(str(exc))
            continue
        actual_sha = compute_file_sha256(path)
        if actual_sha != exp_sha:
            errors.append(
                f"{path.name} SHA-256 mismatch: live={actual_sha[:12]} != audit={exp_sha[:12]}"
            )
        errors.extend(_validate_arrow_schema(tbl, schema, label=path.name))
        loaded[key] = tbl

    return loaded["oof"], loaded["latents"], loaded["history"]


def _validate_checkpoints_and_tensors(
    *,
    report: TeacherAuditReport,
    inputs: LoadedTeacherInputs,
    teacher_cfg: TeacherConfig,
    checkpoints_dir: Path,
    expected_folds: set[tuple[SplitProtocol, int]],
    errors: list[str],
) -> None:
    if checkpoints_dir.is_symlink():
        errors.append(f"Refusing symlink checkpoints directory: {checkpoints_dir}")
        return
    if not checkpoints_dir.is_dir():
        errors.append(f"Missing checkpoints directory: {checkpoints_dir}")
        return

    modality_dims: dict[Modality, int] = {
        m: inputs.modality_inputs[m].embedding_dim for m in report.modalities
    }
    expected_shapes = expected_checkpoint_tensor_shapes(
        report.modalities,
        modality_dims,
        proj_dim=report.proj_dim,
        latent_dim=report.latent_dim,
    )

    records_by_key = {(r.protocol, r.fold_id): r for r in report.fold_records}
    if len(records_by_key) != len(report.fold_records):
        errors.append("Duplicate (protocol, fold_id) entries in audit.fold_records")
    if set(records_by_key.keys()) != expected_folds:
        errors.append(
            f"fold_records keys ({len(records_by_key)}) do not match "
            f"live split folds ({len(expected_folds)})"
        )

    expected_ckpt_files: set[Path] = set()
    for proto, fold_id in sorted(expected_folds):
        rec = records_by_key.get((proto, fold_id))
        if rec is None:
            continue
        for ckpt_label, fname, exp_sha in (
            ("vk", VK_CHECKPOINT_FILENAME, rec.vk_checkpoint_sha256),
            ("final", FINAL_CHECKPOINT_FILENAME, rec.final_checkpoint_sha256),
        ):
            ckpt_path = checkpoints_dir / proto / f"fold_{fold_id}" / fname
            expected_ckpt_files.add(ckpt_path.resolve())
            try:
                inspect_safetensors_header(
                    ckpt_path,
                    max_bytes=teacher_cfg.max_checkpoint_bytes,
                    expected_shapes=expected_shapes,
                )
                read_f32_safetensors(
                    ckpt_path,
                    max_bytes=teacher_cfg.max_checkpoint_bytes,
                    expected_shapes=expected_shapes,
                )
            except TeacherError as exc:
                errors.append(
                    f"Gate 2/3 checkpoint check failed ({proto}/fold_{fold_id}/{ckpt_label}): {exc}"
                )
                continue
            actual_sha = compute_file_sha256(ckpt_path)
            if actual_sha != exp_sha:
                errors.append(
                    f"Checkpoint SHA-256 mismatch for {proto}/fold_{fold_id}/{fname}: "
                    f"live={actual_sha[:12]} != audit={exp_sha[:12]}"
                )

    actual_files = {
        p.resolve() for p in checkpoints_dir.rglob("*") if p.is_file() or p.is_symlink()
    }
    orphan_files = sorted(actual_files - expected_ckpt_files)
    if orphan_files:
        errors.append(
            f"Orphan file(s) detected under checkpoints/: {[p.name for p in orphan_files[:5]]}"
        )


def _validate_history_and_vk_selection(
    *,
    history_tbl: pa.Table,
    report: TeacherAuditReport,
    expected_folds: set[tuple[SplitProtocol, int]],
    errors: list[str],
) -> None:
    protos = history_tbl.column("protocol").to_pylist()
    fids = history_tbl.column("fold_id").to_numpy(zero_copy_only=False)
    epochs = history_tbl.column("epoch").to_numpy(zero_copy_only=False)
    train_losses = history_tbl.column("train_loss").to_numpy(zero_copy_only=False)
    val_losses = history_tbl.column("val_loss").to_numpy(zero_copy_only=False)
    val_av = history_tbl.column("val_auroc_valence").to_numpy(zero_copy_only=False)
    val_aa = history_tbl.column("val_auroc_arousal").to_numpy(zero_copy_only=False)
    val_am = history_tbl.column("val_auroc_mean").to_numpy(zero_copy_only=False)

    for col_name, arr in (
        ("train_loss", train_losses),
        ("val_loss", val_losses),
        ("val_auroc_valence", val_av),
        ("val_auroc_arousal", val_aa),
        ("val_auroc_mean", val_am),
    ):
        if not bool(np.all(np.isfinite(arr))):
            errors.append(f"Gate 3: training_history.{col_name} contains NaN or Inf")

    by_fold: dict[tuple[str, int], list[tuple[int, float, float]]] = defaultdict(list)
    for p, f, ep, am, vl in zip(
        protos, fids.tolist(), epochs.tolist(), val_am.tolist(), val_losses.tolist(), strict=True
    ):
        by_fold[(str(p), int(f))].append((int(ep), float(am), float(vl)))

    expected_epochs = list(range(1, report.max_epochs + 1))
    records_by_key = {(r.protocol, r.fold_id): r for r in report.fold_records}
    for proto, fold_id in sorted(expected_folds):
        entries = sorted(by_fold.get((proto, fold_id), []), key=lambda item: item[0])
        got_epochs = [e[0] for e in entries]
        if got_epochs != expected_epochs:
            errors.append(
                f"Gate 2: training_history epochs mismatch for {proto}/fold_{fold_id}: "
                f"got {len(got_epochs)} epochs, expected 1..{report.max_epochs}"
            )
            continue
        sel_epoch, sel_auroc, sel_loss = select_vk_epoch_sequential(
            [e[0] for e in entries],
            [e[1] for e in entries],
            [e[2] for e in entries],
        )
        rec = records_by_key.get((proto, fold_id))
        if rec is not None:
            if rec.vk_epoch != sel_epoch:
                errors.append(
                    f"Gate 5: vk_epoch mismatch for {proto}/fold_{fold_id}: "
                    f"audit={rec.vk_epoch} != sequential_scan={sel_epoch}"
                )
            if abs(rec.vk_val_auroc_mean - sel_auroc) > _METRIC_ATOL:
                errors.append(f"Gate 5: vk_val_auroc_mean mismatch for {proto}/fold_{fold_id}")
            if abs(rec.vk_val_loss - sel_loss) > _METRIC_ATOL:
                errors.append(f"Gate 5: vk_val_loss mismatch for {proto}/fold_{fold_id}")


def _validate_latents_and_anti_collapse(
    *,
    latents_tbl: pa.Table,
    report: TeacherAuditReport,
    inputs: LoadedTeacherInputs,
    teacher_cfg: TeacherConfig,
    expected_active_keys: set[tuple[str, int, str, str, int]],
    errors: list[str],
) -> dict[tuple[str, str, int, int], tuple[float, float]]:
    """Validate active-role coverage, numerical hygiene, anti-collapse, and return test logits."""
    protos = latents_tbl.column("protocol").to_pylist()
    fids = latents_tbl.column("fold_id").to_numpy(zero_copy_only=False)
    ckpts = latents_tbl.column("checkpoint_type").to_pylist()
    roles = latents_tbl.column("role").to_pylist()
    wids = latents_tbl.column("window_id").to_numpy(zero_copy_only=False)
    sids = latents_tbl.column("subject_id").to_pylist()
    lv_arr = latents_tbl.column("logit_valence").to_numpy(zero_copy_only=False)
    la_arr = latents_tbl.column("logit_arousal").to_numpy(zero_copy_only=False)

    if not bool(np.all(np.isfinite(lv_arr))) or not bool(np.all(np.isfinite(la_arr))):
        errors.append("Gate 3: teacher_latents logits contain NaN or Inf")

    lt_cols = [
        latents_tbl.column(f"lt_{d}").to_numpy(zero_copy_only=False)
        for d in range(report.latent_dim)
    ]
    lt_mat: NDArray[np.float32] = np.column_stack(lt_cols).astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(lt_mat))):
        errors.append("Gate 3: teacher_latents L_T matrix contains NaN or Inf")

    actual_keys: set[tuple[str, int, str, str, int]] = set()
    test_logits: dict[tuple[str, str, int, int], tuple[float, float]] = {}
    test_indices_by_ckpt: dict[str, list[int]] = {"vk": [], "final": []}
    test_indices_by_ckpt_fold: dict[tuple[str, str, int], list[int]] = defaultdict(list)

    bad_roles: set[str] = set()
    subj_mismatch = 0
    for idx, (p, f, ck, role, wid, sid) in enumerate(
        zip(protos, fids.tolist(), ckpts, roles, wids.tolist(), sids, strict=True)
    ):
        role_s = str(role)
        if role_s not in ACTIVE_LATENT_ROLES:
            bad_roles.add(role_s)
        key = (str(p), int(f), str(ck), role_s, int(wid))
        if key in actual_keys:
            errors.append(f"Gate 2: Duplicate row in teacher_latents.parquet: {key}")
            break
        actual_keys.add(key)
        if inputs.subject_ids_by_window.get(int(wid)) != str(sid):
            subj_mismatch += 1
        if role_s == "test" and str(ck) in test_indices_by_ckpt:
            test_logits[(str(p), str(ck), int(f), int(wid))] = (
                float(lv_arr[idx]),
                float(la_arr[idx]),
            )
            test_indices_by_ckpt[str(ck)].append(idx)
            test_indices_by_ckpt_fold[(str(ck), str(p), int(f))].append(idx)

    if bad_roles:
        errors.append(
            f"Gate 2: teacher_latents.parquet contains forbidden role(s): {sorted(bad_roles)}"
        )
    if subj_mismatch > 0:
        errors.append(
            f"Gate 2: teacher_latents.parquet has {subj_mismatch} subject_id mismatch(es)"
        )
    if actual_keys != expected_active_keys:
        errors.append(
            f"Gate 2: teacher_latents.parquet active-role coverage mismatch: "
            f"got {len(actual_keys)} rows, expected {len(expected_active_keys)}"
        )

    for ckpt_type in CHECKPOINT_TYPES:
        pooled_idxs = test_indices_by_ckpt[ckpt_type]
        if not pooled_idxs:
            errors.append(f"Gate 4: No role=='test' rows for checkpoint_type={ckpt_type!r}")
            continue
        pooled_std = compute_latent_median_dim_std(lt_mat[pooled_idxs])
        if pooled_std <= teacher_cfg.anti_collapse_min_median_std:
            errors.append(
                f"Gate 4: Pooled OOF L_T collapsed for {ckpt_type!r}: "
                f"median_std={pooled_std:.4e} <= {teacher_cfg.anti_collapse_min_median_std:.4e}"
            )
        audit_pooled = report.latent_median_std_by_checkpoint[ckpt_type]
        if abs(pooled_std - audit_pooled) > _METRIC_ATOL:
            errors.append(
                f"Gate 4: Pooled OOF L_T median_std mismatch for {ckpt_type!r}: "
                f"live={pooled_std:.6e} != audit={audit_pooled:.6e}"
            )

        fold_stds = [
            compute_latent_median_dim_std(lt_mat[f_idxs])
            for (ck, _p, _f), f_idxs in sorted(test_indices_by_ckpt_fold.items())
            if ck == ckpt_type
        ]
        min_fold_std = min(fold_stds) if fold_stds else 0.0
        if min_fold_std <= teacher_cfg.anti_collapse_min_median_std:
            errors.append(
                f"Gate 4: Per-fold OOF L_T collapsed for {ckpt_type!r}: "
                f"min_fold_median_std={min_fold_std:.4e} <= "
                f"{teacher_cfg.anti_collapse_min_median_std:.4e}"
            )
        audit_min_fold = report.latent_min_fold_median_std_by_checkpoint[ckpt_type]
        if abs(min_fold_std - audit_min_fold) > _METRIC_ATOL:
            errors.append(
                f"Gate 4: Per-fold OOF L_T min_fold_median_std mismatch for {ckpt_type!r}: "
                f"live={min_fold_std:.6e} != audit={audit_min_fold:.6e}"
            )

    return test_logits


def _validate_oof_rows(
    *,
    oof_tbl: pa.Table,
    report: TeacherAuditReport,
    inputs: LoadedTeacherInputs,
    teacher_cfg: TeacherConfig,
    expected_test_keys: set[tuple[str, str, str, int, int]],
    test_logits: Mapping[tuple[str, str, int, int], tuple[float, float]],
    errors: list[str],
) -> tuple[
    dict[tuple[str, str, str], list[int]],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    list[str],
]:
    """Validate OOF numerical bounds, threshold parity, logit parity, and coverage."""
    protos = oof_tbl.column("protocol").to_pylist()
    models = oof_tbl.column("model_name").to_pylist()
    ckpts = oof_tbl.column("checkpoint_type").to_pylist()
    targets = oof_tbl.column("target").to_pylist()
    fids = oof_tbl.column("fold_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    wids = oof_tbl.column("window_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    sids: list[str] = [str(s) for s in oof_tbl.column("subject_id").to_pylist()]
    y_trues = oof_tbl.column("y_true").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    y_probs = oof_tbl.column("y_prob").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    y_preds = oof_tbl.column("y_pred").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

    probs_finite = bool(np.all(np.isfinite(y_probs)))
    if not probs_finite:
        errors.append("Gate 3: oof_predictions.y_prob contains NaN or Inf")
    elif bool(np.any((y_probs < 0.0) | (y_probs > 1.0))):
        errors.append("Gate 3: oof_predictions.y_prob contains values outside [0.0, 1.0]")

    pred_mismatches = int(np.count_nonzero(y_preds != (y_probs >= teacher_cfg.pred_threshold)))
    if pred_mismatches > 0:
        errors.append(
            f"Gate 3: oof_predictions.y_pred threshold mismatch on {pred_mismatches} row(s)"
        )

    # Precompute expected probabilities from test_logits in vectorized float64
    logit_keys = list(test_logits.keys())
    exp_probs_by_key: dict[tuple[str, str, int, int], tuple[float, float, float]] = {}
    if logit_keys:
        lv_vec = np.asarray([test_logits[k][0] for k in logit_keys], dtype=np.float64)
        la_vec = np.asarray([test_logits[k][1] for k in logit_keys], dtype=np.float64)
        pv_vec = sigmoid_f64(lv_vec)
        pa_vec = sigmoid_f64(la_vec)
        ps_vec = derive_stress_prob_f64(pv_vec, pa_vec)
        exp_probs_by_key = {
            k: (float(pv), float(pa_v), float(ps))
            for k, pv, pa_v, ps in zip(
                logit_keys, pv_vec.tolist(), pa_vec.tolist(), ps_vec.tolist(), strict=True
            )
        }

    actual_keys: set[tuple[str, str, str, int, int]] = set()
    grouped_idxs: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    label_mismatches = 0
    logit_mismatches = 0
    model_mismatches = 0

    for idx, (p, m_name, ck, tgt, f, wid, sid, yt, yp) in enumerate(
        zip(
            protos,
            models,
            ckpts,
            targets,
            fids.tolist(),
            wids.tolist(),
            sids,
            y_trues.tolist(),
            y_probs.tolist(),
            strict=True,
        )
    ):
        if str(m_name) != report.model_name:
            model_mismatches += 1
        key = (str(p), str(ck), str(tgt), int(f), int(wid))
        if key in actual_keys:
            errors.append(f"Gate 2: Duplicate OOF prediction row: {key}")
            break
        actual_keys.add(key)

        if inputs.subject_ids_by_window.get(int(wid)) != sid:
            label_mismatches += 1
        exp_yt = (
            inputs.valence_by_window.get(int(wid))
            if tgt == "valence"
            else (
                inputs.arousal_by_window.get(int(wid))
                if tgt == "arousal"
                else inputs.stress_by_window.get(int(wid))
            )
        )
        if exp_yt != int(yt):
            label_mismatches += 1

        prob_triple = exp_probs_by_key.get((str(p), str(ck), int(f), int(wid)))
        if prob_triple is not None and probs_finite:
            exp_prob = (
                prob_triple[0]
                if tgt == "valence"
                else (prob_triple[1] if tgt == "arousal" else prob_triple[2])
            )
            if abs(float(yp) - exp_prob) > _PROB_LOGIT_ATOL:
                logit_mismatches += 1

        grouped_idxs[(str(p), str(ck), str(tgt))].append(idx)

    if model_mismatches > 0:
        errors.append(f"Gate 2: oof_predictions.model_name mismatch on {model_mismatches} row(s)")
    if label_mismatches > 0:
        errors.append(
            f"Gate 2: oof_predictions manifest label/subject mismatch on {label_mismatches} row(s)"
        )
    if logit_mismatches > 0:
        errors.append(
            f"Gate 2: oof_predictions.y_prob vs teacher_latents logit mismatch "
            f"on {logit_mismatches} row(s)"
        )
    if actual_keys != expected_test_keys:
        errors.append(
            f"Gate 2: oof_predictions.parquet coverage mismatch: "
            f"got {len(actual_keys)} rows, expected {len(expected_test_keys)}"
        )

    return grouped_idxs, y_trues, y_probs, y_preds, fids, sids


def _recompute_and_verify_metrics(
    *,
    report: TeacherAuditReport,
    splits_cfg: SplitsConfig,
    grouped_idxs: Mapping[tuple[str, str, str], list[int]],
    y_trues: NDArray[np.int64],
    y_probs: NDArray[np.float64],
    y_preds: NDArray[np.int64],
    fids: NDArray[np.int64],
    sids: list[str],
    errors: list[str],
) -> None:
    """Gate 5: Recompute all 18 (protocol, checkpoint_type, target) metrics and compare."""
    audit_metrics_by_key: dict[
        tuple[SplitProtocol, CheckpointType, BaselineTarget], CheckpointMetricSummary
    ] = {(m.protocol, m.checkpoint_type, m.target): m for m in report.metrics}
    expected_metric_keys = {
        (proto, ck, tgt)
        for proto in splits_cfg.protocols
        for ck in CHECKPOINT_TYPES
        for tgt in TEACHER_TARGETS
    }
    if set(audit_metrics_by_key.keys()) != expected_metric_keys:
        errors.append(
            f"Gate 5: audit.metrics keys ({len(audit_metrics_by_key)}) != "
            f"expected {len(expected_metric_keys)}"
        )
        return

    for proto in splits_cfg.protocols:
        for ck in CHECKPOINT_TYPES:
            for tgt in TEACHER_TARGETS:
                idxs = grouped_idxs.get((proto, ck, tgt))
                if not idxs:
                    errors.append(f"Gate 5: Missing OOF rows for ({proto}, {ck}, {tgt})")
                    continue
                idx_arr = np.asarray(idxs, dtype=np.int64)
                yt_arr = y_trues[idx_arr]
                yp_arr = y_probs[idx_arr]
                ypred_arr = y_preds[idx_arr]
                if splits_cfg.require_both_classes and np.unique(yt_arr).size < 2:
                    errors.append(
                        f"Gate 5: Pooled OOF y_true for ({proto}, {ck}, {tgt}) has < 2 classes"
                    )
                    continue
                if not bool(np.all(np.isfinite(yp_arr))):
                    continue
                bal_acc, macro_f1, auroc, cm = compute_binary_classification_metrics(
                    yt_arr, yp_arr, ypred_arr
                )
                audit_m = audit_metrics_by_key[(proto, ck, tgt)]
                n_folds = int(np.unique(fids[idx_arr]).size)
                n_subjs = len({sids[i] for i in idxs})
                if (
                    abs(bal_acc - audit_m.balanced_accuracy) > _METRIC_ATOL
                    or abs(macro_f1 - audit_m.macro_f1) > _METRIC_ATOL
                    or abs(auroc - audit_m.auroc) > _METRIC_ATOL
                    or cm != audit_m.confusion_matrix
                    or len(idxs) != audit_m.n_test_samples
                    or n_folds != audit_m.num_folds
                    or n_subjs != audit_m.n_subjects
                ):
                    errors.append(
                        f"Gate 5: Metric recomputation mismatch for ({proto}, {ck}, {tgt})"
                    )


def _validate_oof_and_metrics(
    *,
    oof_tbl: pa.Table,
    report: TeacherAuditReport,
    inputs: LoadedTeacherInputs,
    splits_cfg: SplitsConfig,
    teacher_cfg: TeacherConfig,
    expected_test_keys: set[tuple[str, str, str, int, int]],
    test_logits: Mapping[tuple[str, str, int, int], tuple[float, float]],
    errors: list[str],
) -> None:
    grouped_idxs, y_trues, y_probs, y_preds, fids, sids = _validate_oof_rows(
        oof_tbl=oof_tbl,
        report=report,
        inputs=inputs,
        teacher_cfg=teacher_cfg,
        expected_test_keys=expected_test_keys,
        test_logits=test_logits,
        errors=errors,
    )
    _recompute_and_verify_metrics(
        report=report,
        splits_cfg=splits_cfg,
        grouped_idxs=grouped_idxs,
        y_trues=y_trues,
        y_probs=y_probs,
        y_preds=y_preds,
        fids=fids,
        sids=sids,
        errors=errors,
    )


def evaluate_teacher_dir(
    *,
    inputs: LoadedTeacherInputs,
    splits_cfg: SplitsConfig,
    teacher_cfg: TeacherConfig,
    dataset: str,
    synthetic: bool,
    candidate_report: TeacherAuditReport,
    artifact_paths: TeacherArtifactPaths,
    check_dvc: bool = False,
) -> TeacherVerificationResult:
    """Run all 5 read-only verification gates against live or staged teacher artifacts."""
    errors: list[str] = []
    warnings: list[str] = list(candidate_report.warnings)

    oof_tbl, latents_tbl, history_tbl = _validate_provenance_gate(
        report=candidate_report,
        inputs=inputs,
        teacher_cfg=teacher_cfg,
        artifact_paths=artifact_paths,
        dataset=dataset,
        synthetic=synthetic,
        errors=errors,
    )

    expected_folds: set[tuple[SplitProtocol, int]] = set()
    expected_test_keys: set[tuple[str, str, str, int, int]] = set()
    expected_active_keys: set[tuple[str, int, str, str, int]] = set()
    for proto, folds_map in inputs.fold_indices_by_protocol.items():
        for fid, fold_idx in folds_map.items():
            expected_folds.add((proto, fid))
            for role_name, wids_arr in (
                ("train", fold_idx.train_window_ids),
                ("val", fold_idx.val_window_ids),
                ("test", fold_idx.test_window_ids),
            ):
                for wid in wids_arr.tolist():
                    for ck in CHECKPOINT_TYPES:
                        expected_active_keys.add((proto, fid, ck, role_name, int(wid)))
                    if role_name == "test":
                        for ck in CHECKPOINT_TYPES:
                            for tgt in TEACHER_TARGETS:
                                expected_test_keys.add((proto, ck, tgt, fid, int(wid)))

    _validate_checkpoints_and_tensors(
        report=candidate_report,
        inputs=inputs,
        teacher_cfg=teacher_cfg,
        checkpoints_dir=artifact_paths.checkpoints_dir,
        expected_folds=expected_folds,
        errors=errors,
    )

    if history_tbl is not None:
        _validate_history_and_vk_selection(
            history_tbl=history_tbl,
            report=candidate_report,
            expected_folds=expected_folds,
            errors=errors,
        )

    test_logits: dict[tuple[str, str, int, int], tuple[float, float]] = {}
    if latents_tbl is not None:
        test_logits = _validate_latents_and_anti_collapse(
            latents_tbl=latents_tbl,
            report=candidate_report,
            inputs=inputs,
            teacher_cfg=teacher_cfg,
            expected_active_keys=expected_active_keys,
            errors=errors,
        )

    if oof_tbl is not None:
        _validate_oof_and_metrics(
            oof_tbl=oof_tbl,
            report=candidate_report,
            inputs=inputs,
            splits_cfg=splits_cfg,
            teacher_cfg=teacher_cfg,
            expected_test_keys=expected_test_keys,
            test_logits=test_logits,
            errors=errors,
        )

    if check_dvc and not synthetic:
        _, dvc_warn = check_dvc_status(
            inputs.dirs.teacher_dir,
            timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
        )
        if dvc_warn:
            warnings.append(dvc_warn)

    return TeacherVerificationResult(
        passed=len(errors) == 0,
        teacher_dir=inputs.dirs.teacher_dir,
        mode=teacher_cfg.mode,
        audit_report=candidate_report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def verify_teacher(
    *,
    config: SamavConfig,
    dataset: str,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = "edamame",
    synthetic: bool = False,
    strict_full: bool = False,
    check_dvc: bool = True,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    embeddings_dir: Path | None = None,
    normalized_dir: Path | None = None,
    teacher_dir: Path | None = None,
) -> TeacherVerificationResult:
    """Read-only 5-gate verification entry point for a live teacher output directory."""
    ctx = resolve_teacher_context(
        config=config,
        dataset=dataset,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        synthetic=synthetic,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        teacher_dir=teacher_dir,
    )

    audit_path = ctx.dirs.teacher_dir / TEACHER_AUDIT_FILENAME
    if audit_path.is_symlink():
        return TeacherVerificationResult(
            passed=False,
            teacher_dir=ctx.dirs.teacher_dir,
            mode=ctx.teacher_cfg.mode,
            errors=(f"Refusing symlink {TEACHER_AUDIT_FILENAME}: {audit_path}",),
        )
    if not audit_path.is_file():
        return TeacherVerificationResult(
            passed=False,
            teacher_dir=ctx.dirs.teacher_dir,
            mode=ctx.teacher_cfg.mode,
            errors=(f"Missing {TEACHER_AUDIT_FILENAME}: {audit_path}",),
        )

    try:
        audit_report = read_bounded_json(
            audit_path,
            TeacherAuditReport,
            max_bytes=ctx.teacher_cfg.max_audit_json_bytes,
        )
    except ComputeError as exc:
        return TeacherVerificationResult(
            passed=False,
            teacher_dir=ctx.dirs.teacher_dir,
            mode=ctx.teacher_cfg.mode,
            errors=(f"Invalid {TEACHER_AUDIT_FILENAME}: {exc}",),
        )

    try:
        inputs = load_teacher_inputs(
            dirs=ctx.dirs,
            dataset=dataset,
            dataset_cfg=ctx.dataset_cfg,
            splits_cfg=ctx.splits_cfg,
            teacher_cfg=ctx.teacher_cfg,
            encoders_by_modality=ctx.encoders_by_modality,
            synthetic=synthetic,
            strict_full=strict_full,
        )
    except TeacherError as exc:
        return TeacherVerificationResult(
            passed=False,
            teacher_dir=ctx.dirs.teacher_dir,
            mode=ctx.teacher_cfg.mode,
            audit_report=audit_report,
            errors=(str(exc),),
        )

    return evaluate_teacher_dir(
        inputs=inputs,
        splits_cfg=ctx.splits_cfg,
        teacher_cfg=ctx.teacher_cfg,
        dataset=dataset,
        synthetic=synthetic,
        candidate_report=audit_report,
        artifact_paths=TeacherArtifactPaths(
            checkpoints_dir=ctx.dirs.teacher_dir / CHECKPOINTS_DIRNAME,
            oof_path=ctx.dirs.teacher_dir / OOF_FILENAME,
            latents_path=ctx.dirs.teacher_dir / LATENTS_FILENAME,
            history_path=ctx.dirs.teacher_dir / HISTORY_FILENAME,
            audit_path=audit_path,
        ),
        check_dvc=check_dvc,
    )
