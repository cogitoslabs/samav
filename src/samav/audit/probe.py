"""Fast deterministic pure-NumPy CPU probe and fold-local linear evaluator."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from samav.audit.schemas import TrackMetrics
from samav.config.schema import AuditConfig
from samav.errors import AuditError

PROBE_MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "subject_id",
    "stimulus_id",
    "trial_idx",
    "signal_path",
    "start_sample",
    "end_sample",
    "valence_bin",
    "arousal_bin",
    "quadrant",
)

_SAFE_SIGNAL_PATH_REGEX: Final[re.Pattern[str]] = re.compile(r"^signals/[A-Za-z0-9._-]+\.npz$")


@dataclass(frozen=True, slots=True)
class ProbeDataset:
    """In-memory deterministic feature matrix and binary targets indexed by window_id."""

    window_ids: NDArray[np.int64]
    window_id_to_index: dict[int, int]
    features: NDArray[np.float64]
    valence_bin: NDArray[np.int64]
    arousal_bin: NDArray[np.int64]
    n_features: int


def _validate_npz_path(processed_dir: Path, signal_path: str, *, max_npz_bytes: int) -> Path:
    if not _SAFE_SIGNAL_PATH_REGEX.fullmatch(signal_path):
        msg = f"Unsafe or malformed signal_path in manifest: {signal_path!r}"
        raise AuditError(msg)

    processed_resolved = processed_dir.resolve()
    if processed_dir.is_symlink():
        msg = f"Refusing symlink processed_dir: {processed_dir}"
        raise AuditError(msg)
    signals_dir = processed_dir / "signals"
    if signals_dir.is_symlink():
        msg = f"Refusing symlink signals directory: {signals_dir}"
        raise AuditError(msg)

    npz_path = processed_dir / signal_path
    if npz_path.is_symlink():
        msg = f"Refusing symlink signal archive: {npz_path}"
        raise AuditError(msg)
    if not npz_path.is_file():
        msg = f"Missing signal archive: {npz_path}"
        raise AuditError(msg)

    resolved = npz_path.resolve()
    if not resolved.is_relative_to(processed_resolved):
        msg = f"Signal path escapes processed_dir: {signal_path!r}"
        raise AuditError(msg)

    file_bytes = npz_path.stat().st_size
    if file_bytes > max_npz_bytes:
        msg = (
            f"Signal archive {npz_path} ({file_bytes} bytes) "
            f"exceeds max_npz_bytes ({max_npz_bytes})"
        )
        raise AuditError(msg)
    return npz_path


def extract_probe_dataset(
    processed_dir: Path,
    manifest_table: pa.Table,
    audit_cfg: AuditConfig,
) -> ProbeDataset:
    """Extract 2C per-window log-variance and mean-abs-diff features from canonical .npz files."""
    n_rows = manifest_table.num_rows
    if n_rows <= 0:
        msg = "Manifest table is empty; cannot extract probe features"
        raise AuditError(msg)
    if n_rows > audit_cfg.max_windows:
        msg = f"Manifest window count ({n_rows}) exceeds max_windows ({audit_cfg.max_windows})"
        raise AuditError(msg)

    for col in (
        "window_id",
        "trial_idx",
        "signal_path",
        "start_sample",
        "end_sample",
        "valence_bin",
        "arousal_bin",
    ):
        if col not in manifest_table.column_names:
            msg = f"Manifest missing required column {col!r}"
            raise AuditError(msg)
        if manifest_table.column(col).null_count > 0:
            msg = f"Manifest column {col!r} contains null values"
            raise AuditError(msg)

    raw_wids = manifest_table.column("window_id").to_pylist()
    raw_trials = manifest_table.column("trial_idx").to_pylist()
    raw_paths = manifest_table.column("signal_path").to_pylist()
    raw_starts = manifest_table.column("start_sample").to_pylist()
    raw_ends = manifest_table.column("end_sample").to_pylist()
    raw_valence = manifest_table.column("valence_bin").to_pylist()
    raw_arousal = manifest_table.column("arousal_bin").to_pylist()

    window_ids = np.array([int(x) for x in raw_wids], dtype=np.int64)
    valence_bin = np.array([int(x) for x in raw_valence], dtype=np.int64)
    arousal_bin = np.array([int(x) for x in raw_arousal], dtype=np.int64)

    window_id_to_index: dict[int, int] = {}
    grouped_rows: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for row_idx in range(n_rows):
        wid = int(window_ids[row_idx])
        if wid in window_id_to_index:
            msg = f"Duplicate window_id {wid} in manifest"
            raise AuditError(msg)
        window_id_to_index[wid] = row_idx
        grouped_rows[str(raw_paths[row_idx])].append(
            (row_idx, int(raw_trials[row_idx]), int(raw_starts[row_idx]), int(raw_ends[row_idx]))
        )

    features: NDArray[np.float64] | None = None
    expected_channels: int | None = None

    for signal_path in sorted(grouped_rows):
        npz_path = _validate_npz_path(
            processed_dir,
            signal_path,
            max_npz_bytes=audit_cfg.max_npz_bytes,
        )
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                if "signals" not in archive:
                    msg = f"Signal archive {npz_path} missing 'signals' array"
                    raise AuditError(msg)
                signals = archive["signals"]
        except AuditError:
            raise
        except (OSError, ValueError) as exc:
            msg = f"Failed loading signal archive {npz_path}: {exc}"
            raise AuditError(msg) from exc

        if signals.ndim != 3:
            msg = f"Expected 3D signals array in {npz_path}, got shape {signals.shape}"
            raise AuditError(msg)
        n_trials, n_channels, n_samples = signals.shape
        if n_channels < 1:
            msg = f"Expected >= 1 channel in {npz_path}, got {n_channels}"
            raise AuditError(msg)

        if expected_channels is None:
            expected_channels = n_channels
            features = np.empty((n_rows, 2 * n_channels), dtype=np.float64)
        elif n_channels != expected_channels:
            msg = (
                f"Inconsistent channel count in {npz_path}: "
                f"expected {expected_channels}, got {n_channels}"
            )
            raise AuditError(msg)

        if features is None:
            msg = "Internal error: probe feature matrix not initialized"
            raise AuditError(msg)
        for row_idx, trial_idx, start_sample, end_sample in grouped_rows[signal_path]:
            if not (0 <= trial_idx < n_trials):
                msg = f"trial_idx {trial_idx} out of range [0, {n_trials}) in {npz_path}"
                raise AuditError(msg)
            if not (0 <= start_sample < end_sample <= n_samples) or (end_sample - start_sample) < 2:
                msg = (
                    f"Invalid window bounds [{start_sample}, {end_sample}) "
                    f"for n_samples={n_samples} in {npz_path}"
                )
                raise AuditError(msg)

            seg = signals[trial_idx, :, start_sample:end_sample].astype(np.float64, copy=False)
            log_var = np.log(np.var(seg, axis=-1) + audit_cfg.probe_log_var_epsilon)
            mean_abs_diff = np.mean(np.abs(np.diff(seg, axis=-1)), axis=-1)
            features[row_idx] = np.concatenate([log_var, mean_abs_diff])

    if features is None:
        msg = "No signal archives processed; cannot extract probe features"
        raise AuditError(msg)
    if not np.all(np.isfinite(features)):
        msg = "Extracted probe features contain non-finite (NaN or Inf) values"
        raise AuditError(msg)

    return ProbeDataset(
        window_ids=window_ids,
        window_id_to_index=window_id_to_index,
        features=features,
        valence_bin=valence_bin,
        arousal_bin=arousal_bin,
        n_features=int(features.shape[1]),
    )


def evaluate_track_probe(
    dataset: ProbeDataset,
    split_table: pa.Table,
    *,
    target: Literal["valence_bin", "arousal_bin"],
    audit_cfg: AuditConfig,
) -> TrackMetrics:
    """Evaluate fold-local StandardScaler + LogisticRegression and pool out-of-fold test metrics."""
    for col in ("fold_id", "window_id", "role"):
        if col not in split_table.column_names:
            msg = f"Split table missing required column {col!r}"
            raise AuditError(msg)
        if split_table.column(col).null_count > 0:
            msg = f"Split table column {col!r} contains null values"
            raise AuditError(msg)

    target_vec = dataset.valence_bin if target == "valence_bin" else dataset.arousal_bin

    fold_train: dict[int, list[int]] = defaultdict(list)
    fold_test: dict[int, list[int]] = defaultdict(list)
    fold_ids_raw = split_table.column("fold_id").to_pylist()
    window_ids_raw = split_table.column("window_id").to_pylist()
    roles_raw = split_table.column("role").to_pylist()

    all_folds: set[int] = set()
    for fold_id, wid, role in zip(fold_ids_raw, window_ids_raw, roles_raw, strict=True):
        f_int = int(fold_id)
        w_int = int(wid)
        all_folds.add(f_int)
        if role not in {"train", "test"}:
            continue
        if w_int not in dataset.window_id_to_index:
            msg = f"Split references unknown window_id {w_int}"
            raise AuditError(msg)
        if role == "train":
            fold_train[f_int].append(w_int)
        else:
            fold_test[f_int].append(w_int)

    if not all_folds:
        msg = "Split table contains zero folds"
        raise AuditError(msg)

    pooled_y_true: list[NDArray[np.int64]] = []
    pooled_y_pred: list[NDArray[np.int64]] = []
    pooled_y_prob: list[NDArray[np.float64]] = []

    for fold_id in sorted(all_folds):
        train_wids = sorted(fold_train.get(fold_id, ()))
        test_wids = sorted(fold_test.get(fold_id, ()))
        if not train_wids or not test_wids:
            msg = f"Fold {fold_id} has empty train ({len(train_wids)}) or test ({len(test_wids)})"
            raise AuditError(msg)

        train_idx = [dataset.window_id_to_index[w] for w in train_wids]
        test_idx = [dataset.window_id_to_index[w] for w in test_wids]

        x_train = dataset.features[train_idx]
        y_train = target_vec[train_idx]
        x_test = dataset.features[test_idx]
        y_test = target_vec[test_idx]

        unique_train = set(y_train.tolist())
        if len(unique_train) < 2:
            msg = (
                f"Fold {fold_id} training set for {target} has < 2 classes: {sorted(unique_train)}"
            )
            raise AuditError(msg)

        scaler = StandardScaler()
        x_train_s = scaler.fit_transform(x_train)
        x_test_s = scaler.transform(x_test)

        clf = LogisticRegression(
            max_iter=audit_cfg.probe_max_iter,
            class_weight="balanced",
            random_state=audit_cfg.seed,
        )
        clf.fit(x_train_s, y_train)

        y_pred = np.asarray(clf.predict(x_test_s), dtype=np.int64)
        classes_list = list(clf.classes_)
        if 1 not in classes_list:
            msg = f"Positive class 1 missing from classifier classes {classes_list}"
            raise AuditError(msg)
        pos_idx = classes_list.index(1)
        y_prob = np.asarray(clf.predict_proba(x_test_s)[:, pos_idx], dtype=np.float64)

        pooled_y_true.append(y_test)
        pooled_y_pred.append(y_pred)
        pooled_y_prob.append(y_prob)

    y_true_all = np.concatenate(pooled_y_true)
    y_pred_all = np.concatenate(pooled_y_pred)
    y_prob_all = np.concatenate(pooled_y_prob)

    if len(set(y_true_all.tolist())) < 2:
        msg = f"Pooled test labels for {target} contain fewer than 2 classes; cannot compute AUROC"
        raise AuditError(msg)

    return TrackMetrics(
        accuracy=float(accuracy_score(y_true_all, y_pred_all)),
        macro_f1=float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
        auroc=float(roc_auc_score(y_true_all, y_prob_all)),
        n_test_windows=len(y_true_all),
    )
