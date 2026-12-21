"""Leak-free fold-local Pipeline + FeatureUnion training for classical EEG & peripheral models."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from samav.baselines.schemas import (
    BaselineMetricEntry,
    ConfusionMatrixCounts,
    OofPrediction,
)
from samav.config.schema import (
    BaselineModelName,
    BaselinesConfig,
    BaselineTarget,
    SplitProtocol,
)
from samav.errors import BaselineError
from samav.features.cache import FeatureCacheBundle


@dataclass(frozen=True, slots=True)
class _FoldFeatureBundle:
    """Row-aligned fold-only bundle passed into sklearn Pipeline (zero test rows during fit)."""

    tabular: NDArray[np.float64]
    covariances: NDArray[np.float64] | None

    def __len__(self) -> int:
        return int(self.tabular.shape[0])


class _SelectTabular:
    """Extract tabular feature matrix from ``_FoldFeatureBundle`` inside a Pipeline."""

    def fit(self, x: _FoldFeatureBundle, y: object = None) -> "_SelectTabular":
        del x, y
        return self

    def transform(self, x: _FoldFeatureBundle) -> NDArray[np.float64]:
        return x.tabular

    def fit_transform(self, x: _FoldFeatureBundle, y: object = None) -> NDArray[np.float64]:
        del y
        return x.tabular


class _SelectCovariances:
    """Extract EEG SPD covariance tensor from ``_FoldFeatureBundle`` inside a Pipeline."""

    def fit(self, x: _FoldFeatureBundle, y: object = None) -> "_SelectCovariances":
        del x, y
        return self

    def transform(self, x: _FoldFeatureBundle) -> NDArray[np.float64]:
        if x.covariances is None:
            msg = "EEG covariance matrices are required for Riemannian branch"
            raise BaselineError(msg)
        return x.covariances

    def fit_transform(self, x: _FoldFeatureBundle, y: object = None) -> NDArray[np.float64]:
        del y
        return self.transform(x)


class _ConstantBinaryPredictor:
    """Deterministic fallback predictor when a training fold contains only one class."""

    def __init__(self, constant_class: int) -> None:
        self._constant_class = 1 if constant_class == 1 else 0

    def predict_proba(self, x: _FoldFeatureBundle) -> NDArray[np.float64]:
        n = len(x)
        probs = np.zeros((n, 2), dtype=np.float64)
        probs[:, self._constant_class] = 1.0
        return probs


def build_baseline_pipeline(
    model_name: BaselineModelName,
    cfg: BaselinesConfig,
) -> Pipeline:
    """Construct a fresh, unfitted fold-local sklearn Pipeline for the given baseline model."""
    try:
        from lightgbm import LGBMClassifier
        from pyriemann.tangentspace import TangentSpace
    except ImportError as exc:
        msg = (
            "lightgbm and pyriemann are required for classical baseline training. "
            "Install biosignal dependencies via `uv sync --group biosignal`."
        )
        raise BaselineError(msg) from exc

    clf = LGBMClassifier(
        n_estimators=cfg.lgbm_n_estimators,
        learning_rate=cfg.lgbm_learning_rate,
        num_leaves=cfg.lgbm_num_leaves,
        min_child_samples=cfg.lgbm_min_child_samples,
        subsample=cfg.lgbm_subsample,
        colsample_bytree=cfg.lgbm_colsample_bytree,
        class_weight="balanced",
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    )

    tab_pipe = Pipeline(
        steps=[
            ("select", _SelectTabular()),
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )

    if model_name == "peripheral_classical":
        return Pipeline(steps=[("features", tab_pipe), ("clf", clf)])

    riemann_pipe = Pipeline(
        steps=[
            ("select", _SelectCovariances()),
            ("tangent", TangentSpace(metric=cfg.riemann_metric)),
            ("scaler", StandardScaler()),
        ]
    )
    union = FeatureUnion(
        transformer_list=[
            ("tabular", tab_pipe),
            ("riemann", riemann_pipe),
        ]
    )
    return Pipeline(steps=[("features", union), ("clf", clf)])


def _build_model_inputs(
    model_name: BaselineModelName,
    bundle: FeatureCacheBundle,
    indices: NDArray[np.int64],
) -> _FoldFeatureBundle:
    """Slice strictly the requested window indices for the target model modality."""
    if model_name == "eeg_classical":
        return _FoldFeatureBundle(
            tabular=bundle.eeg_features[indices],
            covariances=bundle.eeg_covariances[indices],
        )
    if model_name == "peripheral_classical":
        return _FoldFeatureBundle(
            tabular=bundle.peripheral_features[indices],
            covariances=None,
        )
    concat = np.hstack([bundle.eeg_features[indices], bundle.peripheral_features[indices]])
    return _FoldFeatureBundle(
        tabular=concat,
        covariances=bundle.eeg_covariances[indices],
    )


def target_label_from_manifest_row(
    target: BaselineTarget,
    valence_bin: int,
    arousal_bin: int,
    quadrant: str,
) -> Literal[0, 1]:
    """Derive deterministic binary label {0, 1} for valence, arousal, or stress (HALV)."""
    if target == "valence":
        return 1 if int(valence_bin) == 1 else 0
    if target == "arousal":
        return 1 if int(arousal_bin) == 1 else 0
    return 1 if quadrant == "HALV" else 0


def train_evaluate_combination(
    protocol: SplitProtocol,
    model_name: BaselineModelName,
    target: BaselineTarget,
    split_table: pa.Table,
    feature_bundle: FeatureCacheBundle,
    manifest_labels: dict[int, tuple[str, Literal[0, 1]]],
    cfg: BaselinesConfig,
) -> tuple[list[OofPrediction], BaselineMetricEntry, list[str]]:
    """Train and evaluate one (protocol, model_name, target) across all frozen folds."""
    wid_to_row = {int(wid): idx for idx, wid in enumerate(feature_bundle.window_ids.tolist())}

    fold_ids_col = split_table.column("fold_id").to_pylist()
    wids_col = split_table.column("window_id").to_pylist()
    roles_col = split_table.column("role").to_pylist()

    folds_train: dict[int, list[int]] = defaultdict(list)
    folds_test: dict[int, list[int]] = defaultdict(list)
    for fold_raw, wid_raw, role_raw in zip(fold_ids_col, wids_col, roles_col, strict=True):
        fold_id = int(fold_raw)
        wid = int(wid_raw)
        if role_raw == "train":
            folds_train[fold_id].append(wid)
        elif role_raw == "test":
            folds_test[fold_id].append(wid)

    all_folds = sorted(set(folds_train.keys()) | set(folds_test.keys()))
    if len(all_folds) < 3:
        msg = f"Expected >= 3 folds for protocol {protocol!r}, got {len(all_folds)}"
        raise BaselineError(msg)

    oof_rows: list[OofPrediction] = []
    warnings: list[str] = []

    for fold_id in all_folds:
        train_wids = sorted(folds_train.get(fold_id, []))
        test_wids = sorted(folds_test.get(fold_id, []))
        if not train_wids or not test_wids:
            msg = (
                f"Fold {fold_id} in protocol {protocol!r} has empty train ({len(train_wids)}) "
                f"or test ({len(test_wids)}) set"
            )
            raise BaselineError(msg)

        try:
            train_idx = np.array([wid_to_row[wid] for wid in train_wids], dtype=np.int64)
            test_idx = np.array([wid_to_row[wid] for wid in test_wids], dtype=np.int64)
        except KeyError as exc:
            msg = f"Split references window_id missing from feature cache: {exc}"
            raise BaselineError(msg) from exc

        y_train = np.array([manifest_labels[wid][1] for wid in train_wids], dtype=np.int64)
        x_train = _build_model_inputs(model_name, feature_bundle, train_idx)
        x_test = _build_model_inputs(model_name, feature_bundle, test_idx)

        unique_classes = np.unique(y_train)
        if unique_classes.size < 2:
            const_cls = int(unique_classes[0])
            warnings.append(
                f"Single-class training fold ({protocol}/{model_name}/{target}/fold={fold_id}: "
                f"class={const_cls}); used deterministic constant predictor."
            )
            predictor: Pipeline | _ConstantBinaryPredictor = _ConstantBinaryPredictor(const_cls)
            pos_probs = predictor.predict_proba(x_test)[:, 1]
        else:
            pipe = build_baseline_pipeline(model_name, cfg)
            pipe.fit(x_train, y_train)
            raw_probs = np.asarray(pipe.predict_proba(x_test), dtype=np.float64)
            classes = list(pipe.classes_)
            if 1 in classes:
                pos_col = classes.index(1)
                pos_probs = raw_probs[:, pos_col]
            else:
                pos_probs = np.zeros(len(test_wids), dtype=np.float64)

        pos_probs = np.clip(pos_probs, 0.0, 1.0)
        if not np.all(np.isfinite(pos_probs)):
            msg = (
                f"Non-finite predicted probabilities in "
                f"{protocol}/{model_name}/{target} fold {fold_id}"
            )
            raise BaselineError(msg)

        for wid, prob_raw in zip(test_wids, pos_probs.tolist(), strict=True):
            prob = float(prob_raw)
            pred: Literal[0, 1] = 1 if prob >= 0.5 else 0
            subject_id, y_true_val = manifest_labels[wid]
            oof_rows.append(
                OofPrediction(
                    protocol=protocol,
                    model_name=model_name,
                    target=target,
                    fold_id=fold_id,
                    window_id=wid,
                    subject_id=subject_id,
                    y_true=y_true_val,
                    y_prob=prob,
                    y_pred=pred,
                )
            )

    oof_rows.sort(key=lambda r: (r.fold_id, r.window_id))
    y_true_all = np.array([r.y_true for r in oof_rows], dtype=np.int64)
    y_prob_all = np.array([r.y_prob for r in oof_rows], dtype=np.float64)
    y_pred_all = np.array([r.y_pred for r in oof_rows], dtype=np.int64)

    if np.unique(y_true_all).size < 2:
        msg = (
            f"Pooled OOF ground-truth for ({protocol}, {model_name}, {target}) contains "
            "only one class; AUROC is undefined."
        )
        raise BaselineError(msg)

    bal_acc = float(balanced_accuracy_score(y_true_all, y_pred_all))
    macro_f1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
    auroc = float(roc_auc_score(y_true_all, y_prob_all))
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    cm_counts = ConfusionMatrixCounts(
        tn=int(cm[0, 0]),
        fp=int(cm[0, 1]),
        fn=int(cm[1, 0]),
        tp=int(cm[1, 1]),
    )
    entry = BaselineMetricEntry(
        protocol=protocol,
        model_name=model_name,
        target=target,
        num_folds=len(all_folds),
        n_test_samples=len(oof_rows),
        n_subjects=len({r.subject_id for r in oof_rows}),
        balanced_accuracy=bal_acc,
        macro_f1=macro_f1,
        auroc=auroc,
        confusion_matrix=cm_counts,
    )
    return oof_rows, entry, warnings
