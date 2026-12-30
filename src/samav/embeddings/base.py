"""Torch-free SignalEncoder protocol (EEG/PPG), factory, and strict Pydantic v2 schemas."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    ComputeBackendName,
    EmbeddingModality,
    EmbeddingsConfig,
    EncoderName,
    PoolingMode,
    StrictPath,
)
from samav.errors import EmbeddingError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from samav.compute.base import HardwareTelemetry
else:
    from samav.compute.base import HardwareTelemetry

DvcStatus = Literal["synced", "modified", "untracked", "unavailable", "skipped"]

WINDOW_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings.parquet"
BASELINE_EMBEDDINGS_FILENAME: Final[str] = "baseline_embeddings.parquet"
EMBEDDING_AUDIT_FILENAME: Final[str] = "embedding_audit.json"
SHARDS_DIRNAME: Final[str] = "shards"
EMBED_LOCK_FILENAME: Final[str] = ".embed.lock"
SHA256_HEX_PATTERN: Final[str] = r"^[0-9a-f]{64}$"


class EncoderMetadata(BaseModel):
    """Immutable metadata describing a configured foundation encoder."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    encoder_name: EncoderName
    modality: EmbeddingModality = "eeg"
    repo_id: str | None = None
    checkpoint_revision: str | None = None
    positions_repo_id: str | None = None
    positions_revision: str | None = None
    embedding_dim: int = Field(ge=1)
    target_sample_rate_hz: int = Field(ge=1)
    patch_size: int = Field(ge=1)
    pooling_mode: PoolingMode
    channel_norm: Literal["zscore", "none"]


class EEGEncoder(Protocol):
    """Thin NumPy-boundary protocol implemented by LUNA, REVE, and Mock encoders."""

    def metadata(self) -> EncoderMetadata: ...

    def load_weights(self) -> None: ...

    def preprocess(
        self,
        eeg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]: ...

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]: ...


class PPGEncoder(Protocol):
    """Thin NumPy-boundary protocol implemented by NormWear-2 and Mock PPG encoders."""

    def metadata(self) -> EncoderMetadata: ...

    def load_weights(self) -> None: ...

    def preprocess(
        self,
        ppg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]: ...

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]: ...


class EDAEncoder(Protocol):
    """Thin NumPy-boundary protocol implemented by EDAMAME/UME and Mock EDA encoders."""

    def metadata(self) -> EncoderMetadata: ...

    def load_weights(self) -> None: ...

    def preprocess(
        self,
        eda_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]: ...

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]: ...


SignalEncoder = EEGEncoder | PPGEncoder | EDAEncoder


class ShardCheckpointMeta(BaseModel):
    """Idempotency stamp stored alongside each subject's window and baseline shards."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    subject_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    encoder_name: EncoderName
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    embedding_dim: int = Field(ge=1)
    window_count: int = Field(ge=1)
    baseline_count: int = Field(ge=1)
    flatline_window_count: int = Field(default=0, ge=0)
    flatline_baseline_count: int = Field(default=0, ge=0)
    flatline_counted: bool = Field(default=False)
    generated_at_utc: str = Field(min_length=1, max_length=64)


class SubjectNormSummary(BaseModel):
    """Per-subject embedding norm, collapse, and baseline/window distribution diagnostics."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    subject_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    window_count: int = Field(ge=0)
    baseline_count: int = Field(ge=0)
    window_l2_norm_mean: float
    window_l2_norm_std: float
    baseline_l2_norm_mean: float
    window_max_dim_std: float
    baseline_max_dim_std: float
    baseline_window_centroid_cosine: float
    baseline_window_norm_ratio: float


class EmbeddingAuditReport(BaseModel):
    """Persisted provenance, integrity, anti-collapse, and telemetry report."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: EmbeddingModality = "eeg"
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    encoder_name: EncoderName
    repo_id: str | None = None
    checkpoint_revision: str | None = None
    positions_repo_id: str | None = None
    positions_revision: str | None = None
    embedding_dim: int = Field(ge=1)
    target_sample_rate_hz: int = Field(ge=1)
    pooling_mode: PoolingMode
    expected_subjects: int = Field(ge=0)
    actual_subjects: int = Field(ge=0)
    expected_windows: int = Field(ge=0)
    actual_windows: int = Field(ge=0)
    expected_baselines: int = Field(ge=0)
    actual_baselines: int = Field(ge=0)
    window_nan_inf_count: int = Field(ge=0)
    baseline_nan_inf_count: int = Field(ge=0)
    flatline_window_count: int = Field(default=0, ge=0)
    flatline_baseline_count: int = Field(default=0, ge=0)
    flatline_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    flatline_baseline_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    window_median_dim_std: float = Field(ge=0.0)
    baseline_median_dim_std: float = Field(ge=0.0)
    min_median_dim_std: float = Field(gt=0.0)
    constant_subject_count: int = Field(ge=0)
    collapsed_subjects: tuple[str, ...] = ()
    window_min_l2_norm: float = Field(ge=0.0)
    window_l2_norm_mean: float = Field(ge=0.0)
    window_l2_norm_std: float = Field(ge=0.0)
    baseline_min_l2_norm: float = Field(ge=0.0)
    baseline_l2_norm_mean: float = Field(ge=0.0)
    baseline_l2_norm_std: float = Field(ge=0.0)
    baseline_window_centroid_cosine_mean: float
    baseline_window_norm_ratio_mean: float
    subject_summaries: tuple[SubjectNormSummary, ...] = ()
    backend: ComputeBackendName
    hardware_telemetry: HardwareTelemetry
    total_subjects: int = Field(ge=0)
    computed_subjects: int = Field(ge=0)
    skipped_subjects: int = Field(ge=0)
    elapsed_sec: float = Field(gt=0.0)
    windows_per_sec: float = Field(ge=0.0)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_counts(self) -> EmbeddingAuditReport:
        if self.computed_subjects + self.skipped_subjects != self.total_subjects:
            msg = (
                f"computed_subjects ({self.computed_subjects}) + "
                f"skipped_subjects ({self.skipped_subjects}) must equal "
                f"total_subjects ({self.total_subjects})"
            )
            raise ValueError(msg)
        return self


class EmbeddingVerificationResult(BaseModel):
    """Read-only verification outcome returned by verify_eeg_embeddings()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    embeddings_dir: StrictPath
    audit_report: EmbeddingAuditReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def compute_encoder_config_hash(cfg: EmbeddingsConfig) -> str:
    """Compute deterministic SHA-256 over all encoder/preprocessing-affecting fields.

    Preserves exact P1-S08 hashes for existing EEG configs by appending bandpass
    and NormWear-2 architecture keys only when configured (non-None).
    """
    payload: dict[str, str | int | float | bool | None] = {
        "modality": cfg.modality,
        "encoder_name": cfg.encoder_name,
        "repo_id": cfg.repo_id,
        "checkpoint_revision": cfg.checkpoint_revision,
        "checkpoint_filename": cfg.checkpoint_filename,
        "positions_repo_id": cfg.positions_repo_id,
        "positions_revision": cfg.positions_revision,
        "embedding_dim": cfg.embedding_dim,
        "target_sample_rate_hz": cfg.target_sample_rate_hz,
        "patch_size": cfg.patch_size,
        "model_embed_dim": cfg.model_embed_dim,
        "model_num_queries": cfg.model_num_queries,
        "model_depth": cfg.model_depth,
        "pooling_mode": cfg.pooling_mode,
        "channel_norm": cfg.channel_norm,
        "zscore_eps": cfg.zscore_eps,
    }
    if cfg.bandpass_low_hz is not None or cfg.bandpass_high_hz is not None:
        payload["bandpass_low_hz"] = cfg.bandpass_low_hz
        payload["bandpass_high_hz"] = cfg.bandpass_high_hz
        payload["bandpass_order"] = cfg.bandpass_order
    for key, val in (
        ("model_num_heads", cfg.model_num_heads),
        ("model_mlp_ratio", cfg.model_mlp_ratio),
        ("model_fuse_freq", cfg.model_fuse_freq),
        ("model_max_in_length", cfg.model_max_in_length),
        ("model_trainable_pe", cfg.model_trainable_pe),
        ("model_token_level_fuse", cfg.model_token_level_fuse),
        ("model_use_causal", cfg.model_use_causal),
        ("model_use_cls", cfg.model_use_cls),
    ):
        if val is not None:
            payload[key] = val
    if cfg.modality == "eda":
        # Append EDA/UME fields only for modality='eda' so P1-S08/P1-S09 hashes stay bit-identical.
        payload["eda_deap_invert_geneva_resistance"] = cfg.eda_deap_invert_geneva_resistance
        payload["eda_deap_geneva_max_subject_idx"] = cfg.eda_deap_geneva_max_subject_idx
        eda_extra: tuple[tuple[str, str | int | float | bool | None], ...] = (
            ("model_in_channels", cfg.model_in_channels),
            ("model_stem_channels", cfg.model_stem_channels),
            ("model_head_channels", cfg.model_head_channels),
            ("model_kernel_size", cfg.model_kernel_size),
            ("model_stride", cfg.model_stride),
            ("model_expand_ratio", cfg.model_expand_ratio),
            ("model_se_ratio", cfg.model_se_ratio),
            ("model_dropout", cfg.model_dropout),
            ("eda_tonic_cutoff_hz", cfg.eda_tonic_cutoff_hz),
            ("weights_sha256", cfg.weights_sha256),
        )
        for key, eda_val in eda_extra:
            if eda_val is not None:
                payload[key] = eda_val
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_encoder_metadata(cfg: EmbeddingsConfig) -> EncoderMetadata:
    """Build immutable EncoderMetadata directly from EmbeddingsConfig."""
    return EncoderMetadata(
        encoder_name=cfg.encoder_name,
        modality=cfg.modality,
        repo_id=cfg.repo_id,
        checkpoint_revision=cfg.checkpoint_revision,
        positions_repo_id=cfg.positions_repo_id,
        positions_revision=cfg.positions_revision,
        embedding_dim=cfg.embedding_dim,
        target_sample_rate_hz=cfg.target_sample_rate_hz,
        patch_size=cfg.patch_size,
        pooling_mode=cfg.pooling_mode,
        channel_norm=cfg.channel_norm,
    )


def create_eeg_encoder(cfg: EmbeddingsConfig) -> EEGEncoder:
    """Instantiate the configured EEG encoder, lazily importing GPU adapters only on demand."""
    if cfg.modality != "eeg":
        msg = f"create_eeg_encoder requires modality='eeg', got {cfg.modality!r}"
        raise EmbeddingError(msg)
    if cfg.encoder_name == "mock":
        from samav.embeddings.eeg_mock import MockEEGEncoder

        return MockEEGEncoder(cfg)
    if cfg.encoder_name == "luna":
        from samav.embeddings.eeg_luna import LunaEncoder

        return LunaEncoder(cfg)
    if cfg.encoder_name == "reve":
        from samav.embeddings.eeg_reve import ReveEncoder

        return ReveEncoder(cfg)
    msg = f"Unsupported EEG encoder_name: {cfg.encoder_name!r}"
    raise EmbeddingError(msg)


def create_ppg_encoder(cfg: EmbeddingsConfig) -> PPGEncoder:
    """Instantiate the configured PPG encoder, lazily importing GPU adapters only on demand."""
    if cfg.modality != "ppg":
        msg = f"create_ppg_encoder requires modality='ppg', got {cfg.modality!r}"
        raise EmbeddingError(msg)
    if cfg.encoder_name == "mock":
        from samav.embeddings.ppg_mock import MockPPGEncoder

        return MockPPGEncoder(cfg)
    if cfg.encoder_name == "normwear2":
        from samav.embeddings.ppg_normwear2 import NormWear2Encoder

        return NormWear2Encoder(cfg)
    msg = f"Unsupported PPG encoder_name: {cfg.encoder_name!r}"
    raise EmbeddingError(msg)


def create_eda_encoder(cfg: EmbeddingsConfig) -> EDAEncoder:
    """Instantiate the configured EDA encoder, lazily importing GPU adapters only on demand."""
    if cfg.modality != "eda":
        msg = f"create_eda_encoder requires modality='eda', got {cfg.modality!r}"
        raise EmbeddingError(msg)
    if cfg.encoder_name == "mock":
        from samav.embeddings.eda_mock import MockEDAEncoder

        return MockEDAEncoder(cfg)
    if cfg.encoder_name == "edamame":
        from samav.embeddings.eda_edamame import EdamameEncoder

        return EdamameEncoder(cfg)
    msg = f"Unsupported EDA encoder_name: {cfg.encoder_name!r}"
    raise EmbeddingError(msg)


def create_encoder(cfg: EmbeddingsConfig) -> SignalEncoder:
    """Instantiate the configured foundation encoder for cfg.modality."""
    if cfg.modality == "eeg":
        return create_eeg_encoder(cfg)
    if cfg.modality == "ppg":
        return create_ppg_encoder(cfg)
    if cfg.modality == "eda":
        return create_eda_encoder(cfg)
    msg = f"Unsupported embedding modality: {cfg.modality!r}"
    raise EmbeddingError(msg)
