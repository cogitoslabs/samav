"""Strict Pydantic v2 metadata schemas for cached classical biosignal features."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import SAFE_IDENTIFIER_PATTERN


class FeatureCacheMetadata(BaseModel):
    """Sidecar metadata verifying alignment between cached tabular features and EEG covariances."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature_config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    window_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    window_count: int = Field(ge=1)
    eeg_channel_count: int = Field(ge=1)
    eeg_feature_columns: tuple[str, ...] = Field(min_length=1)
    peripheral_feature_columns: tuple[str, ...] = Field(min_length=1)
    peripheral_nan_window_count: int = Field(ge=0)
    cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"
    eda_features_present: bool = True
