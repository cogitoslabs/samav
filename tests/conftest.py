"""Shared session-scoped pytest fixtures for SAMAV offline test suites."""

import shutil
from pathlib import Path

import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.features.cache import extract_or_load_classical_features
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline


@pytest.fixture(scope="session")
def synthetic_deap_processed_env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one 4-subject synthetic canonical DEAP dataset (biosignal/mne-free)."""
    data_dir = tmp_path_factory.mktemp("deap_processed_env")
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"paths.data_dir={data_dir.as_posix()}",),
        )
    )
    run_deap_pipeline(DeapPipelineRequest(config=cfg, synthetic=True, subjects=4, skip_cloud=True))
    raw_dir = data_dir / "synthetic" / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    return data_dir


@pytest.fixture(scope="session")
def synthetic_deap_classical_env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one 4-subject synthetic DEAP dataset + splits + cached features per session.

    Removes unused raw `.dat` pickles (~577 MB) immediately after canonical processing so
    temp disk usage stays small (~162 MB instead of >3.6 GB across repeated test setups).
    """
    data_dir = tmp_path_factory.mktemp("deap_classical_env")
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"paths.data_dir={data_dir.as_posix()}", "splits.k_folds=4"),
        )
    )
    data_res = run_deap_pipeline(
        DeapPipelineRequest(config=cfg, synthetic=True, subjects=4, skip_cloud=True)
    )
    raw_dir = data_dir / "synthetic" / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert cfg.baselines is not None
    extract_or_load_classical_features(
        data_res.processed_dir,
        data_dir / "synthetic" / "features" / "deap",
        cfg.baselines,
        dataset="deap",
        is_synthetic=True,
    )
    return data_dir
