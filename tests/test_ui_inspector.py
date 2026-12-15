"""Offline rendered UI tests for the P1-S03 DEAP Inspector Streamlit page."""

from pathlib import Path

import pytest

from samav.config.loader import ConfigLoadRequest, load_config
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline

st_testing = pytest.importorskip("streamlit.testing.v1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_DIR = _REPO_ROOT / "configs"
_PAGE_PATH = _REPO_ROOT / "src" / "samav" / "ui" / "pages" / "01_deap_inspector.py"


def test_deap_inspector_renders_synthetic_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR))
    data_dir = tmp_path / "data"
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    isolated_cfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"root_dir": tmp_path, "data_dir": data_dir})}
    )
    monkeypatch.setattr("samav.config.loader.load_config", lambda _req: isolated_cfg)

    at = st_testing.AppTest.from_file(str(_PAGE_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert "2/2" in metric_values
    assert "320/320" in metric_values
    assert len(at.success) >= 1
