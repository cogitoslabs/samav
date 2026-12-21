"""Offline Streamlit AppTest suite for Page 5 (05_compute_launcher.py)."""

from pathlib import Path
from typing import Any

import pytest

from samav.compute.base import BackendCheckReport, RuntimeJobRecord, SyncResult, TeardownResult
from samav.compute.colab import ColabBackend

st_testing = pytest.importorskip("streamlit.testing.v1")

PAGE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "samav"
    / "ui"
    / "pages"
    / "05_compute_launcher.py"
)


def _stub_remote_backends(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Ensure Page 5 tests stay 100% offline with zero wsl/colab/sky subprocess calls."""
    down_calls: list[str] = []

    def _fake_colab_check(self: Any, *, dry_run: bool = False) -> BackendCheckReport:
        del self, dry_run
        return BackendCheckReport(
            backend="colab",
            status="ok",
            cli_available=True,
            authenticated=True,
            cu_balance=180.5,
            hourly_cost_cap_usd=0.0,
            detail="stub colab ready",
        )

    def _fake_colab_status(self: Any) -> tuple[RuntimeJobRecord, ...]:
        del self
        return (
            RuntimeJobRecord(
                backend="colab",
                runtime_id="samav-demo-1",
                name="samav-demo-1",
                status="active",
                gpu_or_instance="L4",
            ),
        )

    def _fake_down(
        self: Any,
        *,
        all_jobs: bool = False,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> TeardownResult:
        del all_jobs, session_id
        down_calls.append(f"{self.name}:{dry_run}")
        return TeardownResult(
            backend=self.name,
            dry_run=dry_run,
            detail=f"stub teardown {self.name}",
        )

    monkeypatch.setattr(ColabBackend, "check", _fake_colab_check)
    monkeypatch.setattr(ColabBackend, "status", _fake_colab_status)
    monkeypatch.setattr(ColabBackend, "down", _fake_down)

    from samav.compute.aws_spot import AwsSpotBackend

    monkeypatch.setattr(AwsSpotBackend, "status", lambda self: ())
    monkeypatch.setattr(AwsSpotBackend, "down", _fake_down)
    return down_calls


def test_ui_compute_launcher_dry_run_local_smoke_and_state_clearing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Page 5 renders KPI cards, dry-run preview, local smoke PASS, and context reset."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("SAMAV_DATA_DIR", data_dir.as_posix())
    monkeypatch.setenv("SAMAV_SKIP_CLOUD", "1")
    down_calls = _stub_remote_backends(monkeypatch)

    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.metric) == 4
    assert any("180.5 CUs" in m.value for m in at.metric)
    assert any("NOT RUN" in m.value for m in at.metric)

    # Trigger dry-run smoke test on default backend (colab)
    run_btn = next(b for b in at.button if b.label == "Run GPU Smoke Test")
    run_btn.click().run()
    assert not at.exception
    assert any("Dry-run spec rendered" in s.value for s in at.success)
    assert any("colab_gpu" in c.value for c in at.code)

    # Dry-run Terminate All Runtimes displays info & commands without calling live teardown
    down_btn = next(b for b in at.button if b.label == "Terminate All Runtimes")
    down_btn.click().run()
    assert not at.exception
    assert "colab:True" in down_calls
    assert "aws_spot:True" in down_calls
    down_calls.clear()

    # Switch backend to local -> stale success banner cleared
    backend_sel = next(s for s in at.selectbox if s.key == "compute_backend_select")
    backend_sel.set_value("local").run()
    assert not at.exception
    assert len(at.success) == 0

    # Turn off dry-run and execute real local smoke test
    dry_toggle = next(t for t in at.toggle if t.key == "compute_dry_run")
    dry_toggle.set_value(False).run()
    run_btn = next(b for b in at.button if b.label == "Run GPU Smoke Test")
    run_btn.click().run()
    assert not at.exception
    assert any("Smoke test passed on local" in s.value for s in at.success)
    assert any("PASS" in m.value for m in at.metric)
    assert len(at.dataframe) == 3

    # Refresh Status button
    refresh_btn = next(b for b in at.button if b.label == "Refresh Status")
    refresh_btn.click().run()
    assert not at.exception
    assert any("Refreshed compute status" in s.value for s in at.success)

    # Sync Queued Bundles button
    sync_btn = next(b for b in at.button if b.label == "Sync Queued Bundles to MLflow/DVC")
    sync_btn.click().run()
    assert not at.exception
    assert any("Sync complete:" in s.value for s in at.success)

    # Live Terminate All Runtimes without confirmation checkbox shows warning and skips teardown
    down_btn = next(b for b in at.button if b.label == "Terminate All Runtimes")
    down_btn.click().run()
    assert not at.exception
    assert any("Confirm terminate" in w.value for w in at.warning)
    assert down_calls == []

    # Check confirmation checkbox -> live teardown runs on both remote backends
    confirm_cb = next(c for c in at.checkbox if c.key == "compute_confirm_terminate")
    confirm_cb.set_value(True).run()
    down_btn = next(b for b in at.button if b.label == "Terminate All Runtimes")
    down_btn.click().run()
    assert not at.exception
    assert any("stub teardown colab" in s.value for s in at.success)
    assert "colab:False" in down_calls
    assert "aws_spot:False" in down_calls


def test_ui_compute_launcher_displays_sync_failure_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-14(b): Failed sync bundles render st.error instead of green st.success."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("SAMAV_DATA_DIR", data_dir.as_posix())
    monkeypatch.setenv("SAMAV_SKIP_CLOUD", "1")
    _stub_remote_backends(monkeypatch)
    monkeypatch.setattr(
        "samav.compute.sync.sync_pending_bundles",
        lambda *_args, **_kwargs: SyncResult(
            dry_run=False,
            failed_bundle_ids=("bad-1",),
            errors=("bad-1: dvc push failed",),
        ),
    )

    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    sync_btn = next(b for b in at.button if b.label == "Sync Queued Bundles to MLflow/DVC")
    sync_btn.click().run()
    assert not at.exception
    assert len(at.success) == 0
    assert any("dvc push failed" in e.value for e in at.error)
