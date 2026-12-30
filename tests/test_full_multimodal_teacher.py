"""Offline integration tests for EDA norm, full_multimodal Teacher, RO fallback & P1-S12 eval."""

import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.baselines.pipeline import BaselinesPipelineRequest, run_baselines_pipeline
from samav.cli.main import app as cli_app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings.eda_pipeline import EdaEmbeddingRequest, run_eda_embedding_pipeline
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.eval.pipeline import EvalPipelineRequest, run_eval_pipeline
from samav.eval.verifier import verify_eval
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    run_normalization_pipeline,
)
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.teacher.data_loader import _has_embeddings_sentinel, resolve_teacher_context
from samav.teacher.job_spec import (
    DVC_REGISTERED_TEACHER_PAIRS,
    build_remote_teacher_job_spec,
)
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.teacher.verifier import verify_teacher

CONFIG_DIR = resolve_default_config_dir()


@pytest.fixture(scope="module")
def full_multimodal_workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build synthetic DEAP -> splits -> baselines -> EEG/PPG/EDA mock -> norm -> teachers."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("mne")
    pytest.importorskip("neurokit2")
    pytest.importorskip("pyriemann")
    data_dir = tmp_path_factory.mktemp("fm_ws") / "data"
    cfg_base = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg_base,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg_base,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            k_folds_override=3,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    cfg_base_with_data = cfg_base.model_copy(
        update={"paths": cfg_base.paths.model_copy(update={"data_dir": data_dir})}
    )
    run_baselines_pipeline(
        BaselinesPipelineRequest(
            config=cfg_base_with_data,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    cfg_eeg = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=eeg_mock",))
    )
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg_eeg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    cfg_ppg = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=ppg_mock",))
    )
    run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=cfg_ppg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    cfg_eda = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=eda_mock",))
    )
    run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=cfg_eda,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    for mod in ("eeg", "ppg", "eda"):
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg_base,
                dataset="deap",
                modality=mod,
                encoder_name="mock",
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=data_dir,
            )
        )
    return data_dir


def test_norm_cli_backward_compat_and_eda(full_multimodal_workspace: Path) -> None:
    """`--modality all` without `--eda-encoder` stays (eeg, ppg); with it includes eda."""
    runner = CliRunner()
    res_r12 = runner.invoke(
        cli_app,
        [
            "norm",
            "verify",
            "deap",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert res_r12.exit_code == 0, res_r12.output
    assert set(json.loads(res_r12.output)["results"].keys()) == {"eeg", "ppg"}

    res_r13 = runner.invoke(
        cli_app,
        [
            "norm",
            "run",
            "deap",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--eda-encoder",
            "mock",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert res_r13.exit_code == 0, res_r13.output
    payload = json.loads(res_r13.output)
    assert {item["modality"] for item in payload} == {"eeg", "ppg", "eda"}


def test_full_multimodal_teacher_and_zero_edit_eval(
    full_multimodal_workspace: Path,
) -> None:
    """Train mock eeg_only/multimodal/full_multimodal Teachers and run zero-edit P1-S12 eval."""
    for preset in ("eeg_only", "default", "full_multimodal"):
        cfg_t = load_config(
            ConfigLoadRequest(
                config_dir=CONFIG_DIR,
                overrides=(
                    f"teacher={preset}",
                    "teacher.latent_dim=32",
                    "teacher.proj_dim=32",
                    "teacher.max_epochs=4",
                ),
            )
        )
        rep = run_teacher_pipeline(
            TeacherPipelineRequest(
                config=cfg_t,
                dataset="deap",
                trainer="mock",
                eeg_encoder="mock",
                ppg_encoder="mock",
                eda_encoder="mock" if preset == "full_multimodal" else None,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=full_multimodal_workspace,
                emit_run_bundle=(preset == "full_multimodal"),
            )
        )
        assert rep.passed
        if preset == "full_multimodal":
            assert rep.model_name == "full_multimodal_teacher"
            assert rep.modalities == ("eeg", "ppg", "eda")
            ver = verify_teacher(
                config=cfg_t,
                dataset="deap",
                eeg_encoder="mock",
                ppg_encoder="mock",
                eda_encoder="mock",
                synthetic=True,
                check_dvc=False,
                data_dir=full_multimodal_workspace,
            )
            assert ver.passed

    # RunBundle includes teacher_eda_encoder
    bundle_files = list((full_multimodal_workspace / "compute" / "runs").rglob("run_bundle.json"))
    assert len(bundle_files) == 1
    bundle = json.loads(bundle_files[0].read_text(encoding="utf-8"))
    assert bundle["params"]["teacher_eda_encoder"] == "mock"

    # Zero-edit P1-S12 lift evaluation
    cfg_eval = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("eval=full_multimodal", "eval.n_bootstrap=200"),
        )
    )
    eval_rep = run_eval_pipeline(
        EvalPipelineRequest(
            config=cfg_eval,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=full_multimodal_workspace,
        )
    )
    assert eval_rep.passed
    assert not eval_rep.errors

    eval_ver = verify_eval(
        config=cfg_eval,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=full_multimodal_workspace,
    )
    assert eval_ver.passed

    eval_dir = full_multimodal_workspace / "synthetic" / "eval" / "deap" / "full_multimodal"
    boot_tbl = pq.read_table(eval_dir / "bootstrap_comparisons.parquet")
    conc_tbl = pq.read_table(eval_dir / "concordance_audit.parquet")
    assert boot_tbl.num_rows == 162
    assert conc_tbl.num_rows == 126


def test_full_multimodal_job_spec_and_split_tree_ro_fallback(
    full_multimodal_workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full_multimodal remote staging and multi-uncentered-modality RO fallback."""
    assert DVC_REGISTERED_TEACHER_PAIRS["full_multimodal"] == (
        ("eeg", "luna"),
        ("ppg", "normwear2"),
        ("eda", "edamame"),
    )
    cfg_spot = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("teacher=full_multimodal", "compute=spot_gpu"),
        )
    )
    assert cfg_spot.dataset is not None and cfg_spot.teacher is not None
    spec_spot = build_remote_teacher_job_spec(
        cfg=cfg_spot,
        dataset_cfg=cfg_spot.dataset,
        teacher_cfg=cfg_spot.teacher,
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        eda_encoder="edamame",
        trainer="torch",
        backend="aws_spot",
        synthetic=False,
        force=False,
        strict_full=False,
        skip_cloud=True,
        skip_dvc=False,
    )
    assert "data/normalized/deap/eda/edamame" in spec_spot.dvc_pull_targets
    assert "data/embeddings/deap/eda/edamame" in spec_spot.dvc_pull_targets
    assert "--eda-encoder edamame" in spec_spot.command
    assert spec_spot.dvc_targets == ("data/teacher/deap/full_multimodal",)

    # Multi-uncentered-modality split-tree RO fallback: ppg local, eda in RO cache.
    local_data = tmp_path / "local_data"
    ro_cache = tmp_path / "ro_cache"
    shutil.copytree(full_multimodal_workspace / "synthetic" / "processed", local_data / "processed")
    shutil.copytree(full_multimodal_workspace / "synthetic" / "splits", local_data / "splits")
    shutil.copytree(
        full_multimodal_workspace / "synthetic" / "normalized", local_data / "normalized"
    )
    # Mark copied normalization audits non-synthetic so real-mode RO cache fallback executes.
    for audit_file in (local_data / "normalized").rglob("normalization_audit.json"):
        data_obj = json.loads(audit_file.read_text(encoding="utf-8"))
        data_obj["is_synthetic"] = False
        audit_file.write_text(json.dumps(data_obj), encoding="utf-8")
    shutil.copytree(
        full_multimodal_workspace / "synthetic" / "embeddings" / "deap" / "ppg",
        local_data / "embeddings" / "deap" / "ppg",
    )
    shutil.copytree(
        full_multimodal_workspace / "synthetic" / "embeddings" / "deap" / "eda",
        ro_cache / "embeddings" / "deap" / "eda",
    )

    monkeypatch.setenv("SAMAV_COLAB_CACHE_RO", str(ro_cache))
    cfg_fm = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("teacher=full_multimodal",),
        )
    )
    assert cfg_fm.normalization is not None
    assert not _has_embeddings_sentinel(
        local_data / "embeddings" / "deap",
        {"eeg": "mock", "ppg": "mock", "eda": "mock"},
        cfg_fm.normalization,
    )
    ctx = resolve_teacher_context(
        config=cfg_fm,
        dataset="deap",
        eeg_encoder="mock",
        ppg_encoder="mock",
        eda_encoder="mock",
        synthetic=False,
        data_dir=local_data,
    )
    assert ctx.dirs.embeddings_ro_root == (ro_cache / "embeddings" / "deap").resolve()

    # Execute end-to-end teacher training & verification against the split-tree RO workspace.
    cfg_fm_base = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=full_multimodal",
                "teacher.latent_dim=32",
                "teacher.proj_dim=32",
                "teacher.max_epochs=4",
            ),
        )
    )
    assert cfg_fm_base.dataset is not None
    cfg_fm_run = cfg_fm_base.model_copy(
        update={"dataset": cfg_fm_base.dataset.model_copy(update={"expected_subjects": 4})}
    )
    ro_report = run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg_fm_run,
            dataset="deap",
            trainer="mock",
            eeg_encoder="mock",
            ppg_encoder="mock",
            eda_encoder="mock",
            synthetic=False,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=local_data,
        )
    )
    assert ro_report.passed
    ro_ver = verify_teacher(
        config=cfg_fm_run,
        dataset="deap",
        eeg_encoder="mock",
        ppg_encoder="mock",
        eda_encoder="mock",
        synthetic=False,
        check_dvc=False,
        data_dir=local_data,
    )
    assert ro_ver.passed

    # Parent modality symlink in RO cache must be rejected.
    sym_ro_cache = tmp_path / "ro_cache_sym"
    sym_ro_deap = sym_ro_cache / "embeddings" / "deap"
    sym_ro_deap.mkdir(parents=True)
    sym_eda_dir = sym_ro_deap / "eda"
    try:
        sym_eda_dir.symlink_to(ro_cache / "embeddings" / "deap" / "eda", target_is_directory=True)
    except OSError:
        pass
    else:
        monkeypatch.setenv("SAMAV_COLAB_CACHE_RO", str(sym_ro_cache))
        sym_ver = verify_teacher(
            config=cfg_fm_run,
            dataset="deap",
            eeg_encoder="mock",
            ppg_encoder="mock",
            eda_encoder="mock",
            synthetic=False,
            check_dvc=False,
            data_dir=local_data,
        )
        assert not sym_ver.passed
        assert any("symlink" in err.lower() for err in sym_ver.errors)


def test_full_multimodal_cli_eval_and_remote_dry_runs(
    full_multimodal_workspace: Path,
    tmp_path: Path,
) -> None:
    """Exercise norm/teacher/eval CLIs (--format json, --mode all compat, remote dry-runs)."""
    runner = CliRunner()

    # Single-modality norm run & verify CLI
    n_run = runner.invoke(
        cli_app,
        [
            "norm",
            "run",
            "deap",
            "--modality",
            "eda",
            "--eda-encoder",
            "mock",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert n_run.exit_code == 0, n_run.output
    n_ver = runner.invoke(
        cli_app,
        [
            "norm",
            "verify",
            "deap",
            "--modality",
            "eda",
            "--eda-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert n_ver.exit_code == 0, n_ver.output

    # Teacher train & verify CLI for full_multimodal (--format json)
    t_train = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "full_multimodal",
            "--trainer",
            "mock",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--eda-encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "-o",
            "teacher.latent_dim=32",
            "-o",
            "teacher.proj_dim=32",
            "-o",
            "teacher.max_epochs=4",
            "--format",
            "json",
        ],
    )
    assert t_train.exit_code == 0, t_train.output
    t_payload = json.loads(t_train.output)
    assert t_payload["mode"] == "full_multimodal"
    assert t_payload["passed"] is True

    # --mode all --format json emits a single valid JSON array
    t_train_all_dry = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "all",
            "--dry-run",
            "--synthetic",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--eda-encoder",
            "mock",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert t_train_all_dry.exit_code == 0, t_train_all_dry.output
    all_payload = json.loads(t_train_all_dry.output)
    assert isinstance(all_payload, list)
    assert {item["mode"] for item in all_payload} == {"multimodal", "eeg_only", "full_multimodal"}

    # --mode all without --eda-encoder stays R1.2 (multimodal, eeg_only)
    t_all_r12 = runner.invoke(
        cli_app,
        [
            "teacher",
            "verify",
            "deap",
            "--mode",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert t_all_r12.exit_code == 0, t_all_r12.output
    assert set(json.loads(t_all_r12.output)["results"].keys()) == {"multimodal", "eeg_only"}

    # --mode all WITH --eda-encoder includes full_multimodal
    t_all_r13 = runner.invoke(
        cli_app,
        [
            "teacher",
            "verify",
            "deap",
            "--mode",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--eda-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "--format",
            "json",
        ],
    )
    assert t_all_r13.exit_code == 0, t_all_r13.output
    assert set(json.loads(t_all_r13.output)["results"].keys()) == {
        "multimodal",
        "eeg_only",
        "full_multimodal",
    }

    # Remote dry-runs for full_multimodal Teacher (colab, export-notebook, aws_spot)
    for extra in (
        [
            "--backend",
            "colab",
            "--dry-run",
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
        [
            "--backend",
            "colab",
            "--export-notebook",
            "--dry-run",
            "--out-dir",
            str(tmp_path / "nb_teacher"),
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
        ["--backend", "aws_spot", "--dry-run"],
    ):
        r = runner.invoke(
            cli_app,
            [
                "teacher",
                "train",
                "deap",
                "--mode",
                "full_multimodal",
                "--trainer",
                "torch",
                "--eeg-encoder",
                "luna",
                "--ppg-encoder",
                "normwear2",
                "--eda-encoder",
                "edamame",
                "--data-dir",
                str(tmp_path),
                "--format",
                "json",
                *extra,
            ],
        )
        assert r.exit_code == 0, r.output
        assert json.loads(r.output) is not None

    # Zero-edit P1-S12 eval CLI run/verify
    e_run = runner.invoke(
        cli_app,
        [
            "eval",
            "run",
            "deap",
            "--candidate-mode",
            "full_multimodal",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "-o",
            "eval.n_bootstrap=200",
            "--format",
            "json",
        ],
    )
    assert e_run.exit_code == 0, e_run.output
    e_ver = runner.invoke(
        cli_app,
        [
            "eval",
            "verify",
            "deap",
            "--candidate-mode",
            "full_multimodal",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(full_multimodal_workspace),
            "-o",
            "eval.n_bootstrap=200",
            "--format",
            "json",
        ],
    )
    assert e_ver.exit_code == 0, e_ver.output


def test_full_multimodal_fusion_net_params_and_torch_trainer(
    full_multimodal_workspace: Path,
    tmp_path: Path,
) -> None:
    """Verify TeacherFusionNet 3-modality param count and optional torch trainer run."""
    pytest.importorskip("torch")
    from samav.teacher.model import TeacherFusionNet

    cfg_fm = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("teacher=full_multimodal",),
        )
    )
    assert cfg_fm.teacher is not None
    net_real = TeacherFusionNet(
        modalities=("eeg", "ppg", "eda"),
        modality_dims={"eeg": 512, "ppg": 768, "eda": 64},
        proj_dim=cfg_fm.teacher.proj_dim,
        latent_dim=cfg_fm.teacher.latent_dim,
        dropout=cfg_fm.teacher.dropout,
        max_param_count=cfg_fm.teacher.max_param_count,
    )
    assert net_real.param_count() == 239_746

    cfg_mock_torch = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=full_multimodal",
                "teacher.latent_dim=32",
                "teacher.proj_dim=32",
                "teacher.max_epochs=2",
            ),
        )
    )
    out_dir = tmp_path / "torch_fm_teacher"
    rep = run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg_mock_torch,
            dataset="deap",
            trainer="torch",
            eeg_encoder="mock",
            ppg_encoder="mock",
            eda_encoder="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=full_multimodal_workspace,
            teacher_dir=out_dir,
        )
    )
    assert rep.passed
    assert rep.modalities == ("eeg", "ppg", "eda")
    assert rep.param_count == 10_786


def test_teacher_remote_post_submit_verify_failure_in_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-submit verify_teacher() failure is embedded in JSON output with exit code 1."""
    from types import SimpleNamespace

    from samav.compute.base import ComputeSubmitResult
    from samav.teacher.schemas import TeacherVerificationResult

    class _FakeRunner:
        def submit(self, _spec: object, *, dry_run: bool = False) -> ComputeSubmitResult:
            del dry_run
            return ComputeSubmitResult(
                job_name="job-test-123",
                backend="aws_spot",
                profile_name="spot_gpu",
                dry_run=False,
                exit_code=0,
                rendered_spec="echo ok",
                auto_stopped=True,
            )

    teacher_out = tmp_path / "teacher" / "deap" / "full_multimodal"
    fake_ctx = SimpleNamespace(
        dataset_cfg=None,
        splits_cfg=None,
        teacher_cfg=None,
        dirs=SimpleNamespace(splits_dir=tmp_path / "splits", teacher_dir=teacher_out),
    )
    monkeypatch.setattr("samav.cli.teacher.resolve_teacher_context", lambda **_kwargs: fake_ctx)
    monkeypatch.setattr(
        "samav.cli.teacher.estimate_local_latents_bytes_from_splits",
        lambda **_kwargs: 1024,
    )
    monkeypatch.setattr(
        "samav.cli.teacher.build_remote_teacher_job_spec",
        lambda **_kwargs: SimpleNamespace(profile="spot_gpu"),
    )
    monkeypatch.setattr(
        "samav.cli.teacher.get_compute_backend",
        lambda *_args, **_kwargs: _FakeRunner(),
    )
    monkeypatch.setattr(
        "samav.cli.teacher.verify_teacher",
        lambda **_kwargs: TeacherVerificationResult(
            passed=False,
            teacher_dir=teacher_out,
            mode="full_multimodal",
            errors=("Gate 1 failed: missing checkpoint",),
        ),
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "full_multimodal",
            "--trainer",
            "torch",
            "--eeg-encoder",
            "luna",
            "--ppg-encoder",
            "normwear2",
            "--eda-encoder",
            "edamame",
            "--backend",
            "aws_spot",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(tmp_path),
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 1, res.output
    payload = json.loads(res.output)
    assert payload["job_name"] == "job-test-123"
    assert payload["verification"]["passed"] is False
    assert "missing checkpoint" in payload["verification"]["errors"][0]
