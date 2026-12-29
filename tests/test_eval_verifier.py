"""End-to-end offline tests for P1-S12 pipeline, 4-gate verifier, tampering & CLI."""

import importlib.abc
import importlib.machinery
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.baselines.pipeline import BaselinesPipelineRequest, run_baselines_pipeline
from samav.baselines.schemas import BaselineSummary
from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SAFE_IDENTIFIER_PATTERN, Modality, TeacherMode
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.errors import EvaluationError
from samav.eval._io import resolve_eval_context
from samav.eval.pipeline import (
    EvalPipelineRequest,
    build_eval_mlflow_metrics,
    plan_eval_dry_run,
    run_eval_pipeline,
)
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_AUDIT_FILENAME,
    EvalAuditReport,
    UpstreamBaselineProvenance,
    UpstreamTeacherProvenance,
)
from samav.eval.verifier import verify_eval
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    run_normalization_pipeline,
)
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.teacher.schemas import TeacherAuditReport

CONFIG_DIR = resolve_default_config_dir()
_SAFE_KEY_RE = re.compile(SAFE_IDENTIFIER_PATTERN)


@pytest.fixture(scope="module")
def synthetic_eval_workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build complete synthetic DEAP -> splits -> baselines -> embeddings -> norm -> teacher."""
    data_dir = tmp_path_factory.mktemp("eval_ws") / "data"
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
            k_folds_override=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    # Guard against leftover broken namespace `torch` dir (missing __init__.py/Tensor)
    # on dev machines where pyriemann/probe_hardware_telemetry hit AttributeError.
    class _BlockBrokenTorchNamespace(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None,
            target: ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if fullname == "torch":
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
                if spec is not None and spec.origin is None:
                    raise ModuleNotFoundError("Broken namespace torch dir ignored")
            return None

    finder = _BlockBrokenTorchNamespace()
    saved_torch = sys.modules.get("torch")
    if saved_torch is not None and not hasattr(saved_torch, "Tensor"):
        del sys.modules["torch"]
    sys.meta_path.insert(0, finder)
    try:
        run_baselines_pipeline(
            BaselinesPipelineRequest(
                config=cfg_base,
                dataset="deap",
                synthetic=True,
                processed_dir=data_dir / "synthetic" / "processed" / "deap",
                splits_dir=data_dir / "synthetic" / "splits" / "deap",
                features_dir=data_dir / "synthetic" / "features" / "deap",
                baselines_dir=data_dir / "synthetic" / "baselines" / "deap",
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
        modalities: tuple[Modality, ...] = ("eeg", "ppg")
        for mod in modalities:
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
        mode_presets: tuple[tuple[TeacherMode, str], ...] = (
            ("multimodal", "default"),
            ("eeg_only", "eeg_only"),
        )
        for _mode, preset in mode_presets:
            t_cfg = load_config(
                ConfigLoadRequest(
                    config_dir=CONFIG_DIR,
                    overrides=(
                        f"teacher={preset}",
                        "teacher.latent_dim=32",
                        "teacher.proj_dim=32",
                        "teacher.max_epochs=6",
                    ),
                )
            )
            run_teacher_pipeline(
                TeacherPipelineRequest(
                    config=t_cfg,
                    dataset="deap",
                    trainer="mock",
                    eeg_encoder="mock",
                    ppg_encoder="mock",
                    synthetic=True,
                    skip_cloud=True,
                    skip_dvc=True,
                    data_dir=data_dir,
                )
            )
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        if saved_torch is not None and "torch" not in sys.modules:
            sys.modules["torch"] = saved_torch
    return data_dir


def test_end_to_end_dry_run_run_cache_hit_verify_and_mlflow_keys(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """Exercise dry-run, live run, cheap cache hit, 4-gate verify, contract drift & key regex."""
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=fast_ci",)))
    eval_dir = tmp_path / "eval_out" / "multimodal"
    req = EvalPipelineRequest(
        config=cfg,
        dataset="deap",
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )

    plan = plan_eval_dry_run(req)
    assert plan.expected_bootstrap_rows == 108
    assert plan.expected_concordance_rows == 90
    assert not eval_dir.exists()

    report = run_eval_pipeline(req)
    assert report.passed is True
    assert report.cache_hit is False
    assert report.bootstrap_row_count == 108
    assert report.concordance_row_count == 90

    # Verify upstream contract drift round-trip directly against live Pydantic models.
    ctx = resolve_eval_context(
        config=cfg,
        dataset="deap",
        synthetic=True,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    live_base = BaselineSummary.model_validate_json(ctx.baseline_summary_path.read_text("utf-8"))
    UpstreamBaselineProvenance.model_validate_json(live_base.model_dump_json())
    live_teacher = TeacherAuditReport.model_validate_json(
        (ctx.candidate_teacher_dir / "teacher_audit.json").read_text("utf-8")
    )
    UpstreamTeacherProvenance.model_validate_json(live_teacher.model_dump_json())

    # Cache hit skips Gate 4 recomputation.
    with patch("samav.eval.verifier._verify_gate4_recomputation") as mock_recomp:
        cached = run_eval_pipeline(req)
    assert cached.cache_hit is True
    mock_recomp.assert_not_called()

    # Full 4-gate verification passes.
    ver = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert ver.passed is True, ver.errors

    # MLflow metric keys all satisfy SAFE_IDENTIFIER_PATTERN (<= 64 chars).
    boot_table = pq.read_table(eval_dir / BOOTSTRAP_FILENAME)
    conc_table = pq.read_table(eval_dir / CONCORDANCE_FILENAME)
    from samav.eval.schemas import BootstrapComparisonResult, ConcordanceAuditResult

    boot_rows = tuple(BootstrapComparisonResult.model_validate(r) for r in boot_table.to_pylist())
    conc_rows = tuple(ConcordanceAuditResult.model_validate(r) for r in conc_table.to_pylist())
    metrics = build_eval_mlflow_metrics(
        report=report,
        bootstrap_rows=boot_rows,
        concordance_rows=conc_rows,
    )
    assert metrics
    for key in metrics:
        assert _SAFE_KEY_RE.fullmatch(key), f"Invalid MLflow metric key: {key!r}"


def test_verifier_catches_orphan_nan_inversion_and_verdict_tampering(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """Prove 4-gate verifier catches orphan files, NaN values, CI inversions & verdict edits."""
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=fast_ci",)))
    eval_dir = tmp_path / "tamper_eval" / "multimodal"
    run_eval_pipeline(
        EvalPipelineRequest(
            config=cfg,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_eval_workspace,
            eval_dir=eval_dir,
        )
    )

    # 1. Orphan file rejected.
    orphan = eval_dir / "stray.tmp"
    orphan.write_text("x", encoding="utf-8")
    res_orphan = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_orphan.passed is False
    assert any("orphan" in e for e in res_orphan.errors)
    orphan.unlink()

    # 2. Tampered gate1_overall_passed rejected.
    audit_path = eval_dir / EVAL_AUDIT_FILENAME
    orig_audit = audit_path.read_text(encoding="utf-8")
    tampered = json.loads(orig_audit)
    tampered["gate1_overall_passed"] = not tampered["gate1_overall_passed"]
    audit_path.write_text(json.dumps(tampered), encoding="utf-8")
    res_verdict = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_verdict.passed is False
    assert any("gate1_overall_passed" in e for e in res_verdict.errors)
    audit_path.write_text(orig_audit, encoding="utf-8")

    # 3. NaN & CI inversion in bootstrap_comparisons.parquet rejected.
    boot_path = eval_dir / BOOTSTRAP_FILENAME
    orig_boot = boot_path.read_bytes()
    tbl = pq.read_table(boot_path)
    ci_lows = tbl.column("ci_low").to_pylist()
    ci_lows[0] = float("nan")
    tbl_nan = tbl.set_column(
        tbl.schema.get_field_index("ci_low"),
        pa.field("ci_low", pa.float64(), nullable=False),
        pa.array(ci_lows, type=pa.float64()),
    )
    pq.write_table(tbl_nan, boot_path, compression="zstd")
    res_nan = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_nan.passed is False
    boot_path.write_bytes(orig_boot)


def test_controlled_ablation_mismatch_rejected(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """Mismatch in trainer between candidate and reference Teacher is rejected pre-flight."""
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=fast_ci",)))
    # Copy eeg_only audit and flip trainer to 'torch' in an isolated teacher_root.
    fake_root = tmp_path / "bad_teacher_root"
    for mode in ("multimodal", "eeg_only"):
        src = synthetic_eval_workspace / "synthetic" / "teacher" / "deap" / mode
        dst = fake_root / mode
        dst.mkdir(parents=True)
        for fname in ("teacher_audit.json", "oof_predictions.parquet"):
            (dst / fname).write_bytes((src / fname).read_bytes())
    eeg_audit_path = fake_root / "eeg_only" / "teacher_audit.json"
    eeg_audit = json.loads(eeg_audit_path.read_text("utf-8"))
    eeg_audit["trainer"] = "torch"
    eeg_audit_path.write_text(json.dumps(eeg_audit), encoding="utf-8")

    with pytest.raises(EvaluationError, match="Controlled ablation mismatch"):
        plan_eval_dry_run(
            EvalPipelineRequest(
                config=cfg,
                dataset="deap",
                synthetic=True,
                data_dir=synthetic_eval_workspace,
                teacher_root=fake_root,
                eval_dir=tmp_path / "out",
            )
        )


def test_cli_eval_dry_run_run_verify_and_fail_on_gate(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """CLI supports --dry-run JSON, live run, verify, and --fail-on-gate exit code."""
    runner = CliRunner()
    eval_dir = tmp_path / "cli_eval" / "multimodal"
    common = [
        "--synthetic",
        "--skip-dvc",
        "--data-dir",
        str(synthetic_eval_workspace),
        "--eval-dir",
        str(eval_dir),
        "-o",
        "eval=fast_ci",
    ]
    dry = runner.invoke(
        app,
        ["eval", "run", "deap", "--dry-run", "--skip-cloud", "--format", "json", *common],
    )
    assert dry.exit_code == 0, dry.stdout
    dry_payload = json.loads(dry.stdout)
    assert dry_payload["expected_bootstrap_rows"] == 108

    run = runner.invoke(
        app,
        ["eval", "run", "deap", "--skip-cloud", "--format", "json", *common],
    )
    assert run.exit_code == 0, run.stdout
    run_payload = json.loads(run.stdout)

    ver = runner.invoke(app, ["eval", "verify", "deap", "--format", "json", *common])
    assert ver.exit_code == 0, ver.stdout

    if not run_payload["gate1_overall_passed"]:
        gated = runner.invoke(
            app,
            ["eval", "run", "deap", "--skip-cloud", "--fail-on-gate", *common],
        )
        assert gated.exit_code == 1
    else:
        forced_fail = EvalAuditReport.model_validate({**run_payload, "gate1_overall_passed": False})
        with patch("samav.cli.eval.run_eval_pipeline", return_value=forced_fail):
            gated = runner.invoke(
                app,
                ["eval", "run", "deap", "--skip-cloud", "--fail-on-gate", *common],
            )
            assert gated.exit_code == 1


def test_verifier_catches_drift_bounds_inversion_duplicates_and_recomp(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """Prove Gates 1-4 catch upstream drift, encoder mismatch, size, dupes, inversion & recomp."""
    from samav.splits.verifier import compute_file_sha256

    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=fast_ci",)))
    eval_dir = tmp_path / "deep_tamper" / "multimodal"
    run_eval_pipeline(
        EvalPipelineRequest(
            config=cfg,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_eval_workspace,
            eval_dir=eval_dir,
        )
    )

    # 1. Upstream manifest_sha256 / oof_sha256 drift caught by pre-flight & verifier.
    bad_teacher_root = tmp_path / "drift_teacher_root"
    for mode in ("multimodal", "eeg_only"):
        src = synthetic_eval_workspace / "synthetic" / "teacher" / "deap" / mode
        dst = bad_teacher_root / mode
        dst.mkdir(parents=True)
        for fname in ("teacher_audit.json", "oof_predictions.parquet"):
            (dst / fname).write_bytes((src / fname).read_bytes())

    mm_audit_path = bad_teacher_root / "multimodal" / "teacher_audit.json"
    orig_mm = mm_audit_path.read_text("utf-8")
    mm_data = json.loads(orig_mm)
    mm_data["manifest_sha256"] = "0" * 64
    mm_audit_path.write_text(json.dumps(mm_data), encoding="utf-8")
    with pytest.raises(EvaluationError, match="manifest_sha256 drift"):
        plan_eval_dry_run(
            EvalPipelineRequest(
                config=cfg,
                dataset="deap",
                synthetic=True,
                data_dir=synthetic_eval_workspace,
                teacher_root=bad_teacher_root,
                eval_dir=tmp_path / "out_drift",
            )
        )
    mm_audit_path.write_text(orig_mm, encoding="utf-8")

    # 2. Controlled ablation mismatch on shared-modality encoder_name rejected pre-flight.
    eeg_audit_path = bad_teacher_root / "eeg_only" / "teacher_audit.json"
    orig_eeg = eeg_audit_path.read_text("utf-8")
    eeg_data = json.loads(orig_eeg)
    eeg_data["modality_provenance"]["eeg"]["encoder_name"] = "reve"
    eeg_audit_path.write_text(json.dumps(eeg_data), encoding="utf-8")
    with pytest.raises(EvaluationError, match="encoder_name"):
        plan_eval_dry_run(
            EvalPipelineRequest(
                config=cfg,
                dataset="deap",
                synthetic=True,
                data_dir=synthetic_eval_workspace,
                teacher_root=bad_teacher_root,
                eval_dir=tmp_path / "out_ablation",
            )
        )
    eeg_audit_path.write_text(orig_eeg, encoding="utf-8")

    # 3. Oversized Parquet rejected by Gate 1 max_parquet_bytes bound.
    assert cfg.eval is not None
    tiny_cfg = cfg.model_copy(
        update={"eval": cfg.eval.model_copy(update={"max_parquet_bytes": 1024})}
    )
    res_size = verify_eval(
        config=tiny_cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_size.passed is False
    assert any("size bound" in e for e in res_size.errors)

    # 4. Gate 2 duplicate rows & Gate 3 CI inversion + tampered row passed flag.
    boot_path = eval_dir / BOOTSTRAP_FILENAME
    audit_path = eval_dir / EVAL_AUDIT_FILENAME
    orig_boot = boot_path.read_bytes()
    orig_audit = audit_path.read_text("utf-8")
    tbl = pq.read_table(boot_path)

    tbl_dup = pa.concat_tables([tbl, tbl.slice(0, 1)])
    pq.write_table(tbl_dup, boot_path, compression="zstd")
    res_dup = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_dup.passed is False
    assert any("duplicate" in e.lower() for e in res_dup.errors)

    ci_lows = tbl.column("ci_low").to_pylist()
    ci_highs = tbl.column("ci_high").to_pylist()
    ci_lows[0] = ci_highs[0] + 0.05
    tbl_inv = tbl.set_column(
        tbl.schema.get_field_index("ci_low"),
        pa.field("ci_low", pa.float64(), nullable=False),
        pa.array(ci_lows, type=pa.float64()),
    )
    pq.write_table(tbl_inv, boot_path, compression="zstd")
    res_inv = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_inv.passed is False
    assert any("Gate 3" in e for e in res_inv.errors)

    # 5. Gate 4 seeded recomputation drift (keep digest & internal arithmetic consistent).
    c_scores = tbl.column("candidate_score").to_pylist()
    r_scores = tbl.column("reference_score").to_pylist()
    deltas = tbl.column("delta_obs").to_pylist()
    c_scores[0] = c_scores[0] - 1e-4 if c_scores[0] >= 0.5 else c_scores[0] + 1e-4
    deltas[0] = c_scores[0] - r_scores[0]
    tbl_drift = tbl.set_column(
        tbl.schema.get_field_index("candidate_score"),
        pa.field("candidate_score", pa.float64(), nullable=False),
        pa.array(c_scores, type=pa.float64()),
    ).set_column(
        tbl.schema.get_field_index("delta_obs"),
        pa.field("delta_obs", pa.float64(), nullable=False),
        pa.array(deltas, type=pa.float64()),
    )
    pq.write_table(tbl_drift, boot_path, compression="zstd")
    audit_drift = json.loads(orig_audit)
    audit_drift["bootstrap_parquet_sha256"] = compute_file_sha256(boot_path)
    audit_path.write_text(json.dumps(audit_drift), encoding="utf-8")
    res_recomp = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_recomp.passed is False
    assert any("Gate 4 bootstrap recomputation drift" in e for e in res_recomp.errors)
    boot_path.write_bytes(orig_boot)
    audit_path.write_text(orig_audit, encoding="utf-8")

    # 6. Tampered row-level passed flag caught by Gate 3.
    passed_vals = tbl.column("passed").to_pylist()
    passed_vals[0] = not passed_vals[0]
    tbl_pass = tbl.set_column(
        tbl.schema.get_field_index("passed"),
        pa.field("passed", pa.bool_(), nullable=False),
        pa.array(passed_vals, type=pa.bool_()),
    )
    pq.write_table(tbl_pass, boot_path, compression="zstd")
    res_pass = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res_pass.passed is False
    assert any("tampered passed flag" in e for e in res_pass.errors)
    boot_path.write_bytes(orig_boot)


def test_concordance_references_and_no_ref_row_counts(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """Classical checkpoint_type='none' is audited when enabled; disabled yields 36 rows."""
    cfg_on = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=fast_ci",)))
    assert cfg_on.eval is not None
    eval_on = tmp_path / "conc_on" / "multimodal"
    run_eval_pipeline(
        EvalPipelineRequest(
            config=cfg_on,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_eval_workspace,
            eval_dir=eval_on,
        )
    )
    conc_on = pq.read_table(eval_on / CONCORDANCE_FILENAME).to_pylist()
    assert len(conc_on) == 90
    assert any(
        r["model_name"] == "multimodal_classical" and r["checkpoint_type"] == "none"
        for r in conc_on
    )

    cfg_off = cfg_on.model_copy(
        update={"eval": cfg_on.eval.model_copy(update={"concordance_include_references": False})}
    )
    eval_off = tmp_path / "conc_off" / "multimodal"
    rep_off = run_eval_pipeline(
        EvalPipelineRequest(
            config=cfg_off,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_eval_workspace,
            eval_dir=eval_off,
        )
    )
    assert rep_off.concordance_row_count == 36
    ver_off = verify_eval(
        config=cfg_off,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_off,
    )
    assert ver_off.passed is True, ver_off.errors


def test_symlinked_eval_audit_rejected(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """Symlinked eval_audit.json is rejected by verify_eval."""
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=fast_ci",)))
    eval_dir = tmp_path / "sym_eval" / "multimodal"
    run_eval_pipeline(
        EvalPipelineRequest(
            config=cfg,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_eval_workspace,
            eval_dir=eval_dir,
        )
    )
    audit_path = eval_dir / EVAL_AUDIT_FILENAME
    target = tmp_path / "outside_audit.json"
    target.write_bytes(audit_path.read_bytes())
    audit_path.unlink()
    try:
        audit_path.symlink_to(target)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlink creation")

    res = verify_eval(
        config=cfg,
        dataset="deap",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_eval_workspace,
        eval_dir=eval_dir,
    )
    assert res.passed is False
    assert any("symlink" in e.lower() for e in res.errors)


def test_two_reference_teacher_modes_key_counts(
    synthetic_eval_workspace: Path,
    tmp_path: Path,
) -> None:
    """configs/eval/full_multimodal.yaml expects 162 bootstrap rows & 126 concordance rows."""
    cfg_mm = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("eval=full_multimodal", "eval.n_bootstrap=200"),
        )
    )
    fake_root = tmp_path / "fmm_teacher_root"
    for mode in ("eeg_only", "multimodal"):
        src = synthetic_eval_workspace / "synthetic" / "teacher" / "deap" / mode
        dst = fake_root / mode
        dst.mkdir(parents=True)
        for fname in ("teacher_audit.json", "oof_predictions.parquet"):
            (dst / fname).write_bytes((src / fname).read_bytes())
    # Create a valid full_multimodal teacher dir sharing eeg+ppg provenance with multimodal.
    fmm_dir = fake_root / "full_multimodal"
    fmm_dir.mkdir(parents=True)
    mm_src = synthetic_eval_workspace / "synthetic" / "teacher" / "deap" / "multimodal"
    mm_audit = json.loads((mm_src / "teacher_audit.json").read_text("utf-8"))
    mm_audit["mode"] = "full_multimodal"
    mm_audit["model_name"] = "full_multimodal_teacher"
    (fmm_dir / "teacher_audit.json").write_text(json.dumps(mm_audit), encoding="utf-8")
    (fmm_dir / "oof_predictions.parquet").write_bytes(
        (mm_src / "oof_predictions.parquet").read_bytes()
    )

    plan = plan_eval_dry_run(
        EvalPipelineRequest(
            config=cfg_mm,
            dataset="deap",
            synthetic=True,
            data_dir=synthetic_eval_workspace,
            teacher_root=fake_root,
            eval_dir=tmp_path / "fmm_out",
        )
    )
    assert plan.expected_bootstrap_rows == 162
    assert plan.expected_concordance_rows == 126
