"""Offline unit tests for Drive-staged 1-cell Colab Web notebook export and bundle import."""

import ast
import base64
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from samav.cli.compute import compute_app
from samav.cli.embed import embed_app
from samav.compute.base import ComputeJobSpec, GpuSmokeReport, HardwareTelemetry, RunBundle
from samav.compute.colab_notebook import (
    BOOTSTRAP_SCRIPT_FILENAME,
    EXPORT_MANIFEST_FILENAME,
    OUTPUT_ARCHIVE_FILENAME,
    SOURCE_ARCHIVE_FILENAME,
    ColabNotebookExportManifest,
    export_colab_notebook,
    find_export_manifest,
    import_colab_bundle,
    normalize_rclone_remote,
    pull_colab_bundle_via_rclone,
    render_colab_runner_notebook,
    resolve_full_job_id,
    resolve_job_bundle_tar,
    resolve_latest_job_id,
)
from samav.compute.runtime import assert_archive_secret_free
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import ComputeConfig, SamavConfig
from samav.errors import ComputeError
from samav.utils.provenance import hash_config

REPO_ROOT = Path(__file__).resolve().parents[1]
_runner = CliRunner()


def _make_fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src" / "samav").mkdir(parents=True)
    (repo / "configs" / "compute").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "samav"\n', encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (repo / "src" / "samav" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "configs" / "compute" / "colab_gpu.yaml").write_text(
        "profile_name: colab_gpu\n", encoding="utf-8"
    )
    (repo / ".env").write_text("SECRET=should_never_be_archived\n", encoding="utf-8")
    return repo


def _load_colab_cfg_typed(
    tmp_path: Path, *, gpu_type: str = "L4"
) -> tuple[SamavConfig, ComputeConfig]:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("compute=colab_gpu", f"compute.gpu_type={gpu_type}"),
        )
    )
    data_dir = (tmp_path / "data").resolve()
    cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"data_dir": data_dir})})
    assert cfg.compute is not None
    return cfg, cfg.compute


def _make_out_tar(
    dest: Path,
    *,
    files: dict[str, bytes],
    symlink_name: str | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tf:
        for rel, content in files.items():
            info = tarfile.TarInfo(name=rel)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
        if symlink_name is not None:
            sym = tarfile.TarInfo(name=symlink_name)
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            tf.addfile(sym)
    return dest


def test_render_colab_runner_notebook_valid_python_and_auto_disconnect() -> None:
    sample_b64 = base64.b64encode(b"fake-tar-bytes").decode("ascii")
    nb_dl = render_colab_runner_notebook(
        job_id="smoke-abc12345",
        job_name="smoke",
        gpu_type="L4",
        gdrive_job_dir="/content/drive/MyDrive/samav_jobs/smoke-abc12345",
        compute_subdir="compute",
        bootstrap_script='print("hello")\nraise SystemExit(0)\n',
        source_archive_b64=sample_b64,
        mount_drive_for_cache=False,
        output_mode="download",
        auto_disconnect=True,
    )
    assert nb_dl["nbformat"] == 4
    assert nb_dl["nbformat_minor"] == 5
    metadata: Any = nb_dl["metadata"]
    assert metadata["colab"]["gpuType"] == "L4"
    cells: Any = nb_dl["cells"]
    assert len(cells) == 1
    code_dl = "".join(cells[0]["source"])
    ast.parse(code_dl)
    assert "AUTO_DISCONNECT = True" in code_dl
    assert "AUTO_BROWSER_DOWNLOAD = False" in code_dl
    assert "drive.mount" not in code_dl
    assert "SRC_ARCHIVE_B64" in code_dl
    assert 'content_out = Path("/content") / LOCAL_OUT.name' in code_dl
    assert "Files sidebar" in code_dl
    assert "Press Enter once samav_out.tar.gz finishes downloading" in code_dl
    assert "runtime.unassign()" in code_dl

    nb_drive = render_colab_runner_notebook(
        job_id="smoke-abc12345",
        job_name="smoke",
        gpu_type="L4",
        gdrive_job_dir="/content/drive/MyDrive/samav_jobs/smoke-abc12345",
        compute_subdir="compute",
        bootstrap_script='print("hello")\nraise SystemExit(0)\n',
        source_archive_b64=None,
        mount_drive_for_cache=True,
        output_mode="drive",
        auto_disconnect=True,
    )
    drive_cells: Any = nb_drive["cells"]
    code_drive = "".join(drive_cells[0]["source"])
    ast.parse(code_drive)
    assert "drive.mount" in code_drive
    assert "SRC_ARCHIVE_B64" not in code_drive
    assert "BOOTSTRAP_LINES" not in code_drive
    assert "import base64" not in code_drive
    assert "BOOTSTRAP_ON_DRIVE" in code_drive
    assert 'userdata.get("HF_TOKEN")' in code_drive
    assert 'os.environ["HF_TOKEN"] = _hf_tok' in code_drive
    assert "os.replace(tmp_out, OUT_ON_DRIVE)" in code_drive
    assert "drive.flush_and_unmount()" in code_drive
    assert "runtime.unassign()" in code_drive


def test_export_colab_notebook_writes_secret_free_bundle_and_copies_to_drive(
    tmp_path: Path,
) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    drive_root = tmp_path / "My Drive"
    drive_root.mkdir()
    spec = ComputeJobSpec(
        job_name="embed-eeg-deap-luna",
        command="samav embed eeg deap --encoder luna --backend local --skip-cloud --skip-dvc",
        profile=profile,
        env="dev",
        output_rel_paths=("embeddings/deap/eeg/luna/embedding_audit.json",),
        dvc_targets=("data/embeddings/deap/eeg/luna",),
    )

    res = export_colab_notebook(
        spec,
        config=cfg,
        repo_root=repo,
        out_dir=tmp_path / "exports",
        gdrive_root=drive_root,
        sync_mode="auto",
        auto_disconnect=True,
        dry_run=False,
    )

    assert not res.dry_run
    assert res.copied_to_gdrive is True
    assert res.auto_disconnect is True
    assert res.source_embedded is True
    assert res.output_mode == "download"
    assert res.gpu_type == "L4"
    assert res.notebook_path.is_file()
    assert res.archive_path.is_file()
    assert res.manifest_path.is_file()
    assert_archive_secret_free(res.archive_path, max_bytes=profile.max_bundle_bytes)

    manifest = ColabNotebookExportManifest.model_validate_json(
        res.manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.job_id == res.job_id
    assert manifest.gpu_type == "L4"
    assert manifest.auto_disconnect is True
    assert manifest.source_embedded is True
    assert manifest.output_mode == "download"
    assert manifest.gdrive_jobs_dir == "/content/drive/MyDrive/samav_jobs"

    nb_doc = json.loads(res.notebook_path.read_text(encoding="utf-8"))
    code = "".join(nb_doc["cells"][0]["source"])
    assert "SRC_ARCHIVE_B64" in code
    assert "samav_jobs/" in code
    assert "/content/drive/MyDrive/samav_cache/samav_jobs" not in code
    ast.parse(code)
    tree = ast.parse(code)
    b64_assign = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "SRC_ARCHIVE_B64"
    )
    embedded_bytes = base64.b64decode("".join(ast.literal_eval(b64_assign.value)))
    assert embedded_bytes == res.archive_path.read_bytes()

    assert res.gdrive_mount_dir is not None
    assert (res.gdrive_mount_dir / SOURCE_ARCHIVE_FILENAME).is_file()
    assert (res.gdrive_mount_dir / BOOTSTRAP_SCRIPT_FILENAME).is_file()
    assert (res.gdrive_mount_dir / EXPORT_MANIFEST_FILENAME).is_file()
    assert (res.gdrive_mount_dir / res.notebook_path.name).is_file()


def test_export_defaults_skip_drive_desktop_and_enforce_embed_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    fake_drive = tmp_path / "My Drive"
    fake_drive.mkdir()
    monkeypatch.setattr(
        "samav.compute.colab_notebook.detect_gdrive_mount_root",
        lambda: fake_drive,
    )
    spec = ComputeJobSpec(job_name="no-drive-job", command="echo ok", profile=profile, env="dev")
    res = export_colab_notebook(
        spec,
        config=cfg,
        repo_root=repo,
        out_dir=tmp_path / "exports",
    )
    assert res.copied_to_gdrive is False
    assert res.gdrive_mount_dir is None
    assert res.source_embedded is True
    assert res.output_mode == "download"
    assert not (fake_drive / "samav_jobs").exists()

    with pytest.raises(ComputeError, match="max_embedded_bytes"):
        export_colab_notebook(
            spec,
            config=cfg,
            repo_root=repo,
            out_dir=tmp_path / "exports2",
            max_embedded_bytes=10,
        )


def test_export_rejects_jobs_dir_inside_cache_dir(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    spec = ComputeJobSpec(
        job_name="bad-dir-job",
        command="echo ok",
        profile=profile,
        env="dev",
    )
    with pytest.raises(ComputeError, match="must not be inside"):
        export_colab_notebook(
            spec,
            config=cfg,
            repo_root=repo,
            gdrive_jobs_dir="/content/drive/MyDrive/samav_cache/jobs",
            sync_mode="none",
        )


def test_export_dry_run_and_unmounted_rclone_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    spec = ComputeJobSpec(job_name="dry-job", command="echo ok", profile=profile, env="dev")
    monkeypatch.setattr(
        "samav.compute.colab_notebook.detect_gdrive_mount_root",
        lambda: None,
    )
    out_dir = tmp_path / "exports"
    res = export_colab_notebook(
        spec,
        config=cfg,
        repo_root=repo,
        out_dir=out_dir,
        sync_mode="auto",
        dry_run=True,
    )
    assert res.dry_run is True
    assert not out_dir.exists()
    assert res.copied_to_gdrive is False
    assert res.rclone_hint and res.rclone_hint[0] == "rclone"
    assert res.warnings


def test_import_colab_bundle_extracts_and_honors_confirm_stopped(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    bundle_id = "smoke-deadbeef"
    effective_cfg = cfg.model_copy(update={"compute": profile})
    report = GpuSmokeReport(
        bundle_id=bundle_id,
        generated_at_utc="2026-12-22T00:00:00+00:00",
        backend="colab",
        profile_name=profile.profile_name,
        requested_gpu_type="L4",
        git_sha="a" * 40,
        config_hash=hash_config(effective_cfg),
        telemetry=HardwareTelemetry(
            device="cuda:0",
            cuda_available=True,
            gpu_model="NVIDIA L4",
            vram_gb=22.5,
            compute_capability=(8, 9),
            amp_dtype="bfloat16",
            torch_version="2.5.0",
            cuda_version="12.4",
            python_version="3.12.7",
        ),
        matmul_size=1024,
        matmul_latency_ms=1.25,
        matmul_checksum=0.01,
        storage_source="skipped",
        storage_check_status="skipped",
        storage_detail="skipped",
        auto_teardown_verified=False,
        status="pass",
    )
    bundle = RunBundle(
        bundle_id=bundle_id,
        job_name="gpu_smoke_test",
        backend="colab",
        profile_name=profile.profile_name,
        created_at_utc="2026-12-22T00:00:00+00:00",
        git_sha="a" * 40,
        config_hash=hash_config(effective_cfg),
        mlflow_experiment_name=profile.mlflow_experiment_name,
        run_name="gpu_smoke_test-colab",
        metrics={"exit_code": 0.0},
        artifact_rel_paths=("compute/gpu_smoke_report.json",),
    )
    tar_path = _make_out_tar(
        tmp_path / "job" / OUTPUT_ARCHIVE_FILENAME,
        files={
            "compute/gpu_smoke_report.json": report.model_dump_json().encode("utf-8"),
            f"compute/runs/{bundle_id}/run_bundle.json": bundle.model_dump_json().encode("utf-8"),
        },
    )

    dry = import_colab_bundle(
        tar_path,
        config=cfg,
        repo_root=repo,
        skip_cloud=True,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert not (cfg.paths.data_dir / "compute").exists()

    unconfirmed = import_colab_bundle(
        tar_path,
        config=cfg,
        repo_root=repo,
        confirm_stopped=False,
        skip_cloud=True,
    )
    assert unconfirmed.exit_code == 1
    assert any("--confirm-stopped" in w for w in unconfirmed.warnings)

    confirmed = import_colab_bundle(
        tar_path,
        config=cfg,
        repo_root=repo,
        confirm_stopped=True,
        skip_cloud=True,
    )
    assert confirmed.exit_code == 0
    assert confirmed.bundle_id == bundle_id
    assert confirmed.smoke_report_path is not None and confirmed.smoke_report_path.is_file()


def test_import_colab_bundle_rejects_symlink_and_traversal(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, _profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")

    sym_tar = _make_out_tar(
        tmp_path / "sym.tar.gz",
        files={"compute/ok.txt": b"hi"},
        symlink_name="compute/evil",
    )
    with pytest.raises(ComputeError, match="unsafe tar entry type"):
        import_colab_bundle(sym_tar, config=cfg, repo_root=repo, skip_cloud=True)

    trav_tar = _make_out_tar(
        tmp_path / "trav.tar.gz",
        files={"../escape.txt": b"nope"},
    )
    with pytest.raises(ComputeError, match="traversal"):
        import_colab_bundle(trav_tar, config=cfg, repo_root=repo, skip_cloud=True)


def test_resolve_job_bundle_tar_uses_drive_mount_and_validates_id(tmp_path: Path) -> None:
    drive_root = tmp_path / "My Drive"
    drive_root.mkdir()
    resolved = resolve_job_bundle_tar(
        bundle_tar=None,
        job_id="smoke-12345678",
        gdrive_jobs_dir="/content/drive/MyDrive/samav_jobs",
        gdrive_root=drive_root,
    )
    assert resolved == drive_root / "samav_jobs" / "smoke-12345678" / OUTPUT_ARCHIVE_FILENAME

    with pytest.raises(ComputeError, match="Invalid --job-id"):
        resolve_job_bundle_tar(
            bundle_tar=None,
            job_id="../escape",
            gdrive_jobs_dir="/content/drive/MyDrive/samav_jobs",
            gdrive_root=drive_root,
        )


def test_cli_export_and_embed_notebook_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "exports"
    res = _runner.invoke(
        compute_app,
        [
            "export-notebook",
            "--name",
            "cli-nb-test",
            "--cmd",
            "echo ok",
            "--gpu",
            "L4",
            "--out-dir",
            str(out_dir),
            "--sync-mode",
            "none",
            "--dry-run",
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["gpu_type"] == "L4"
    assert payload["auto_disconnect"] is True
    assert payload["source_embedded"] is True
    assert payload["output_mode"] == "download"
    assert not out_dir.exists()

    embed_res = _runner.invoke(
        embed_app,
        [
            "eeg",
            "deap",
            "--encoder",
            "luna",
            "--backend",
            "colab",
            "--gpu",
            "L4",
            "--export-notebook",
            "--out-dir",
            str(out_dir),
            "--sync-mode",
            "none",
            "--dry-run",
        ],
    )
    assert embed_res.exit_code == 0, embed_res.output
    assert "DRY RUN" in embed_res.stdout
    assert "gpu=L4" in embed_res.stdout

    bad_res = _runner.invoke(
        embed_app,
        [
            "eeg",
            "deap",
            "--encoder",
            "luna",
            "--backend",
            "local",
            "--export-notebook",
            "--dry-run",
        ],
    )
    assert bad_res.exit_code == 1
    assert "--export-notebook requires --backend colab" in bad_res.stdout


def test_rclone_remote_validation_export_and_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert normalize_rclone_remote("colab_gdrive") == "colab_gdrive:"
    assert normalize_rclone_remote("colab_gdrive:/") == "colab_gdrive:"
    for bad in ("", "  ", "-flag", "bad/remote:", "bad remote:"):
        with pytest.raises(ComputeError, match="rclone"):
            normalize_rclone_remote(bad)

    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    spec = ComputeJobSpec(job_name="rclone-job", command="echo ok", profile=profile, env="dev")

    called: list[list[str]] = []

    class _FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(
        "samav.compute.colab_notebook.shutil.which", lambda _name: "/usr/bin/rclone"
    )

    real_run = __import__("subprocess").run

    def _fake_run(argv: list[str], **kwargs: Any) -> Any:
        if argv and argv[0] == "rclone":
            called.append(argv)
            return _FakeProc()
        return real_run(argv, **kwargs)

    monkeypatch.setattr("samav.compute.colab_notebook.subprocess.run", _fake_run)

    res = export_colab_notebook(
        spec,
        config=cfg,
        repo_root=repo,
        out_dir=tmp_path / "exports",
        sync_mode="rclone",
        rclone_remote="colab_gdrive",
        output_mode="drive",
        embed_source=False,
    )
    assert res.uploaded_via_rclone is True
    assert res.rclone_remote == "colab_gdrive:"
    assert res.copied_to_gdrive is False
    assert res.source_embedded is False
    assert res.bootstrap_path is not None and res.bootstrap_path.is_file()
    bootstrap_text = res.bootstrap_path.read_text(encoding="utf-8")
    assert f"FALLBACK_BUNDLE_ID = {res.bundle_id!r}" in bootstrap_text
    assert 'env["SAMAV_BUNDLE_ID"] = FALLBACK_BUNDLE_ID' in bootstrap_text
    nb_doc = json.loads(res.notebook_path.read_text(encoding="utf-8"))
    nb_code = "".join(nb_doc["cells"][0]["source"])
    assert "SRC_ARCHIVE_B64" not in nb_code
    assert "BOOTSTRAP_LINES" not in nb_code
    assert BOOTSTRAP_SCRIPT_FILENAME in nb_code
    assert len(called) == 1
    assert called[0][0:2] == ["rclone", "copy"]
    assert called[0][3] == f"colab_gdrive:samav_jobs/{res.job_id}"
    assert "--exclude" not in called[0]

    pulled, pull_cmd = pull_colab_bundle_via_rclone(
        job_id=res.job_id,
        rclone_remote="colab_gdrive:",
        gdrive_jobs_dir="/content/drive/MyDrive/samav_jobs",
        dest_dir=tmp_path / "pulled",
    )
    assert pulled == tmp_path / "pulled" / OUTPUT_ARCHIVE_FILENAME
    assert pull_cmd[0:3] == ("rclone", "copy", f"colab_gdrive:samav_jobs/{res.job_id}")
    assert len(called) == 2

    # Missing rclone fails cleanly in live mode.
    monkeypatch.setattr("samav.compute.colab_notebook.shutil.which", lambda _name: None)
    with pytest.raises(ComputeError, match="not installed"):
        export_colab_notebook(
            spec,
            config=cfg,
            repo_root=repo,
            out_dir=tmp_path / "exports2",
            sync_mode="rclone",
            rclone_remote="colab_gdrive:",
        )

    # CLI --rclone-remote implies --sync-mode rclone and --output-mode drive.
    cli_res = _runner.invoke(
        embed_app,
        [
            "eeg",
            "deap",
            "--encoder",
            "luna",
            "--backend",
            "colab",
            "--gpu",
            "L4",
            "--export-notebook",
            "--rclone-remote",
            "colab_gdrive:",
            "--out-dir",
            str(tmp_path / "cli_exports"),
            "--dry-run",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "output_mode=drive" in cli_res.stdout
    assert "embedded=False" in cli_res.stdout
    assert "rclone copy" in cli_res.stdout

    imp_dry = _runner.invoke(
        compute_app,
        [
            "import-bundle",
            "--job-id",
            res.job_id,
            "--rclone-remote",
            "colab_gdrive:",
            "--dry-run",
        ],
    )
    assert imp_dry.exit_code == 0, imp_dry.output
    assert "Dry-run rclone pull:" in imp_dry.stdout


def test_resolve_full_job_id_suffix_and_ambiguity(tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    (exports / "embed-eeg-deap-luna-aaaa1111").mkdir(parents=True)
    (exports / "embed-eeg-deap-reve-ce1eb8cc").mkdir(parents=True)

    assert (
        resolve_full_job_id("embed-eeg-deap-reve-ce1eb8cc", exports_dir=exports)
        == "embed-eeg-deap-reve-ce1eb8cc"
    )
    assert resolve_full_job_id("ce1eb8cc", exports_dir=exports) == "embed-eeg-deap-reve-ce1eb8cc"
    assert resolve_full_job_id("notfound", exports_dir=exports) == "notfound"

    (exports / "embed-eeg-deap-other-ce1eb8cc").mkdir(parents=True)
    with pytest.raises(ComputeError, match="Ambiguous"):
        resolve_full_job_id("ce1eb8cc", exports_dir=exports)


def test_resolve_latest_job_id_uses_manifest_timestamp(tmp_path: Path) -> None:
    empty = tmp_path / "empty_exports"
    with pytest.raises(ComputeError, match="No exported jobs"):
        resolve_latest_job_id(empty)

    exports = tmp_path / "exports"
    for job_id, ts in (
        ("embed-eeg-deap-luna-11111111", "2026-12-22T10:00:00+00:00"),
        ("embed-eeg-deap-reve-22222222", "2026-12-22T12:30:00+00:00"),
        ("embed-eeg-deap-reve-00000000", "2026-12-22T09:00:00+00:00"),
    ):
        d = exports / job_id
        d.mkdir(parents=True)
        manifest = ColabNotebookExportManifest(
            job_id=job_id,
            bundle_id=job_id,
            job_name="embed-eeg-deap-reve",
            profile_name="colab_gpu",
            gpu_type="L4",
            git_sha="a" * 40,
            config_hash="0" * 64,
            created_at_utc=ts,
        )
        (d / EXPORT_MANIFEST_FILENAME).write_text(manifest.model_dump_json(), encoding="utf-8")

    assert resolve_latest_job_id(exports) == "embed-eeg-deap-reve-22222222"

    # Also resolves newer jobs exported under extra_dirs (e.g. compute/notebooks).
    notebooks = tmp_path / "notebooks"
    nb_job_id = "teacher-deap-multimodal-33333333"
    (notebooks / nb_job_id).mkdir(parents=True)
    nb_manifest = ColabNotebookExportManifest(
        job_id=nb_job_id,
        bundle_id=nb_job_id,
        job_name="teacher-deap-multimodal",
        profile_name="colab_gpu",
        gpu_type="L4",
        git_sha="a" * 40,
        config_hash="0" * 64,
        created_at_utc="2026-12-28T09:00:00+00:00",
    )
    (notebooks / nb_job_id / EXPORT_MANIFEST_FILENAME).write_text(
        nb_manifest.model_dump_json(), encoding="utf-8"
    )
    assert resolve_latest_job_id(exports, extra_dirs=(notebooks,)) == nb_job_id
    assert (
        resolve_full_job_id("33333333", exports_dir=exports, extra_dirs=(notebooks,)) == nb_job_id
    )
    assert (
        find_export_manifest(nb_job_id, (exports, notebooks))
        == notebooks / nb_job_id / EXPORT_MANIFEST_FILENAME
    )
    assert find_export_manifest("missing-job", (exports, notebooks)) is None


def test_export_colab_notebook_syncs_cache_rel_paths_rclone_and_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_fake_repo(tmp_path)
    cfg, profile = _load_colab_cfg_typed(tmp_path, gpu_type="L4")
    profile = profile.model_copy(update={"mount_gdrive_ro": True})
    data_dir = cfg.paths.data_dir

    # Populate two required cache dirs plus staging/tmp junk that must be excluded.
    splits_dir = data_dir / "splits" / "deap"
    splits_dir.mkdir(parents=True)
    (splits_dir / "loso.parquet").write_bytes(b"split-bytes")
    (splits_dir / "partial.tmp").write_bytes(b"skip-me")
    norm_dir = data_dir / "normalized" / "deap" / "eeg" / "luna"
    staging_dir = norm_dir / ".staging-abc123"
    staging_dir.mkdir(parents=True)
    (norm_dir / "normalization_audit.json").write_text("{}", encoding="utf-8")
    (staging_dir / "junk.bin").write_bytes(b"skip-staging")

    spec = ComputeJobSpec(
        job_name="teacher-cache-job",
        command="echo ok",
        profile=profile,
        env="dev",
        cache_rel_paths=("splits/deap", "normalized/deap/eeg/luna"),
    )

    called: list[list[str]] = []

    class _FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(
        "samav.compute.colab_notebook.shutil.which", lambda _name: "/usr/bin/rclone"
    )
    real_run = __import__("subprocess").run

    def _fake_run(argv: list[str], **kwargs: Any) -> Any:
        if argv and argv[0] == "rclone":
            called.append(argv)
            return _FakeProc()
        return real_run(argv, **kwargs)

    monkeypatch.setattr("samav.compute.colab_notebook.subprocess.run", _fake_run)

    # rclone mode uploads both cache dirs (with staging/tmp excludes) before job folder.
    res = export_colab_notebook(
        spec,
        config=cfg,
        repo_root=repo,
        out_dir=tmp_path / "exports_rclone",
        sync_mode="rclone",
        rclone_remote="colab_gdrive:",
        output_mode="drive",
        embed_source=False,
    )
    assert res.synced_cache_rel_paths == ("splits/deap", "normalized/deap/eeg/luna")
    assert len(called) == 3
    assert called[0][3] == "colab_gdrive:samav_cache/splits/deap"
    assert ".staging-*/**" in called[0]
    assert "*.tmp" in called[0]
    assert called[1][3] == "colab_gdrive:samav_cache/normalized/deap/eeg/luna"
    assert called[2][3] == f"colab_gdrive:samav_jobs/{res.job_id}"

    # mount mode copies non-excluded cache files into Drive mount root.
    drive_root = tmp_path / "My Drive"
    drive_root.mkdir()
    mount_res = export_colab_notebook(
        spec,
        config=cfg,
        repo_root=repo,
        out_dir=tmp_path / "exports_mount",
        gdrive_root=drive_root,
        sync_mode="mount",
        output_mode="drive",
    )
    assert mount_res.synced_cache_rel_paths == ("splits/deap", "normalized/deap/eeg/luna")
    assert (drive_root / "samav_cache" / "splits" / "deap" / "loso.parquet").is_file()
    assert not (drive_root / "samav_cache" / "splits" / "deap" / "partial.tmp").exists()
    assert (
        drive_root
        / "samav_cache"
        / "normalized"
        / "deap"
        / "eeg"
        / "luna"
        / "normalization_audit.json"
    ).is_file()
    assert not (
        drive_root / "samav_cache" / "normalized" / "deap" / "eeg" / "luna" / ".staging-abc123"
    ).exists()

    # Missing required cache dir warns in dry-run and fails fast in live mode.
    missing_spec = ComputeJobSpec(
        job_name="missing-cache-job",
        command="echo ok",
        profile=profile,
        env="dev",
        cache_rel_paths=("splits/missing",),
    )
    dry_missing = export_colab_notebook(
        missing_spec,
        config=cfg,
        repo_root=repo,
        out_dir=tmp_path / "exports_missing",
        sync_mode="rclone",
        rclone_remote="colab_gdrive:",
        dry_run=True,
    )
    assert any("not found locally" in w for w in dry_missing.warnings)
    assert dry_missing.synced_cache_rel_paths == ()

    with pytest.raises(ComputeError, match="Required cache directory not found"):
        export_colab_notebook(
            missing_spec,
            config=cfg,
            repo_root=repo,
            out_dir=tmp_path / "exports_missing",
            sync_mode="rclone",
            rclone_remote="colab_gdrive:",
            dry_run=False,
        )
