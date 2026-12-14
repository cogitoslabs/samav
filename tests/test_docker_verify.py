"""Offline tests for scripts/docker_verify.py CLI and command orchestration."""

import json
import subprocess
from pathlib import Path

import docker_verify
import pytest

from samav.errors import ConfigValidationError


def _make_docker_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal fake Dockerfile and context directory under tmp_path."""
    ctx = tmp_path / "repo"
    (ctx / "docker").mkdir(parents=True)
    dockerfile = ctx / "docker" / "Dockerfile.base"
    dockerfile.write_text("FROM python:3.12-slim\n", encoding="utf-8")
    return dockerfile, ctx


def test_docker_verify_dry_run_auto_sha_and_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run resolves SHA automatically and invokes zero subprocesses."""
    dockerfile, ctx = _make_docker_inputs(tmp_path)
    auto_sha = "0123456789abcdef0123456789abcdef01234567"

    monkeypatch.setattr(docker_verify, "get_git_sha", lambda repo_path: auto_sha)

    def _forbid_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise AssertionError("subprocess.run must not be called during --dry-run")

    monkeypatch.setattr(subprocess, "run", _forbid_run)

    code_text = docker_verify.main(
        [
            "--dockerfile",
            str(dockerfile),
            "--context-dir",
            str(ctx),
            "--dry-run",
        ]
    )
    assert code_text == 0
    text_out = capsys.readouterr().out
    assert "image_tag=samav-base" in text_out
    assert f"git_sha={auto_sha}" in text_out
    assert "dry_run=true" in text_out
    assert f"SAMAV_GIT_SHA={auto_sha}" in text_out

    code_json = docker_verify.main(
        [
            "--dockerfile",
            str(dockerfile),
            "--context-dir",
            str(ctx),
            "--git-sha",
            "abcdef1",
            "--skip-build",
            "--dry-run",
            "--format",
            "json",
        ]
    )
    assert code_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["git_sha"] == "abcdef1"
    assert payload["dry_run"] is True
    assert len(payload["commands"]) == 2


def test_docker_verify_validates_before_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing paths, invalid tags, and malformed --git-sha return exit code 2 on --dry-run."""
    dockerfile, ctx = _make_docker_inputs(tmp_path)

    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(tmp_path / "missing.Dockerfile"),
                "--context-dir",
                str(ctx),
                "--git-sha",
                "unknown",
                "--dry-run",
            ]
        )
        == 2
    )
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(tmp_path / "missing_ctx"),
                "--git-sha",
                "unknown",
                "--dry-run",
            ]
        )
        == 2
    )
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(ctx),
                "--image-tag",
                "BAD TAG!",
                "--git-sha",
                "unknown",
                "--dry-run",
            ]
        )
        == 2
    )
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(ctx),
                "--git-sha",
                "not-hex!",
                "--dry-run",
            ]
        )
        == 2
    )
    _ = capsys.readouterr()

    bad_req = docker_verify.DockerVerifyRequest(
        dockerfile=tmp_path / "absent",
        context_dir=ctx,
        git_sha="unknown",
        dry_run=True,
    )
    with pytest.raises(ConfigValidationError):
        docker_verify.run_docker_verify(bad_req)


def test_docker_verify_execution_and_failure_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify full 3-step command execution and exit code 1 on binary/exit/timeout failures."""
    dockerfile, ctx = _make_docker_inputs(tmp_path)
    executed: list[list[str]] = []

    def _fake_success(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        executed.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_success)
    ok_code = docker_verify.main(
        [
            "--dockerfile",
            str(dockerfile),
            "--context-dir",
            str(ctx),
            "--git-sha",
            "unknown",
        ]
    )
    assert ok_code == 0
    assert len(executed) == 3
    assert executed[0][:2] == ["docker", "build"]
    assert executed[1] == ["docker", "run", "--rm", "samav-base", "pytest"]
    assert executed[2] == [
        "docker",
        "run",
        "--rm",
        "samav-base",
        "python",
        "scripts/smoke_check.py",
        "experiment=smoke",
    ]
    _ = capsys.readouterr()

    def _raise_missing(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("docker missing")

    monkeypatch.setattr(subprocess, "run", _raise_missing)
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(ctx),
                "--git-sha",
                "unknown",
            ]
        )
        == 1
    )

    def _return_fail(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=1)

    monkeypatch.setattr(subprocess, "run", _return_fail)
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(ctx),
                "--git-sha",
                "unknown",
            ]
        )
        == 1
    )

    def _raise_timeout(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(ctx),
                "--git-sha",
                "unknown",
            ]
        )
        == 1
    )

    def _raise_oserror(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("permission denied")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    assert (
        docker_verify.main(
            [
                "--dockerfile",
                str(dockerfile),
                "--context-dir",
                str(ctx),
                "--git-sha",
                "unknown",
            ]
        )
        == 1
    )

    assert docker_verify.main(["--unknown-flag"]) == 2
    _ = capsys.readouterr()


def test_build_docker_commands_omits_unknown_git_sha(tmp_path: Path) -> None:
    """build_docker_commands omits --build-arg when git_sha is 'unknown'."""
    dockerfile, ctx = _make_docker_inputs(tmp_path)

    unknown_req = docker_verify.DockerVerifyRequest(
        dockerfile=dockerfile,
        context_dir=ctx,
        git_sha="unknown",
    )
    unknown_build_cmd = docker_verify.build_docker_commands(unknown_req)[0]
    assert "--build-arg" not in unknown_build_cmd
    assert not any(arg.startswith("SAMAV_GIT_SHA=") for arg in unknown_build_cmd)

    hex_req = docker_verify.DockerVerifyRequest(
        dockerfile=dockerfile,
        context_dir=ctx,
        git_sha="abcdef1",
    )
    hex_build_cmd = docker_verify.build_docker_commands(hex_req)[0]
    assert "--build-arg" in hex_build_cmd
    assert "SAMAV_GIT_SHA=abcdef1" in hex_build_cmd
