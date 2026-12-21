"""Offline tests for ``samav control-plane`` Typer/Rich CLI subcommands."""

import json

from typer.testing import CliRunner

from samav.cli.main import app

runner = CliRunner()


def test_samav_control_plane_help_lists_all_subcommands() -> None:
    result = runner.invoke(app, ["control-plane", "--help"])
    assert result.exit_code == 0, result.output
    for subcmd in (
        "bootstrap",
        "apply",
        "sync-dvc",
        "start",
        "stop",
        "status",
        "deploy-stack",
        "tunnel",
    ):
        assert subcmd in result.output


def test_samav_control_plane_status_dry_run_text_and_json() -> None:
    text_res = runner.invoke(app, ["control-plane", "status", "--env", "dev", "--dry-run"])
    assert text_res.exit_code == 0, text_res.output
    assert "Control Plane: status (dev)" in text_res.output
    assert "DRY-RUN" in text_res.output

    json_res = runner.invoke(
        app,
        ["control-plane", "status", "--env", "dev", "--dry-run", "--format", "json"],
    )
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.output)
    assert payload["action"] == "status"
    assert payload["env"] == "dev"
    assert payload["dry_run"] is True
    assert payload["details"]["state"] == "dry-run"


def test_samav_control_plane_bootstrap_and_tunnel_dry_run_json() -> None:
    boot_res = runner.invoke(
        app,
        ["control-plane", "bootstrap", "--region", "us-east-1", "--dry-run", "--format", "json"],
    )
    assert boot_res.exit_code == 0, boot_res.output
    boot_payload = json.loads(boot_res.output)
    assert boot_payload["action"] == "bootstrap"
    assert boot_payload["details"]["aws_region"] == "us-east-1"

    tunnel_res = runner.invoke(
        app,
        [
            "control-plane",
            "tunnel",
            "--env",
            "dev",
            "--local-port",
            "5001",
            "--dry-run",
            "--format",
            "json",
        ],
    )
    assert tunnel_res.exit_code == 0, tunnel_res.output
    tunnel_payload = json.loads(tunnel_res.output)
    assert tunnel_payload["action"] == "tunnel"
    assert tunnel_payload["details"]["local_port"] == "5001"


def test_samav_control_plane_validation_error_exit_code_2() -> None:
    bad_env = runner.invoke(app, ["control-plane", "status", "--env", "staging", "--dry-run"])
    assert bad_env.exit_code == 2

    non_dev = runner.invoke(app, ["control-plane", "apply", "--env", "prod", "--dry-run"])
    assert non_dev.exit_code == 2
