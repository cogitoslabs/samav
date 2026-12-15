"""Offline tests for scripts/control_plane.py CLI, safety guards, and port orchestration."""

import json
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

import control_plane
import pytest

from samav.cloud import (
    DeployStagingUpload,
    InstanceRef,
    InstanceState,
    InstanceStatus,
    SsmCommandRequest,
    SsmCommandResult,
    aws_adapter,
)
from samav.errors import CloudInfraError

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_KMS_ARN = "arn:aws:kms:us-east-1:123456789012:key/11111111-2222-3333-4444-555555555555"
VALID_RAW_ARN = "arn:aws:s3:::samav-raw-shared-123456789012-us-east-1"


@pytest.fixture
def fake_repo_root(tmp_path: Path) -> Path:
    """Create an isolated repo root with required infra stubs for container-safe CLI tests."""
    (tmp_path / "infra" / "bootstrap").mkdir(parents=True)
    for env_name in ("dev", "qa", "prod"):
        (tmp_path / "infra" / "envs" / env_name).mkdir(parents=True)
    cp_dir = tmp_path / "infra" / "control-plane"
    cp_dir.mkdir(parents=True)
    (cp_dir / "Dockerfile.mlflow").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (cp_dir / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (cp_dir / "backup_pg.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    return tmp_path


class _FakeCloudPort:
    """In-memory ControlPlaneCloudPort double for offline control-plane CLI tests."""

    def __init__(self, initial_state: InstanceState = "running") -> None:
        self.state: InstanceState = initial_state
        self.ssm_params: dict[str, str] = {}
        self.uploads: list[DeployStagingUpload] = []
        self.ssm_requests: list[SsmCommandRequest] = []
        self.actions: list[str] = []

    def get_instance_status(self, ref: InstanceRef) -> InstanceStatus:
        self.actions.append("status")
        return InstanceStatus(instance_id=ref.instance_id, region=ref.region, state=self.state)

    def start_instance(self, ref: InstanceRef) -> InstanceStatus:
        self.actions.append("start")
        self.state = "pending"
        return InstanceStatus(instance_id=ref.instance_id, region=ref.region, state=self.state)

    def stop_instance(self, ref: InstanceRef) -> InstanceStatus:
        self.actions.append("stop")
        self.state = "stopping"
        return InstanceStatus(instance_id=ref.instance_id, region=ref.region, state=self.state)

    def ensure_ssm_secure_string(
        self,
        *,
        region: str,
        name: str,
        kms_key_arn: str,
        value: str,
    ) -> bool:
        if name in self.ssm_params:
            return False
        self.ssm_params[name] = value
        return True

    def upload_staging_object(self, upload: DeployStagingUpload) -> str:
        self.uploads.append(upload)
        return f"s3://{upload.bucket}/{upload.key}"

    def run_ssm_shell_command(self, request: SsmCommandRequest) -> SsmCommandResult:
        self.ssm_requests.append(request)
        return SsmCommandResult(
            command_id="cmd-fake-1234",
            status="Success",
            exit_code=0,
            stdout="ok",
            stderr="",
        )


def _fake_tf_outputs_runner(
    bootstrap_payload: Mapping[str, object] | None = None,
    env_payload: Mapping[str, object] | None = None,
) -> tuple[
    list[tuple[tuple[str, ...], Path | None]],
    control_plane.CommandRunner,
]:
    """Build a deterministic fake CommandRunner recording executed commands."""
    recorded: list[tuple[tuple[str, ...], Path | None]] = []

    def _runner(
        command: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        recorded.append((command, cwd))
        if len(command) >= 4 and command[0] == "terraform" and command[2] == "output":
            target = command[1]
            if target.endswith("bootstrap") and bootstrap_payload is not None:
                return subprocess.CompletedProcess(
                    args=list(command),
                    returncode=0,
                    stdout=json.dumps(bootstrap_payload),
                    stderr="",
                )
            if env_payload is not None:
                return subprocess.CompletedProcess(
                    args=list(command),
                    returncode=0,
                    stdout=json.dumps(env_payload),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                args=list(command),
                returncode=1,
                stdout="",
                stderr="No outputs found",
            )
        return subprocess.CompletedProcess(args=list(command), returncode=0, stdout="", stderr="")

    return recorded, _runner


@pytest.mark.parametrize(
    "argv",
    [
        ["bootstrap", "--dry-run", "--format", "json"],
        ["apply", "--env", "dev", "--dry-run", "--format", "json"],
        ["sync-dvc", "--env", "dev", "--dry-run", "--format", "json"],
        ["start", "--env", "dev", "--dry-run", "--format", "json"],
        ["stop", "--env", "dev", "--dry-run", "--format", "json"],
        ["status", "--env", "dev", "--dry-run", "--format", "json"],
        ["deploy-stack", "--env", "dev", "--dry-run", "--format", "json"],
        ["tunnel", "--env", "dev", "--dry-run", "--format", "json"],
    ],
)
def test_control_plane_dry_run_all_subcommands_idempotent(
    argv: list[str],
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every subcommand succeeds cleanly under --dry-run with zero AWS/DVC mutations."""
    cloud = _FakeCloudPort()
    recorded, runner = _fake_tf_outputs_runner()
    code = control_plane.main(argv, repo_root=fake_repo_root, cloud_port=cloud, runner=runner)
    assert code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["action"] == argv[0]
    assert cloud.actions == []
    assert cloud.uploads == []
    assert cloud.ssm_requests == []
    # Only read-only terraform output probes (never apply/dvc/aws mutations) may occur.
    for cmd, _ in recorded:
        assert cmd[0] == "terraform" and cmd[2] == "output"


@pytest.mark.parametrize("restricted_env", ["qa", "prod"])
def test_apply_blocks_non_dev_without_confirmation(
    restricted_env: str,
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Applying qa or prod fails with exit code 2 unless --confirm-non-dev is supplied."""
    cloud = _FakeCloudPort()
    recorded, runner = _fake_tf_outputs_runner()

    code_blocked = control_plane.main(
        ["apply", "--env", restricted_env, "--dry-run"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    err = capsys.readouterr().err
    assert code_blocked == 2
    assert "confirm-non-dev" in err
    assert recorded == []

    code_confirmed = control_plane.main(
        ["apply", "--env", restricted_env, "--confirm-non-dev", "--dry-run", "--format", "json"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert code_confirmed == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["env"] == restricted_env


def test_deploy_stack_and_tunnel_fail_fast_when_instance_stopped(
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """deploy-stack and tunnel fail fast with exit code 1 when EC2 is not running."""
    env_outputs = {
        "ec2_instance_id": {"value": "i-0123456789abcdef0"},
        "mlops_bucket_name": {"value": "samav-mlops-dev-123456789012-us-east-1"},
        "kms_key_arn": {"value": VALID_KMS_ARN},
        "aws_region": {"value": "us-east-1"},
    }
    _, runner = _fake_tf_outputs_runner(env_payload=env_outputs)
    stopped_cloud = _FakeCloudPort(initial_state="stopped")

    for cmd in (["deploy-stack", "--env", "dev"], ["tunnel", "--env", "dev"]):
        code = control_plane.main(
            cmd,
            repo_root=fake_repo_root,
            cloud_port=stopped_cloud,
            runner=runner,
        )
        err = capsys.readouterr().err
        assert code == 1
        assert "start --env dev" in err
        assert stopped_cloud.uploads == []
        assert stopped_cloud.ssm_requests == []


def test_deploy_stack_end_to_end_with_fake_port(
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """deploy-stack generates $-free hex secret, uploads with SSE-KMS, and runs SSM setup."""
    env_outputs = {
        "ec2_instance_id": {"value": "i-0123456789abcdef0"},
        "mlops_bucket_name": {"value": "samav-mlops-dev-123456789012-us-east-1"},
        "kms_key_arn": {"value": VALID_KMS_ARN},
        "aws_region": {"value": "us-east-1"},
    }
    _, runner = _fake_tf_outputs_runner(env_payload=env_outputs)
    cloud = _FakeCloudPort(initial_state="running")

    code = control_plane.main(
        ["deploy-stack", "--env", "dev", "--format", "json"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["details"]["ssm_param_created"] == "true"
    assert payload["details"]["ssm_status"] == "Success"

    secret = cloud.ssm_params["/samav/dev/mlflow/postgres_password"]
    assert re.fullmatch(r"^[0-9a-f]{64}$", secret)
    assert "$" not in secret

    uploaded_keys = [u.key for u in cloud.uploads]
    assert uploaded_keys == [
        "control-plane-deploy/dev/Dockerfile.mlflow",
        "control-plane-deploy/dev/docker-compose.yml",
        "control-plane-deploy/dev/backup_pg.sh",
    ]
    assert all(u.kms_key_arn == VALID_KMS_ARN for u in cloud.uploads)

    joined_ssm = "\n".join(cloud.ssm_requests[0].commands)
    assert "cloud-init status --wait" in joined_ssm
    assert "/opt/samav/control-plane/.env" in joined_ssm
    assert "docker compose up -d --build" in joined_ssm
    assert "samav-pg-backup.timer" in joined_ssm

    # Second deploy is idempotent: SSM secret is preserved, not rotated.
    code_second = control_plane.main(
        ["deploy-stack", "--env", "dev", "--format", "json"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert code_second == 0
    payload_second = json.loads(capsys.readouterr().out)
    assert payload_second["details"]["ssm_param_created"] == "false"
    assert cloud.ssm_params["/samav/dev/mlflow/postgres_password"] == secret


def test_sync_dvc_and_lifecycle_with_mocked_terraform(
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """sync-dvc, start, stop, status, and tunnel resolve Terraform outputs cleanly."""
    bootstrap_outputs = {
        "aws_region": {"value": "us-east-1"},
        "tfstate_bucket_name": {"value": "samav-tfstate-123456789012-us-east-1"},
        "shared_raw_bucket_arn": {"value": VALID_RAW_ARN},
        "bootstrap_kms_key_arn": {"value": VALID_KMS_ARN},
    }
    env_outputs = {
        "ec2_instance_id": {"value": "i-0123456789abcdef0"},
        "mlops_bucket_name": {"value": "samav-mlops-dev-123456789012-us-east-1"},
        "kms_key_arn": {"value": VALID_KMS_ARN},
        "aws_region": {"value": "us-east-1"},
    }
    recorded, runner = _fake_tf_outputs_runner(bootstrap_outputs, env_outputs)
    cloud = _FakeCloudPort(initial_state="running")

    assert (
        control_plane.main(
            ["apply", "--env", "dev", "--format", "json"],
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=runner,
        )
        == 0
    )
    apply_out = json.loads(capsys.readouterr().out)
    assert apply_out["details"]["tfstate_bucket_name"] == "samav-tfstate-123456789012-us-east-1"
    init_cmds = [cmd for cmd, _ in recorded if cmd[0] == "terraform" and "init" in cmd]
    assert len(init_cmds) == 1
    assert f"-backend-config=kms_key_id={VALID_KMS_ARN}" in init_cmds[0]

    assert (
        control_plane.main(
            ["sync-dvc", "--env", "dev", "--format", "json"],
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=runner,
        )
        == 0
    )
    dvc_out = json.loads(capsys.readouterr().out)
    assert dvc_out["details"]["url"] == "s3://samav-mlops-dev-123456789012-us-east-1/dvc-cache"

    assert (
        control_plane.main(
            ["tunnel", "--env", "dev", "--local-port", "5050", "--format", "json"],
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=runner,
        )
        == 0
    )
    tunnel_out = json.loads(capsys.readouterr().out)
    assert tunnel_out["details"]["local_port"] == "5050"
    assert any("AWS-StartPortForwardingSession" in " ".join(cmd) for cmd, _ in recorded)

    assert (
        control_plane.main(
            ["stop", "--env", "dev", "--format", "json"],
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=runner,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["details"]["state"] == "stopping"
    assert (
        control_plane.main(
            ["start", "--env", "dev", "--format", "json"],
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=runner,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["details"]["state"] == "pending"


def test_malformed_terraform_json_and_invalid_overrides_rejected(
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Malformed Terraform JSON fails with exit 1; invalid overrides fail with exit 2."""
    cloud = _FakeCloudPort()

    def _malformed_runner(
        command: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=list(command),
            returncode=0,
            stdout="{not-valid-json",
            stderr="",
        )

    malformed_code = control_plane.main(
        ["status", "--env", "dev", "--dry-run"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=_malformed_runner,
    )
    assert malformed_code == 1
    assert "Malformed Terraform output JSON" in capsys.readouterr().err

    for bad_args in (
        ["bootstrap", "--region", "invalid-region", "--dry-run"],
        [
            "status",
            "--env",
            "dev",
            "--instance-id",
            "not-an-id",
            "--region",
            "us-east-1",
            "--dry-run",
        ],
        ["status", "--env", "dev", "--instance-id", "not-an-id", "--dry-run"],
        ["deploy-stack", "--env", "dev", "--instance-id", "not-an-id", "--dry-run"],
        ["tunnel", "--env", "dev", "--local-port", "0", "--dry-run"],
        ["apply", "--env", "invalid-env", "--dry-run"],
    ):
        bad_code = control_plane.main(
            bad_args,
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=_malformed_runner,
        )
        _ = capsys.readouterr()
        assert bad_code == 2


def test_aws_control_plane_adapter_lifecycle_ssm_and_s3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AwsControlPlaneAdapter handles EC2, S3 SSE-KMS, SSM SecureString, and bounded polling."""
    adapter_ns = vars(aws_adapter)
    client_error_cls: type[Exception] = adapter_ns["ClientError"]
    boto_core_error_cls: type[Exception] = adapter_ns["BotoCoreError"]

    ec2_state: dict[str, object] = {
        "describe": {"Reservations": [{"Instances": [{"State": {"Name": "running"}}]}]},
        "start": {"StartingInstances": [{"CurrentState": {"Name": "pending"}}]},
        "stop": {"StoppingInstances": [{"CurrentState": {"Name": "stopping"}}]},
    }
    ssm_params: dict[str, dict[str, str]] = {}
    s3_uploads: list[dict[str, object]] = []
    poll_responses: list[object] = []

    class _FakeEc2Client:
        def describe_instances(self, *, InstanceIds: list[str]) -> object:
            val = ec2_state["describe"]
            if isinstance(val, Exception):
                raise val
            return val

        def start_instances(self, *, InstanceIds: list[str]) -> object:
            val = ec2_state["start"]
            if isinstance(val, Exception):
                raise val
            return val

        def stop_instances(self, *, InstanceIds: list[str]) -> object:
            val = ec2_state["stop"]
            if isinstance(val, Exception):
                raise val
            return val

    class _FakeS3Client:
        def upload_file(
            self,
            *,
            Filename: str,
            Bucket: str,
            Key: str,
            ExtraArgs: dict[str, str],
        ) -> None:
            if Bucket == "fail-bucket":
                raise client_error_cls(
                    {"Error": {"Code": "AccessDenied", "Message": "denied"}},
                    "PutObject",
                )
            s3_uploads.append(
                {
                    "Filename": Filename,
                    "Bucket": Bucket,
                    "Key": Key,
                    "ExtraArgs": ExtraArgs,
                }
            )

    class _FakeSsmClient:
        def get_parameter(self, *, Name: str, WithDecryption: bool) -> object:
            if Name == "/samav/err":
                raise client_error_cls(
                    {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
                    "GetParameter",
                )
            if Name == "/samav/botocore-err":
                raise boto_core_error_cls()
            if Name not in ssm_params:
                raise client_error_cls(
                    {"Error": {"Code": "ParameterNotFound", "Message": "missing"}},
                    "GetParameter",
                )
            return {"Parameter": ssm_params[Name]}

        def put_parameter(
            self,
            *,
            Name: str,
            Value: str,
            Type: str,
            KeyId: str,
            Overwrite: bool,
        ) -> None:
            ssm_params[Name] = {
                "Value": Value,
                "Type": Type,
                "KeyId": KeyId,
                "Overwrite": str(Overwrite),
            }

        def send_command(
            self,
            *,
            InstanceIds: list[str],
            DocumentName: str,
            Parameters: dict[str, list[str]],
            TimeoutSeconds: int,
        ) -> object:
            if Parameters["commands"][0] == "empty-id":
                return {"Command": {"CommandId": ""}}
            if Parameters["commands"][0] == "send-err":
                raise boto_core_error_cls()
            return {"Command": {"CommandId": "cmd-abc"}}

        def get_command_invocation(self, *, CommandId: str, InstanceId: str) -> object:
            item = poll_responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeBoto3:
        @staticmethod
        def client(service_name: str, *, region_name: str) -> object:
            if service_name == "ec2":
                return _FakeEc2Client()
            if service_name == "s3":
                return _FakeS3Client()
            if service_name == "ssm":
                return _FakeSsmClient()
            raise AssertionError(f"Unexpected service: {service_name}")

    monkeypatch.setattr(aws_adapter, "boto3", _FakeBoto3())
    adapter = aws_adapter.AwsControlPlaneAdapter(sleep_fn=lambda _secs: None)
    ref = InstanceRef(instance_id="i-0123456789abcdef0", region="us-east-1")

    assert adapter.get_instance_status(ref).state == "running"
    ec2_state["describe"] = {"Reservations": [{"Instances": [{"State": {"Name": "weird"}}]}]}
    assert adapter.get_instance_status(ref).state == "unknown"
    ec2_state["describe"] = {"Reservations": []}
    with pytest.raises(CloudInfraError, match="not found"):
        adapter.get_instance_status(ref)
    ec2_state["describe"] = boto_core_error_cls()
    with pytest.raises(CloudInfraError, match="Failed to describe"):
        adapter.get_instance_status(ref)

    assert adapter.start_instance(ref).state == "pending"
    assert adapter.stop_instance(ref).state == "stopping"
    ec2_state["start"] = boto_core_error_cls()
    with pytest.raises(CloudInfraError, match="Failed to start"):
        adapter.start_instance(ref)
    ec2_state["stop"] = boto_core_error_cls()
    with pytest.raises(CloudInfraError, match="Failed to stop"):
        adapter.stop_instance(ref)

    created = adapter.ensure_ssm_secure_string(
        region="us-east-1",
        name="/samav/dev/mlflow/postgres_password",
        kms_key_arn=VALID_KMS_ARN,
        value="deadbeef",
    )
    assert created is True
    assert ssm_params["/samav/dev/mlflow/postgres_password"]["Type"] == "SecureString"
    assert ssm_params["/samav/dev/mlflow/postgres_password"]["KeyId"] == VALID_KMS_ARN

    created_again = adapter.ensure_ssm_secure_string(
        region="us-east-1",
        name="/samav/dev/mlflow/postgres_password",
        kms_key_arn=VALID_KMS_ARN,
        value="other",
    )
    assert created_again is False

    with pytest.raises(CloudInfraError, match="Failed to read SSM"):
        adapter.ensure_ssm_secure_string(
            region="us-east-1",
            name="/samav/err",
            kms_key_arn=VALID_KMS_ARN,
            value="x",
        )
    with pytest.raises(CloudInfraError, match="Failed to query SSM"):
        adapter.ensure_ssm_secure_string(
            region="us-east-1",
            name="/samav/botocore-err",
            kms_key_arn=VALID_KMS_ARN,
            value="x",
        )

    missing_file = tmp_path / "missing.yml"
    with pytest.raises(CloudInfraError, match="does not exist"):
        adapter.upload_staging_object(
            DeployStagingUpload(
                bucket="samav-mlops-dev",
                key="control-plane-deploy/dev/missing.yml",
                kms_key_arn=VALID_KMS_ARN,
                local_path=missing_file,
                region="us-east-1",
            )
        )

    payload_file = tmp_path / "docker-compose.yml"
    payload_file.write_text("services: {}\n", encoding="utf-8")
    s3_uri = adapter.upload_staging_object(
        DeployStagingUpload(
            bucket="samav-mlops-dev",
            key="control-plane-deploy/dev/docker-compose.yml",
            kms_key_arn=VALID_KMS_ARN,
            local_path=payload_file,
            region="us-east-1",
        )
    )
    assert s3_uri == "s3://samav-mlops-dev/control-plane-deploy/dev/docker-compose.yml"
    assert s3_uploads[0]["ExtraArgs"] == {
        "ServerSideEncryption": "aws:kms",
        "SSEKMSKeyId": VALID_KMS_ARN,
    }
    with pytest.raises(CloudInfraError, match="Failed to upload"):
        adapter.upload_staging_object(
            DeployStagingUpload(
                bucket="fail-bucket",
                key="k",
                kms_key_arn=VALID_KMS_ARN,
                local_path=payload_file,
                region="us-east-1",
            )
        )

    poll_responses.extend(
        [
            client_error_cls({"Error": {"Code": "InvocationDoesNotExist"}}, "GetCommandInvocation"),
            {"Status": "InProgress"},
            {
                "Status": "Success",
                "ResponseCode": 0,
                "StandardOutputContent": "deployed",
                "StandardErrorContent": "",
            },
        ]
    )
    res = adapter.run_ssm_shell_command(
        SsmCommandRequest(instance=ref, commands=("echo ok",), timeout_seconds=10)
    )
    assert res.status == "Success"
    assert res.stdout == "deployed"

    with pytest.raises(CloudInfraError, match="CommandId"):
        adapter.run_ssm_shell_command(
            SsmCommandRequest(instance=ref, commands=("empty-id",), timeout_seconds=10)
        )
    with pytest.raises(CloudInfraError, match="Failed to dispatch"):
        adapter.run_ssm_shell_command(
            SsmCommandRequest(instance=ref, commands=("send-err",), timeout_seconds=10)
        )

    poll_responses.clear()
    poll_responses.append(
        {
            "Status": "Failed",
            "ResponseCode": 1,
            "StandardOutputContent": "",
            "StandardErrorContent": "boom",
        }
    )
    with pytest.raises(CloudInfraError, match="exit_code=1"):
        adapter.run_ssm_shell_command(
            SsmCommandRequest(instance=ref, commands=("exit 1",), timeout_seconds=10)
        )

    poll_responses.clear()
    poll_responses.extend([{"Status": "InProgress"}] * 5)
    with pytest.raises(CloudInfraError, match="did not finish"):
        adapter.run_ssm_shell_command(
            SsmCommandRequest(instance=ref, commands=("sleep 60",), timeout_seconds=10)
        )


def test_control_plane_bootstrap_text_overrides_and_json_errors(
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify non-dry-run bootstrap/status, text output, explicit overrides, and JSON errors."""
    recorded, runner = _fake_tf_outputs_runner()
    cloud = _FakeCloudPort(initial_state="running")

    boot_code = control_plane.main(
        ["bootstrap", "--region", "us-west-2", "--format", "text"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert boot_code == 0
    boot_out = capsys.readouterr().out
    assert "action=bootstrap" in boot_out
    assert "aws_region=us-west-2" in boot_out
    assert "command_1=terraform" in boot_out
    assert len(recorded) == 2

    recorded.clear()
    apply_code = control_plane.main(
        [
            "apply",
            "--env",
            "dev",
            "--region",
            "us-east-1",
            "--tfstate-bucket",
            "samav-tfstate-custom",
            "--shared-raw-bucket-arn",
            VALID_RAW_ARN,
            "--bootstrap-kms-key-arn",
            VALID_KMS_ARN,
            "--format",
            "json",
        ],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert apply_code == 0
    _ = capsys.readouterr()
    assert all(cmd[2] != "output" for cmd, _ in recorded)

    recorded.clear()
    dvc_code = control_plane.main(
        [
            "sync-dvc",
            "--env",
            "dev",
            "--bucket",
            "samav-mlops-dev-override",
            "--kms-key-arn",
            VALID_KMS_ARN,
            "--region",
            "us-east-1",
            "--format",
            "json",
        ],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert dvc_code == 0
    dvc_payload = json.loads(capsys.readouterr().out)
    assert dvc_payload["details"]["url"] == "s3://samav-mlops-dev-override/dvc-cache"
    assert all(
        cmd[:6] == ("uv", "run", "--frozen", "--group", "mlops", "dvc") for cmd, _ in recorded
    )

    status_code = control_plane.main(
        [
            "status",
            "--env",
            "dev",
            "--instance-id",
            "i-0123456789abcdef0",
            "--region",
            "us-east-1",
            "--format",
            "text",
        ],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=runner,
    )
    assert status_code == 0
    status_out = capsys.readouterr().out
    assert "action=status" in status_out
    assert "state=running" in status_out

    def _failing_runner(
        command: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=list(command),
            returncode=1,
            stdout="",
            stderr="terraform error",
        )

    assert (
        control_plane.main(
            ["bootstrap", "--region", "us-east-1"],
            repo_root=fake_repo_root,
            cloud_port=cloud,
            runner=_failing_runner,
        )
        == 1
    )
    _ = capsys.readouterr()

    for bad_json in ("[]", '{"a": {}}', '{"a": {"value": "  "}}', '{"a": {"value": 123}}'):
        with pytest.raises(CloudInfraError):
            control_plane.parse_terraform_outputs_json(bad_json, stack_label="test")


def test_tunnel_uses_inherited_stdio_with_default_runner(
    fake_repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default tunnel execution captures terraform output but inherits stdio for SSM."""
    calls: list[dict[str, object]] = []
    env_outputs = {
        "ec2_instance_id": {"value": "i-0123456789abcdef0"},
        "aws_region": {"value": "us-east-1"},
    }

    def _fake_subprocess_run(
        command: list[str],
        *,
        cwd: Path | None,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        calls.append({"command": command, "cwd": cwd, "capture_output": capture_output})
        if command[0] == "terraform":
            return subprocess.CompletedProcess(
                args=command,
                returncode=0,
                stdout=json.dumps(env_outputs),
                stderr="",
            )
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)
    cloud = _FakeCloudPort(initial_state="running")

    code = control_plane.main(
        ["tunnel", "--env", "dev", "--format", "json"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
    )
    assert code == 0
    _ = capsys.readouterr()
    assert len(calls) == 2
    assert calls[0]["capture_output"] is True
    assert calls[1]["capture_output"] is False

    # Non-zero exit from interactive runner with None stdout/stderr raises clean operational error.
    def _failing_interactive_run(
        command: list[str],
        *,
        cwd: Path | None,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=command, returncode=1, stdout=None, stderr=None)

    monkeypatch.setattr(subprocess, "run", _failing_interactive_run)
    fail_code = control_plane.main(
        [
            "tunnel",
            "--env",
            "dev",
            "--instance-id",
            "i-0123456789abcdef0",
            "--region",
            "us-east-1",
        ],
        repo_root=fake_repo_root,
        cloud_port=cloud,
    )
    assert fail_code == 1
    assert "exit 1" in capsys.readouterr().err


def test_live_infra_layout_matches_cli_expectations(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When infra/ is present (outside slim Docker builds), CLI dry-runs accept live layout."""
    if not (REPO_ROOT / "infra").is_dir():
        pytest.skip("infra/ directory omitted in slim container builds")

    cloud = _FakeCloudPort()
    _, runner = _fake_tf_outputs_runner()
    for argv in (
        ["bootstrap", "--dry-run", "--format", "json"],
        ["apply", "--env", "dev", "--dry-run", "--format", "json"],
        ["deploy-stack", "--env", "dev", "--dry-run", "--format", "json"],
    ):
        assert control_plane.main(argv, repo_root=REPO_ROOT, cloud_port=cloud, runner=runner) == 0
        _ = capsys.readouterr()


def test_aws_adapter_additional_states_and_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover EC2 states, SSM put/poll errors, and TimedOut/Cancelled terminal states."""
    adapter_ns = vars(aws_adapter)
    client_error_cls: type[Exception] = adapter_ns["ClientError"]
    boto_core_error_cls: type[Exception] = adapter_ns["BotoCoreError"]

    ec2_state_name = "stopped"
    poll_items: list[object] = []

    class _FakeEc2:
        def describe_instances(self, *, InstanceIds: list[str]) -> object:
            return {"Reservations": [{"Instances": [{"State": {"Name": ec2_state_name}}]}]}

    class _FakeSsm:
        def get_parameter(self, *, Name: str, WithDecryption: bool) -> object:
            raise client_error_cls(
                {"Error": {"Code": "ParameterNotFound", "Message": "missing"}},
                "GetParameter",
            )

        def put_parameter(self, **kwargs: object) -> None:
            raise client_error_cls(
                {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
                "PutParameter",
            )

        def send_command(self, **kwargs: object) -> object:
            return {"Command": {"CommandId": "cmd-1"}}

        def get_command_invocation(self, **kwargs: object) -> object:
            item = poll_items.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    class _FakeBoto3:
        @staticmethod
        def client(service_name: str, *, region_name: str) -> object:
            if service_name == "ec2":
                return _FakeEc2()
            if service_name == "ssm":
                return _FakeSsm()
            raise AssertionError(f"Unexpected service: {service_name}")

    monkeypatch.setattr(aws_adapter, "boto3", _FakeBoto3())
    adapter = aws_adapter.AwsControlPlaneAdapter(sleep_fn=lambda _secs: None)
    ref = InstanceRef(instance_id="i-0123456789abcdef0", region="us-east-1")

    for state_name in ("stopped", "shutting-down", "terminated"):
        ec2_state_name = state_name
        assert adapter.get_instance_status(ref).state == state_name

    with pytest.raises(CloudInfraError, match="Failed to create SSM SecureString"):
        adapter.ensure_ssm_secure_string(
            region="us-east-1",
            name="/samav/dev/mlflow/postgres_password",
            kms_key_arn=VALID_KMS_ARN,
            value="secret",
        )

    poll_items.append(
        client_error_cls({"Error": {"Code": "InvalidCommandId"}}, "GetCommandInvocation")
    )
    with pytest.raises(CloudInfraError, match="Failed to poll SSM command"):
        adapter.run_ssm_shell_command(
            SsmCommandRequest(instance=ref, commands=("echo ok",), timeout_seconds=10)
        )

    poll_items.append(boto_core_error_cls())
    with pytest.raises(CloudInfraError, match="Failed to poll SSM command"):
        adapter.run_ssm_shell_command(
            SsmCommandRequest(instance=ref, commands=("echo ok",), timeout_seconds=10)
        )

    for terminal_state in ("TimedOut", "Cancelled"):
        poll_items.append({"Status": terminal_state, "ResponseCode": 1})
        with pytest.raises(CloudInfraError, match=f"status={terminal_state}"):
            adapter.run_ssm_shell_command(
                SsmCommandRequest(instance=ref, commands=("echo ok",), timeout_seconds=10)
            )


def test_control_plane_missing_outputs_missing_files_and_compose_security_guards(
    fake_repo_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify missing output/file failures, port upper bound, and control-plane stack security."""
    cloud = _FakeCloudPort(initial_state="running")
    _, empty_runner = _fake_tf_outputs_runner(env_payload={})

    missing_out_code = control_plane.main(
        ["status", "--env", "dev"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=empty_runner,
    )
    assert missing_out_code == 1
    assert "Missing required Terraform output" in capsys.readouterr().err

    port_high_code = control_plane.main(
        ["tunnel", "--env", "dev", "--local-port", "65536", "--dry-run"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=empty_runner,
    )
    _ = capsys.readouterr()
    assert port_high_code == 2

    (fake_repo_root / "infra" / "control-plane" / "backup_pg.sh").unlink()
    missing_file_code = control_plane.main(
        ["deploy-stack", "--env", "dev", "--dry-run"],
        repo_root=fake_repo_root,
        cloud_port=cloud,
        runner=empty_runner,
    )
    assert missing_file_code == 2
    assert "Required control-plane deployment file missing" in capsys.readouterr().err

    live_cp = REPO_ROOT / "infra" / "control-plane"
    if not live_cp.is_dir():
        pytest.skip("infra/control-plane omitted in slim container builds")

    compose_text = (live_cp / "docker-compose.yml").read_text(encoding="utf-8")
    assert "127.0.0.1:${MLFLOW_PORT:-5000}:5000" in compose_text
    assert "postgres:18.7-alpine" in compose_text
    assert "pgdata:/var/lib/postgresql" in compose_text
    assert "pgdata:/var/lib/postgresql/data" not in compose_text

    backup_text = (live_cp / "backup_pg.sh").read_text(encoding="utf-8")
    assert "--sse aws:kms" in backup_text
    assert "--sse-kms-key-id" in backup_text
