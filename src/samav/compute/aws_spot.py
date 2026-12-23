"""AwsSpotBackend orchestrating SkyPilot Spot GPU jobs with secret-free packaging."""

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Final, Literal

import yaml

from samav.cloud.control_plane import default_command_runner, read_terraform_outputs
from samav.cloud.ports import (
    ObjectStoragePort,
    S3ObjectDownloadRequest,
    S3ObjectUploadRequest,
    SpotPricingPort,
)
from samav.compute.base import (
    BackendCheckReport,
    ComputeJobSpec,
    ComputeSubmitResult,
    RuntimeJobRecord,
    SyncResult,
    TeardownResult,
)
from samav.compute.runtime import (
    ProcessRunner,
    build_clean_source_archive,
    copy_extracted_outputs,
    safe_extract_tarball,
    tokenize_safe_job_command,
)
from samav.compute.smoke import finalize_smoke_report_teardown
from samav.compute.sync import (
    SMOKE_REPORT_FILENAME,
    sync_backend_bundles,
    sync_run_bundle,
)
from samav.config.loader import resolve_skip_cloud
from samav.config.schema import ComputeBackendName, ComputeConfig, SamavConfig
from samav.errors import CloudInfraError, ComputeError, ConfigValidationError
from samav.utils.provenance import GIT_SHA_PATTERN, get_git_sha

_DRY_RUN_BUCKET: Final[str] = "samav-mlops-dry-run-placeholder"
_DRY_RUN_KMS_ARN: Final[str] = (
    "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000"
)
_TERMINAL_SKY_STATES: Final[frozenset[str]] = frozenset(
    {
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "CANCELED",
        "TERMINATED",
        "FAILED_SETUP",
        "FAILED_PRECHECKS",
        "FAILED_NO_RESOURCE",
        "FAILED_CONTROLLER",
    }
)


def _default_object_storage_port() -> ObjectStoragePort:
    from samav.cloud.aws_adapter import AwsObjectStorageAdapter

    return AwsObjectStorageAdapter()


def _default_spot_pricing_port() -> SpotPricingPort:
    from samav.cloud.aws_adapter import AwsSpotPricingAdapter

    return AwsSpotPricingAdapter()


_MAX_STREAM_TAIL_CHARS: Final[int] = 8192
_CAPACITY_ERROR_MARKERS: Final[tuple[str, ...]] = (
    "insufficientinstancecapacity",
    "resourcesunavailableerror",
    "no spot capacity available",
    "failed to acquire resources",
    "failed to provision all possible launchable resources",
)


def _is_capacity_failure(output_text: str) -> bool:
    """Return True if SkyPilot launch output indicates transient Spot capacity exhaustion."""
    lower = output_text.lower()
    return any(marker in lower for marker in _CAPACITY_ERROR_MARKERS)


def _default_sky_runner(
    argv: tuple[str, ...],
    *,
    env: dict[str, str],
    timeout: int,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    try:
        if not stream_output:
            return subprocess.run(
                list(argv),
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
        tail = ""
        timed_out = threading.Event()
        with subprocess.Popen(
            list(argv),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        ) as proc:

            def _on_timeout() -> None:
                timed_out.set()
                proc.kill()

            timer = threading.Timer(timeout, _on_timeout)
            timer.start()
            try:
                if proc.stdout is not None:
                    for line in proc.stdout:
                        sys.stderr.write(line)
                        sys.stderr.flush()
                        tail = (tail + line)[-_MAX_STREAM_TAIL_CHARS:]
                rc = proc.wait()
            finally:
                timer.cancel()
        if timed_out.is_set():
            raise subprocess.TimeoutExpired(list(argv), timeout, output=tail)
        return subprocess.CompletedProcess(list(argv), rc, stdout=tail, stderr="")
    except FileNotFoundError as exc:
        msg = f"Required executable {argv[0]!r} not found on PATH"
        raise ComputeError(msg) from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        msg = f"SkyPilot CLI command failed ({' '.join(argv[:3])}): {exc}"
        raise ComputeError(msg) from exc


def parse_sky_records(stdout: str, *, source: str) -> list[RuntimeJobRecord]:
    """Parse `sky jobs queue` or `sky status` stdout into RuntimeJobRecord entries."""
    records: list[RuntimeJobRecord] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if (
            not line
            or line.startswith(("-", "ID ", "NAME ", "No ", "Managed "))
            or "Clusters" in line
        ):
            continue
        parts = line.split()
        entry_id = parts[0]
        entry_name = parts[1] if len(parts) > 1 else entry_id
        status = parts[2] if len(parts) > 2 else "UNKNOWN"
        if status.upper() in _TERMINAL_SKY_STATES:
            continue
        note = None
        if "sky-jobs-controller" in line:
            note = "SkyPilot managed-jobs controller CPU VM (subject to controller autostop)"
        records.append(
            RuntimeJobRecord(
                backend="aws_spot",
                runtime_id=entry_id,
                name=entry_name,
                status=status,
                gpu_or_instance=source,
                note=note,
            )
        )
    return records


def render_skypilot_job_yaml(
    spec: ComputeJobSpec,
    *,
    archive_local_path: Path,
    spot_worker_role_name: str,
    mlops_bucket_name: str,
    kms_key_arn: str,
    aws_region: str,
    git_sha: str,
    bundle_id: str,
    storage_region: str | None = None,
    src_s3_key: str | None = None,
) -> tuple[str, str]:
    """Render (sky_config_yaml, task_yaml) with zero workdir/secret mounts."""
    effective_storage_region = storage_region or aws_region
    profile = spec.profile
    argv = tokenize_safe_job_command(
        spec.command,
        allowed_executables=profile.allowed_executables,
    )

    if profile.skypilot_mode == "managed_job":
        sky_config: dict[str, object] = {
            "aws": {
                "remote_identity": [
                    {"sky-jobs-controller-*": "SERVICE_ACCOUNT"},
                    {"*": spot_worker_role_name},
                ],
            },
            "jobs": {
                "controller": {
                    "autostop": {
                        "idle_minutes": profile.autostop_idle_minutes,
                        "down": True,
                    },
                },
            },
        }
    else:
        sky_config = {
            "aws": {
                "remote_identity": spot_worker_role_name,
            },
        }

    any_of_entries = [
        {
            "instance_type": item.instance_type,
            "accelerators": item.accelerators,
            "use_spot": True,
        }
        for item in profile.any_of
    ]

    dvc_pull_lines: list[str] = []
    if spec.dvc_pull_targets:
        quoted_pull = " ".join(shlex.quote(t) for t in spec.dvc_pull_targets)
        quoted_env = shlex.quote(spec.env)
        dvc_pull_lines.extend(
            [
                "uv run --frozen --group mlops dvc config --local core.no_scm true",
                f"uv run --frozen --group mlops dvc config --local core.remote {quoted_env}",
                (
                    f"uv run --frozen --group mlops dvc remote modify --local {quoted_env} "
                    'url "s3://${SAMAV_MLOPS_BUCKET}/dvc-cache"'
                ),
                (
                    f"uv run --frozen --group mlops dvc remote modify --local {quoted_env} "
                    "sse aws:kms"
                ),
                (
                    f"uv run --frozen --group mlops dvc remote modify --local {quoted_env} "
                    'sse_kms_key_id "${SAMAV_KMS_KEY_ARN}"'
                ),
                f"uv run --frozen --group mlops dvc pull -- {quoted_pull}",
            ]
        )

    upload_script = "uv run --frozen --no-sync python -c " + shlex.quote(
        "import os, tarfile\n"
        "from pathlib import Path\n"
        "from samav.cloud.aws_adapter import AwsObjectStorageAdapter\n"
        "from samav.cloud.ports import S3ObjectUploadRequest\n"
        "from samav.data.adapters.deap import compute_sha256\n"
        "data_dir = Path('/tmp/samav_work/data')\n"
        f"compute_dir = data_dir / {profile.compute_subdir!r}\n"
        "out_tar = Path('/tmp/samav_out.tar.gz')\n"
        "with tarfile.open(out_tar, 'w:gz') as tf:\n"
        "    if compute_dir.is_dir():\n"
        "        for p in sorted(compute_dir.rglob('*')):\n"
        "            if p.is_file() and not p.is_symlink():\n"
        "                tf.add(p, arcname=p.relative_to(data_dir).as_posix())\n"
        f"    for rel in {list(spec.output_rel_paths)!r}:\n"
        "        cand = data_dir / rel\n"
        "        if cand.is_symlink():\n"
        "            continue\n"
        "        if cand.is_file():\n"
        "            tf.add(cand, arcname=rel)\n"
        "        elif cand.is_dir():\n"
        "            for r, _ds, fs in os.walk(cand, followlinks=False):\n"
        "                for fn in sorted(fs):\n"
        "                    fp = Path(r) / fn\n"
        "                    if fp.is_file() and not fp.is_symlink():\n"
        "                        tf.add(fp, arcname=fp.relative_to(data_dir).as_posix())\n"
        "adapter = AwsObjectStorageAdapter()\n"
        f"bucket = {mlops_bucket_name!r}\n"
        f"kms = {kms_key_arn!r}\n"
        f"region = {effective_storage_region!r}\n"
        f"prefix = 'compute-runs/{bundle_id}'\n"
        f"max_b = {profile.max_bundle_bytes}\n"
        "adapter.upload_object_kms(S3ObjectUploadRequest("
        "bucket=bucket, key=f'{prefix}/out.tar.gz', kms_key_arn=kms, "
        "local_path=out_tar, sha256=compute_sha256(out_tar), "
        "region=region, max_bytes=max_b))\n"
    )

    exec_python = "python3 -c " + shlex.quote(
        "import os, subprocess; "
        "env = dict(os.environ); env['SAMAV_SKIP_CLOUD'] = '1'; "
        f"raise SystemExit(subprocess.run({list(argv)!r}, cwd='/tmp/samav_work', "
        "env=env, shell=False, check=False).returncode)"
    )

    compute_log_rel = f"data/{profile.compute_subdir}/bootstrap.log"
    git_sha_export = (
        [f"export SAMAV_GIT_SHA={shlex.quote(git_sha)}"]
        if GIT_SHA_PATTERN.fullmatch(git_sha)
        else []
    )
    run_lines = [
        "set -euo pipefail",
        "export SAMAV_SKIP_CLOUD=1",
        *git_sha_export,
        f"export SAMAV_MLOPS_BUCKET={shlex.quote(mlops_bucket_name)}",
        f"export SAMAV_KMS_KEY_ARN={shlex.quote(kms_key_arn)}",
        f"export SAMAV_AWS_REGION={shlex.quote(effective_storage_region)}",
        "cd /tmp/samav_work",
        f"mkdir -p {shlex.quote(f'data/{profile.compute_subdir}')}",
        "JOB_RC=0",
        "(",
        "  set -euo pipefail",
        *[f"  {line}" for line in dvc_pull_lines],
        f"  {exec_python}",
        f") 2>&1 | tee {shlex.quote(compute_log_rel)} || JOB_RC=$?",
        upload_script,
        'exit "${JOB_RC}"',
    ]

    fetch_src_lines: list[str] = []
    if src_s3_key is not None:
        src_uri = f"s3://{mlops_bucket_name}/{src_s3_key}"
        fetch_src_lines = [
            "command -v aws >/dev/null 2>&1 || python3 -m pip install -q awscli",
            (
                f"aws s3 cp --region {shlex.quote(effective_storage_region)} "
                f"{shlex.quote(src_uri)} /tmp/samav_src.tar.gz"
            ),
        ]

    setup_cmd = "\n".join(
        [
            "set -euo pipefail",
            "rm -rf /tmp/samav_work && mkdir -p /tmp/samav_work",
            *fetch_src_lines,
            "tar -xzf /tmp/samav_src.tar.gz -C /tmp/samav_work",
            "command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv",
            "cd /tmp/samav_work",
            "uv python install 3.12",
            "uv sync --frozen --extra gpu --group mlops --python 3.12",
        ]
    )

    task_doc: dict[str, object] = {
        "name": f"samav-{spec.job_name}",
        "resources": {
            "cloud": "aws",
            "region": aws_region,
            "use_spot": True,
            "autostop": {
                "idle_minutes": profile.autostop_idle_minutes,
                "down": True,
            },
            "any_of": any_of_entries,
        },
        "envs": {
            "SAMAV_SKIP_CLOUD": "1",
            "SAMAV_ENV": spec.env,
            "SAMAV_BUNDLE_ID": bundle_id,
        },
        "setup": setup_cmd,
        "run": "\n".join(run_lines),
    }
    if src_s3_key is None:
        task_doc["file_mounts"] = {
            "/tmp/samav_src.tar.gz": str(archive_local_path),  # noqa: S108
        }
    if spec.passthrough_env_vars:
        task_doc["secrets"] = dict.fromkeys(spec.passthrough_env_vars)

    sky_cfg_yaml = yaml.safe_dump(sky_config, sort_keys=False)
    task_yaml = yaml.safe_dump(task_doc, sort_keys=False)
    return sky_cfg_yaml, task_yaml


class AwsSpotBackend:
    """AWS Spot GPU backend via SkyPilot Managed Jobs or ephemeral cluster fallback."""

    def __init__(
        self,
        *,
        config: SamavConfig,
        profile: ComputeConfig,
        repo_root: Path,
        data_dir: Path | None = None,
        env: str = "dev",
        region: str | None = None,
        runner: ProcessRunner | None = None,
        storage_port: ObjectStoragePort | None = None,
        pricing_port: SpotPricingPort | None = None,
    ) -> None:
        self._config = config
        self._profile = profile
        self._repo_root = repo_root.resolve()
        self._data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
        self._env = env
        self._region = region
        self._runner = runner
        self._storage_port = storage_port
        self._pricing_port = pricing_port

    @property
    def name(self) -> ComputeBackendName:
        return "aws_spot"

    def _resolve_infra(
        self,
        *,
        env: str,
        override_region: str | None,
        dry_run: bool,
    ) -> dict[str, str]:
        stack_dir = self._repo_root / "infra" / "envs" / env
        tf_outputs: dict[str, str] = {}
        if stack_dir.is_dir():
            try:
                tf_outputs = read_terraform_outputs(
                    stack_dir,
                    runner=default_command_runner,
                    allow_empty_in_dry_run=dry_run,
                )
            except (CloudInfraError, ConfigValidationError):
                if not dry_run:
                    raise
        elif not dry_run:
            msg = f"Terraform environment directory not found for env={env!r}: {stack_dir}"
            raise ComputeError(msg)

        storage_region = tf_outputs.get("aws_region") or self._profile.aws_region
        if storage_region is None:
            msg = "AWS region could not be resolved from --region, Terraform, or ComputeConfig"
            raise ComputeError(msg)
        resolved_region = override_region or storage_region

        if dry_run:
            return {
                "aws_region": resolved_region,
                "storage_region": storage_region,
                "mlops_bucket_name": tf_outputs.get("mlops_bucket_name", _DRY_RUN_BUCKET),
                "kms_key_arn": tf_outputs.get("kms_key_arn", _DRY_RUN_KMS_ARN),
                "spot_worker_role_name": tf_outputs.get(
                    "spot_worker_role_name",
                    f"samav-{env}-spot-worker",
                ),
                "spot_worker_passrole_policy_arn": tf_outputs.get(
                    "spot_worker_passrole_policy_arn",
                    "",
                ),
            }

        bucket_name = tf_outputs.get("mlops_bucket_name", "").strip()
        kms_key_arn = tf_outputs.get("kms_key_arn", "").strip()
        role_name = tf_outputs.get("spot_worker_role_name", "").strip()
        missing = [
            key
            for key, val in (
                ("mlops_bucket_name", bucket_name),
                ("kms_key_arn", kms_key_arn),
                ("spot_worker_role_name", role_name),
            )
            if not val
        ]
        if missing:
            msg = (
                f"Required Terraform outputs missing for env={env!r}: {', '.join(missing)}. "
                f"Run: uv run samav control-plane apply --env {env}"
            )
            raise ComputeError(msg)
        return {
            "aws_region": resolved_region,
            "storage_region": storage_region,
            "mlops_bucket_name": bucket_name,
            "kms_key_arn": kms_key_arn,
            "spot_worker_role_name": role_name,
            "spot_worker_passrole_policy_arn": tf_outputs.get(
                "spot_worker_passrole_policy_arn",
                "",
            ),
        }

    def _candidate_regions(
        self,
        *,
        override_region: str | None,
        storage_region: str,
        profile: ComputeConfig,
    ) -> tuple[str, ...]:
        """Return ordered candidate compute regions (explicit override pins a single region)."""
        if override_region is not None:
            return (override_region,)
        if profile.fallback_regions:
            deduped: list[str] = []
            for reg in profile.fallback_regions:
                if reg not in deduped:
                    deduped.append(reg)
            return tuple(deduped)
        return (storage_region,)

    def _rank_compute_regions(
        self,
        *,
        pricing: SpotPricingPort,
        candidate_regions: tuple[str, ...],
        instance_types: tuple[str, ...],
        max_hourly_cost_usd: float,
    ) -> tuple[
        tuple[str, ...],
        dict[str, dict[str, float]],
        dict[str, int],
        list[str],
        float | None,
    ]:
        """Filter by Spot price cap, then rank by highest placement score (ties keep order)."""
        prices_by_region: dict[str, dict[str, float]] = {}
        eligible: list[str] = []
        warnings: list[str] = []
        lowest_rejected: float | None = None

        for reg in candidate_regions:
            try:
                quotes = pricing.get_latest_spot_prices(reg, instance_types)
            except CloudInfraError as exc:
                warnings.append(f"Spot price lookup failed in {reg}: {exc}")
                continue
            price_map = {q.instance_type: q.spot_price_usd_per_hour for q in quotes}
            prices_by_region[reg] = price_map
            if price_map:
                lowest = min(price_map.values())
                if lowest > max_hourly_cost_usd:
                    if lowest_rejected is None or lowest < lowest_rejected:
                        lowest_rejected = lowest
                    continue
            eligible.append(reg)

        scores_by_region: dict[str, int] = {}
        if len(eligible) > 1:
            try:
                scores = pricing.get_spot_placement_scores(tuple(eligible), instance_types)
                for entry in scores:
                    prev = scores_by_region.get(entry.region)
                    if prev is None or entry.score > prev:
                        scores_by_region[entry.region] = entry.score
            except CloudInfraError as exc:
                warnings.append(f"Spot placement score probe failed: {exc}")
        elif len(eligible) == 1:
            try:
                scores = pricing.get_spot_placement_scores(tuple(eligible), instance_types)
                for entry in scores:
                    prev = scores_by_region.get(entry.region)
                    if prev is None or entry.score > prev:
                        scores_by_region[entry.region] = entry.score
            except CloudInfraError:
                pass

        order_idx = {reg: idx for idx, reg in enumerate(candidate_regions)}
        ranked = tuple(
            sorted(
                eligible,
                key=lambda reg: (-scores_by_region.get(reg, 0), order_idx[reg]),
            )
        )
        return ranked, prices_by_region, scores_by_region, warnings, lowest_rejected

    def _run_sky(
        self,
        args: tuple[str, ...],
        *,
        env: dict[str, str] | None = None,
        timeout: int,
        stream_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        full_argv = ("sky", *args)
        active_env = env if env is not None else dict(os.environ)
        if self._runner is not None:
            proc: subprocess.CompletedProcess[str] = self._runner(
                full_argv,
                env=active_env,
                timeout=timeout,
            )
            return proc
        return _default_sky_runner(
            full_argv,
            env=active_env,
            timeout=timeout,
            stream_output=stream_output,
        )

    def _pricing(self) -> SpotPricingPort:
        if self._pricing_port is not None:
            return self._pricing_port
        return _default_spot_pricing_port()

    def _storage(self) -> ObjectStoragePort:
        if self._storage_port is not None:
            return self._storage_port
        return _default_object_storage_port()

    def check(self, *, dry_run: bool = False) -> BackendCheckReport:
        remediation = "In WSL2/Linux: uv sync --extra gpu (or uv tool install 'skypilot[aws]')"
        cli_ok = shutil.which("sky") is not None
        if dry_run:
            return BackendCheckReport(
                backend="aws_spot",
                status="ok",
                cli_available=cli_ok,
                hourly_cost_cap_usd=self._profile.max_hourly_cost_usd,
                detail="AWS Spot dry-run check (live IAM/Spot pricing skipped)",
                remediation=remediation,
            )

        warnings: list[str] = []
        if not cli_ok and self._runner is None:
            return BackendCheckReport(
                backend="aws_spot",
                status="unconfigured",
                cli_available=False,
                hourly_cost_cap_usd=self._profile.max_hourly_cost_usd,
                detail="SkyPilot `sky` CLI not found on PATH",
                remediation=remediation,
            )

        try:
            infra = self._resolve_infra(env=self._env, override_region=self._region, dry_run=False)
        except (CloudInfraError, ConfigValidationError, ComputeError) as exc:
            return BackendCheckReport(
                backend="aws_spot",
                status="unconfigured",
                cli_available=cli_ok,
                hourly_cost_cap_usd=self._profile.max_hourly_cost_usd,
                detail=f"Terraform outputs unavailable: {exc}",
                remediation=f"Run: uv run samav control-plane apply --env {self._env}",
            )

        role_name = infra["spot_worker_role_name"]
        if not role_name:
            return BackendCheckReport(
                backend="aws_spot",
                status="unconfigured",
                cli_available=cli_ok,
                iam_ready=False,
                hourly_cost_cap_usd=self._profile.max_hourly_cost_usd,
                detail="Terraform output spot_worker_role_name is missing",
                remediation=f"Run: uv run samav control-plane apply --env {self._env}",
            )

        storage_region = infra["storage_region"]
        candidate_regions = self._candidate_regions(
            override_region=self._region,
            storage_region=storage_region,
            profile=self._profile,
        )
        pricing = self._pricing()
        iam_check = pricing.verify_spot_iam_readiness(
            storage_region,
            role_name,
            check_controller_role=self._profile.skypilot_mode == "managed_job",
        )
        iam_ready = iam_check.instance_profile_exists and (iam_check.pass_role_allowed is not False)
        if iam_check.controller_pass_role_allowed is False:
            warnings.append(iam_check.detail)
        if self._profile.skypilot_mode == "managed_job":
            warnings.append(
                "managed_job mode uses a lightweight CPU sky-jobs-controller-* VM "
                f"(autostop {self._profile.autostop_idle_minutes}m idle -> down); "
                "use -o compute.skypilot_mode=ephemeral_cluster for zero controller VM"
            )

        instance_types = tuple(item.instance_type for item in self._profile.any_of)
        ranked, prices_by_region, scores_by_region, probe_warnings, lowest_rejected = (
            self._rank_compute_regions(
                pricing=pricing,
                candidate_regions=candidate_regions,
                instance_types=instance_types,
                max_hourly_cost_usd=self._profile.max_hourly_cost_usd,
            )
        )
        warnings.extend(probe_warnings)
        spot_prices: dict[str, float] = {}
        detail = iam_check.detail
        if ranked:
            chosen = ranked[0]
            spot_prices = prices_by_region.get(chosen, {})
            if len(candidate_regions) > 1 or self._region is not None:
                score_note = ", ".join(f"{r}(score={scores_by_region.get(r, '?')})" for r in ranked)
                detail = f"{iam_check.detail} | Regions: {score_note}"
        else:
            if candidate_regions:
                spot_prices = prices_by_region.get(candidate_regions[0], {})
            if lowest_rejected is not None:
                warnings.append(
                    f"Lowest Spot price (${lowest_rejected:.3f}/hr) exceeds cap "
                    f"(${self._profile.max_hourly_cost_usd:.2f}/hr)"
                )

        status: str = "ok" if iam_ready and not warnings else "warn"
        if not iam_check.instance_profile_exists:
            status = "unconfigured"
        check_status: Literal["ok", "warn", "unconfigured"] = (
            "ok" if status == "ok" else ("unconfigured" if status == "unconfigured" else "warn")
        )
        return BackendCheckReport(
            backend="aws_spot",
            status=check_status,
            cli_available=cli_ok,
            authenticated=True,
            hourly_cost_cap_usd=self._profile.max_hourly_cost_usd,
            spot_prices_usd=spot_prices,
            iam_ready=iam_ready,
            detail=detail,
            remediation=remediation if not cli_ok else None,
            warnings=tuple(warnings),
        )

    def submit(self, spec: ComputeJobSpec, *, dry_run: bool = False) -> ComputeSubmitResult:
        profile = spec.profile
        if (
            not profile.use_spot
            or not profile.down
            or not (0.0 < profile.max_hourly_cost_usd <= 2.0)
        ):
            msg = "AWS Spot guardrails failed: require use_spot=True, down=True, 0 < cap <= 2.0"
            raise ComputeError(msg)

        # Validate secret passthrough env vars exist locally before infra calls or launching a VM.
        if not dry_run:
            missing_env_vars = [
                var for var in spec.passthrough_env_vars if not os.environ.get(var, "").strip()
            ]
            if missing_env_vars:
                msg = (
                    "Missing required passthrough environment variable(s) for AWS Spot launch: "
                    f"{', '.join(missing_env_vars)}"
                )
                raise ComputeError(msg)

        infra = self._resolve_infra(
            env=spec.env,
            override_region=spec.aws_region or self._region,
            dry_run=dry_run,
        )
        role_name = infra["spot_worker_role_name"]
        storage_region = infra["storage_region"]
        candidate_regions = self._candidate_regions(
            override_region=spec.aws_region or self._region,
            storage_region=storage_region,
            profile=profile,
        )
        bundle_id = f"{spec.job_name}-{uuid.uuid4().hex[:8]}"
        git_sha = get_git_sha(self._repo_root)

        # Keep Spot staging on Path.home()'s filesystem on POSIX/WSL2 so SkyPilot's
        # managed_job file_mounts translation into ~/.sky never hits EXDEV (Errno 18).
        staging_root: Path | None = None
        if not dry_run and os.name != "nt":
            staging_root = Path.home() / ".cache" / "samav" / "tmp"
            staging_root.mkdir(parents=True, exist_ok=True)
            os.chmod(staging_root, 0o700)

        with tempfile.TemporaryDirectory(prefix="samav_spot_", dir=staging_root) as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            os.chmod(tmp_dir, 0o700)
            archive_path = tmp_dir / "samav_src.tar.gz"
            build_clean_source_archive(
                self._repo_root,
                archive_path,
                max_bytes=profile.max_bundle_bytes,
            )
            dry_run_compute_region = candidate_regions[0]
            src_s3_key: str | None = (
                f"compute-runs/{bundle_id}/src.tar.gz"
                if profile.skypilot_mode == "managed_job"
                else None
            )
            sky_cfg_yaml, task_yaml = render_skypilot_job_yaml(
                spec,
                archive_local_path=archive_path,
                spot_worker_role_name=role_name,
                mlops_bucket_name=infra["mlops_bucket_name"],
                kms_key_arn=infra["kms_key_arn"],
                aws_region=dry_run_compute_region,
                storage_region=storage_region,
                git_sha=git_sha,
                bundle_id=bundle_id,
                src_s3_key=src_s3_key,
            )
            env_comment = (
                f"# passthrough_env_vars: {', '.join(spec.passthrough_env_vars)}\n"
                if spec.passthrough_env_vars
                else ""
            )
            rendered = (
                f"{env_comment}"
                f"# --- SKYPILOT_CONFIG ({profile.skypilot_mode}) ---\n"
                f"{sky_cfg_yaml}\n"
                f"# --- TASK YAML ({profile.profile_name}) ---\n"
                f"{task_yaml}"
            )

            if dry_run:
                return ComputeSubmitResult(
                    job_name=spec.job_name,
                    backend="aws_spot",
                    profile_name=profile.profile_name,
                    dry_run=True,
                    exit_code=0,
                    rendered_spec=rendered,
                    auto_stopped=True,
                )

            # Live pre-flight IAM & multi-region Spot placement/price checks.
            pricing = self._pricing()
            iam_check = pricing.verify_spot_iam_readiness(
                storage_region,
                role_name,
                check_controller_role=profile.skypilot_mode == "managed_job",
            )
            if not iam_check.instance_profile_exists or iam_check.pass_role_allowed is False:
                msg = f"AWS Spot IAM pre-flight failed: {iam_check.detail}"
                raise ComputeError(msg)
            if (
                profile.skypilot_mode == "managed_job"
                and iam_check.controller_pass_role_allowed is False
            ):
                msg = f"AWS Spot controller PassRole check failed: {iam_check.detail}"
                raise ComputeError(msg)

            instance_types = tuple(item.instance_type for item in profile.any_of)
            ranked_regions, _prices, scores_by_region, probe_warnings, lowest_rejected = (
                self._rank_compute_regions(
                    pricing=pricing,
                    candidate_regions=candidate_regions,
                    instance_types=instance_types,
                    max_hourly_cost_usd=profile.max_hourly_cost_usd,
                )
            )
            if not ranked_regions:
                if lowest_rejected is not None:
                    msg = (
                        f"Spot price (${lowest_rejected:.3f}/hr) exceeds max_hourly_cost_usd "
                        f"(${profile.max_hourly_cost_usd:.2f}/hr)"
                    )
                    raise ComputeError(msg)
                ranked_regions = candidate_regions

            sky_cfg_path = tmp_dir / "sky_config.yaml"
            task_yaml_path = tmp_dir / "task.yaml"
            sky_cfg_path.write_text(sky_cfg_yaml, encoding="utf-8")
            # Pass --config instead of SKYPILOT_CONFIG so SkyPilot's auto-started API server
            # never inherits a temporary config path that is deleted when submit() exits.
            sky_env = dict(os.environ)
            sky_env.pop("SKYPILOT_CONFIG", None)
            if staging_root is not None:
                sky_env["TMPDIR"] = str(staging_root)

            if src_s3_key is not None:
                archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
                self._storage().upload_object_kms(
                    S3ObjectUploadRequest(
                        bucket=infra["mlops_bucket_name"],
                        key=src_s3_key,
                        kms_key_arn=infra["kms_key_arn"],
                        local_path=archive_path,
                        sha256=archive_sha256,
                        region=storage_region,
                        max_bytes=profile.max_bundle_bytes,
                    )
                )

            exec_timeout = profile.max_runtime_minutes * 60 + profile.exec_grace_timeout_seconds
            warnings: list[str] = list(probe_warnings)
            exit_code = 1
            launch_name = ""
            launch_detail = ""
            for attempt_idx, compute_region in enumerate(ranked_regions):
                score_val = scores_by_region.get(compute_region)
                score_suffix = f" (placement score={score_val})" if score_val is not None else ""
                if len(ranked_regions) > 1:
                    sys.stderr.write(
                        f"Launching AWS Spot job in {compute_region}{score_suffix} "
                        f"[{attempt_idx + 1}/{len(ranked_regions)}]...\n"
                    )
                    sys.stderr.flush()
                sky_cfg_yaml, task_yaml = render_skypilot_job_yaml(
                    spec,
                    archive_local_path=archive_path,
                    spot_worker_role_name=role_name,
                    mlops_bucket_name=infra["mlops_bucket_name"],
                    kms_key_arn=infra["kms_key_arn"],
                    aws_region=compute_region,
                    storage_region=storage_region,
                    git_sha=git_sha,
                    bundle_id=bundle_id,
                    src_s3_key=src_s3_key,
                )
                task_yaml_path.write_text(task_yaml, encoding="utf-8")
                rendered = (
                    f"# --- SKYPILOT_CONFIG ({profile.skypilot_mode}) ---\n"
                    f"{sky_cfg_yaml}\n"
                    f"# --- TASK YAML ({profile.profile_name}) ---\n"
                    f"{task_yaml}"
                )

                secret_flags: tuple[str, ...] = tuple(
                    tok for var in spec.passthrough_env_vars for tok in ("--secret", var)
                )
                launch_name = f"samav-{spec.job_name[:20]}-{uuid.uuid4().hex[:6]}"
                if profile.skypilot_mode == "managed_job":
                    launch_args: tuple[str, ...] = (
                        "jobs",
                        "launch",
                        "--config",
                        str(sky_cfg_path),
                        "-n",
                        launch_name,
                        *secret_flags,
                        "-y",
                        str(task_yaml_path),
                    )
                else:
                    launch_args = (
                        "launch",
                        "--config",
                        str(sky_cfg_path),
                        "-c",
                        launch_name,
                        *secret_flags,
                        "-y",
                        *(("--retry-until-up",) if profile.spot_retry_until_up else ()),
                        "--idle-minutes-to-autostop",
                        str(profile.autostop_idle_minutes),
                        "--down",
                        str(task_yaml_path),
                    )

                launch_proc = self._run_sky(
                    launch_args,
                    env=sky_env,
                    timeout=exec_timeout,
                    stream_output=True,
                )
                exit_code = int(launch_proc.returncode)
                launch_detail = (launch_proc.stderr or launch_proc.stdout or "").strip()
                if exit_code == 0:
                    break
                can_retry = (
                    profile.skypilot_mode == "ephemeral_cluster"
                    and attempt_idx + 1 < len(ranked_regions)
                    and _is_capacity_failure(launch_detail)
                )
                if can_retry:
                    next_region = ranked_regions[attempt_idx + 1]
                    warnings.append(
                        f"Spot capacity unavailable in {compute_region}; retrying in {next_region}"
                    )
                    continue
                break

            if exit_code != 0 and launch_detail:
                warnings.append(
                    f"SkyPilot launch failed (exit {exit_code}): {launch_detail[-600:]}"
                )

            include_managed_jobs = profile.skypilot_mode == "managed_job"
            active, probe_errors = self._probe_status(include_managed_jobs=include_managed_jobs)
            if (
                not include_managed_jobs
                and profile.auto_stop_on_exit
                and launch_name
                and not probe_errors
                and any(launch_name in r.name or launch_name in r.runtime_id for r in active)
            ):
                try:
                    down_proc = self._run_sky(
                        ("down", "-y", launch_name),
                        env=sky_env,
                        timeout=profile.teardown_timeout_seconds,
                    )
                    if down_proc.returncode != 0:
                        detail = (
                            down_proc.stderr or down_proc.stdout or f"exit {down_proc.returncode}"
                        ).strip()
                        warnings.append(f"sky down -y {launch_name} failed: {detail[:240]}")
                except ComputeError as exc:
                    warnings.append(f"Failed to tear down ephemeral cluster {launch_name}: {exc}")
                active, probe_errors = self._probe_status(include_managed_jobs=False)

            if probe_errors:
                observed_stopped = False
                warnings.extend(f"Could not verify worker teardown: {err}" for err in probe_errors)
            else:
                worker_active = [
                    r for r in active if launch_name in r.name or launch_name in r.runtime_id
                ]
                observed_stopped = len(worker_active) == 0
                if not observed_stopped:
                    warnings.append(f"Worker {launch_name} still present after launch exit")

            local_out_tar = tmp_dir / "samav_out.tar.gz"
            smoke_report_path: Path | None = None
            bundle_path: Path | None = None
            try:
                self._storage().download_object(
                    S3ObjectDownloadRequest(
                        bucket=infra["mlops_bucket_name"],
                        key=f"compute-runs/{bundle_id}/out.tar.gz",
                        dest_path=local_out_tar,
                        region=storage_region,
                        max_bytes=profile.max_bundle_bytes,
                    )
                )
                stage_dir = tmp_dir / "extracted"
                safe_extract_tarball(
                    local_out_tar,
                    stage_dir,
                    max_members=profile.max_tar_members,
                    max_file_bytes=profile.max_bundle_bytes,
                    max_total_bytes=profile.max_bundle_bytes * 2,
                )
                smoke_report_path, bundle_path = copy_extracted_outputs(
                    stage_dir,
                    self._data_dir,
                    smoke_report_filename=SMOKE_REPORT_FILENAME,
                )
            except CloudInfraError as exc:
                warnings.append(f"Failed to download Spot outputs from S3: {exc}")

            if smoke_report_path is not None:
                finalized = finalize_smoke_report_teardown(
                    smoke_report_path,
                    auto_teardown_verified=observed_stopped,
                    compute_cfg=profile,
                )
                if finalized.status != "pass":
                    exit_code = 1
            elif spec.job_name == "gpu_smoke_test":
                warnings.append("Smoke test produced no retrievable gpu_smoke_report.json")
                if exit_code == 0:
                    exit_code = 1

            mlflow_run_id: str | None = None
            if bundle_path is not None and not resolve_skip_cloud(spec.skip_cloud):
                effective_cfg = self._config.model_copy(update={"compute": profile})
                sync_res = sync_run_bundle(
                    bundle_path,
                    config=effective_cfg,
                    repo_root=self._repo_root,
                    data_dir=self._data_dir,
                    skip_dvc=spec.skip_dvc,
                )
                mlflow_run_id = next(iter(sync_res.mlflow_run_ids.values()), None)
                warnings.extend(sync_res.warnings)
                warnings.extend(sync_res.errors)

            return ComputeSubmitResult(
                job_name=spec.job_name,
                backend="aws_spot",
                profile_name=profile.profile_name,
                dry_run=False,
                exit_code=exit_code,
                rendered_spec=rendered,
                bundle_path=bundle_path,
                smoke_report_path=smoke_report_path,
                mlflow_run_id=mlflow_run_id,
                auto_stopped=observed_stopped,
                warnings=tuple(warnings),
            )

    def _probe_status(
        self,
        *,
        include_managed_jobs: bool = True,
    ) -> tuple[tuple[RuntimeJobRecord, ...], list[str]]:
        records: list[RuntimeJobRecord] = []
        errors: list[str] = []
        probes: list[tuple[tuple[str, ...], str]] = []
        if include_managed_jobs:
            probes.append((("jobs", "queue"), "managed_job"))
        probes.append((("status",), "cluster"))
        for sub_args, source in probes:
            try:
                proc = self._run_sky(
                    sub_args,
                    timeout=self._profile.cli_probe_timeout_seconds,
                )
            except ComputeError as exc:
                errors.append(f"sky {' '.join(sub_args)} failed: {exc}")
                continue
            if proc.returncode == 0:
                records.extend(parse_sky_records(proc.stdout or "", source=source))
            else:
                detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
                errors.append(
                    f"sky {' '.join(sub_args)} returned {proc.returncode}: {detail[:200]}"
                )
        return tuple(records), errors

    def status(self) -> tuple[RuntimeJobRecord, ...]:
        records, _errors = self._probe_status()
        return records

    def down(
        self,
        *,
        all_jobs: bool = False,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> TeardownResult:
        if all_jobs:
            cancel_args: tuple[str, ...] = ("jobs", "cancel", "-y", "-a")
            down_args: tuple[str, ...] = ("down", "-y", "-a")
        elif session_id is not None:
            cancel_args = ("jobs", "cancel", "-y", session_id)
            down_args = ("down", "-y", session_id)
        else:
            return TeardownResult(
                backend="aws_spot",
                dry_run=dry_run,
                detail="No matching SkyPilot target specified; pass --all or --session <id>",
            )

        cmds = (("sky", *cancel_args), ("sky", *down_args))
        if dry_run:
            return TeardownResult(
                backend="aws_spot",
                dry_run=True,
                commands=cmds,
                detail=(
                    "Dry-run: would cancel SkyPilot managed jobs and tear down clusters/controller"
                ),
            )

        warnings: list[str] = []
        stopped: list[str] = []
        for sub_args in (cancel_args, down_args):
            try:
                proc = self._run_sky(
                    sub_args,
                    timeout=self._profile.teardown_timeout_seconds,
                )
                if proc.returncode == 0:
                    stopped.append(" ".join(sub_args))
                else:
                    detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
                    warnings.append(f"sky {' '.join(sub_args[:2])} warning: {detail[:240]}")
            except ComputeError as exc:
                warnings.append(str(exc))

        remaining_records, probe_errors = self._probe_status()
        warnings.extend(f"Teardown verification probe failed: {err}" for err in probe_errors)
        remaining = tuple(rec.runtime_id for rec in remaining_records)
        if len(stopped) == len(cmds) and not warnings and not remaining:
            detail = "SkyPilot managed job cancel and cluster/controller teardown completed"
        elif len(stopped) == 0:
            detail = "SkyPilot teardown commands failed; inspect warnings"
        else:
            detail = (
                f"SkyPilot teardown partially completed ({len(stopped)}/{len(cmds)} commands ok)"
            )
        return TeardownResult(
            backend="aws_spot",
            dry_run=False,
            stopped_ids=tuple(stopped),
            remaining_ids=remaining,
            commands=cmds,
            warnings=tuple(warnings),
            detail=detail,
        )

    def sync(
        self,
        bundle_path: Path | None = None,
        *,
        skip_dvc: bool = False,
        dry_run: bool = False,
    ) -> SyncResult:
        return sync_backend_bundles(
            config=self._config,
            profile=self._profile,
            repo_root=self._repo_root,
            data_dir=self._data_dir,
            bundle_path=bundle_path,
            skip_dvc=skip_dvc,
            dry_run=dry_run,
        )
