"""Idempotent RunBundle local replay into MLflow and dvc.yaml-verified DVC push."""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Final

import yaml

from samav.compute.base import GpuSmokeReport, RunBundle, SyncResult
from samav.compute.runtime import atomic_write_json, read_bounded_json, utc_now_iso
from samav.config.schema import ComputeConfig, SamavConfig
from samav.errors import ComputeError, SamavError
from samav.tracking.mlflow_client import (
    MAX_RUN_PARAMS,
    TrackedRunRequest,
    TrackingBackend,
    _flatten_mapping,
    mlflow_run,
)
from samav.utils.locking import pipeline_lock

SYNC_LOCK_FILENAME: Final[str] = ".compute_sync.lock"
SMOKE_REPORT_FILENAME: Final[str] = "gpu_smoke_report.json"

DvcCommandRunner = Callable[[tuple[str, ...], Path | None], subprocess.CompletedProcess[str]]


def _default_dvc_runner(
    command: tuple[str, ...],
    cwd: Path | None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except (FileNotFoundError, OSError) as exc:
        msg = f"Failed to invoke DVC command {command[0]!r}: {exc}"
        raise ComputeError(msg) from exc


def write_run_bundle(bundle_path: Path, bundle: RunBundle) -> Path:
    """Atomically write a validated RunBundle to disk."""
    return atomic_write_json(bundle_path, bundle)


def read_dvc_declared_outputs(repo_root: Path) -> set[str]:
    """Parse dvc.yaml stages.*.outs into a set of normalized relative POSIX paths."""
    dvc_yaml_path = repo_root / "dvc.yaml"
    if not dvc_yaml_path.is_file() or dvc_yaml_path.is_symlink():
        return set()
    try:
        raw_doc: object = yaml.safe_load(dvc_yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return set()

    if not isinstance(raw_doc, dict):
        return set()
    stages = raw_doc.get("stages")
    if not isinstance(stages, dict):
        return set()

    declared: set[str] = set()
    for stage_def in stages.values():
        if not isinstance(stage_def, dict):
            continue
        outs = stage_def.get("outs")
        if not isinstance(outs, list):
            continue
        for entry in outs:
            raw_path: object = None
            if isinstance(entry, str):
                raw_path = entry
            elif isinstance(entry, dict) and entry:
                raw_path = next(iter(entry.keys()))
            if isinstance(raw_path, str) and raw_path.strip():
                declared.add(raw_path.strip().replace("\\", "/").strip("/"))
    return declared


def _is_registered_dvc_target(
    target_rel: str,
    *,
    repo_root: Path,
    data_dir: Path,
    declared_outs: set[str],
) -> bool:
    """Validate target resolves inside data_dir and is declared in dvc.yaml or a .dvc file."""
    resolved_data = data_dir.resolve()
    resolved_repo = repo_root.resolve()
    candidate = (
        (resolved_repo / target_rel)
        if target_rel.startswith("data/")
        else (resolved_data / target_rel)
    )
    if candidate.is_symlink():
        msg = f"Refusing symlink DVC target: {candidate}"
        raise ComputeError(msg)
    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_data):
        msg = f"DVC target {target_rel!r} escapes data_dir {resolved_data}"
        raise ComputeError(msg)

    rel_to_data = resolved_candidate.relative_to(resolved_data).as_posix()
    data_prefixed = f"data/{rel_to_data}"
    repo_rel = (
        resolved_candidate.relative_to(resolved_repo).as_posix()
        if resolved_candidate.is_relative_to(resolved_repo)
        else target_rel
    )
    norm_target = target_rel.strip("/")
    if norm_target in declared_outs or repo_rel in declared_outs or data_prefixed in declared_outs:
        return True
    dvc_sidecar = Path(f"{resolved_candidate}.dvc")
    return dvc_sidecar.is_file() and not dvc_sidecar.is_symlink()


def _validate_bundle_artifact_path(
    rel_path: str,
    *,
    data_dir: Path,
    max_bytes: int,
) -> Path:
    """Ensure a RunBundle artifact resolves inside data_dir, is regular, and respects max_bytes."""
    resolved_data = data_dir.resolve()
    candidate = resolved_data / rel_path
    if candidate.is_symlink():
        msg = f"Refusing symlink artifact path in RunBundle: {candidate}"
        raise ComputeError(msg)
    if not candidate.is_file():
        msg = f"RunBundle artifact not found: {candidate}"
        raise ComputeError(msg)
    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_data):
        msg = f"RunBundle artifact {rel_path!r} escapes data_dir {resolved_data}"
        raise ComputeError(msg)
    size_bytes = resolved_candidate.stat().st_size
    if size_bytes > max_bytes:
        msg = (
            f"RunBundle artifact {rel_path!r} exceeds max_bundle_bytes ({size_bytes} > {max_bytes})"
        )
        raise ComputeError(msg)
    return resolved_candidate


def _compute_extra_bundle_params(
    effective_config: SamavConfig,
    bundle_params: dict[str, str],
) -> dict[str, str]:
    """Check param collisions and verify flattened config + bundle params fit MAX_RUN_PARAMS."""
    cfg_params = _flatten_mapping(effective_config.model_dump(mode="json"))
    extra: dict[str, str] = {}
    for key in sorted(bundle_params):
        val = bundle_params[key]
        if key in cfg_params:
            if cfg_params[key] != val:
                msg = (
                    f"RunBundle param {key!r} collides with config param "
                    f"({val!r} != {cfg_params[key]!r})"
                )
                raise ComputeError(msg)
            continue
        extra[key] = val

    total_params = len(cfg_params) + len(extra)
    if total_params > MAX_RUN_PARAMS:
        msg = (
            f"Combined config + RunBundle params ({total_params}) exceed "
            f"MAX_RUN_PARAMS ({MAX_RUN_PARAMS})"
        )
        raise ComputeError(msg)
    return extra


def _backfill_smoke_report_run_id(
    compute_dir: Path,
    *,
    bundle_id: str,
    mlflow_run_id: str,
    compute_cfg: ComputeConfig,
) -> None:
    """Update gpu_smoke_report.json with mlflow_run_id if bundle_id matches."""
    report_path = compute_dir / SMOKE_REPORT_FILENAME
    if not report_path.is_file() or report_path.is_symlink():
        return
    try:
        report = read_bounded_json(
            report_path,
            GpuSmokeReport,
            max_bytes=compute_cfg.max_report_bytes,
        )
    except ComputeError:
        return
    if report.bundle_id != bundle_id or report.mlflow_run_id == mlflow_run_id:
        return
    updated = report.model_copy(update={"mlflow_run_id": mlflow_run_id})
    atomic_write_json(report_path, updated)


def _effective_config_for_bundle(config: SamavConfig, bundle: RunBundle) -> SamavConfig:
    if config.tracking is None:
        return config
    updated_tracking = config.tracking.model_copy(
        update={"experiment_name": bundle.mlflow_experiment_name}
    )
    return config.model_copy(update={"tracking": updated_tracking})


def list_queued_bundles(
    compute_dir: Path,
    *,
    compute_cfg: ComputeConfig,
) -> list[tuple[Path, RunBundle]]:
    """Return validated RunBundles under compute_dir/runs sorted by (created_at_utc, bundle_id)."""
    runs_dir = compute_dir / "runs"
    if not runs_dir.is_dir():
        return []

    bundle_paths = sorted(runs_dir.glob("*/run_bundle.json"))
    if len(bundle_paths) > compute_cfg.max_queued_bundles:
        msg = (
            f"Queued bundle count ({len(bundle_paths)}) exceeds "
            f"max_queued_bundles ({compute_cfg.max_queued_bundles})"
        )
        raise ComputeError(msg)

    loaded: list[tuple[Path, RunBundle]] = []
    for path in bundle_paths:
        if path.is_symlink():
            continue
        bundle = read_bounded_json(path, RunBundle, max_bytes=compute_cfg.max_report_bytes)
        loaded.append((path, bundle))

    loaded.sort(key=lambda item: (item[1].created_at_utc, item[1].bundle_id))
    return loaded


def sync_run_bundle(
    bundle_path: Path,
    *,
    config: SamavConfig,
    repo_root: Path,
    data_dir: Path | None = None,
    skip_dvc: bool = False,
    dry_run: bool = False,
    tracking_backend: TrackingBackend | None = None,
    runner: DvcCommandRunner | None = None,
) -> SyncResult:
    """Replay a single RunBundle into MLflow and push declared DVC targets idempotently."""
    if config.compute is None:
        msg = "SamavConfig.compute is required for RunBundle sync"
        raise ComputeError(msg)
    compute_cfg = config.compute
    effective_data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
    compute_dir = effective_data_dir / compute_cfg.compute_subdir

    warnings: list[str] = []
    lock_path = compute_dir / SYNC_LOCK_FILENAME
    with pipeline_lock(
        lock_path,
        timeout_seconds=compute_cfg.lock_timeout_seconds,
        stale_ttl_seconds=compute_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
        error_cls=ComputeError,
    ):
        bundle = read_bounded_json(
            bundle_path,
            RunBundle,
            max_bytes=compute_cfg.max_report_bytes,
        )
        if bundle.sync_state == "synced":
            run_map = (
                {bundle.bundle_id: bundle.mlflow_run_id} if bundle.mlflow_run_id is not None else {}
            )
            return SyncResult(
                dry_run=dry_run,
                skipped_bundle_ids=(bundle.bundle_id,),
                mlflow_run_ids=run_map,
                warnings=tuple(warnings),
            )

        effective_cfg = _effective_config_for_bundle(config, bundle)
        extra_params = _compute_extra_bundle_params(effective_cfg, bundle.params)
        artifact_files = [
            _validate_bundle_artifact_path(
                rel,
                data_dir=effective_data_dir,
                max_bytes=compute_cfg.max_bundle_bytes,
            )
            for rel in bundle.artifact_rel_paths
        ]

        declared_outs = read_dvc_declared_outputs(repo_root)
        if bundle.dvc_targets and not bundle.dvc_pushed and not skip_dvc:
            for target in bundle.dvc_targets:
                if not _is_registered_dvc_target(
                    target,
                    repo_root=repo_root,
                    data_dir=effective_data_dir,
                    declared_outs=declared_outs,
                ):
                    msg = (
                        f"DVC target {target!r} is not declared in dvc.yaml stages.*.outs "
                        "or tracked by an existing .dvc file"
                    )
                    raise ComputeError(msg)

        if dry_run:
            return SyncResult(
                dry_run=True,
                synced_bundle_ids=(bundle.bundle_id,),
                warnings=tuple(warnings),
            )

        current = bundle
        # Phase A: bounded MLflow replay (persist mlflow_run_id before DVC push).
        if current.mlflow_run_id is None:
            try:
                with mlflow_run(
                    TrackedRunRequest(
                        config=effective_cfg,
                        run_name=current.run_name,
                        tags=current.tags,
                        repo_path=repo_root,
                    ),
                    backend=tracking_backend,
                ) as handle:
                    for key in sorted(extra_params):
                        handle.log_param(key, extra_params[key])
                    if current.metrics:
                        handle.log_metrics(current.metrics)
                    for art_path in artifact_files:
                        handle.log_artifact(art_path, artifact_path="compute")
                    handle.log_artifact(bundle_path, artifact_path="compute")
                    run_id = handle.summary.run_id
            except SamavError as exc:
                failed = current.model_copy(
                    update={"last_sync_error": str(exc)[:512], "sync_state": "pending"}
                )
                write_run_bundle(bundle_path, failed)
                return SyncResult(
                    dry_run=False,
                    failed_bundle_ids=(current.bundle_id,),
                    warnings=tuple(warnings),
                    errors=(f"{current.bundle_id}: {exc}",),
                )
            current = current.model_copy(update={"mlflow_run_id": run_id})
            write_run_bundle(bundle_path, current)
            _backfill_smoke_report_run_id(
                compute_dir,
                bundle_id=current.bundle_id,
                mlflow_run_id=run_id,
                compute_cfg=compute_cfg,
            )

        # Phase B: dvc.yaml-verified DVC push.
        dvc_pushed = current.dvc_pushed
        if current.dvc_targets and not dvc_pushed and not skip_dvc:
            dvc_runner = runner if runner is not None else _default_dvc_runner
            cmd = (
                "uv",
                "run",
                "--frozen",
                "--group",
                "mlops",
                "dvc",
                "push",
                "--",
                *current.dvc_targets,
            )
            proc = dvc_runner(cmd, repo_root)
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
                failed = current.model_copy(
                    update={"last_sync_error": detail[:512], "sync_state": "pending"}
                )
                write_run_bundle(bundle_path, failed)
                return SyncResult(
                    dry_run=False,
                    failed_bundle_ids=(current.bundle_id,),
                    mlflow_run_ids=(
                        {current.bundle_id: current.mlflow_run_id} if current.mlflow_run_id else {}
                    ),
                    warnings=tuple(warnings),
                    errors=(f"{current.bundle_id}: dvc push failed: {detail[:300]}",),
                )
            dvc_pushed = True

        synced = current.model_copy(
            update={
                "sync_state": "synced",
                "dvc_pushed": dvc_pushed,
                "synced_at_utc": utc_now_iso(),
                "last_sync_error": None,
            }
        )
        write_run_bundle(bundle_path, synced)

        run_map = (
            {synced.bundle_id: synced.mlflow_run_id} if synced.mlflow_run_id is not None else {}
        )
        return SyncResult(
            dry_run=False,
            synced_bundle_ids=(synced.bundle_id,),
            mlflow_run_ids=run_map,
            warnings=tuple(warnings),
        )


def sync_pending_bundles(
    compute_dir: Path,
    *,
    config: SamavConfig,
    repo_root: Path,
    data_dir: Path | None = None,
    skip_dvc: bool = False,
    dry_run: bool = False,
    tracking_backend: TrackingBackend | None = None,
    runner: DvcCommandRunner | None = None,
) -> SyncResult:
    """Replay all pending RunBundles under compute_dir/runs in deterministic order."""
    if config.compute is None:
        msg = "SamavConfig.compute is required for syncing pending bundles"
        raise ComputeError(msg)
    bundles = list_queued_bundles(compute_dir, compute_cfg=config.compute)
    synced: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    run_ids: dict[str, str] = {}
    warnings: list[str] = []
    errors: list[str] = []

    for bundle_path, bundle in bundles:
        if bundle.sync_state == "synced":
            skipped.append(bundle.bundle_id)
            if bundle.mlflow_run_id is not None:
                run_ids[bundle.bundle_id] = bundle.mlflow_run_id
            continue
        if bundle.sync_state == "skipped":
            skipped.append(bundle.bundle_id)
            continue
        res = sync_run_bundle(
            bundle_path,
            config=config,
            repo_root=repo_root,
            data_dir=data_dir,
            skip_dvc=skip_dvc,
            dry_run=dry_run,
            tracking_backend=tracking_backend,
            runner=runner,
        )
        synced.extend(res.synced_bundle_ids)
        skipped.extend(res.skipped_bundle_ids)
        failed.extend(res.failed_bundle_ids)
        run_ids.update(res.mlflow_run_ids)
        warnings.extend(res.warnings)
        errors.extend(res.errors)

    return SyncResult(
        dry_run=dry_run,
        synced_bundle_ids=tuple(synced),
        skipped_bundle_ids=tuple(skipped),
        failed_bundle_ids=tuple(failed),
        mlflow_run_ids=run_ids,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
