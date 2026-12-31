"""Pure helper functions for Workbench Page 15 (Gate 1 Freeze, P1-S17).

Layer isolation: zero imports from streamlit, torch, safetensors, typer, hydra, mlflow, or boto3.
"""

from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from samav.compute.runtime import read_bounded_json
from samav.config.schema import Gate1CandidateModeChoice
from samav.errors import ComputeError, EvaluationError
from samav.eval._gate1_lineage import Gate1Paths
from samav.eval._io import check_not_symlink_dir, check_regular_bounded_file
from samav.eval.schemas import (
    CHAMPION_MANIFEST_FILENAME,
    EVAL_AUDIT_FILENAME,
    GATE1_REPORT_FILENAME,
    IDENTITY_PROBE_AUDIT_FILENAME,
    TRANSFER_AUDIT_FILENAME,
    ChampionTeacherManifest,
    EvalAuditReport,
    Gate1Report,
    IdentityProbeAuditReport,
    TransferAuditReport,
)
from samav.splits.verifier import compute_file_sha256
from samav.ui.eeg_embeddings_helpers import StatToken, stat_token

__all__ = [
    "StatToken",
    "cache_tokens_for_gate1",
    "format_gate1_cli_command",
    "load_gate1_artifacts",
    "probe_upstream_readiness",
    "stat_token",
]


def cache_tokens_for_gate1(paths: Gate1Paths) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens for bundle and 6 upstream audit JSONs."""
    return (
        stat_token("champion_manifest", paths.manifest_path),
        stat_token("gate1_report", paths.report_path),
        stat_token("deap_eval_mm", paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME),
        stat_token("deap_eval_fmm", paths.deap_eval_full_multimodal_dir / EVAL_AUDIT_FILENAME),
        stat_token("dens_eval_mm", paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME),
        stat_token("transfer", paths.transfer_dir / TRANSFER_AUDIT_FILENAME),
        stat_token("deap_idp", paths.deap_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME),
        stat_token("dens_idp", paths.dens_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME),
    )


def format_gate1_cli_command(
    *,
    candidate_mode: Gate1CandidateModeChoice = "auto",
    synthetic: bool = True,
    freeze: bool = False,
    skip_cloud: bool = True,
    force: bool = False,
) -> str:
    """Format the exact reproducible `samav eval gate1` CLI command."""
    parts = ["uv run samav eval gate1", f"--candidate-mode {candidate_mode}"]
    if synthetic:
        parts.append("--synthetic")
    if freeze:
        parts.append("--freeze")
    if skip_cloud:
        parts.append("--skip-cloud")
    if force:
        parts.append("--force")
    return " ".join(parts)


def _probe_single_audit(
    *,
    label: str,
    path: Path,
    model_kind: Literal["eval", "transfer", "identity_probe"],
    max_audit_json_bytes: int,
) -> dict[str, object]:
    if path.is_symlink() or path.parent.is_symlink():
        return {
            "Audit": label,
            "Path": str(path),
            "Present": "symlink",
            "Integrity": "ERROR",
            "Gate Verdict": "-",
            "Detail": "Refusing symlinked path",
        }
    if not path.exists():
        return {
            "Audit": label,
            "Path": str(path),
            "Present": "no",
            "Integrity": "-",
            "Gate Verdict": "-",
            "Detail": "Not generated yet",
        }
    try:
        check_regular_bounded_file(path, max_bytes=max_audit_json_bytes, label=label)
        if model_kind == "eval":
            ev = read_bounded_json(path, EvalAuditReport, max_bytes=max_audit_json_bytes)
            return {
                "Audit": label,
                "Path": str(path),
                "Present": "yes",
                "Integrity": "PASS" if ev.passed else "FAIL",
                "Gate Verdict": "PASS" if ev.gate1_overall_passed else "FAIL",
                "Detail": (
                    f"boot={ev.gate1_summary.bootstrap_checks_passed}/"
                    f"{ev.gate1_summary.bootstrap_checks_total}, "
                    f"conc={ev.gate1_summary.concordance_checks_passed}/"
                    f"{ev.gate1_summary.concordance_checks_total}"
                ),
            }
        if model_kind == "transfer":
            tr = read_bounded_json(path, TransferAuditReport, max_bytes=max_audit_json_bytes)
            return {
                "Audit": label,
                "Path": str(path),
                "Present": "yes",
                "Integrity": "PASS" if tr.passed else "FAIL",
                "Gate Verdict": "PASS" if tr.transfer_overall_passed else "FAIL",
                "Detail": (
                    f"vs_chance={tr.gate_summary.vs_chance_checks_passed}/"
                    f"{tr.gate_summary.vs_chance_checks_total}"
                ),
            }
        idp = read_bounded_json(path, IdentityProbeAuditReport, max_bytes=max_audit_json_bytes)
        return {
            "Audit": label,
            "Path": str(path),
            "Present": "yes",
            "Integrity": "PASS" if idp.passed else "FAIL",
            "Gate Verdict": "PASS" if idp.identity_probe_overall_passed else "FAIL",
            "Detail": (
                f"supp={idp.summary.suppression_checks_passed}/"
                f"{idp.summary.suppression_checks_total}"
            ),
        }
    except (EvaluationError, ComputeError, ValidationError, OSError) as exc:
        return {
            "Audit": label,
            "Path": str(path),
            "Present": "yes",
            "Integrity": "ERROR",
            "Gate Verdict": "-",
            "Detail": str(exc)[:180],
        }


def probe_upstream_readiness(
    paths: Gate1Paths,
    *,
    max_audit_json_bytes: int = 4_194_304,
) -> tuple[dict[str, object], ...]:
    """Build read-only readiness table rows for all 6 Phase 1 upstream audits."""
    specs: tuple[tuple[str, Path, Literal["eval", "transfer", "identity_probe"]], ...] = (
        (
            "DEAP Eval (multimodal)",
            paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            "eval",
        ),
        (
            "DEAP Eval (full_multimodal)",
            paths.deap_eval_full_multimodal_dir / EVAL_AUDIT_FILENAME,
            "eval",
        ),
        (
            "DENS Native Eval (multimodal)",
            paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            "eval",
        ),
        (
            "DEAP -> DENS Transfer",
            paths.transfer_dir / TRANSFER_AUDIT_FILENAME,
            "transfer",
        ),
        (
            "DEAP Identity Probe",
            paths.deap_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
            "identity_probe",
        ),
        (
            "DENS Identity Probe",
            paths.dens_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
            "identity_probe",
        ),
    )
    return tuple(
        _probe_single_audit(
            label=label,
            path=path,
            model_kind=kind,
            max_audit_json_bytes=max_audit_json_bytes,
        )
        for label, path, kind in specs
    )


def load_gate1_artifacts(
    registry_dir: Path,
    *,
    max_manifest_json_bytes: int = 1_048_576,
    expected_is_synthetic: bool | None = None,
) -> tuple[
    Literal["ok", "missing", "error"],
    Gate1Report | None,
    ChampionTeacherManifest | None,
    str | None,
]:
    """Load persisted Gate 1 freeze bundle, distinguishing 'missing' vs 'error'."""
    try:
        check_not_symlink_dir(registry_dir.parent, label="registry_dir parent")
        check_not_symlink_dir(registry_dir, label="registry_dir")
    except EvaluationError as exc:
        return ("error", None, None, str(exc))

    manifest_path = registry_dir / CHAMPION_MANIFEST_FILENAME
    report_path = registry_dir / GATE1_REPORT_FILENAME

    if manifest_path.is_symlink() or report_path.is_symlink():
        return ("error", None, None, f"Refusing symlinked Gate 1 bundle file under {registry_dir}")

    has_manifest = manifest_path.exists()
    has_report = report_path.exists()
    if not has_manifest and not has_report:
        return ("missing", None, None, None)
    if has_manifest != has_report:
        return (
            "error",
            None,
            None,
            f"Incomplete Gate 1 bundle in {registry_dir}: "
            f"manifest={has_manifest}, report={has_report}",
        )

    try:
        check_regular_bounded_file(
            manifest_path,
            max_bytes=max_manifest_json_bytes,
            label=CHAMPION_MANIFEST_FILENAME,
        )
        check_regular_bounded_file(
            report_path,
            max_bytes=max_manifest_json_bytes,
            label=GATE1_REPORT_FILENAME,
        )
        manifest_sha = compute_file_sha256(manifest_path)
        manifest = read_bounded_json(
            manifest_path,
            ChampionTeacherManifest,
            max_bytes=max_manifest_json_bytes,
        )
        report = read_bounded_json(
            report_path,
            Gate1Report,
            max_bytes=max_manifest_json_bytes,
        )
    except (EvaluationError, ComputeError, ValidationError, OSError) as exc:
        return ("error", None, None, str(exc))

    if report.champion_manifest_sha256 != manifest_sha:
        return (
            "error",
            None,
            None,
            f"champion_manifest_sha256 mismatch: "
            f"report={report.champion_manifest_sha256[:12]} != disk={manifest_sha[:12]}",
        )
    if not report.passed:
        return ("error", report, manifest, f"Gate 1 bundle failed verification: {report.errors}")
    if expected_is_synthetic is not None and (
        report.is_synthetic != expected_is_synthetic
        or manifest.is_synthetic != expected_is_synthetic
    ):
        return (
            "error",
            None,
            None,
            f"is_synthetic mismatch: expected {expected_is_synthetic}, "
            f"report={report.is_synthetic}, manifest={manifest.is_synthetic}",
        )
    return ("ok", report, manifest, None)
