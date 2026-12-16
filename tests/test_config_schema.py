"""Offline tests for Hydra composition, strict Pydantic v2 schema, and env parity."""

import re
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from samav.config.loader import ConfigLoadRequest, load_config, validate_config_mapping
from samav.config.schema import (
    ENV_DEFAULT_ALIAS,
    MAX_CLI_OVERRIDES,
    MAX_CONFIG_FILES,
    MAX_CONFIG_YAML_BYTES,
    MAX_OVERRIDE_LENGTH,
    MAX_SEED,
    MAX_TRACKING_TAGS,
    MAX_TRACKING_TIMEOUT_SECONDS,
    SamavConfig,
    SplitsConfig,
    TrackingConfig,
)
from samav.errors import ConfigValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_CONFIG_DIR = REPO_ROOT / "configs"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "configs"

ENV_TOKEN_PATTERN = re.compile(r"\$\{oc\.env:([A-Z0-9_]+)")


def _copy_valid_fixture(tmp_path: Path) -> Path:
    """Create a mutable copy of the valid config fixture tree under tmp_path."""
    target = tmp_path / "configs"
    shutil.copytree(FIXTURES_DIR / "valid", target)
    return target


def test_load_live_configs_and_smoke_experiment() -> None:
    """Live configs/config.yaml and experiment=smoke validate against SamavConfig."""
    cfg = load_config(
        ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR, overrides=("experiment=smoke",))
    )
    assert isinstance(cfg, SamavConfig)
    assert cfg.project_name == "samav"
    assert cfg.schema_version == "1.0"
    assert cfg.seed == 42
    assert cfg.log_level == "INFO"
    assert cfg.experiment.name == "smoke"
    assert cfg.experiment.dry_run_check is True
    assert cfg.tracking is not None
    assert cfg.tracking.env == "dev"
    assert cfg.tracking.tracking_uri == "http://127.0.0.1:5000"
    assert cfg.tracking.experiment_name == "samav-phase1"
    assert cfg.tracking.model_registry_alias == "candidate"
    assert cfg.tracking.http_request_timeout_seconds == 30
    assert cfg.tracking.default_tags == {"story_id": "P1-S02", "dataset": "synthetic"}
    assert cfg.splits is not None
    assert cfg.splits.seed == 42
    assert cfg.splits.k_folds == 5
    assert cfg.splits.loso_folds == 5
    assert cfg.splits.lso_folds == 5
    assert cfg.splits.bi_disjoint_folds == 5
    assert cfg.splits.bi_disjoint_mode == "diagonal"
    assert cfg.splits.protocols == ("loso", "lso", "bi_disjoint")


def test_load_valid_offline_fixture() -> None:
    """Offline valid Hydra fixture resolves and validates all nested fields."""
    cfg = load_config(ConfigLoadRequest(config_dir=FIXTURES_DIR / "valid"))
    assert cfg.project_name == "samav-fixture"
    assert cfg.seed == 101
    assert cfg.log_level == "DEBUG"
    assert cfg.paths.data_dir == Path("data")
    assert cfg.experiment.name == "smoke-fixture"


@pytest.mark.parametrize(
    "fixture_name",
    [
        "missing_key",
        "extra_key",
        "bool_seed",
        "negative_seed",
        "oversized_seed",
        "invalid_log_level",
        "wrong_schema_version",
        "blank_description",
        "unresolved_missing",
    ],
)
def test_malformed_yaml_fixtures_raise_config_validation_error(fixture_name: str) -> None:
    """Every malformed offline YAML fixture fails fast with ConfigValidationError."""
    with pytest.raises(ConfigValidationError):
        load_config(ConfigLoadRequest(config_dir=FIXTURES_DIR / fixture_name))


def test_null_byte_and_empty_paths_rejected() -> None:
    """StrictPath rejects null bytes, control chars, whitespace, and non-string types."""
    base_payload: dict[str, object] = {
        "project_name": "samav",
        "schema_version": "1.0",
        "seed": 42,
        "log_level": "INFO",
        "paths": {"root_dir": ".", "data_dir": "data\x00bad", "output_dir": "outputs"},
        "experiment": {
            "name": "smoke",
            "phase": "phase1",
            "release": "R1.1",
            "description": "Valid description",
            "dry_run_check": True,
        },
    }
    with pytest.raises(ConfigValidationError):
        validate_config_mapping(base_payload)

    base_payload["paths"] = {"root_dir": "data\x07bad", "data_dir": "data", "output_dir": "outputs"}
    with pytest.raises(ConfigValidationError):
        validate_config_mapping(base_payload)

    base_payload["paths"] = {"root_dir": "   ", "data_dir": "data", "output_dir": "outputs"}
    with pytest.raises(ConfigValidationError):
        validate_config_mapping(base_payload)

    base_payload["paths"] = {"root_dir": 123, "data_dir": "data", "output_dir": "outputs"}
    with pytest.raises(ConfigValidationError):
        validate_config_mapping(base_payload)

    base_payload["paths"] = {"root_dir": ".", "data_dir": "data", "output_dir": "outputs"}
    experiment_payload = (
        dict(base_payload["experiment"]) if isinstance(base_payload["experiment"], dict) else {}
    )
    experiment_payload["description"] = "  trimmed description  "
    base_payload["experiment"] = experiment_payload
    validated = validate_config_mapping(base_payload)
    assert validated.experiment.description == "trimmed description"


def test_missing_dir_missing_root_and_non_mapping_root_raise(tmp_path: Path) -> None:
    """Missing config dir, missing root YAML, and non-mapping YAML roots fail fast."""
    with pytest.raises(ConfigValidationError, match="does not exist"):
        load_config(ConfigLoadRequest(config_dir=tmp_path / "absent"))

    cfg_dir = _copy_valid_fixture(tmp_path)
    with pytest.raises(ConfigValidationError, match="Root config file not found"):
        load_config(ConfigLoadRequest(config_dir=cfg_dir, config_name="nonexistent"))

    (cfg_dir / "list_root.yaml").write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="DictConfig"):
        load_config(ConfigLoadRequest(config_dir=cfg_dir, config_name="list_root"))


def test_yaml_file_size_and_count_guards(tmp_path: Path) -> None:
    """Pre-load scan rejects empty files, oversized YAML files, and excessive file counts."""
    cfg_dir = _copy_valid_fixture(tmp_path)
    (cfg_dir / "empty.yaml").write_bytes(b"")
    with pytest.raises(ConfigValidationError, match="Empty YAML"):
        load_config(ConfigLoadRequest(config_dir=cfg_dir))

    (cfg_dir / "empty.yaml").unlink()
    (cfg_dir / "huge.yaml").write_bytes(b"a: 1\n" + b" " * (MAX_CONFIG_YAML_BYTES + 1))
    with pytest.raises(ConfigValidationError, match="exceeds"):
        load_config(ConfigLoadRequest(config_dir=cfg_dir))

    (cfg_dir / "huge.yaml").unlink()
    extra_dir = cfg_dir / "extra"
    extra_dir.mkdir()
    for idx in range(MAX_CONFIG_FILES + 1):
        (extra_dir / f"f_{idx:03d}.yaml").write_text("k: 1\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Too many YAML"):
        load_config(ConfigLoadRequest(config_dir=cfg_dir))


def test_config_load_request_strict_tuple_enforcement() -> None:
    """ConfigLoadRequest rejects list for overrides under strict Pydantic v2 mode."""
    with pytest.raises(ValidationError):
        ConfigLoadRequest.model_validate(
            {
                "config_dir": FIXTURES_DIR / "valid",
                "overrides": ["seed=1"],
            }
        )


@pytest.mark.parametrize(
    "bad_override",
    [
        "",
        "   ",
        "-badflag",
        "hydra.run.dir=/tmp",
        "+hydra.verbose=true",
        "++hydra/launcher=local",
        "~hydra",
        "project_name=${oc.env:PATH}",
        "x=" + ("a" * MAX_OVERRIDE_LENGTH),
        "seed=1\nfoo=2",
    ],
)
def test_cli_override_guardrails(bad_override: str) -> None:
    """Reject flag-like, Hydra-internal, interpolated, or oversized CLI overrides."""
    with pytest.raises(ConfigValidationError):
        load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR, overrides=(bad_override,)))


def test_override_count_bound() -> None:
    """ConfigLoadRequest and load_config both enforce MAX_CLI_OVERRIDES."""
    too_many = tuple(f"seed={i}" for i in range(MAX_CLI_OVERRIDES + 1))
    with pytest.raises(ValidationError):
        ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR, overrides=too_many)

    bypassed = ConfigLoadRequest.model_construct(
        config_dir=LIVE_CONFIG_DIR,
        config_name="config",
        overrides=too_many,
    )
    with pytest.raises(ConfigValidationError, match="Too many CLI overrides"):
        load_config(bypassed)


def test_samav_seed_env_resolver_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify oc.decode behavior for SAMAV_SEED edge cases and valid overrides."""
    monkeypatch.setenv("SAMAV_SEED", "1_000")
    cfg = load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))
    assert cfg.seed == 1000

    monkeypatch.setenv("SAMAV_SEED", str(MAX_SEED))
    cfg_max = load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))
    assert cfg_max.seed == MAX_SEED

    for invalid_seed in ("0x10", " 5", "true", "-1", str(MAX_SEED + 1)):
        monkeypatch.setenv("SAMAV_SEED", invalid_seed)
        with pytest.raises(ConfigValidationError):
            load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))


def test_samav_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify SAMAV_* env variables override live YAML defaults cleanly."""
    monkeypatch.setenv("SAMAV_PROJECT_NAME", "samav-env-test")
    monkeypatch.setenv("SAMAV_SEED", "777")
    monkeypatch.setenv("SAMAV_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("SAMAV_ROOT_DIR", str(tmp_path))
    monkeypatch.setenv("SAMAV_DATA_DIR", str(tmp_path / "custom_data"))
    monkeypatch.setenv("SAMAV_OUTPUT_DIR", str(tmp_path / "custom_out"))

    cfg = load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))
    assert cfg.project_name == "samav-env-test"
    assert cfg.seed == 777
    assert cfg.log_level == "WARNING"
    assert cfg.paths.root_dir == tmp_path
    assert cfg.paths.data_dir == tmp_path / "custom_data"
    assert cfg.paths.output_dir == tmp_path / "custom_out"


def test_env_example_parity_with_configs() -> None:
    """Assert exact 1-to-1 key parity between configs/*.yaml env tokens and .env.example."""
    config_env_vars: set[str] = {
        "SAMAV_GIT_SHA",
        "DEAP_USER",
        "DEAP_PASS",
        "SAMAV_RAW_S3_BUCKET",
        "SAMAV_RAW_KMS_KEY_ARN",
        "SAMAV_AWS_REGION",
    }
    for yaml_path in LIVE_CONFIG_DIR.rglob("*.yaml"):
        content = yaml_path.read_text(encoding="utf-8")
        config_env_vars.update(ENV_TOKEN_PATTERN.findall(content))

    env_example_vars: set[str] = set()
    for raw_line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, _ = line.partition("=")
        assert sep == "=", f"Malformed .env.example line: {raw_line!r}"
        env_example_vars.add(key.strip())

    assert env_example_vars == config_env_vars


def test_tracking_config_uri_and_tag_validation() -> None:
    """TrackingConfig enforces TLS/loopback URIs, zero credentials, and bounded tags."""
    for valid_uri in (
        "https://mlflow.internal.example.com",
        "http://127.0.0.1:5000",
        "http://localhost:5000",
        "http://[::1]:5000",
        "sqlite:///C:/tmp/mlflow.db",
        "file:///tmp/mlruns",
    ):
        cfg = TrackingConfig(
            env="dev",
            tracking_uri=valid_uri,
            experiment_name="samav-phase1",
            model_registry_alias=ENV_DEFAULT_ALIAS["dev"],
            http_request_timeout_seconds=30,
        )
        assert cfg.tracking_uri == valid_uri

    for bad_uri in (
        "http://mlflow.example.com:5000",
        "http://0.0.0.0:5000",
        "https:///missing-host",
        "https://user:secret@mlflow.example.com",
        "https://mlflow.example.com/with space",
        "https://mlflow.example.com/\x00bad",
        "ftp://mlflow.example.com",
        "file://",
        "sqlite://relative-bad",
    ):
        with pytest.raises(ValidationError):
            TrackingConfig(
                env="dev",
                tracking_uri=bad_uri,
                experiment_name="samav-phase1",
                model_registry_alias="candidate",
                http_request_timeout_seconds=30,
            )

    too_many_tags = {f"tag_{i}": "ok" for i in range(MAX_TRACKING_TAGS + 1)}
    with pytest.raises(ValidationError):
        TrackingConfig(
            env="dev",
            tracking_uri="http://127.0.0.1:5000",
            experiment_name="samav-phase1",
            model_registry_alias="candidate",
            http_request_timeout_seconds=30,
            default_tags=too_many_tags,
        )

    for bad_tags in (
        {"bad key": "val"},
        {"ok": "   "},
        {"ok": "bad\nval"},
        {"ok": "x" * 257},
    ):
        with pytest.raises(ValidationError):
            TrackingConfig(
                env="dev",
                tracking_uri="http://127.0.0.1:5000",
                experiment_name="samav-phase1",
                model_registry_alias="candidate",
                http_request_timeout_seconds=30,
                default_tags=bad_tags,
            )

    for bad_timeout in (True, 0, MAX_TRACKING_TIMEOUT_SECONDS + 1):
        with pytest.raises(ValidationError):
            TrackingConfig(
                env="dev",
                tracking_uri="http://127.0.0.1:5000",
                experiment_name="samav-phase1",
                model_registry_alias="candidate",
                http_request_timeout_seconds=bad_timeout,
            )


def test_tracking_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SAMAV_ENV and SAMAV_MLFLOW_* env variables override tracking YAML defaults."""
    monkeypatch.setenv("SAMAV_ENV", "qa")
    monkeypatch.setenv("SAMAV_MLFLOW_TRACKING_URI", "https://mlflow.qa.example.com")
    monkeypatch.setenv("SAMAV_MLFLOW_EXPERIMENT", "samav-qa")
    monkeypatch.setenv("SAMAV_MODEL_ALIAS", "staging")
    monkeypatch.setenv("SAMAV_MLFLOW_TIMEOUT_SEC", "45")

    cfg = load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))
    assert cfg.tracking is not None
    assert cfg.tracking.env == "qa"
    assert cfg.tracking.tracking_uri == "https://mlflow.qa.example.com"
    assert cfg.tracking.experiment_name == "samav-qa"
    assert cfg.tracking.model_registry_alias == "staging"
    assert cfg.tracking.http_request_timeout_seconds == 45

    for bad_timeout_env in ("true", "0", "301"):
        monkeypatch.setenv("SAMAV_MLFLOW_TIMEOUT_SEC", bad_timeout_env)
        with pytest.raises(ConfigValidationError):
            load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))


def test_splits_config_validation_and_invariants() -> None:
    """SplitsConfig enforces protocol uniqueness, fold bounds, lock TTL, and safe subdirs."""
    base_kwargs: dict[str, object] = {
        "seed": 42,
        "k_folds": 5,
        "loso_folds": 32,
        "lso_folds": None,
        "bi_disjoint_folds": 5,
        "bi_disjoint_mode": "diagonal",
        "protocols": ["loso", "lso", "bi_disjoint"],
        "splits_subdir": "splits",
        "synthetic_splits_subdir": "synthetic/splits",
        "require_both_classes": True,
        "max_split_parquet_bytes": 5_242_880,
        "max_manifest_bytes": 2_097_152,
        "max_audit_json_bytes": 2_097_152,
        "ui_heatmap_cache_entries": 32,
        "lock_timeout_seconds": 10,
        "stale_lock_ttl_seconds": 3600,
        "dvc_status_timeout_seconds": 15,
    }
    valid_cfg = SplitsConfig.model_validate(base_kwargs)
    assert valid_cfg.folds_for_protocol("loso") == 32
    assert valid_cfg.folds_for_protocol("lso") == 5
    assert valid_cfg.folds_for_protocol("bi_disjoint") == 5
    assert valid_cfg.folds_for_protocol("loso", override=4) == 4

    invalid_updates: list[dict[str, object]] = [
        {"k_folds": 2},
        {"k_folds": 65},
        {"k_folds": True},
        {"protocols": []},
        {"protocols": ["loso", "loso"]},
        {"stale_lock_ttl_seconds": 5, "lock_timeout_seconds": 10},
        {"splits_subdir": "/abs/path"},
        {"synthetic_splits_subdir": "splits"},
        {"splits_subdir": "../escape"},
    ]
    for patch in invalid_updates:
        with pytest.raises(ValidationError):
            SplitsConfig.model_validate({**base_kwargs, **patch})
