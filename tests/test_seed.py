"""Offline tests for deterministic seeding and provenance helpers."""

import os
import random
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from omegaconf import OmegaConf

import samav.utils.provenance as provenance_mod
from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import (
    MAX_CONFIG_DEPTH,
    MAX_SEED,
    ExperimentConfig,
    PathsConfig,
    SamavConfig,
)
from samav.errors import ProvenanceError, SeedValidationError
from samav.utils.provenance import UNKNOWN_GIT_SHA, get_git_sha, hash_config
from samav.utils.seed import create_numpy_rng, set_global_seed

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "configs"


def _sample_mapping(data_dir: object = "./data") -> dict[str, object]:
    """Return a valid raw configuration mapping matching the valid fixture."""
    return {
        "project_name": "samav-fixture",
        "schema_version": "1.0",
        "seed": 101,
        "log_level": "DEBUG",
        "paths": {
            "root_dir": ".",
            "data_dir": data_dir,
            "output_dir": "./outputs",
        },
        "experiment": {
            "name": "smoke-fixture",
            "phase": "phase1",
            "release": "R1.1",
            "description": "Offline valid fixture experiment",
            "dry_run_check": True,
        },
    }


def test_set_global_seed_reproducibility_and_distinctness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated set_global_seed calls yield identical stdlib and NumPy sequences."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)

    report_1 = set_global_seed(12345)
    py_seq_1 = [random.randint(0, 10_000) for _ in range(5)]
    np_arr_1 = np.random.random(6)

    report_2 = set_global_seed(12345)
    py_seq_2 = [random.randint(0, 10_000) for _ in range(5)]
    np_arr_2 = np.random.random(6)

    assert report_1 == report_2
    assert report_1.seed == 12345
    assert report_1.python_hash_seed == "12345"
    assert os.environ["PYTHONHASHSEED"] == "12345"
    assert report_1.numpy_seeded is True
    assert report_1.torch_seeded is False
    assert report_1.cuda_seeded is False
    assert py_seq_1 == py_seq_2
    assert np.array_equal(np_arr_1, np_arr_2)

    set_global_seed(999)
    np_arr_other = np.random.random(6)
    assert not np.array_equal(np_arr_1, np_arr_other)


def test_create_numpy_rng_determinism() -> None:
    """create_numpy_rng produces deterministic independent streams."""
    rng_a = create_numpy_rng(42)
    rng_b = create_numpy_rng(42)
    rng_c = create_numpy_rng(43)
    assert np.array_equal(rng_a.normal(size=8), rng_b.normal(size=8))
    assert not np.array_equal(rng_a.normal(size=8), rng_c.normal(size=8))


def test_set_global_seed_mocked_torch_cpu_and_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked torch module triggers CPU and CUDA deterministic seeding hooks."""
    calls: list[tuple[str, int]] = []
    fake_cudnn = SimpleNamespace(deterministic=False, benchmark=True)
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        manual_seed_all=lambda seed: calls.append(("cuda", seed)),
    )
    fake_torch = SimpleNamespace(
        manual_seed=lambda seed: calls.append(("cpu", seed)),
        cuda=fake_cuda,
        backends=SimpleNamespace(cudnn=fake_cudnn),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    report = set_global_seed(2026)
    assert report.torch_seeded is True
    assert report.cuda_seeded is True
    assert calls == [("cpu", 2026), ("cuda", 2026)]
    assert fake_cudnn.deterministic is True
    assert fake_cudnn.benchmark is False

    cpu_calls: list[int] = []
    cpu_only_torch = SimpleNamespace(
        manual_seed=lambda seed: cpu_calls.append(seed),
        cuda=SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda _seed: None),
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)),
    )
    monkeypatch.setitem(sys.modules, "torch", cpu_only_torch)
    cpu_report = set_global_seed(2027)
    assert cpu_report.torch_seeded is True
    assert cpu_report.cuda_seeded is False
    assert cpu_calls == [2027]


@pytest.mark.parametrize(
    "bad_seed",
    [True, False, -1, MAX_SEED + 1, 1.5, "42", None],
)
def test_seed_validation_rejects_invalid_inputs(bad_seed: object) -> None:
    """Both set_global_seed and create_numpy_rng reject booleans, non-ints, and out-of-range."""
    with pytest.raises(SeedValidationError):
        set_global_seed(cast(int, bad_seed))
    with pytest.raises(SeedValidationError):
        create_numpy_rng(cast(int, bad_seed))


def test_hash_config_canonical_across_entry_types_and_key_order() -> None:
    """hash_config yields identical SHA-256 digests across SamavConfig, DictConfig, and Mapping."""
    samav_cfg = load_config(ConfigLoadRequest(config_dir=FIXTURES_DIR / "valid"))
    mapping_dot_slash = _sample_mapping("./data")
    mapping_reordered = {
        "experiment": mapping_dot_slash["experiment"],
        "log_level": mapping_dot_slash["log_level"],
        "paths": {
            "output_dir": "outputs",
            "data_dir": Path("data"),
            "root_dir": ".",
        },
        "seed": 101,
        "schema_version": "1.0",
        "project_name": "samav-fixture",
    }
    dict_cfg = OmegaConf.create(mapping_dot_slash)

    digest_model = hash_config(samav_cfg)
    digest_dict = hash_config(dict_cfg)
    digest_map = hash_config(mapping_dot_slash)
    digest_reordered = hash_config(mapping_reordered)

    assert len(digest_model) == 64
    assert digest_model == digest_dict == digest_map == digest_reordered


def test_hash_config_cross_platform_path_canonicalization() -> None:
    """PureWindowsPath and PurePosixPath produce identical canonical digests."""
    win_val = provenance_mod._canonicalize_value({"p": PureWindowsPath("data\\raw\\deap")})
    posix_val = provenance_mod._canonicalize_value({"p": PurePosixPath("data/raw/deap")})
    assert win_val == posix_val == {"p": "data/raw/deap"}


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), b"bytes", {1, 2}, object()],
)
def test_hash_config_rejects_non_json_and_non_finite_values(bad_value: object) -> None:
    """Canonicalizer rejects NaN, Inf, bytes, sets, and arbitrary objects with ProvenanceError."""
    with pytest.raises(ProvenanceError):
        provenance_mod._canonicalize_value({"bad": bad_value})

    constructed = SamavConfig.model_construct(
        project_name="samav",
        schema_version="1.0",
        seed=42,
        log_level="INFO",
        paths=cast(PathsConfig, {"bad": bad_value}),
        experiment=cast(ExperimentConfig, {}),
    )
    with (
        pytest.warns(UserWarning, match="PydanticSerializationUnexpectedValue"),
        pytest.raises(ProvenanceError),
    ):
        hash_config(constructed)
    with pytest.raises(ProvenanceError):
        hash_config({"bad": bad_value})


def test_hash_config_rejects_excessive_nesting_depth() -> None:
    """Mappings nested deeper than MAX_CONFIG_DEPTH raise ProvenanceError."""
    deep: dict[str, object] = {"leaf": 1}
    for _ in range(MAX_CONFIG_DEPTH + 2):
        deep = {"nested": deep}

    with pytest.raises(ProvenanceError, match="depth"):
        hash_config(deep)


@pytest.mark.parametrize("bad_root", [None, "str", 123, [1, 2], True])
def test_hash_config_rejects_non_mapping_roots_and_unresolved_dictconfig(
    bad_root: object,
) -> None:
    """hash_config rejects non-mapping roots, non-str keys, and unresolved DictConfig."""
    with pytest.raises(ProvenanceError):
        hash_config(cast(dict[str, object], bad_root))

    with pytest.raises(ProvenanceError, match="Mapping keys must be str"):
        provenance_mod._canonicalize_value({1: "a"})

    unresolved_cfg = OmegaConf.create({"seed": "???"})
    with pytest.raises(ProvenanceError, match="DictConfig"):
        hash_config(unresolved_cfg)


def test_get_git_sha_env_precedence_and_validation() -> None:
    """SAMAV_GIT_SHA takes precedence over GITHUB_SHA and rejects malformed SHAs."""
    full_sha = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678"
    other_sha = "1111111222222333333444444555555666666777"

    assert get_git_sha(env={"SAMAV_GIT_SHA": full_sha, "GITHUB_SHA": other_sha}) == full_sha.lower()
    assert get_git_sha(env={"SAMAV_GIT_SHA": "  ", "GITHUB_SHA": other_sha}, short=True) == (
        "1111111"
    )

    with pytest.raises(ProvenanceError):
        get_git_sha(env={"SAMAV_GIT_SHA": "not-a-sha!"})
    with pytest.raises(ProvenanceError):
        get_git_sha(env={"GITHUB_SHA": "abc"})


def test_get_git_sha_real_git_repo_and_cwd_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_git_sha reads repo_path via git CLI while ignoring unrelated cwd repos."""
    if shutil.which("git") is None:
        pytest.skip("git CLI not available in current runtime environment")

    unrelated_repo = tmp_path / "other_repo"
    unrelated_repo.mkdir()
    subprocess.run(["git", "init"], cwd=unrelated_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=unrelated_repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Tester"],
        cwd=unrelated_repo,
        check=True,
        capture_output=True,
    )
    (unrelated_repo / "file.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "file.txt"], cwd=unrelated_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=unrelated_repo,
        check=True,
        capture_output=True,
    )

    monkeypatch.chdir(unrelated_repo)
    fake_pkg_dir = tmp_path / "site-packages" / "samav" / "utils"
    fake_pkg_dir.mkdir(parents=True)
    fake_file = fake_pkg_dir / "provenance.py"
    fake_file.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(provenance_mod, "__file__", str(fake_file))

    assert get_git_sha(env={}) == UNKNOWN_GIT_SHA

    repo_sha = get_git_sha(repo_path=unrelated_repo, env={})
    assert len(repo_sha) == 40
    assert get_git_sha(repo_path=unrelated_repo, short=True, env={}) == repo_sha[:7]


def test_get_git_sha_fallbacks_without_git_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_git_sha handles non-git installs, bad timeouts, and git failures without git CLI."""
    fake_cwd_repo = tmp_path / "cwd_repo"
    fake_cwd_repo.mkdir()
    (fake_cwd_repo / ".git").mkdir()
    monkeypatch.chdir(fake_cwd_repo)

    fake_pkg_dir = tmp_path / "site-packages" / "samav" / "utils"
    fake_pkg_dir.mkdir(parents=True)
    fake_file = fake_pkg_dir / "provenance.py"
    fake_file.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(provenance_mod, "__file__", str(fake_file))

    assert get_git_sha(env={}) == UNKNOWN_GIT_SHA
    assert get_git_sha(repo_path=tmp_path / "does_not_exist", env={}) == UNKNOWN_GIT_SHA

    invalid_timeouts = (
        0.0,
        -1.0,
        cast(float, True),
        float("nan"),
        float("inf"),
        float("-inf"),
    )
    for bad_timeout in invalid_timeouts:
        with pytest.raises(ProvenanceError, match="timeout_seconds"):
            get_git_sha(env={}, timeout_seconds=bad_timeout)

    def _raise_not_found(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(subprocess, "run", _raise_not_found)
    assert get_git_sha(repo_path=fake_cwd_repo, env={}) == UNKNOWN_GIT_SHA

    def _raise_timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["git", "rev-parse", "HEAD"], timeout=5.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert get_git_sha(repo_path=fake_cwd_repo, env={}) == UNKNOWN_GIT_SHA
