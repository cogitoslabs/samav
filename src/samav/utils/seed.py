"""Global deterministic seeding helpers for Python, NumPy, and optional PyTorch."""

import importlib
import importlib.util
import os
import random
import sys
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import MAX_SEED, MIN_SEED
from samav.errors import SeedValidationError


@runtime_checkable
class _TorchCudnnProtocol(Protocol):
    deterministic: bool
    benchmark: bool


@runtime_checkable
class _TorchBackendsProtocol(Protocol):
    cudnn: _TorchCudnnProtocol


@runtime_checkable
class _TorchCudaProtocol(Protocol):
    def is_available(self) -> bool: ...

    def manual_seed_all(self, seed: int) -> object: ...


@runtime_checkable
class _TorchModuleProtocol(Protocol):
    cuda: _TorchCudaProtocol
    backends: _TorchBackendsProtocol

    def manual_seed(self, seed: int) -> object: ...


class SeedReport(BaseModel):
    """Structured summary of RNG subsystems initialized by ``set_global_seed``."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    python_hash_seed: str
    numpy_seeded: bool
    torch_seeded: bool
    cuda_seeded: bool


def _validate_seed(seed: object) -> int:
    """Ensure seed is a non-boolean int within [MIN_SEED, MAX_SEED]."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        msg = f"Seed must be an int (not {type(seed).__name__})"
        raise SeedValidationError(msg)
    if seed < MIN_SEED or seed > MAX_SEED:
        msg = f"Seed {seed} out of valid range [{MIN_SEED}, {MAX_SEED}]"
        raise SeedValidationError(msg)
    return seed


def _resolve_torch_module() -> _TorchModuleProtocol | None:
    """Return an optional torch-compatible module without requiring torch at install time."""
    module: object | None = sys.modules.get("torch")
    if module is None:
        if importlib.util.find_spec("torch") is None:
            return None
        module = importlib.import_module("torch")

    if isinstance(module, _TorchModuleProtocol):
        return module
    return None


def set_global_seed(seed: int) -> SeedReport:
    """Seed stdlib random, PYTHONHASHSEED (for child processes), NumPy, and optional torch."""
    validated_seed = _validate_seed(seed)

    # CPython reads PYTHONHASHSEED at interpreter startup; setting it here propagates to workers.
    hash_seed_str = str(validated_seed)
    os.environ["PYTHONHASHSEED"] = hash_seed_str
    random.seed(validated_seed)
    np.random.seed(validated_seed)

    torch_seeded = False
    cuda_seeded = False
    torch_mod = _resolve_torch_module()
    if torch_mod is not None:
        torch_mod.manual_seed(validated_seed)
        torch_seeded = True
        if isinstance(torch_mod.cuda, _TorchCudaProtocol) and torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(validated_seed)
            if isinstance(torch_mod.backends, _TorchBackendsProtocol) and isinstance(
                torch_mod.backends.cudnn, _TorchCudnnProtocol
            ):
                torch_mod.backends.cudnn.deterministic = True
                torch_mod.backends.cudnn.benchmark = False
            cuda_seeded = True

    return SeedReport(
        seed=validated_seed,
        python_hash_seed=hash_seed_str,
        numpy_seeded=True,
        torch_seeded=torch_seeded,
        cuda_seeded=cuda_seeded,
    )


def create_numpy_rng(seed: int) -> np.random.Generator:
    """Create an isolated NumPy Generator seeded from a validated integer seed."""
    validated_seed = _validate_seed(seed)
    return np.random.default_rng(validated_seed)
