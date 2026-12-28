"""Lazy-torch TeacherFusionNet architecture and pickle-free safetensors.torch I/O."""

import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import Tensor, nn

from samav.config.schema import Modality
from samav.errors import TeacherError
from samav.teacher._safetensors_io import (
    expected_checkpoint_tensor_shapes,
    inspect_safetensors_header,
)

if TYPE_CHECKING:

    class _ModuleBase:
        """Typing stub avoiding mypy disallow_subclassing_any when torch stubs are absent."""

        training: bool

        def __init__(self) -> None: ...
        def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
        def eval(self) -> Any: ...
        def train(self, mode: bool = True) -> Any: ...
        def parameters(self) -> Any: ...
        def state_dict(self) -> dict[str, Any]: ...
        def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> Any: ...
        def to(self, *args: Any, **kwargs: Any) -> Any: ...
else:
    _ModuleBase = nn.Module


class TeacherFusionNet(_ModuleBase):
    """Compact modality-list fusion teacher producing shared latent L_T and dual heads."""

    def __init__(
        self,
        *,
        modalities: tuple[Modality, ...],
        modality_dims: Mapping[Modality, int],
        proj_dim: int,
        latent_dim: int,
        dropout: float,
        max_param_count: int,
    ) -> None:
        super().__init__()
        if not modalities:
            msg = "TeacherFusionNet requires at least one modality"
            raise TeacherError(msg)
        self.modalities = modalities
        self.modality_dims = {m: int(modality_dims[m]) for m in modalities}
        self.proj_dim = proj_dim
        self.latent_dim = latent_dim

        self.projectors = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.Linear(self.modality_dims[modality], proj_dim),
                    nn.LayerNorm(proj_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for modality in modalities
            }
        )
        fused_in = len(modalities) * proj_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_in, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.head_valence = nn.Linear(latent_dim, 1)
        self.head_arousal = nn.Linear(latent_dim, 1)

        total_params = self.param_count()
        if total_params > max_param_count:
            msg = (
                f"TeacherFusionNet parameter count ({total_params:,}) exceeds "
                f"max_param_count ({max_param_count:,})"
            )
            raise TeacherError(msg)

    def param_count(self) -> int:
        """Return exact total trainable parameter count."""
        return sum(int(p.numel()) for p in self.parameters())

    def forward(self, inputs: Mapping[Modality, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Project each modality, fuse into shared L_T, and emit Valence/Arousal logits."""
        projected = [self.projectors[modality](inputs[modality]) for modality in self.modalities]
        concat = torch.cat(projected, dim=-1)
        lt: Tensor = self.fusion(concat)
        logit_valence: Tensor = self.head_valence(lt).squeeze(-1)
        logit_arousal: Tensor = self.head_arousal(lt).squeeze(-1)
        return lt, logit_valence, logit_arousal


def save_teacher_checkpoint(
    model: TeacherFusionNet,
    path: Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically persist contiguous float32 CPU state_dict via safetensors.torch."""
    if path.is_symlink() or path.parent.is_symlink():
        msg = f"Refusing symlink checkpoint path: {path}"
        raise TeacherError(msg)
    cpu_state: dict[str, Tensor] = {}
    for key, tensor in model.state_dict().items():
        t32 = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(t32).all()):
            msg = f"Refusing to save non-finite tensor {key!r} to {path}"
            raise TeacherError(msg)
        cpu_state[key] = t32

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    clean_meta = {str(k): str(v) for k, v in sorted(metadata.items())} if metadata else None
    try:
        safetensors_save_file(cpu_state, str(tmp_path), metadata=clean_meta)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def load_teacher_checkpoint(
    model: TeacherFusionNet,
    path: Path,
    *,
    max_bytes: int,
) -> TeacherFusionNet:
    """Validate safetensors header & shapes, then reload state_dict strictly via safetensors."""
    expected_shapes = expected_checkpoint_tensor_shapes(
        model.modalities,
        model.modality_dims,
        proj_dim=model.proj_dim,
        latent_dim=model.latent_dim,
    )
    inspect_safetensors_header(path, max_bytes=max_bytes, expected_shapes=expected_shapes)
    state = safetensors_load_file(str(path), device="cpu")
    model.load_state_dict(state, strict=True)
    return model
