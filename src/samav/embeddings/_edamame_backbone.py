"""Audited pure-PyTorch UME EfficientNetContrastive backbone (zero ume-eda dependency).

Adapted from upstream ``PCC-Lab-USI/UME-eda-foundation-model`` /
``LeonardoAlchieri/ume-eda-foundation-model`` (MIT License, commit
``6ee5a174525487ef8824b35d250f93bd923c74b2``). Only the frozen encoder graph is
reproduced here so SHA-pinned ``model.safetensors`` weights can be loaded directly
via ``safetensors.torch.load_file`` without pulling ``ume-eda`` or remote code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from samav.config.schema import EmbeddingsConfig
from samav.errors import EmbeddingError

if TYPE_CHECKING:

    class _ModuleBase:
        """Typing stub avoiding mypy disallow_subclassing_any when torch stubs are absent."""

        training: bool

        def __init__(self) -> None: ...
        def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
        def eval(self) -> Any: ...
        def parameters(self) -> Any: ...
        def state_dict(self) -> dict[str, Any]: ...
        def to(self, *args: Any, **kwargs: Any) -> Any: ...
else:
    _ModuleBase = nn.Module


class _Swish(_ModuleBase):
    """Swish activation (x * sigmoid(x)) matching upstream UME exactly."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class _MBConv1D(_ModuleBase):
    """1D Mobile Inverted Bottleneck Convolution with Squeeze-and-Excitation."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
        se_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        se_channels = max(1, int(in_channels * se_ratio))

        self.expand_conv = nn.Conv1d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.expand_bn = nn.BatchNorm1d(hidden_dim)
        self.expand_activation = _Swish()

        self.depthwise_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=hidden_dim,
            bias=False,
        )
        self.depthwise_bn = nn.BatchNorm1d(hidden_dim)
        self.depthwise_activation = _Swish()

        self.se_pool = nn.AdaptiveAvgPool1d(1)
        self.se_conv1 = nn.Conv1d(hidden_dim, se_channels, kernel_size=1)
        self.se_activation = _Swish()
        self.se_conv2 = nn.Conv1d(se_channels, hidden_dim, kernel_size=1)
        self.se_sigmoid = nn.Sigmoid()

        self.project_conv = nn.Conv1d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.project_bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.use_skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.expand_activation(self.expand_bn(self.expand_conv(x)))
        out = self.depthwise_activation(self.depthwise_bn(self.depthwise_conv(out)))
        se = self.se_sigmoid(self.se_conv2(self.se_activation(self.se_conv1(self.se_pool(out)))))
        out = out * se
        out = self.dropout(self.project_bn(self.project_conv(out)))
        if self.use_skip:
            out = out + identity
        return cast(torch.Tensor, out)


class EfficientNetContrastive(_ModuleBase):
    """Frozen encoder-only UME architecture matching model.safetensors 1:1.

    Accepts channel-first input ``(B, in_channels, T)`` directly (unlike upstream
    ``forward_single``, which permutes ``(B, T, in_channels)`` -> ``(B, in_channels, T)``).
    """

    def __init__(
        self,
        *,
        in_channels: int,
        stem_channels: int,
        mbconv_channels: int,
        num_mbconv_blocks: int,
        head_channels: int,
        embedding_dim: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
        se_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim

        self.stem_conv = nn.Conv1d(
            in_channels,
            stem_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False,
        )
        self.stem_bn = nn.BatchNorm1d(stem_channels)
        self.stem_activation = _Swish()

        blocks: list[_MBConv1D] = []
        current_channels = stem_channels
        for idx in range(num_mbconv_blocks):
            out_channels = mbconv_channels if idx == 0 else current_channels
            # Upstream UME downsamples in block 0 only (so block 0 has use_skip=False).
            block_stride = stride if idx == 0 else 1
            blocks.append(
                _MBConv1D(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=block_stride,
                    expand_ratio=expand_ratio,
                    se_ratio=se_ratio,
                    dropout=dropout,
                )
            )
            current_channels = out_channels
        self.mbconv_blocks = nn.ModuleList(cast(list[nn.Module], blocks))

        self.head_conv = nn.Conv1d(current_channels, head_channels, kernel_size=1, bias=False)
        self.head_bn = nn.BatchNorm1d(head_channels)
        self.head_activation = _Swish()
        self.head_pool = nn.AdaptiveAvgPool1d(1)
        self.embedding = nn.Linear(head_channels, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode channel-first ``(B, in_channels, T)`` into ``(B, embedding_dim)``."""
        if x.ndim != 3:
            msg = f"Expected 3D input (B, C, T), got shape {tuple(x.shape)}"
            raise EmbeddingError(msg)
        if int(x.shape[1]) != self.in_channels:
            msg = f"Expected {self.in_channels} input channels, got {int(x.shape[1])}"
            raise EmbeddingError(msg)
        out = self.stem_activation(self.stem_bn(self.stem_conv(x)))
        for block in self.mbconv_blocks:
            out = block(out)
        out = self.head_activation(self.head_bn(self.head_conv(out)))
        out = self.head_pool(out).squeeze(-1)
        return cast(torch.Tensor, self.embedding(out))


def build_edamame_backbone(cfg: EmbeddingsConfig) -> EfficientNetContrastive:
    """Instantiate EfficientNetContrastive strictly from validated EmbeddingsConfig fields."""
    if (
        cfg.model_in_channels is None
        or cfg.model_stem_channels is None
        or cfg.model_embed_dim is None
        or cfg.model_depth is None
        or cfg.model_head_channels is None
        or cfg.model_kernel_size is None
        or cfg.model_stride is None
        or cfg.model_expand_ratio is None
        or cfg.model_se_ratio is None
        or cfg.model_dropout is None
    ):
        msg = "EfficientNetContrastive requires all UME architecture fields in EmbeddingsConfig"
        raise EmbeddingError(msg)
    return EfficientNetContrastive(
        in_channels=cfg.model_in_channels,
        stem_channels=cfg.model_stem_channels,
        mbconv_channels=cfg.model_embed_dim,
        num_mbconv_blocks=cfg.model_depth,
        head_channels=cfg.model_head_channels,
        embedding_dim=cfg.embedding_dim,
        kernel_size=cfg.model_kernel_size,
        stride=cfg.model_stride,
        expand_ratio=cfg.model_expand_ratio,
        se_ratio=cfg.model_se_ratio,
        dropout=cfg.model_dropout,
    )
