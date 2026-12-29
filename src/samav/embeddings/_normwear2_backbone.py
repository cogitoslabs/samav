"""Audited pure-PyTorch NormWear-2 encoder backbone (zero transformers dependency).

Adapted from upstream ``mosaic-laboratory/normwear2`` (Apache-2.0 License, commit
``3d1281c9994140056edfbbdedab57f2e6493dfaa``). Only the frozen encoder graph is
reproduced here so SHA-pinned ``model.safetensors`` weights can be loaded directly
via ``safetensors.torch.load_file`` without ``transformers`` or remote code execution.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from samav.config.schema import EmbeddingsConfig
from samav.errors import EmbeddingError

# Checkpoint-pinned invariants of mosaic-laboratory/normwear2 (3d1281c9...).
_NORM_EPS: Final[float] = 1e-6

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
        def register_buffer(
            self,
            name: str,
            tensor: Any,
            persistent: bool = True,
        ) -> None: ...
        def register_parameter(self, name: str, param: Any) -> None: ...
else:
    _ModuleBase = nn.Module


class _TimeAbsolutePositionalEncoding(_ModuleBase):
    """Time Absolute Position Encoding (tAPE) matching upstream NormWear-2 keys."""

    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int, *, trainable: bool) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.trainable = trainable

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term * (d_model / max_len))
        pe[:, 1::2] = torch.cos(position * div_term * (d_model / max_len))
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

        if trainable:
            self.trainable_pe: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, max_len, d_model, dtype=torch.float32)
            )
        else:
            self.register_parameter("trainable_pe", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = int(x.size(1))
        if seq_len > self.max_len:
            msg = f"Input patch length ({seq_len}) exceeds model_max_in_length ({self.max_len})"
            raise EmbeddingError(msg)
        pos = self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)
        if self.trainable_pe is not None:
            pos = pos + self.trainable_pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)
        return x + pos


class _SwiGLUMlp(_ModuleBase):
    """SwiGLU feed-forward network matching upstream ``fc1``/``fc2``/``fc3`` keys."""

    def __init__(self, dim: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc3 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc3(F.silu(self.fc1(x)) * self.fc2(x)))


class _MultiHeadAttention(_ModuleBase):
    """Multi-head self-attention via PyTorch SDPA (optional causal mask)."""

    def __init__(self, dim: int, num_heads: int, *, use_causal: bool) -> None:
        super().__init__()
        if dim % num_heads != 0:
            msg = f"embed_dim ({dim}) must be divisible by num_heads ({num_heads})"
            raise EmbeddingError(msg)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_causal = use_causal
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.use_causal)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, channels)
        return cast(torch.Tensor, self.proj(out))


class _TransformerBlock(_ModuleBase):
    """Pre-norm Transformer block matching upstream NormWear-2 parameter names."""

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        norm_cls: type[nn.RMSNorm] | type[nn.LayerNorm],
        use_causal: bool,
    ) -> None:
        super().__init__()
        self.norm1 = norm_cls(dim, eps=_NORM_EPS)
        self.attn = _MultiHeadAttention(dim, num_heads, use_causal=use_causal)
        self.norm2 = norm_cls(dim, eps=_NORM_EPS)
        self.mlp = _SwiGLUMlp(dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _NormWear2EncoderLayer(_ModuleBase):
    """Variate-wise causal encoder (RMSNorm) + optional cross-variate fusion (LayerNorm)."""

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        use_causal: bool,
        enable_fusion: bool,
        token_level_fuse: bool,
    ) -> None:
        super().__init__()
        self.token_level_fuse = token_level_fuse
        self.variate_encoder = _TransformerBlock(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            norm_cls=nn.RMSNorm,
            use_causal=use_causal,
        )
        # Upstream EncoderLayer omits norm_layer for cls_fusion -> defaults to nn.LayerNorm.
        self.cls_fusion: _TransformerBlock | None = (
            _TransformerBlock(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                norm_cls=nn.LayerNorm,
                use_causal=False,
            )
            if enable_fusion
            else None
        )

    def forward(self, x: torch.Tensor, nvar: int) -> torch.Tensor:
        x = self.variate_encoder(x)
        if self.cls_fusion is None:
            return x
        if self.token_level_fuse:
            bn, n_patches, dim = x.shape
            batch_size = bn // nvar
            fused = x.view(batch_size, nvar, n_patches, dim).permute(0, 2, 1, 3)
            fused = fused.reshape(batch_size * n_patches, nvar, dim)
            fused = cast(torch.Tensor, self.cls_fusion(fused))
            return (
                fused.view(batch_size, n_patches, nvar, dim)
                .permute(0, 2, 1, 3)
                .reshape(bn, n_patches, dim)
            )
        return cast(torch.Tensor, self.cls_fusion(x))


class NormWear2Backbone(_ModuleBase):
    """Frozen encoder-only NormWear-2 architecture matching model.safetensors 1:1."""

    def __init__(
        self,
        *,
        patch_size: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        fuse_freq: int,
        max_in_length: int,
        trainable_pe: bool,
        token_level_fuse: bool,
        use_causal: bool,
        use_cls: bool,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.max_in_length = max_in_length
        self.use_cls = use_cls

        self.patch_embed = nn.Sequential(
            nn.Conv1d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        )
        self.pos_embed = _TimeAbsolutePositionalEncoding(
            d_model=embed_dim,
            max_len=max_in_length,
            trainable=trainable_pe,
        )
        if use_cls:
            self.cls_token: nn.Parameter | None = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.register_parameter("cls_token", None)

        layers: list[_NormWear2EncoderLayer] = []
        for idx in range(depth):
            curr_layer = depth if idx == depth - 1 else idx
            layers.append(
                _NormWear2EncoderLayer(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_causal=use_causal,
                    enable_fusion=(curr_layer % fuse_freq == 0),
                    token_level_fuse=token_level_fuse,
                )
            )
        self.encoder_blocks = nn.ModuleList(cast(list[nn.Module], layers))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (B, nvar, L) into patch-level features (B, nvar, P, embed_dim)."""
        if x.ndim != 3:
            msg = f"Expected 3D input (B, nvar, L), got shape {tuple(x.shape)}"
            raise EmbeddingError(msg)
        batch_size, nvar, seq_len = x.shape
        if seq_len % self.patch_size != 0:
            msg = f"Input length ({seq_len}) must be divisible by patch_size ({self.patch_size})"
            raise EmbeddingError(msg)
        n_patches = seq_len // self.patch_size
        if n_patches <= 0 or n_patches > self.max_in_length:
            msg = f"Patch count ({n_patches}) out of valid range [1, {self.max_in_length}]"
            raise EmbeddingError(msg)

        flat = x.reshape(batch_size * nvar, 1, seq_len)
        tokens = self.patch_embed(flat).transpose(1, 2)  # (B * nvar, P, E)
        tokens = self.pos_embed(tokens)
        if self.cls_token is not None:
            cls_tok = self.cls_token.expand(batch_size * nvar, -1, -1).to(
                dtype=tokens.dtype, device=tokens.device
            )
            tokens = torch.cat([cls_tok, tokens], dim=1)
        for layer in self.encoder_blocks:
            tokens = layer(tokens, nvar)
        if self.cls_token is not None:
            tokens = tokens[:, 1:, :]
        return cast(torch.Tensor, tokens.view(batch_size, nvar, n_patches, self.embed_dim))


def build_normwear2_backbone(cfg: EmbeddingsConfig) -> NormWear2Backbone:
    """Instantiate NormWear2Backbone strictly from validated EmbeddingsConfig fields."""
    if (
        cfg.model_embed_dim is None
        or cfg.model_depth is None
        or cfg.model_num_heads is None
        or cfg.model_mlp_ratio is None
        or cfg.model_fuse_freq is None
        or cfg.model_max_in_length is None
        or cfg.model_trainable_pe is None
        or cfg.model_token_level_fuse is None
        or cfg.model_use_causal is None
        or cfg.model_use_cls is None
    ):
        msg = "NormWear2Backbone requires all model_* hyperparameters in EmbeddingsConfig"
        raise EmbeddingError(msg)
    return NormWear2Backbone(
        patch_size=cfg.patch_size,
        embed_dim=cfg.model_embed_dim,
        depth=cfg.model_depth,
        num_heads=cfg.model_num_heads,
        mlp_ratio=cfg.model_mlp_ratio,
        fuse_freq=cfg.model_fuse_freq,
        max_in_length=cfg.model_max_in_length,
        trainable_pe=cfg.model_trainable_pe,
        token_level_fuse=cfg.model_token_level_fuse,
        use_causal=cfg.model_use_causal,
        use_cls=cfg.model_use_cls,
    )
