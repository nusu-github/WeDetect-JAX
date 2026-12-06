"""Configuration dataclasses and model presets for WeDetect-Ref (Qwen3-VL + RoIAlign).

Canonical import path: ``wedetect_jax.ref``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp

from wedetect_jax.types import Precision

if TYPE_CHECKING:
    from jax.typing import DTypeLike

type DtypeArg = DTypeLike | Precision


def _normalize_dtype(value: DtypeArg) -> jnp.dtype:
    """Normalize a Precision enum or JAX dtype-like value into a canonical ``jnp.dtype``."""
    if isinstance(value, Precision):
        return value.to_dtype()
    return jnp.dtype(value)


@dataclass(frozen=True, slots=True)
class Qwen3VLVisionConfig:
    """Configuration for :class:`Qwen3VLVisionModel`.

    Matches the HuggingFace ``Qwen3VLVisionConfig`` used by WeDetect-Ref-2B and
    WeDetect-Ref-4B (24-layer ViT, 1024 hidden dim, 16 heads, patch size 16,
    spatial merge 2, DeepStack layers ``(5, 11, 17)``).

    Attributes:
        depth: Number of Vision Transformer blocks.
        hidden_size: Hidden width of patch embeddings and ViT blocks.
        intermediate_size: Hidden width of the ViT MLP feed-forward layer.
        num_heads: Number of multi-head self-attention heads.
        in_channels: Number of input RGB channels.
        patch_size: Spatial patch height and width in pixels.
        spatial_merge_size: Patch-merger spatial downsampling factor per axis.
        temporal_patch_size: Temporal tubelet size for 3D patch projection.
        out_hidden_size: Output projection width matching the LLM hidden size.
        num_position_embeddings: Learned 2D position table length (must be a perfect square).
        deepstack_visual_indexes: 0-based ViT block indices tapped for DeepStack features.
        hidden_act: ViT MLP activation (``"gelu_pytorch_tanh"`` or ``"gelu"``).
        layer_norm_eps: Epsilon for ViT LayerNorm layers (``1e-6`` in Qwen3-VL).
        rope_theta: Base frequency for axial 2D rotary embeddings (``10000.0``).
        initializer_range: Standard deviation for truncated normal weight init.
        remat: Whether to checkpoint each ViT block activation during training.
        dtype: Compute dtype for activations and matrix multiplications.
        param_dtype: Storage dtype for learnable parameters.
    """

    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: tuple[int, ...] = (5, 11, 17)
    hidden_act: str = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    initializer_range: float = 0.02
    remat: bool = False
    dtype: DtypeArg = jnp.float32
    param_dtype: DtypeArg = jnp.float32

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _normalize_dtype(self.dtype))
        object.__setattr__(self, "param_dtype", _normalize_dtype(self.param_dtype))
        object.__setattr__(self, "deepstack_visual_indexes", tuple(self.deepstack_visual_indexes))
        if self.depth <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            msg = "depth, hidden_size, and intermediate_size must be positive."
            raise ValueError(msg)
        if self.num_heads <= 0 or self.hidden_size % self.num_heads != 0:
            msg = (
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_heads ({self.num_heads})."
            )
            raise ValueError(msg)
        head_dim = self.hidden_size // self.num_heads
        if head_dim % 4 != 0:
            msg = f"Vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE."
            raise ValueError(msg)
        if self.patch_size <= 0 or self.spatial_merge_size <= 0 or self.temporal_patch_size <= 0:
            msg = "patch_size, spatial_merge_size, and temporal_patch_size must be positive."
            raise ValueError(msg)
        side = math.isqrt(self.num_position_embeddings)
        if side * side != self.num_position_embeddings or side <= 0:
            msg = (
                f"num_position_embeddings ({self.num_position_embeddings}) must be a positive "
                "perfect square."
            )
            raise ValueError(msg)
        if any(idx < 0 or idx >= self.depth for idx in self.deepstack_visual_indexes):
            msg = (
                f"deepstack_visual_indexes {self.deepstack_visual_indexes} must be within "
                f"[0, {self.depth - 1}]."
            )
            raise ValueError(msg)
        if self.hidden_act not in {"gelu_pytorch_tanh", "gelu"}:
            msg = f"Unsupported vision hidden_act {self.hidden_act!r}."
            raise ValueError(msg)

    @property
    def head_dim(self) -> int:
        """Per-head attention width."""
        return self.hidden_size // self.num_heads

    @property
    def num_grid_per_side(self) -> int:
        """Side length of the square learned 2D position-embedding grid."""
        return math.isqrt(self.num_position_embeddings)

    @property
    def spatial_merge_unit(self) -> int:
        """Number of patches merged into one LLM visual token."""
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def patch_stride(self) -> int:
        """Effective pixel stride per merged LLM visual token."""
        return self.patch_size * self.spatial_merge_size


@dataclass(frozen=True, slots=True)
class Qwen3VLTextConfig:
    """Configuration for :class:`Qwen3VLTextModel`.

    Matches Qwen3-VL's GQA decoder with per-head QK-RMSNorm, SwiGLU MLP,
    3D interleaved M-RoPE, and DeepStack visual feature injection.

    Note that Qwen3-VL-4B sets ``head_dim=128`` independently of
    ``hidden_size // num_attention_heads`` (``2560 // 32 = 80``), so ``head_dim``
    is an explicit field rather than derived.

    Attributes:
        vocab_size: Token vocabulary size (``151936`` for Qwen3-VL).
        hidden_size: Transformer residual stream width ``D``.
        intermediate_size: SwiGLU MLP hidden width.
        num_hidden_layers: Number of decoder layers.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads for GQA.
        head_dim: Width of each attention head (``128`` for both 2B and 4B).
        hidden_act: Feed-forward gate activation (``"silu"``).
        max_position_embeddings: Maximum nominal sequence length.
        rms_norm_eps: Epsilon for all RMSNorm layers (``1e-6``).
        rope_theta: RoPE base frequency (``5_000_000.0`` in WeDetect-Ref).
        mrope_section: ``(T, H, W)`` frequency counts summing to ``head_dim // 2``.
        mrope_interleaved: Whether to interleave ``(T, H, W)`` frequencies (``True`` in Qwen3-VL).
        attention_bias: Whether Q/K/V/O projections include bias terms (``False`` in Qwen3-VL).
        initializer_range: Standard deviation for weight initialization.
        tie_word_embeddings: Whether ``lm_head`` conceptually ties to ``embed_tokens``.
        remat: Whether to checkpoint each decoder layer activation during training.
        dtype: Compute dtype for activations and matrix multiplications.
        param_dtype: Storage dtype for learnable parameters.
    """

    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    mrope_interleaved: bool = True
    attention_bias: bool = False
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    remat: bool = False
    dtype: DtypeArg = jnp.float32
    param_dtype: DtypeArg = jnp.float32

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _normalize_dtype(self.dtype))
        object.__setattr__(self, "param_dtype", _normalize_dtype(self.param_dtype))
        if len(self.mrope_section) != 3:
            msg = f"mrope_section must have 3 elements (T, H, W), got {self.mrope_section}."
            raise ValueError(msg)
        object.__setattr__(
            self,
            "mrope_section",
            (self.mrope_section[0], self.mrope_section[1], self.mrope_section[2]),
        )
        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            msg = "vocab_size, hidden_size, and intermediate_size must be positive."
            raise ValueError(msg)
        if self.num_hidden_layers <= 0 or self.num_attention_heads <= 0 or self.head_dim <= 0:
            msg = "num_hidden_layers, num_attention_heads, and head_dim must be positive."
            raise ValueError(msg)
        if (
            self.num_key_value_heads <= 0
            or self.num_attention_heads % self.num_key_value_heads != 0
        ):
            msg = (
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
            raise ValueError(msg)
        if self.head_dim % 2 != 0:
            msg = f"head_dim ({self.head_dim}) must be even for RoPE."
            raise ValueError(msg)
        half_dim = self.head_dim // 2
        if sum(self.mrope_section) != half_dim:
            msg = (
                f"sum(mrope_section) ({sum(self.mrope_section)}) must equal "
                f"head_dim // 2 ({half_dim})."
            )
            raise ValueError(msg)
        if self.mrope_interleaved:
            _, h_sec, w_sec = self.mrope_section
            if h_sec * 3 > half_dim or w_sec * 3 > half_dim:
                msg = (
                    f"For interleaved M-RoPE, 3 * H ({h_sec * 3}) and 3 * W ({w_sec * 3}) "
                    f"must not exceed head_dim // 2 ({half_dim})."
                )
                raise ValueError(msg)
        if self.hidden_act != "silu":
            msg = f"Unsupported text hidden_act {self.hidden_act!r}; expected 'silu'."
            raise ValueError(msg)

    @property
    def num_key_value_groups(self) -> int:
        """Number of query heads sharing each KV head."""
        return self.num_attention_heads // self.num_key_value_heads


@dataclass(frozen=True, slots=True)
class WeDetectRefConfig:
    """Top-level configuration for :class:`WeDetectRef` and :class:`WeDetectRefGrounding`.

    Attributes:
        vision_config: Qwen3-VL vision encoder configuration.
        text_config: Qwen3-VL language decoder configuration.
        roi_output_size: Spatial resolution ``(P, P)`` of multi-scale RoIAlign features (``7``).
        roi_sampling_ratio: RoIAlign sub-bin sampling grid (``-1`` uses adaptive
            ``ceil(size / P)``).
        roi_aligned: Whether to subtract the 0.5-pixel alignment offset (``False`` matches
            upstream).
        object_token_id: Token ID of ``<object>`` proposal placeholders (``151669``).
        image_token_id: Token ID of ``<|image_pad|>`` visual placeholders (``151655``).
        video_token_id: Token ID of ``<|video_pad|>`` video placeholders (``151656``).
        vision_start_token_id: Token ID of ``<|vision_start|>`` (``151652``).
        vision_end_token_id: Token ID of ``<|vision_end|>`` (``151653``).
        out_proj_prior_prob: Prior foreground probability used to initialize ``out_proj`` bias.
        remat: Whether activation checkpointing is enabled on vision and LLM blocks.
        dtype: Compute dtype for activations and projections.
        param_dtype: Storage dtype for learnable parameters.
    """

    vision_config: Qwen3VLVisionConfig = Qwen3VLVisionConfig()
    text_config: Qwen3VLTextConfig = Qwen3VLTextConfig()
    roi_output_size: int = 7
    roi_sampling_ratio: int = -1
    roi_aligned: bool = False
    object_token_id: int = 151669
    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    out_proj_prior_prob: float = 0.01
    remat: bool = False
    dtype: DtypeArg = jnp.float32
    param_dtype: DtypeArg = jnp.float32

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", _normalize_dtype(self.dtype))
        object.__setattr__(self, "param_dtype", _normalize_dtype(self.param_dtype))
        if self.vision_config.out_hidden_size != self.text_config.hidden_size:
            msg = (
                f"vision_config.out_hidden_size ({self.vision_config.out_hidden_size}) must match "
                f"text_config.hidden_size ({self.text_config.hidden_size})."
            )
            raise ValueError(msg)
        if self.text_config.hidden_size % 4 != 0:
            msg = (
                f"text_config.hidden_size ({self.text_config.hidden_size}) must be divisible by 4 "
                "for DeepStack upsampling (D // 4) and 4D sinusoidal box embeddings."
            )
            raise ValueError(msg)
        if len(self.vision_config.deepstack_visual_indexes) < 2:
            msg = (
                "WeDetect-Ref requires at least 2 DeepStack visual layers "
                "(deepstack[-2] for 1/8 scale and deepstack[-1] for 1/16 scale)."
            )
            raise ValueError(msg)
        if self.roi_output_size <= 0:
            msg = f"roi_output_size ({self.roi_output_size}) must be positive."
            raise ValueError(msg)
        if not (0.0 < self.out_proj_prior_prob < 1.0):
            msg = f"out_proj_prior_prob ({self.out_proj_prior_prob}) must be in (0, 1)."
            raise ValueError(msg)


def wedetect_ref_2b_config(
    *,
    remat: bool = False,
    dtype: DtypeArg = jnp.float32,
    param_dtype: DtypeArg = jnp.float32,
) -> WeDetectRefConfig:
    """Create the official ``fushh7/WeDetect-Ref-2B`` (Qwen3-VL-2B) configuration."""
    norm_dtype = _normalize_dtype(dtype)
    norm_param_dtype = _normalize_dtype(param_dtype)
    vision = Qwen3VLVisionConfig(
        depth=24,
        hidden_size=1024,
        intermediate_size=4096,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=2048,
        num_position_embeddings=2304,
        deepstack_visual_indexes=(5, 11, 17),
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        rope_theta=10_000.0,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
    text = Qwen3VLTextConfig(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        rope_theta=5_000_000.0,
        mrope_section=(24, 20, 20),
        mrope_interleaved=True,
        attention_bias=False,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
    return WeDetectRefConfig(
        vision_config=vision,
        text_config=text,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )


def wedetect_ref_4b_config(
    *,
    remat: bool = False,
    dtype: DtypeArg = jnp.float32,
    param_dtype: DtypeArg = jnp.float32,
) -> WeDetectRefConfig:
    """Create the official ``fushh7/WeDetect-Ref-4B`` (Qwen3-VL-4B) configuration."""
    norm_dtype = _normalize_dtype(dtype)
    norm_param_dtype = _normalize_dtype(param_dtype)
    vision = Qwen3VLVisionConfig(
        depth=24,
        hidden_size=1024,
        intermediate_size=4096,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=2560,
        num_position_embeddings=2304,
        deepstack_visual_indexes=(5, 11, 17),
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        rope_theta=10_000.0,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
    text = Qwen3VLTextConfig(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        rope_theta=5_000_000.0,
        mrope_section=(24, 20, 20),
        mrope_interleaved=True,
        attention_bias=False,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
    return WeDetectRefConfig(
        vision_config=vision,
        text_config=text,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )


def wedetect_ref_micro_config(
    *,
    remat: bool = False,
    dtype: DtypeArg = jnp.float32,
    param_dtype: DtypeArg = jnp.float32,
) -> WeDetectRefConfig:
    """Create a tiny WeDetect-Ref configuration for fast CPU unit and parity tests.

    Uses ``D=64``, 3 LLM layers (exercising all 3 DeepStack injections), 4Q/2KV heads
    with ``head_dim=16``, and a 4-layer 32-dim ViT with ``deepstack=(0, 1, 2)``.
    """
    norm_dtype = _normalize_dtype(dtype)
    norm_param_dtype = _normalize_dtype(param_dtype)
    vision = Qwen3VLVisionConfig(
        depth=4,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=16,
        deepstack_visual_indexes=(0, 1, 2),
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        rope_theta=10_000.0,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
    text = Qwen3VLTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_theta=5_000_000.0,
        mrope_section=(4, 2, 2),
        mrope_interleaved=True,
        attention_bias=False,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
    return WeDetectRefConfig(
        vision_config=vision,
        text_config=text,
        object_token_id=250,
        image_token_id=251,
        video_token_id=252,
        vision_start_token_id=253,
        vision_end_token_id=254,
        remat=remat,
        dtype=norm_dtype,
        param_dtype=norm_param_dtype,
    )
