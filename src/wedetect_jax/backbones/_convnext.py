"""ConvNeXt vision backbone implemented in Flax NNX (NHWC layout).

Follows the hierarchical ConvNeXt architecture used in WeDetect
(``tiny``, ``base``, ``large``), returning all four multi-scale stage feature
maps ``(c1, c2, c3, c4)`` at spatial strides ``(4, 8, 16, 32)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from wedetect_jax.kernels._backend import KernelBackend, active_kernel_backend
from wedetect_jax.kernels._dwconv7x7 import dwconv7x7_nhwc

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)

# Upstream ConvNeXt uses truncated normal (std=0.02) for conv and linear weights.
_TRUNC_NORMAL_STD: float = 0.02


@dataclass(frozen=True, slots=True)
class ConvNeXtConfig:
    """Configuration for :class:`ConvNeXt`.

    Attributes:
        in_channels: Number of input image channels (RGB = 3).
        depths: Number of :class:`ConvNeXtBlock` layers in each of the 4 stages.
        dims: Feature channel width for each of the 4 stages ``(c1, c2, c3, c4)``.
        drop_path_rate: Maximum stochastic depth drop rate linearly scheduled across blocks.
        layer_scale_init_value: Initial value for per-channel LayerScale ``gamma``;
            set to ``0.0`` to disable LayerScale.
        layer_norm_eps: Epsilon for LayerNorm (upstream ConvNeXt uses ``1e-6``,
            distinct from PyTorch's default ``1e-5``).
        remat: Whether to apply ``nnx.remat`` activation checkpointing per block
            during training.
        dtype: Compute dtype for activations and matrix multiplications.
        param_dtype: Storage dtype for learnable parameters.
    """

    in_channels: int = 3
    depths: tuple[int, int, int, int] = (3, 3, 27, 3)
    dims: tuple[int, int, int, int] = (128, 256, 512, 1024)
    drop_path_rate: float = 0.0
    layer_scale_init_value: float = 1e-6
    layer_norm_eps: float = 1e-6
    remat: bool = False
    dtype: jnp.dtype = _DEFAULT_DTYPE
    param_dtype: jnp.dtype = _DEFAULT_DTYPE

    def __post_init__(self) -> None:
        if self.in_channels <= 0:
            msg = f"in_channels must be positive, got {self.in_channels}."
            raise ValueError(msg)
        if len(self.depths) != 4 or any(d <= 0 for d in self.depths):
            msg = f"depths must be a 4-tuple of positive ints, got {self.depths}."
            raise ValueError(msg)
        if len(self.dims) != 4 or any(c <= 0 for c in self.dims):
            msg = f"dims must be a 4-tuple of positive ints, got {self.dims}."
            raise ValueError(msg)
        if not (0.0 <= self.drop_path_rate < 1.0):
            msg = f"drop_path_rate must be in [0, 1), got {self.drop_path_rate}."
            raise ValueError(msg)
        if self.layer_scale_init_value < 0.0:
            msg = f"layer_scale_init_value must be non-negative, got {self.layer_scale_init_value}."
            raise ValueError(msg)
        if self.layer_norm_eps <= 0.0:
            msg = f"layer_norm_eps must be positive, got {self.layer_norm_eps}."
            raise ValueError(msg)

    @property
    def out_channels(self) -> tuple[int, int, int, int]:
        """Output channel widths ``(c1, c2, c3, c4)`` at strides ``(4, 8, 16, 32)``."""
        return self.dims

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        drop_path_rate: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        remat: bool = False,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
    ) -> ConvNeXtConfig:
        """Build a :class:`ConvNeXtConfig` from a named preset."""
        builders = {
            "tiny": convnext_tiny_config,
            "base": convnext_base_config,
            "large": convnext_large_config,
            "micro": convnext_micro_config,
        }
        if preset not in builders:
            msg = f"Unknown ConvNeXt preset {preset!r}; expected one of {tuple(builders)}."
            raise ValueError(msg)
        return builders[preset](
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
            remat=remat,
            dtype=dtype,
            param_dtype=param_dtype,
        )


def convnext_tiny_config(
    *,
    drop_path_rate: float = 0.0,
    layer_scale_init_value: float = 1e-6,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> ConvNeXtConfig:
    """Create the ConvNeXt-Tiny backbone configuration (``WeDetect-Tiny``)."""
    return ConvNeXtConfig(
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=layer_scale_init_value,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


def convnext_base_config(
    *,
    drop_path_rate: float = 0.0,
    layer_scale_init_value: float = 1e-6,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> ConvNeXtConfig:
    """Create the ConvNeXt-Base backbone configuration (``WeDetect-Base``)."""
    return ConvNeXtConfig(
        depths=(3, 3, 27, 3),
        dims=(128, 256, 512, 1024),
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=layer_scale_init_value,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


def convnext_large_config(
    *,
    drop_path_rate: float = 0.0,
    layer_scale_init_value: float = 1e-6,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> ConvNeXtConfig:
    """Create the ConvNeXt-Large backbone configuration (``WeDetect-Large``)."""
    return ConvNeXtConfig(
        depths=(3, 3, 27, 3),
        dims=(192, 384, 768, 1536),
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=layer_scale_init_value,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


def convnext_micro_config(
    *,
    drop_path_rate: float = 0.0,
    layer_scale_init_value: float = 1e-6,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> ConvNeXtConfig:
    """Create a tiny ConvNeXt-Micro configuration for fast CPU unit tests."""
    return ConvNeXtConfig(
        depths=(1, 1, 2, 1),
        dims=(16, 32, 64, 128),
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=layer_scale_init_value,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


class DropPath(nnx.Module):
    """Per-sample stochastic depth regularization.

    Args:
        rate: Probability of dropping a residual branch when ``deterministic=False``.
        rngs: Optional NNX RNG collection providing a ``dropout`` (or default) stream.
    """

    def __init__(self, rate: float = 0.0, *, rngs: nnx.Rngs | None = None) -> None:
        self.rate = float(rate)
        self.rngs = rngs

    def __call__(
        self,
        x: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        if deterministic or self.rate <= 0.0:
            return x
        if self.rate >= 1.0:
            return jnp.zeros_like(x)
        active_rngs = rngs if rngs is not None else self.rngs
        if active_rngs is None:
            msg = "DropPath requires rngs when deterministic=False and rate > 0."
            raise ValueError(msg)
        key = active_rngs.dropout() if "dropout" in active_rngs else active_rngs()
        keep_prob = 1.0 - self.rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = jax.random.bernoulli(key, p=keep_prob, shape=shape)
        return jnp.where(mask, x / jnp.asarray(keep_prob, dtype=x.dtype), jnp.zeros_like(x))


class ConvNeXtBlock(nnx.Module):
    """Residual ConvNeXt block operating natively in NHWC layout.

    Applies ``7x7 depthwise Conv -> LayerNorm(1e-6) -> Linear(dim, 4*dim) ->
    exact GELU -> Linear(4*dim, dim) -> gamma * x -> DropPath -> residual add``.

    Args:
        dim: Feature channel dimension.
        drop_path_rate: Stochastic depth probability for this block.
        layer_scale_init_value: Initial value for learnable ``gamma``; ``0.0`` disables it.
        layer_norm_eps: Epsilon for LayerNorm (``1e-6`` matching upstream ConvNeXt).
        dtype: Compute dtype for activations.
        param_dtype: Parameter storage dtype.
        rngs: NNX RNG collection for initialization and stochastic depth.
    """

    def __init__(
        self,
        dim: int,
        *,
        drop_path_rate: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        layer_norm_eps: float = 1e-6,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        kernel_init = nnx.initializers.truncated_normal(stddev=_TRUNC_NORMAL_STD)
        bias_init = nnx.initializers.zeros_init()

        self.dwconv = nnx.Conv(
            in_features=dim,
            out_features=dim,
            kernel_size=(7, 7),
            strides=(1, 1),
            padding=((3, 3), (3, 3)),
            feature_group_count=dim,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        # ConvNeXt LayerNorm uses eps=1e-6; changing to 1e-5 breaks pretrained parity.
        self.norm = nnx.LayerNorm(
            dim,
            epsilon=layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.pwconv1 = nnx.Linear(
            dim,
            4 * dim,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.pwconv2 = nnx.Linear(
            4 * dim,
            dim,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.gamma: nnx.Param[jax.Array] | None = (
            nnx.Param(jnp.full((dim,), layer_scale_init_value, dtype=param_dtype))
            if layer_scale_init_value > 0.0
            else None
        )
        self.drop_path = DropPath(rate=drop_path_rate, rngs=rngs)

    def fold_layer_scale(self) -> None:
        """Algebraically fold LayerScale ``gamma`` into ``pwconv2`` for inference.

        Maps ``gamma * (h @ W2 + b2)`` to ``h @ (W2 * gamma) + (b2 * gamma)`` in float32
        and clears ``self.gamma = None``. Eliminates 1 full-tensor multiply per block across
        all backends (CPU, GPU, TPU, StableHLO, PJRT).
        """
        if self.gamma is None:
            return
        gamma_f32 = self.gamma[...].astype(jnp.float32)
        param_dtype = self.pwconv2.kernel[...].dtype
        w2_f32 = self.pwconv2.kernel[...].astype(jnp.float32) * gamma_f32[None, :]
        self.pwconv2.kernel = nnx.Param(w2_f32.astype(param_dtype))
        if self.pwconv2.bias is not None:
            b2_f32 = self.pwconv2.bias[...].astype(jnp.float32) * gamma_f32
            self.pwconv2.bias = nnx.Param(b2_f32.astype(param_dtype))
        self.gamma = None

    def fold_layernorm_affine(self) -> None:
        """Algebraically fold ``LayerNorm`` affine ``(scale, bias)`` into ``pwconv1``.

        Maps ``(scale * x_hat + bias) @ W1 + b1`` to
        ``x_hat @ (scale[:, None] * W1) + (bias @ W1 + b1)`` in float32 and removes the
        affine parameters from ``self.norm``. 100% portable and algebraically exact.
        """
        if not self.norm.use_scale and not self.norm.use_bias:
            return
        param_dtype = self.pwconv1.kernel[...].dtype
        w1_f32 = self.pwconv1.kernel[...].astype(jnp.float32)  # (C, 4C)
        in_c, out_c = w1_f32.shape
        b1_f32 = (
            self.pwconv1.bias[...].astype(jnp.float32)
            if self.pwconv1.bias is not None
            else jnp.zeros((out_c,), dtype=jnp.float32)
        )
        scale_f32 = (
            self.norm.scale[...].astype(jnp.float32)
            if self.norm.scale is not None
            else jnp.ones((in_c,), dtype=jnp.float32)
        )
        bias_f32 = (
            self.norm.bias[...].astype(jnp.float32)
            if self.norm.bias is not None
            else jnp.zeros((in_c,), dtype=jnp.float32)
        )

        fused_w1 = scale_f32[:, None] * w1_f32
        fused_b1 = b1_f32 + jnp.einsum(
            "c,co->o", bias_f32, w1_f32, precision=jax.lax.Precision.HIGHEST
        )
        self.pwconv1.kernel = nnx.Param(fused_w1.astype(param_dtype))
        self.pwconv1.use_bias = True
        self.pwconv1.bias = nnx.Param(fused_b1.astype(param_dtype))
        self.norm = nnx.LayerNorm(
            in_c,
            epsilon=self.norm.epsilon,
            use_bias=False,
            use_scale=False,
            dtype=self.norm.dtype,
            param_dtype=self.norm.param_dtype,
            rngs=nnx.Rngs(0),
        )

    def __call__(
        self,
        x: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply ConvNeXt residual block to NHWC tensor ``(B, H, W, C)``."""
        identity = x
        if (
            active_kernel_backend() is KernelBackend.GPU_CUSTOM
            and isinstance(self.dwconv.kernel[...], jax.Array)
            and (self.dwconv.bias is None or isinstance(self.dwconv.bias[...], jax.Array))
        ):
            x = dwconv7x7_nhwc(
                x,
                self.dwconv.kernel[...],
                self.dwconv.bias[...] if self.dwconv.bias is not None else None,
            )
        else:
            x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        # PyTorch nn.GELU() defaults to exact erf-based GELU (approximate=False).
        x = nnx.gelu(x, approximate=False)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma[...].astype(x.dtype) * x
        return identity + self.drop_path(x, deterministic=deterministic, rngs=rngs)


@nnx.remat(static_argnums=(2,))
def _run_convnext_block_remat(
    blk: ConvNeXtBlock,
    x: jax.Array,
    deterministic: bool,
) -> jax.Array:
    return blk(x, deterministic=deterministic)


class ConvNeXt(nnx.Module):
    """Four-stage ConvNeXt vision backbone returning NHWC feature maps.

    Args:
        config: Frozen :class:`ConvNeXtConfig` specifying depths, widths, and options.
        rngs: NNX RNG collection for parameter and stochastic depth initialization.
    """

    def __init__(self, config: ConvNeXtConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        dtype = config.dtype
        param_dtype = config.param_dtype
        eps = config.layer_norm_eps
        kernel_init = nnx.initializers.truncated_normal(stddev=_TRUNC_NORMAL_STD)
        bias_init = nnx.initializers.zeros_init()

        # Stem (stride 4) + 3 intermediate 2x spatial downsampling layers.
        downsamples: list[nnx.Sequential] = [
            nnx.Sequential(
                nnx.Conv(
                    in_features=config.in_channels,
                    out_features=config.dims[0],
                    kernel_size=(4, 4),
                    strides=(4, 4),
                    padding="VALID",
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=kernel_init,
                    bias_init=bias_init,
                    rngs=rngs,
                ),
                nnx.LayerNorm(
                    config.dims[0],
                    epsilon=eps,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                ),
            )
        ]
        downsamples.extend(
            nnx.Sequential(
                nnx.LayerNorm(
                    config.dims[i],
                    epsilon=eps,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                ),
                nnx.Conv(
                    in_features=config.dims[i],
                    out_features=config.dims[i + 1],
                    kernel_size=(2, 2),
                    strides=(2, 2),
                    padding="VALID",
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=kernel_init,
                    bias_init=bias_init,
                    rngs=rngs,
                ),
            )
            for i in range(3)
        )
        self.downsample_layers = nnx.List(downsamples)

        total_depth = sum(config.depths)
        dp_rates = np.linspace(0.0, config.drop_path_rate, total_depth).tolist()

        stages: list[nnx.List[ConvNeXtBlock]] = []
        cursor = 0
        for i in range(4):
            depth = config.depths[i]
            stage_blocks = nnx.List(
                [
                    ConvNeXtBlock(
                        dim=config.dims[i],
                        drop_path_rate=dp_rates[cursor + j],
                        layer_scale_init_value=config.layer_scale_init_value,
                        layer_norm_eps=eps,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        rngs=rngs,
                    )
                    for j in range(depth)
                ]
            )
            stages.append(stage_blocks)
            cursor += depth
        self.stages = nnx.List(stages)

    def fold_inference_affines(
        self,
        *,
        fold_layer_scale: bool = True,
        fold_layernorm_affine: bool = True,
    ) -> None:
        """Fold inference-only ConvNeXt LayerScale and LayerNorm affines in-place.

        Folds:
        1. ``ConvNeXtBlock.gamma`` into ``pwconv2`` (when ``fold_layer_scale=True``).
        2. ``ConvNeXtBlock.norm`` ``(scale, bias)`` into ``pwconv1`` and
           ``downsample_layers[1..3]`` ``LayerNorm`` ``(scale, bias)`` into their
           following ``VALID``-padded ``2x2`` downsampling convolutions (when
           ``fold_layernorm_affine=True``).

        Note that ``downsample_layers[0]``'s trailing ``LayerNorm`` precedes a
        zero-padded ``7x7`` depthwise convolution and is intentionally left untouched.
        """
        for stage in self.stages:
            for blk in stage:
                if fold_layer_scale:
                    blk.fold_layer_scale()
                if fold_layernorm_affine:
                    blk.fold_layernorm_affine()

        if fold_layernorm_affine:
            for i in range(1, len(self.downsample_layers)):
                seq = self.downsample_layers[i]
                if len(seq.layers) != 2:
                    continue
                ln, conv = seq.layers[0], seq.layers[1]
                if not isinstance(ln, nnx.LayerNorm) or not isinstance(conv, nnx.Conv):
                    continue
                if not ln.use_scale and not ln.use_bias:
                    continue
                param_dtype = conv.kernel[...].dtype
                w_f32 = conv.kernel[...].astype(jnp.float32)  # (kh, kw, cin, cout)
                in_c, out_c = w_f32.shape[2], w_f32.shape[3]
                b_f32 = (
                    conv.bias[...].astype(jnp.float32)
                    if conv.bias is not None
                    else jnp.zeros((out_c,), dtype=jnp.float32)
                )
                scale_f32 = (
                    ln.scale[...].astype(jnp.float32)
                    if ln.scale is not None
                    else jnp.ones((in_c,), dtype=jnp.float32)
                )
                bias_f32 = (
                    ln.bias[...].astype(jnp.float32)
                    if ln.bias is not None
                    else jnp.zeros((in_c,), dtype=jnp.float32)
                )
                fused_w = w_f32 * scale_f32[None, None, :, None]
                fused_b = b_f32 + jnp.einsum(
                    "c,hwco->o", bias_f32, w_f32, precision=jax.lax.Precision.HIGHEST
                )
                conv.kernel = nnx.Param(fused_w.astype(param_dtype))
                conv.use_bias = True
                conv.bias = nnx.Param(fused_b.astype(param_dtype))
                seq.layers[0] = nnx.LayerNorm(
                    in_c,
                    epsilon=ln.epsilon,
                    use_bias=False,
                    use_scale=False,
                    dtype=ln.dtype,
                    param_dtype=ln.param_dtype,
                    rngs=nnx.Rngs(0),
                )

    def __call__(
        self,
        x: jax.Array,
        *,
        train: bool = False,
        rngs: nnx.Rngs | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Extract multi-scale NHWC feature maps ``(c1, c2, c3, c4)``.

        Args:
            x: Input RGB image tensor of shape ``(B, H, W, C)`` scaled to ``[0, 1]``,
                with ``H`` and ``W`` divisible by ``32``.
            train: Enables stochastic depth and per-block ``remat`` (if configured).
            rngs: Optional RNG override for stochastic depth during training.

        Returns:
            4-tuple ``(c1, c2, c3, c4)`` of NHWC feature maps at strides
            ``(4, 8, 16, 32)``.
        """
        x = x.astype(self.config.dtype)
        deterministic = not train
        outputs: list[jax.Array] = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            for blk in self.stages[i]:
                if self.config.remat and train and rngs is None:
                    x = _run_convnext_block_remat(blk, x, deterministic)
                else:
                    x = blk(x, deterministic=deterministic, rngs=rngs)
            outputs.append(x)
        return outputs[0], outputs[1], outputs[2], outputs[3]


__all__ = [
    "ConvNeXt",
    "ConvNeXtBlock",
    "ConvNeXtConfig",
    "DropPath",
    "convnext_base_config",
    "convnext_large_config",
    "convnext_micro_config",
    "convnext_tiny_config",
]
