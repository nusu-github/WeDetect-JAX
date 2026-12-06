"""CSPRepBiFPANNeck (YOLOv6-style BiFPAN) implemented in Flax NNX (NHWC layout).

Fuses all four ConvNeXt feature maps ``(c1, c2, c3, c4)`` at strides
``(4, 8, 16, 32)`` into three detection pyramid outputs ``(p3, p4, p5)`` at
strides ``(8, 16, 32)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)

# Upstream CSPRepBiFPANNeck base channel table (before multiplying by scale_factor).
_BASE_CHANNELS: tuple[int, ...] = (64, 128, 256, 512, 1024, 256, 128, 128, 256, 256, 512)

# Neck BatchNorm constants matching PyTorch nn.BatchNorm2d defaults (momentum=0.1, eps=1e-5):
#   - Flax momentum = 1 - PyTorch momentum = 0.9 (exponential decay on running stats).
#   - epsilon = 1e-5 (distinct from the detection head's MMCV eps=1e-3!).
#   - use_fast_variance=False avoids E[X^2] - E[X]^2 cancellation and guarantees exact
#     fp32 parity with PyTorch BatchNorm2d.
NECK_BN_MOMENTUM: float = 0.9
NECK_BN_EPSILON: float = 1e-5

type ActivationName = Literal["relu", "silu"] | None


@dataclass(frozen=True, slots=True)
class NeckConfig:
    """Configuration for :class:`CSPRepBiFPANNeck`.

    Attributes:
        channels_list: Unscaled 11-entry channel table matching upstream
            ``CSPRepBiFPANNeck``.
        scale_factor: Width multiplier (``0.75`` tiny, ``1.0`` base, ``1.5`` large).
        num_repeats: 4-tuple of repeat counts ``num_repeats[5:9]`` for
            ``(Rep_p4, Rep_p3, Rep_n3, Rep_n4)`` (each creates ``n // 2``
            :class:`BottleRep` blocks: ``(6, 6, 6, 6)`` tiny, ``(12, 12, 12, 12)``
            base/large).
        csp_e: Hidden channel expansion ratio inside :class:`BepC3` (``0.5``).
        bn_momentum: Flax BatchNorm running-stat decay (``0.9`` == PyTorch ``0.1``).
        bn_epsilon: BatchNorm epsilon (``1e-5`` matching PyTorch default).
        dtype: Compute dtype for activations.
        param_dtype: Storage dtype for parameters.
    """

    channels_list: tuple[int, ...] = _BASE_CHANNELS
    scale_factor: float = 1.0
    num_repeats: tuple[int, int, int, int] = (12, 12, 12, 12)
    csp_e: float = 0.5
    bn_momentum: float = NECK_BN_MOMENTUM
    bn_epsilon: float = NECK_BN_EPSILON
    dtype: jnp.dtype = _DEFAULT_DTYPE
    param_dtype: jnp.dtype = _DEFAULT_DTYPE

    def __post_init__(self) -> None:
        if len(self.channels_list) != 11:
            msg = f"channels_list must have 11 entries, got {len(self.channels_list)}."
            raise ValueError(msg)
        if self.scale_factor <= 0.0:
            msg = f"scale_factor must be positive, got {self.scale_factor}."
            raise ValueError(msg)
        if len(self.num_repeats) != 4 or any(n < 2 for n in self.num_repeats):
            msg = f"num_repeats must be a 4-tuple of ints >= 2, got {self.num_repeats}."
            raise ValueError(msg)
        if not (0.0 < self.csp_e <= 1.0):
            msg = f"csp_e must be in (0, 1], got {self.csp_e}."
            raise ValueError(msg)

    def scaled_channel(self, idx: int) -> int:
        """Return ``int(channels_list[idx] * scale_factor)``."""
        return int(self.channels_list[idx] * self.scale_factor)

    @property
    def in_channels(self) -> tuple[int, int, int, int]:
        """Expected input channels ``(c1, c2, c3, c4)`` from ConvNeXt."""
        return (
            self.scaled_channel(1),
            self.scaled_channel(2),
            self.scaled_channel(3),
            self.scaled_channel(4),
        )

    @property
    def out_channels(self) -> tuple[int, int, int]:
        """Output channels ``(p3, p4, p5)`` at strides ``(8, 16, 32)``."""
        return (
            self.scaled_channel(6),
            self.scaled_channel(8),
            self.scaled_channel(10),
        )


class ConvBNAct(nnx.Module):
    """Standard NHWC ``Conv -> BatchNorm -> Activation`` building block.

    Uses ``use_bias=False`` on the convolution and ``use_fast_variance=False`` on
    BatchNorm to match PyTorch ``BatchNorm2d`` numerically. Defaults match
    ``CSPRepBiFPANNeck`` (``momentum=0.9``, ``epsilon=1e-5``); the detection head
    overrides these to ``momentum=0.97``, ``epsilon=1e-3``.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        kernel_size: Spatial kernel height/width.
        stride: Spatial stride.
        activation: Activation function (``"relu"``, ``"silu"``, or ``None``).
        padding: Optional explicit symmetric spatial padding; defaults to ``kernel_size // 2``.
        groups: Grouped convolution count.
        use_bias: Whether the conv layer has a bias (``False`` when followed by BN).
        bn_momentum: Flax BatchNorm running-average decay (``1 - pt_momentum``).
        bn_epsilon: BatchNorm variance epsilon.
        dtype: Compute dtype.
        param_dtype: Parameter dtype.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        *,
        activation: ActivationName = "silu",
        padding: int | None = None,
        groups: int = 1,
        use_bias: bool = False,
        bn_momentum: float = NECK_BN_MOMENTUM,
        bn_epsilon: float = NECK_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        pad = kernel_size // 2 if padding is None else padding
        self.activation = activation
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((pad, pad), (pad, pad)),
            feature_group_count=groups,
            use_bias=use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        # use_fast_variance=False is required for exact numerical parity with PyTorch BatchNorm2d.
        self.bn: nnx.BatchNorm | None = nnx.BatchNorm(
            num_features=out_channels,
            momentum=bn_momentum,
            epsilon=bn_epsilon,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def fold_bn(self) -> None:
        """Algebraically fold BatchNorm running statistics into ``self.conv`` for inference.

        Eliminates the BatchNorm op and its intermediate memory traffic with exact FP32
        equivalence at ``train=False``. Calling ``__call__(..., train=True)`` after folding
        raises :class:`RuntimeError`.
        """
        if self.bn is None:
            return
        bn = self.bn
        kernel_f32 = self.conv.kernel[...].astype(jnp.float32)
        param_dtype = self.conv.kernel[...].dtype
        out_c = kernel_f32.shape[-1]
        conv_bias_f32 = (
            self.conv.bias[...].astype(jnp.float32)
            if self.conv.bias is not None
            else jnp.zeros((out_c,), dtype=jnp.float32)
        )

        mean_f32 = bn.mean[...].astype(jnp.float32)
        var_f32 = bn.var[...].astype(jnp.float32)
        inv_std = jax.lax.rsqrt(var_f32 + jnp.asarray(bn.epsilon, dtype=jnp.float32))
        gamma = (
            bn.scale[...].astype(jnp.float32)
            if bn.scale is not None
            else jnp.ones((out_c,), dtype=jnp.float32)
        )
        beta = (
            bn.bias[...].astype(jnp.float32)
            if bn.bias is not None
            else jnp.zeros((out_c,), dtype=jnp.float32)
        )

        scale_eff = gamma * inv_std
        fused_kernel = kernel_f32 * scale_eff[None, None, None, :]
        fused_bias = (conv_bias_f32 - mean_f32) * scale_eff + beta

        self.conv.kernel = nnx.Param(fused_kernel.astype(param_dtype))
        self.conv.use_bias = True
        self.conv.bias = nnx.Param(fused_bias.astype(param_dtype))
        self.bn = None

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x, use_running_average=not train)
        elif train:
            msg = "Cannot run ConvBNAct with train=True after BatchNorm has been folded."
            raise RuntimeError(msg)
        if self.activation == "relu":
            return nnx.relu(x)
        if self.activation == "silu":
            return nnx.silu(x)
        return x


class TransposeBlock(nnx.Module):
    """Learned 2x spatial upsampling via ``ConvTranspose`` matching PyTorch ``ConvTranspose2d``.

    Uses ``padding="VALID"`` and ``transpose_kernel=True``:
    - For ``kernel_size=(2, 2)`` and ``strides=(2, 2)``, ``padding="VALID"``
      maps ``(B, H, W, C)`` to exact ``(B, 2*H, 2*W, C)`` matching PyTorch
      ``ConvTranspose2d(c, c, kernel_size=2, stride=2, padding=0, bias=True)``.
    - ``transpose_kernel=True`` disables Flax's default spatial kernel reversal so
      the kernel has shape ``(kH, kW, out_channels, in_channels)`` and PyTorch
      weights ``(in_channels, out_channels, kH, kW)`` convert directly via
      ``np.transpose(w, (2, 3, 1, 0))`` with zero spatial flipping.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 2,
        stride: int = 2,
        *,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.upsample_transpose = nnx.ConvTranspose(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.upsample_transpose(x)


class BottleRep(nnx.Module):
    """Two-conv ``ConvBNSiLU`` residual block with learnable scalar gate ``alpha``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_alpha: bool = True,
        bn_momentum: float = NECK_BN_MOMENTUM,
        bn_epsilon: float = NECK_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv1 = ConvBNAct(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv2 = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.shortcut = in_channels == out_channels
        self.alpha: nnx.Param[jax.Array] | None = (
            nnx.Param(jnp.ones((1,), dtype=param_dtype)) if use_alpha else None
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        out = self.conv1(x, train=train)
        out = self.conv2(out, train=train)
        if not self.shortcut:
            return out
        if self.alpha is not None:
            return out + self.alpha[...].astype(out.dtype) * x
        return out + x


class RepBlock(nnx.Module):
    """Sequential stack of ``max(n // 2, 1)`` :class:`BottleRep` blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        *,
        bn_momentum: float = NECK_BN_MOMENTUM,
        bn_epsilon: float = NECK_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv1 = BottleRep(
            in_channels,
            out_channels,
            use_alpha=True,
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        num_blocks = max(n // 2, 1)
        self.block = nnx.List(
            [
                BottleRep(
                    out_channels,
                    out_channels,
                    use_alpha=True,
                    bn_momentum=bn_momentum,
                    bn_epsilon=bn_epsilon,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for _ in range(num_blocks - 1)
            ]
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        x = self.conv1(x, train=train)
        for blk in self.block:
            x = blk(x, train=train)
        return x


class BepC3(nnx.Module):
    """CSPStackRep cross-stage partial fusion block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        *,
        e: float = 0.5,
        bn_momentum: float = NECK_BN_MOMENTUM,
        bn_epsilon: float = NECK_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        hidden = int(out_channels * e)
        self.cv1 = ConvBNAct(
            in_channels,
            hidden,
            kernel_size=1,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv2 = ConvBNAct(
            in_channels,
            hidden,
            kernel_size=1,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.m = RepBlock(
            hidden,
            hidden,
            n=n,
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv3 = ConvBNAct(
            2 * hidden,
            out_channels,
            kernel_size=1,
            stride=1,
            activation="silu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
        y1 = self.m(self.cv1(x, train=train), train=train)
        y2 = self.cv2(x, train=train)
        return self.cv3(jnp.concatenate([y1, y2], axis=-1), train=train)


class BiFusion(nnx.Module):
    """Tri-scale bidirectional feature fusion block in ``CSPRepBiFPANNeck``.

    Combines ``(feat_high, feat_mid, feat_low)`` by 2x transposed-conv upsampling
    ``feat_high``, 1x1 projecting ``feat_mid``, and 1x1 + stride-2 3x3 downsampling
    ``feat_low``, then fusing the channel concatenation with a 1x1 ``ConvBNReLU``.
    """

    def __init__(
        self,
        in_channels: tuple[int, int],
        out_channels: int,
        *,
        bn_momentum: float = NECK_BN_MOMENTUM,
        bn_epsilon: float = NECK_BN_EPSILON,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
        rngs: nnx.Rngs,
    ) -> None:
        self.cv1 = ConvBNAct(
            in_channels[0],
            out_channels,
            kernel_size=1,
            stride=1,
            activation="relu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv2 = ConvBNAct(
            in_channels[1],
            out_channels,
            kernel_size=1,
            stride=1,
            activation="relu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.upsample = TransposeBlock(
            out_channels,
            out_channels,
            kernel_size=2,
            stride=2,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.downsample = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            activation="relu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv3 = ConvBNAct(
            out_channels * 3,
            out_channels,
            kernel_size=1,
            stride=1,
            activation="relu",
            bn_momentum=bn_momentum,
            bn_epsilon=bn_epsilon,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        feats: tuple[jax.Array, jax.Array, jax.Array],
        *,
        train: bool = False,
    ) -> jax.Array:
        feat_high, feat_mid, feat_low = feats
        x0 = self.upsample(feat_high)
        x1 = self.cv1(feat_mid, train=train)
        x2 = self.downsample(self.cv2(feat_low, train=train), train=train)
        return self.cv3(jnp.concatenate([x0, x1, x2], axis=-1), train=train)


class CSPRepBiFPANNeck(nnx.Module):
    """WeDetect ``CSPRepBiFPANNeck`` multi-scale feature pyramid network (NHWC).

    Args:
        config: Frozen :class:`NeckConfig` specifying width scaling and repeats.
        rngs: NNX RNG collection.
    """

    def __init__(self, config: NeckConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        c = config.scaled_channel
        n_rep = config.num_repeats
        kw = {
            "bn_momentum": config.bn_momentum,
            "bn_epsilon": config.bn_epsilon,
            "dtype": config.dtype,
            "param_dtype": config.param_dtype,
            "rngs": rngs,
        }

        self.reduce_layer0 = ConvBNAct(c(4), c(5), kernel_size=1, stride=1, activation="relu", **kw)
        self.bifusion0 = BiFusion((c(3), c(2)), c(5), **kw)
        self.rep_p4 = BepC3(c(5), c(5), n=n_rep[0], e=config.csp_e, **kw)

        self.reduce_layer1 = ConvBNAct(c(5), c(6), kernel_size=1, stride=1, activation="relu", **kw)
        self.bifusion1 = BiFusion((c(2), c(1)), c(6), **kw)
        self.rep_p3 = BepC3(c(6), c(6), n=n_rep[1], e=config.csp_e, **kw)

        self.downsample2 = ConvBNAct(c(6), c(7), kernel_size=3, stride=2, activation="relu", **kw)
        self.rep_n3 = BepC3(c(6) + c(7), c(8), n=n_rep[2], e=config.csp_e, **kw)

        self.downsample1 = ConvBNAct(c(8), c(9), kernel_size=3, stride=2, activation="relu", **kw)
        self.rep_n4 = BepC3(c(5) + c(9), c(10), n=n_rep[3], e=config.csp_e, **kw)

    def __call__(
        self,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        *,
        train: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Fuse ``(c1, c2, c3, c4)`` into ``(p3, p4, p5)`` at strides ``(8, 16, 32)``."""
        x3, x2, x1, x0 = inputs  # strides 4, 8, 16, 32

        fpn_out0 = self.reduce_layer0(x0, train=train)
        f_concat_layer0 = self.bifusion0((fpn_out0, x1, x2), train=train)
        f_out0 = self.rep_p4(f_concat_layer0, train=train)

        fpn_out1 = self.reduce_layer1(f_out0, train=train)
        f_concat_layer1 = self.bifusion1((fpn_out1, x2, x3), train=train)
        pan_out2 = self.rep_p3(f_concat_layer1, train=train)  # P3 (stride 8)

        down_feat1 = self.downsample2(pan_out2, train=train)
        p_concat_layer1 = jnp.concatenate([down_feat1, fpn_out1], axis=-1)
        pan_out1 = self.rep_n3(p_concat_layer1, train=train)  # P4 (stride 16)

        down_feat0 = self.downsample1(pan_out1, train=train)
        p_concat_layer2 = jnp.concatenate([down_feat0, fpn_out0], axis=-1)
        pan_out0 = self.rep_n4(p_concat_layer2, train=train)  # P5 (stride 32)

        return pan_out2, pan_out1, pan_out0


__all__ = [
    "NECK_BN_EPSILON",
    "NECK_BN_MOMENTUM",
    "BepC3",
    "BiFusion",
    "BottleRep",
    "CSPRepBiFPANNeck",
    "ConvBNAct",
    "NeckConfig",
    "RepBlock",
    "TransposeBlock",
]
