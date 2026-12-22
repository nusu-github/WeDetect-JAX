"""Pure Flax NNX CSPRepBiFPANNeck operating natively in NHWC layout (train & fused inference)."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import WeDetectConfig


def _apply_activation(x: jax.Array, activation_type: str | None) -> jax.Array:
    if activation_type is None:
        return x
    if activation_type == "relu":
        return jax.nn.relu(x)
    if activation_type == "silu":
        return jax.nn.silu(x)
    if activation_type == "hardswish":
        return jax.nn.hard_swish(x)
    raise ValueError(f"Unsupported activation_type: {activation_type!r}")


class ConvBNAct(nnx.Module):
    """Conv2D + BatchNorm (eps=1e-5, momentum=0.9) + Activation in NHWC.

    Matches PyTorch ``ConvModule_torch`` (default ``nn.BatchNorm2d`` with PyTorch
    ``momentum=0.1`` -> Flax ``momentum=0.9, epsilon=1e-5``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        activation_type: str | None = "relu",
        padding: int | None = None,
        groups: int = 1,
        use_bias: bool = False,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.9,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        pad = kernel_size // 2 if padding is None else padding
        self.activation_type = activation_type
        self.fused_bn = fused_bn
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=((pad, pad), (pad, pad)),
            feature_group_count=groups,
            use_bias=(True if fused_bn else use_bias),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        bn_compute_dtype = jnp.float32 if jnp.dtype(dtype) == jnp.float16 else dtype
        self.bn = (
            None
            if fused_bn
            else nnx.BatchNorm(
                num_features=out_channels,
                use_running_average=True,
                momentum=bn_momentum,
                epsilon=bn_eps,
                dtype=bn_compute_dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        )

    def __call__(self, x: jax.Array, *, use_running_average: bool = True) -> jax.Array:
        x = self.conv(x)
        if self.bn is not None:
            in_dt = x.dtype
            bn_in = x.astype(jnp.float32) if in_dt == jnp.float16 else x
            x = self.bn(bn_in, use_running_average=use_running_average).astype(in_dt)
        return _apply_activation(x, self.activation_type)


class BottleRep(nnx.Module):
    """Residual 2-conv block with learnable shortcut scalar ``alpha``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation_type: str = "silu",
        use_alpha: bool = True,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.conv1 = ConvBNAct(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            activation_type=activation_type,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.conv2 = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            activation_type=activation_type,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.shortcut = in_channels == out_channels
        self.use_alpha = use_alpha
        if use_alpha:
            self.alpha = nnx.Param(jnp.ones((1,), dtype=param_dtype))

    def __call__(self, x: jax.Array, *, use_running_average: bool = True) -> jax.Array:
        out = self.conv2(
            self.conv1(x, use_running_average=use_running_average),
            use_running_average=use_running_average,
        )
        if not self.shortcut:
            return out
        scale = jnp.squeeze(self.alpha[...]).astype(out.dtype) if self.use_alpha else 1.0
        return out + scale * x


class RepBlock(nnx.Module):
    """Sequence of ``BottleRep`` blocks (count = n // 2, minimum 1)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        activation_type: str = "silu",
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.conv1 = BottleRep(
            in_channels,
            out_channels,
            activation_type=activation_type,
            use_alpha=True,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        num_extra = max(0, (n // 2) - 1)
        self.blocks = nnx.List(
            [
                BottleRep(
                    out_channels,
                    out_channels,
                    activation_type=activation_type,
                    use_alpha=True,
                    fused_bn=fused_bn,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for _ in range(num_extra)
            ]
        )

    def __call__(self, x: jax.Array, *, use_running_average: bool = True) -> jax.Array:
        x = self.conv1(x, use_running_average=use_running_average)
        for blk in self.blocks:
            x = blk(x, use_running_average=use_running_average)
        return x


class BepC3(nnx.Module):
    """CSPStackRep block used in CSPRepBiFPANNeck."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        e: float = 0.5,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        c_ = int(out_channels * e)
        self.cv1 = ConvBNAct(
            in_channels,
            c_,
            1,
            1,
            "silu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv2 = ConvBNAct(
            in_channels,
            c_,
            1,
            1,
            "silu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv3 = ConvBNAct(
            2 * c_,
            out_channels,
            1,
            1,
            "silu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.m = RepBlock(
            c_,
            c_,
            n=n,
            activation_type="silu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, use_running_average: bool = True) -> jax.Array:
        y1 = self.m(
            self.cv1(x, use_running_average=use_running_average),
            use_running_average=use_running_average,
        )
        y2 = self.cv2(x, use_running_average=use_running_average)
        return self.cv3(jnp.concatenate([y1, y2], axis=-1), use_running_average=use_running_average)


class BiFusion(nnx.Module):
    """Tri-scale feature fusion block: ConvTranspose2d upsample + 1x1 + 3x3 stride-2."""

    def __init__(
        self,
        in_channels: tuple[int, int],
        out_channels: int,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.cv1 = ConvBNAct(
            in_channels[0],
            out_channels,
            1,
            1,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv2 = ConvBNAct(
            in_channels[1],
            out_channels,
            1,
            1,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.cv3 = ConvBNAct(
            out_channels * 3,
            out_channels,
            1,
            1,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.upsample = nnx.ConvTranspose(
            in_features=out_channels,
            out_features=out_channels,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.downsample = ConvBNAct(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            activation_type="relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        x0: jax.Array,
        x1: jax.Array,
        x2: jax.Array,
        *,
        use_running_average: bool = True,
    ) -> jax.Array:
        u = self.upsample(x0)
        m = self.cv1(x1, use_running_average=use_running_average)
        d = self.downsample(
            self.cv2(x2, use_running_average=use_running_average),
            use_running_average=use_running_average,
        )
        return self.cv3(
            jnp.concatenate([u, m, d], axis=-1), use_running_average=use_running_average
        )


class CSPRepBiFPANNeck(nnx.Module):
    """WeDetect CSPRepBiFPANNeck producing 3 NHWC FPN/PAN levels (strides 8, 16, 32)."""

    _BASE_CHANNELS = (64, 128, 256, 512, 1024, 256, 128, 128, 256, 256, 512)

    def __init__(
        self,
        cfg: WeDetectConfig,
        fused_bn: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        sf = cfg.neck_scale_factor
        r5, r6, r7, r8 = cfg.neck_num_repeats

        def c(idx: int) -> int:
            return int(self._BASE_CHANNELS[idx] * sf)

        self.reduce_layer0 = ConvBNAct(
            c(4),
            c(5),
            1,
            1,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.Bifusion0 = BiFusion(
            (c(3), c(2)), c(5), fused_bn=fused_bn, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.Rep_p4 = BepC3(
            c(5),
            c(5),
            n=r5,
            e=0.5,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        self.reduce_layer1 = ConvBNAct(
            c(5),
            c(6),
            1,
            1,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.Bifusion1 = BiFusion(
            (c(2), c(1)), c(6), fused_bn=fused_bn, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.Rep_p3 = BepC3(
            c(6),
            c(6),
            n=r6,
            e=0.5,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        self.downsample2 = ConvBNAct(
            c(6),
            c(7),
            3,
            2,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.Rep_n3 = BepC3(
            c(6) + c(7),
            c(8),
            n=r7,
            e=0.5,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        self.downsample1 = ConvBNAct(
            c(8),
            c(9),
            3,
            2,
            "relu",
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.Rep_n4 = BepC3(
            c(5) + c(9),
            c(10),
            n=r8,
            e=0.5,
            fused_bn=fused_bn,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        *,
        use_running_average: bool = True,
    ) -> list[jax.Array]:
        x3, x2, x1, x0 = inputs

        fpn_out0 = self.reduce_layer0(x0, use_running_average=use_running_average)
        f_concat_layer0 = self.Bifusion0(fpn_out0, x1, x2, use_running_average=use_running_average)
        f_out0 = self.Rep_p4(f_concat_layer0, use_running_average=use_running_average)

        fpn_out1 = self.reduce_layer1(f_out0, use_running_average=use_running_average)
        f_concat_layer1 = self.Bifusion1(fpn_out1, x2, x3, use_running_average=use_running_average)
        pan_out2 = self.Rep_p3(f_concat_layer1, use_running_average=use_running_average)

        down_feat1 = self.downsample2(pan_out2, use_running_average=use_running_average)
        pan_out1 = self.Rep_n3(
            jnp.concatenate([down_feat1, fpn_out1], axis=-1),
            use_running_average=use_running_average,
        )

        down_feat0 = self.downsample1(pan_out1, use_running_average=use_running_average)
        pan_out0 = self.Rep_n4(
            jnp.concatenate([down_feat0, fpn_out0], axis=-1),
            use_running_average=use_running_average,
        )

        return [pan_out2, pan_out1, pan_out0]
