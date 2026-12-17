"""Pure Flax NNX ConvNeXt backbone operating natively in NHWC layout."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import WeDetectConfig


class ConvNeXtBlock(nnx.Module):
    """ConvNeXt residual block in NHWC layout: 7x7 dwconv -> LN -> MLP -> LayerScale."""

    def __init__(
        self,
        dim: int,
        layer_scale_init_value: float = 1e-6,
        fused_gamma: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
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
            rngs=rngs,
        )
        self.norm = nnx.LayerNorm(
            num_features=dim,
            epsilon=1e-6,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.pwconv1 = nnx.Linear(dim, 4 * dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.pwconv2 = nnx.Linear(4 * dim, dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.fused_gamma = fused_gamma
        self.gamma = (
            None
            if fused_gamma
            else nnx.Param(jnp.full((dim,), layer_scale_init_value, dtype=param_dtype))
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        identity = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = jax.nn.gelu(x, approximate=False)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = x * self.gamma[...].astype(x.dtype)
        return identity + x


class ConvNeXtBackbone(nnx.Module):
    """Multi-scale ConvNeXt backbone returning 4 NHWC feature maps (strides 4, 8, 16, 32)."""

    def __init__(
        self,
        cfg: WeDetectConfig,
        fused_gamma: bool = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        depths = cfg.depths
        dims = cfg.dims

        self.stem_conv = nnx.Conv(
            in_features=3,
            out_features=dims[0],
            kernel_size=(4, 4),
            strides=(4, 4),
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.stem_norm = nnx.LayerNorm(
            num_features=dims[0],
            epsilon=1e-6,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        self.downsample_norms = nnx.List(
            [
                nnx.LayerNorm(
                    num_features=dims[i],
                    epsilon=1e-6,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for i in range(3)
            ]
        )
        self.downsample_convs = nnx.List(
            [
                nnx.Conv(
                    in_features=dims[i],
                    out_features=dims[i + 1],
                    kernel_size=(2, 2),
                    strides=(2, 2),
                    padding="VALID",
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for i in range(3)
            ]
        )

        self.stages = nnx.List(
            [
                nnx.List(
                    [
                        ConvNeXtBlock(
                            dim=dims[i],
                            fused_gamma=fused_gamma,
                            dtype=dtype,
                            param_dtype=param_dtype,
                            rngs=rngs,
                        )
                        for _ in range(depths[i])
                    ]
                )
                for i in range(4)
            ]
        )

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Forward pass.

        Args:
            x: Float array of shape ``(B, H, W, 3)`` in RGB [0, 1].

        Returns:
            Tuple of 4 stage feature maps ``(c2, c3, c4, c5)`` in NHWC.
        """
        outputs = []
        x = self.stem_norm(self.stem_conv(x))
        for block in self.stages[0]:
            x = block(x)
        outputs.append(x)

        for i in range(3):
            x = self.downsample_convs[i](self.downsample_norms[i](x))
            for block in self.stages[i + 1]:
                x = block(x)
            outputs.append(x)

        return (outputs[0], outputs[1], outputs[2], outputs[3])
