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
        approx_gelu: bool = False,
        mlp_tile_strips: int = 1,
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
        self.approx_gelu = approx_gelu
        self.mlp_tile_strips = mlp_tile_strips
        self.mlp_tile_min_bytes = 64_000_000
        self.gamma = (
            None
            if fused_gamma
            else nnx.Param(jnp.full((dim,), layer_scale_init_value, dtype=param_dtype))
        )

    def _apply_mlp(self, x: jax.Array) -> jax.Array:
        x = self.norm(x)
        x = self.pwconv1(x)
        # Note: approx_gelu=True lowers to a single native TFLite `GELU` op in LiteRT
        # (vs 47 ops + 2 XNNPACK delegate splits for `erf`), giving ~2x CPU speedup & -40% RAM.
        x = jax.nn.gelu(x, approximate=self.approx_gelu)
        x = self.pwconv2(x)
        if self.gamma is not None:
            g = self.gamma[...].astype(x.dtype).reshape((1,) * (x.ndim - 1) + (-1,))
            x = x * g
        return x

    def __call__(self, x: jax.Array) -> jax.Array:
        identity = x
        x = self.dwconv(x)
        b, h, w, c = x.shape
        strips = self.mlp_tile_strips
        # Optional L2-cache spatial tiling for high-resolution 1280px Stage-0/1 feature maps
        # (cuts WeDetect-Large MXFP8/NVFP4 temp VRAM by 44-47%: 374 -> 197 MB at 0ms penalty).
        if strips > 1 and h * w * 4 * c * 2 > self.mlp_tile_min_bytes and h % strips == 0:
            xs = x.reshape(b, strips, h // strips, w, c)

            def _strip_body(carry: None, strip: jax.Array) -> tuple[None, jax.Array]:
                return carry, self._apply_mlp(strip)

            _, ys = jax.lax.scan(_strip_body, None, jnp.swapaxes(xs, 0, 1))
            x = jnp.swapaxes(ys, 0, 1).reshape(b, h, w, c)
        else:
            x = self._apply_mlp(x)
        return identity + x


def set_convnext_mlp_tiling(module: nnx.Module, strips: int = 4) -> int:
    """Enable/disable spatial H-strip MLP tiling on all ``ConvNeXtBlock`` submodules in-place."""
    count = 0

    def _walk(obj: nnx.Module | nnx.List) -> None:
        nonlocal count
        if isinstance(obj, ConvNeXtBlock):
            obj.mlp_tile_strips = strips
            count += 1
            return
        if isinstance(obj, nnx.List):
            for item in obj:
                if isinstance(item, (nnx.Module, nnx.List)):
                    _walk(item)
            return
        if isinstance(obj, nnx.Module):
            for attr, child in vars(obj).items():
                if not attr.startswith("_") and isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child)

    _walk(module)
    return count


def set_convnext_approx_gelu(module: nnx.Module, enabled: bool = True) -> int:
    """Toggle ``approx_gelu`` on all ``ConvNeXtBlock`` submodules in-place (e.g. for LiteRT)."""
    count = 0

    def _walk(obj: nnx.Module | nnx.List) -> None:
        nonlocal count
        if isinstance(obj, ConvNeXtBlock):
            obj.approx_gelu = enabled
            count += 1
            return
        if isinstance(obj, nnx.List):
            for item in obj:
                if isinstance(item, (nnx.Module, nnx.List)):
                    _walk(item)
            return
        if isinstance(obj, nnx.Module):
            for attr, child in vars(obj).items():
                if not attr.startswith("_") and isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child)

    _walk(module)
    return count


class ConvNeXtBackbone(nnx.Module):
    """Multi-scale ConvNeXt backbone returning 4 NHWC feature maps (strides 4, 8, 16, 32)."""

    def __init__(
        self,
        cfg: WeDetectConfig,
        fused_gamma: bool = False,
        use_remat: bool | tuple[int, ...] = False,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.use_remat: bool | tuple[int, ...] = use_remat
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

        def _remat_stage(stage_idx: int) -> bool:
            if isinstance(self.use_remat, bool):
                return self.use_remat
            return stage_idx in self.use_remat

        outputs = []
        x = self.stem_norm(self.stem_conv(x))
        remat0 = _remat_stage(0)
        for block in self.stages[0]:
            x = nnx.remat(lambda mod, inp: mod(inp))(block, x) if remat0 else block(x)
        outputs.append(x)

        for i in range(3):
            x = self.downsample_convs[i](self.downsample_norms[i](x))
            remat_i = _remat_stage(i + 1)
            for block in self.stages[i + 1]:
                x = nnx.remat(lambda mod, inp: mod(inp))(block, x) if remat_i else block(x)
            outputs.append(x)

        return (outputs[0], outputs[1], outputs[2], outputs[3])
