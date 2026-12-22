"""Pure Flax NNX inference quantization for Turing (SM 7.5) through Blackwell (SM 12.0).

Supports six 100%-Safetensors-compatible, Direct-PJRT-exportable quantization modules:
  1. ``QuantizedLinear`` (INT8 ``W8A8`` / ``W8A16``): native INT8 IMMA Tensor Cores on SM 7.5+.
  2. ``FP8Linear`` (E4M3FN FP8): Qwix ``*.kernel.array.{qvalue,scale}`` compatible; uses 2D
     ``dot_general(..., preferred_element_type=out_dtype)`` so XLA emits fast Triton/TensorCore
     FP8 GEMMs (~350 TFLOP/s on Blackwell instead of the slow FP32-output cuBLAS fallback).
  3. ``Int4Linear`` (Group-wise W4A16): packed ``uint8`` storage bitcast to native ``jnp.int4``
     inside XLA — 3.9× smaller weights, 100% portable StableHLO across SM 7.5–12.0 & CPU.
  4. ``MXFP8Linear`` (Blackwell SM 10.0/12.0): native ``jax.nn.scaled_matmul`` with block-32
     ``float8_e8m0fnu`` scales (stored as standard ``uint8`` in Safetensors, ~450 TFLOP/s).
  5. ``NVFP4Linear`` (Blackwell SM 10.0/12.0): native ``jax.nn.scaled_matmul`` with 4-bit
     ``float4_e2m1fn`` (stored as packed ``uint8``) + block-16 ``float8_e4m3fn`` scales +
     global ``float32`` scale (~550–710 TFLOP/s and 4× smaller weights).
  6. ``QuantizedEmbed`` (Per-row INT8 or packed-U8 INT4 embedding): compresses the 622–778 MB
     ``embed_tokens`` table by 2×–4× while supporting both lookup and tied ``lm_head`` ``attend``.
"""

import re
from collections.abc import Callable
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike


def _explicit_safe_gather(table: jax.Array, indices: jax.Array) -> jax.Array:
    """Gather rows along axis 0 while preserving Shardy ``AxisType.Explicit`` sharding."""
    idx_sharding = jax.typeof(indices).sharding
    if idx_sharding.mesh.empty:
        return table[indices]
    idx_spec = tuple(idx_sharding.spec) + (None,) * (indices.ndim - len(idx_sharding.spec))
    out_spec = P(*idx_spec, *((None,) * (table.ndim - 1)))
    return table.at[indices].get(out_sharding=NamedSharding(idx_sharding.mesh, out_spec))


# Core Transformer layers only (backward-compatible default).
DEFAULT_REF_QUANT_REGEX: str = (
    r"^(layers/\d+/(q_proj|k_proj|v_proj|qkv_proj|o_proj|gate_proj|up_proj|gate_up_proj|down_proj)"
    r"|visual/blocks/\d+/(qkv|proj|mlp_fc1|mlp_fc2))$"
)

# Full WeDetect-Ref coverage: also quantizes the 419–655 MB object_vision_projector,
# 201–218 MB visual mergers/deepstack_mergers, pos projectors, and merge linear,
# while preserving the tiny out_proj classifier head, patch_embed, norms, and ConvTranspose.
FULL_REF_QUANT_REGEX: str = (
    r"^(layers/\d+/(q_proj|k_proj|v_proj|qkv_proj|o_proj|gate_proj|up_proj|gate_up_proj|down_proj)"
    r"|visual/blocks/\d+/(qkv|proj|mlp_fc1|mlp_fc2)"
    r"|visual/merger/(fc1|fc2)"
    r"|visual/deepstack_mergers/\d+/(fc1|fc2)"
    r"|object_vision_projector/(fc1|fc2)"
    r"|image_pos_projector/(fc1|fc2)"
    r"|object_pos_projector/(fc1|fc2)"
    r"|merge)$"
)

# ConvNeXt pointwise MLP layers in WeDetect / WeDetect-Uni Vision Towers (72 layers on Large/Base).
CONVNEXT_PWCONV_QUANT_REGEX: str = r"^backbone/stages/\d+/\d+/pwconv[12]$"


class QuantizedLinear(nnx.Module):
    """Per-channel INT8 Linear supporting W8A8 (INT8 Tensor Cores) and W8A16 (FP16/BF16 compute).

    Weight layout matches ``nnx.Linear``: ``w_q`` has shape ``(in_features, out_features)``
    in ``int8``, and ``w_scale`` has shape ``(1, out_features)`` in ``float32`` so small
    channel scales never suffer FP16 subnormal precision loss.
    """

    def __init__(
        self,
        w_q: jax.Array,
        w_scale: jax.Array,
        bias: jax.Array | None = None,
        mode: str = "w8a8",
        out_dtype: DTypeLike = jnp.float16,
    ):
        if mode not in ("w8a8", "w8a16"):
            raise ValueError(
                f"Unsupported QuantizedLinear mode: {mode!r} (expected 'w8a8' or 'w8a16')"
            )
        self.w_q = nnx.Param(w_q)
        self.w_scale = nnx.Param(w_scale)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.mode = mode
        self.out_dtype = jnp.dtype(out_dtype)

    @classmethod
    def from_linear(
        cls,
        lin: nnx.Linear,
        mode: str = "w8a8",
        out_dtype: DTypeLike = jnp.float16,
    ) -> "QuantizedLinear":
        """Deterministically RTN-quantize an ``nnx.Linear`` weight per output channel."""
        w = lin.kernel[...].astype(jnp.float32)  # (I, O)
        absmax = jnp.maximum(jnp.max(jnp.abs(w), axis=0, keepdims=True), 1e-8)
        w_scale = (absmax / 127.0).astype(jnp.float32)
        w_q = jnp.clip(jnp.round(w / w_scale), -127.0, 127.0).astype(jnp.int8)
        bias = lin.bias[...].astype(out_dtype) if lin.bias is not None else None
        return cls(w_q=w_q, w_scale=w_scale, bias=bias, mode=mode, out_dtype=out_dtype)

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.mode == "w8a8":
            xf = x.astype(jnp.float32)
            a_scale = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / 127.0
            x_q = jnp.clip(jnp.round(xf / a_scale), -127.0, 127.0).astype(jnp.int8)
            acc = jax.lax.dot_general(
                x_q,
                self.w_q[...],
                dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
                preferred_element_type=jnp.int32,
            )
            w_sc = self.w_scale[...].reshape((1,) * (x.ndim - 1) + (-1,))
            y = (acc.astype(jnp.float32) * (a_scale * w_sc)).astype(self.out_dtype)
        else:
            # W8A16: zero activation quantization overhead, 2x lower weight HBM traffic.
            w_deq = (self.w_q[...].astype(jnp.float32) * self.w_scale[...]).astype(self.out_dtype)
            y = jax.lax.dot_general(
                x.astype(self.out_dtype),
                w_deq,
                dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(self.out_dtype)

        if self.bias is not None:
            b = self.bias[...].astype(self.out_dtype).reshape((1,) * (y.ndim - 1) + (-1,))
            y = y + b
        return y


class _FP8QArray(nnx.Module):
    """Inner state holder matching Qwix ``array.{qvalue,scale}`` attribute names."""

    def __init__(self, qvalue: jax.Array, scale: jax.Array):
        self.qvalue = nnx.Param(qvalue)
        self.scale = nnx.Param(scale)


class _FP8KernelHolder(nnx.Module):
    """Outer kernel holder matching Qwix ``kernel.array.{qvalue,scale}`` attribute names."""

    def __init__(self, qvalue: jax.Array, scale: jax.Array):
        self.array = _FP8QArray(qvalue, scale)


class FP8Linear(nnx.Module):
    """Per-channel E4M3FN FP8 Linear compatible with Qwix ``*.kernel.array.{qvalue,scale}`` state."""

    _FP8_MAX: float = 448.0

    def __init__(
        self,
        qvalue: jax.Array,
        scale: jax.Array,
        bias: jax.Array | None = None,
        out_dtype: DTypeLike = jnp.bfloat16,
        act_fp8: bool = True,
    ):
        self.kernel = _FP8KernelHolder(qvalue, scale)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.out_dtype = jnp.dtype(out_dtype)
        self.act_fp8 = act_fp8

    @classmethod
    def from_linear(
        cls,
        lin: nnx.Linear,
        out_dtype: DTypeLike = jnp.bfloat16,
        act_fp8: bool = True,
    ) -> "FP8Linear":
        """Deterministically RTN-quantize an ``nnx.Linear`` weight to ``float8_e4m3fn``."""
        w = lin.kernel[...].astype(jnp.float32)
        absmax = jnp.maximum(jnp.max(jnp.abs(w), axis=0, keepdims=True), 1e-8)
        scale_f32 = absmax / cls._FP8_MAX
        qval = jnp.clip(w / scale_f32, -cls._FP8_MAX, cls._FP8_MAX).astype(jnp.float8_e4m3fn)
        scale = scale_f32.astype(out_dtype)
        bias = lin.bias[...].astype(out_dtype) if lin.bias is not None else None
        return cls(qvalue=qval, scale=scale, bias=bias, out_dtype=out_dtype, act_fp8=act_fp8)

    def __call__(self, x: jax.Array) -> jax.Array:
        w_q = self.kernel.array.qvalue[...]
        w_scale = self.kernel.array.scale[...].astype(jnp.float32)
        in_f, out_f = w_q.shape
        orig_lead = x.shape[:-1]
        x2 = x.reshape(-1, in_f)

        if x2.shape[0] == 1:
            # Fused single-reduction GEMV for autoregressive M=1 decode:
            # zero activation quantization error, zero HBM temp allocation.
            y2 = (
                jnp.sum(
                    w_q.astype(jnp.float32) * x2.reshape(in_f, 1).astype(jnp.float32),
                    axis=0,
                    keepdims=True,
                )
                * w_scale
            ).astype(self.out_dtype)
        elif self.act_fp8:

            def _cpu_deq() -> jax.Array:
                w_deq = (w_q.astype(jnp.float32) * w_scale).astype(self.out_dtype)
                return jax.lax.dot_general(
                    x2.astype(self.out_dtype),
                    w_deq,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(self.out_dtype)

            def _accel_fp8() -> jax.Array:
                xf = x2.astype(jnp.float32)
                a_scale = (
                    jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / self._FP8_MAX
                )
                x_q = jnp.clip(xf / a_scale, -self._FP8_MAX, self._FP8_MAX).astype(
                    jnp.float8_e4m3fn
                )
                # Flattened 2D FP8 dot with BF16 epilogue avoids BOTH XLA's slow FP32-output
                # cuBLAS fallback (1.8x faster on Blackwell: 350 vs 194 TFLOP/s) AND float16
                # overflow (unscaled E4M3FN dot products routinely exceed 65,504) while keeping
                # Tensor Core FP32 internal accumulation.
                acc = jax.lax.dot_general(
                    x_q,
                    w_q,
                    dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.bfloat16,
                )
                return (acc.astype(jnp.float32) * (a_scale * w_scale)).astype(self.out_dtype)

            y2 = jax.lax.platform_dependent(cpu=_cpu_deq, default=_accel_fp8)
        else:
            w_deq = (w_q.astype(jnp.float32) * w_scale).astype(self.out_dtype)
            y2 = jax.lax.dot_general(
                x2.astype(self.out_dtype),
                w_deq,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(self.out_dtype)

        y = y2.reshape(*orig_lead, out_f)
        if self.bias is not None:
            b = self.bias[...].astype(self.out_dtype).reshape((1,) * (y.ndim - 1) + (-1,))
            y = y + b
        return y


def _choose_group_size(in_features: int, preferred: int = 128) -> int:
    for cand in (preferred, 128, 64, 32, 16):
        if cand <= preferred and in_features % cand == 0:
            return cand
    raise ValueError(f"in_features={in_features} is not divisible by any valid int4 group size")


class Int4Linear(nnx.Module):
    """Portable group-wise W4A16 INT4 Linear (Turing SM 7.5 through Blackwell SM 12.0 & CPU).

    Stores weights as standard Safetensors ``uint8`` of shape ``(in_features, out_features // 2)``
    packing two signed ``int4`` values per byte, and bitcasts to native ``jnp.int4`` inside XLA
    so Triton fuses sub-byte dequantization into the GEMM (~240-280 TFLOP/s, 3.9x smaller).
    """

    def __init__(
        self,
        w_q4_u8: jax.Array,
        w_scale: jax.Array,
        bias: jax.Array | None = None,
        out_dtype: DTypeLike = jnp.float16,
    ):
        self.w_q4_u8 = nnx.Param(w_q4_u8)
        self.w_scale = nnx.Param(w_scale)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.out_dtype = jnp.dtype(out_dtype)

    @classmethod
    def from_linear(
        cls,
        lin: nnx.Linear,
        group_size: int = 128,
        out_dtype: DTypeLike = jnp.float16,
    ) -> "Int4Linear":
        """Deterministically RTN-quantize an ``nnx.Linear`` weight to symmetric group-wise INT4."""
        w = lin.kernel[...].astype(jnp.float32)  # (K, N)
        k_dim, n_dim = w.shape
        if n_dim % 2 != 0:
            raise ValueError(f"Int4Linear requires even out_features, got {n_dim}")
        g = _choose_group_size(k_dim, preferred=group_size)
        w_g = w.reshape(k_dim // g, g, n_dim)
        absmax = jnp.maximum(jnp.max(jnp.abs(w_g), axis=1, keepdims=True), 1e-8)
        scale_f32 = absmax / 7.0
        w_i4 = jnp.clip(jnp.round(w_g / scale_f32), -7.0, 7.0).astype(jnp.int4)
        w_u8 = jax.lax.bitcast_convert_type(w_i4.reshape(k_dim, n_dim // 2, 2), jnp.uint8)
        w_scale = scale_f32.astype(out_dtype)
        bias = lin.bias[...].astype(out_dtype) if lin.bias is not None else None
        return cls(w_q4_u8=w_u8, w_scale=w_scale, bias=bias, out_dtype=out_dtype)

    def __call__(self, x: jax.Array) -> jax.Array:
        wu8 = self.w_q4_u8[...]
        w_scale = self.w_scale[...].astype(self.out_dtype)  # (num_groups, 1, N)
        k_dim = wu8.shape[0]
        n_dim = wu8.shape[1] * 2
        num_groups = w_scale.shape[0]
        g = k_dim // num_groups

        orig_lead = x.shape[:-1]
        x2 = x.reshape(-1, k_dim).astype(self.out_dtype)
        if x2.shape[0] == 1:
            # Fused single-reduction W4A16 GEMV for M=1 decode: eliminates 38-50 MB/layer
            # dequantized weight HBM materialization (tmp ~0.1 MB) across SM 7.5-12.0 & CPU.
            w_i4 = jax.lax.bitcast_convert_type(wu8, jnp.int4).reshape(num_groups, g, n_dim)
            xg = x2.reshape(num_groups, g, 1).astype(jnp.float32)
            y2 = jnp.sum(
                w_i4.astype(jnp.float32) * w_scale.astype(jnp.float32) * xg,
                axis=(0, 1),
            ).astype(self.out_dtype)[None, :]
        else:
            # Guard giant K matrices (e.g. object_vision_projector.fc1: 100,352 x 2,048 = 411 MB in FP16)
            # from materializing a single huge dequantized weight tensor in XLA temp VRAM when M is small.
            if k_dim * n_dim * 2 > 64_000_000 and num_groups >= 7:
                chunk_g = next((c for c in (7, 8, 4, 2) if num_groups % c == 0), 1)
            else:
                chunk_g = 1

            if chunk_g > 1:
                g_per_c = num_groups // chunk_g
                k_per_c = g_per_c * g
                x_c = x2.reshape(-1, chunk_g, k_per_c)
                wu8_c = wu8.reshape(chunk_g, k_per_c, n_dim // 2)
                wsc_c = w_scale.reshape(chunk_g, g_per_c, 1, n_dim)

                def _accum_chunk(acc: jax.Array, inputs: tuple[jax.Array, jax.Array, jax.Array]):
                    xc_i, wu8_i, wsc_i = inputs
                    wi4 = jax.lax.bitcast_convert_type(wu8_i, jnp.int4).reshape(g_per_c, g, n_dim)
                    w_deq_i = (wi4.astype(self.out_dtype) * wsc_i).reshape(k_per_c, n_dim)
                    part = jax.lax.dot_general(
                        xc_i,
                        w_deq_i,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    return acc + part, None

                init_acc = jnp.zeros((x2.shape[0], n_dim), dtype=jnp.float32)
                y2_f32, _ = jax.lax.scan(
                    _accum_chunk,
                    init_acc,
                    (jnp.swapaxes(x_c, 0, 1), wu8_c, wsc_c),
                )
                y2 = y2_f32.astype(self.out_dtype)
            else:
                w_i4 = jax.lax.bitcast_convert_type(wu8, jnp.int4).reshape(num_groups, g, n_dim)
                w_deq = (w_i4.astype(self.out_dtype) * w_scale).reshape(k_dim, n_dim)
                # preferred_element_type=out_dtype enables fused Triton W4A16 GEMM on GPU
                # while Tensor Cores accumulate internally in FP32; CPU uses explicit FP32.
                y2 = jax.lax.platform_dependent(
                    cpu=lambda: jax.lax.dot_general(
                        x2,
                        w_deq,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(self.out_dtype),
                    default=lambda: jax.lax.dot_general(
                        x2,
                        w_deq,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=self.out_dtype,
                    ).astype(self.out_dtype),
                )
        y = y2.reshape(*orig_lead, n_dim)
        if self.bias is not None:
            b = self.bias[...].astype(self.out_dtype).reshape((1,) * (y.ndim - 1) + (-1,))
            y = y + b
        return y


class MXFP8Linear(nnx.Module):
    """Blackwell SM 10.0/12.0 native block-32 MXFP8 Linear via ``jax.nn.scaled_matmul``.

    Stores ``w_mxfp8: (N, K) float8_e4m3fn`` and ``w_e8m0_u8: (N, K // 32) uint8`` (bitcast to
    ``float8_e8m0fnu`` inside XLA) so checkpoints remain 100% standard Safetensors.
    """

    _BLOCK: int = 32
    _FP8_MAX: float = 448.0

    def __init__(
        self,
        w_mxfp8: jax.Array,
        w_e8m0_u8: jax.Array,
        bias: jax.Array | None = None,
        out_dtype: DTypeLike = jnp.bfloat16,
    ):
        self.w_mxfp8 = nnx.Param(w_mxfp8)
        self.w_e8m0_u8 = nnx.Param(w_e8m0_u8)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.out_dtype = jnp.dtype(out_dtype)

    @classmethod
    def from_linear(
        cls,
        lin: nnx.Linear,
        out_dtype: DTypeLike = jnp.bfloat16,
    ) -> "MXFP8Linear":
        """Quantize ``nnx.Linear`` to block-32 MXFP8 with power-of-two ``float8_e8m0fnu`` scales."""
        w_t = lin.kernel[...].astype(jnp.float32).T  # (N, K)
        n_dim, k_dim = w_t.shape
        if k_dim % cls._BLOCK != 0:
            raise ValueError(f"MXFP8Linear requires K % 32 == 0, got K={k_dim}")
        w_g = w_t.reshape(n_dim, k_dim // cls._BLOCK, cls._BLOCK)
        bmax = jnp.maximum(jnp.max(jnp.abs(w_g), axis=-1), 1e-12) / cls._FP8_MAX
        e8m0 = (2.0 ** jnp.ceil(jnp.log2(bmax))).astype(jnp.float8_e8m0fnu)
        w_q = jnp.clip(
            w_g / e8m0.astype(jnp.float32)[..., None], -cls._FP8_MAX, cls._FP8_MAX
        ).astype(jnp.float8_e4m3fn)
        w_e8m0_u8 = jax.lax.bitcast_convert_type(e8m0, jnp.uint8)
        bias = lin.bias[...].astype(out_dtype) if lin.bias is not None else None
        return cls(
            w_mxfp8=w_q.reshape(n_dim, k_dim),
            w_e8m0_u8=w_e8m0_u8,
            bias=bias,
            out_dtype=out_dtype,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        w_q = self.w_mxfp8[...]  # (N, K)
        w_sc = jax.lax.bitcast_convert_type(self.w_e8m0_u8[...], jnp.float8_e8m0fnu)  # (N, K//32)
        n_dim, k_dim = w_q.shape
        orig_lead = x.shape[:-1]
        x2 = x.reshape(-1, k_dim)

        if x2.shape[0] == 1:
            # Fused single-reduction MXFP8 GEMV for M=1 decode (~1.78 TB/s, tmp ~0.1 MB).
            xg = x2.reshape(1, k_dim // self._BLOCK, self._BLOCK).astype(jnp.float32)
            w_f32 = w_q.reshape(n_dim, k_dim // self._BLOCK, self._BLOCK).astype(jnp.float32)
            y2 = jnp.sum(
                w_f32 * w_sc.astype(jnp.float32)[..., None] * xg,
                axis=(1, 2),
            ).astype(self.out_dtype)
            y = y2.reshape(*orig_lead, n_dim)
        else:

            def _cpu_mxfp8() -> jax.Array:
                w_deq = (
                    w_q.reshape(n_dim, k_dim // self._BLOCK, self._BLOCK).astype(jnp.float32)
                    * w_sc.astype(jnp.float32)[..., None]
                ).reshape(n_dim, k_dim)
                return jax.lax.dot_general(
                    x2.astype(jnp.float32),
                    w_deq,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(self.out_dtype)

            def _accel_mxfp8() -> jax.Array:
                xf = x2.reshape(1, -1, k_dim).astype(jnp.float32)
                xg = xf.reshape(1, -1, k_dim // self._BLOCK, self._BLOCK)
                xbmax = jnp.maximum(jnp.max(jnp.abs(xg), axis=-1), 1e-12) / self._FP8_MAX
                x_sc = (2.0 ** jnp.ceil(jnp.log2(xbmax))).astype(jnp.float8_e8m0fnu)
                x_q = jnp.clip(
                    xg / x_sc.astype(jnp.float32)[..., None], -self._FP8_MAX, self._FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                out = jax.nn.scaled_matmul(
                    x_q.reshape(1, -1, k_dim),
                    w_q[None, :, :],
                    x_sc,
                    w_sc[None, :, :],
                    preferred_element_type=self.out_dtype,
                )
                return out.reshape(-1, n_dim).astype(self.out_dtype)

            y2 = jax.lax.platform_dependent(cpu=_cpu_mxfp8, default=_accel_mxfp8)
            y = y2.reshape(*orig_lead, n_dim)

        if self.bias is not None:
            b = self.bias[...].astype(self.out_dtype).reshape((1,) * (y.ndim - 1) + (-1,))
            y = y + b
        return y


class NVFP4Linear(nnx.Module):
    """Blackwell SM 10.0/12.0 native block-16 NVFP4 Linear via ``jax.nn.scaled_matmul``.

    Uses two-level scaling (per-16-element ``float8_e4m3fn`` block scales + scalar ``float32``
    tensor scale) with ``float4_e2m1fn`` weights packed as standard Safetensors ``uint8`` of
    shape ``(N, K // 2)`` (~550–710 TFLOP/s on Blackwell and 3.6× smaller than BF16).
    """

    _BLOCK: int = 16
    _FP4_MAX: float = 6.0
    _FP8_MAX: float = 448.0
    # Smallest positive float8_e4m3fn subnormal (2^-9 = 0.001953125); values < 2^-10 flush to 0.0
    # and would cause 0.0 / 0.0 = NaN on zero-padded 16-element blocks.
    _FP8_MIN_POS: float = float(2.0**-9)

    def __init__(
        self,
        w_fp4_u8: jax.Array,
        w_block_scale: jax.Array,
        w_global_scale: jax.Array,
        bias: jax.Array | None = None,
        out_dtype: DTypeLike = jnp.bfloat16,
    ):
        self.w_fp4_u8 = nnx.Param(w_fp4_u8)
        self.w_block_scale = nnx.Param(w_block_scale)
        self.w_global_scale = nnx.Param(w_global_scale)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.out_dtype = jnp.dtype(out_dtype)

    @classmethod
    def from_linear(
        cls,
        lin: nnx.Linear,
        out_dtype: DTypeLike = jnp.bfloat16,
    ) -> "NVFP4Linear":
        """Quantize ``nnx.Linear`` to two-level NVFP4 (``float4_e2m1fn`` + ``float8_e4m3fn``)."""
        w_t = lin.kernel[...].astype(jnp.float32).T  # (N, K)
        n_dim, k_dim = w_t.shape
        if k_dim % cls._BLOCK != 0:
            raise ValueError(f"NVFP4Linear requires K % 16 == 0, got K={k_dim}")
        w_g = w_t.reshape(n_dim, k_dim // cls._BLOCK, cls._BLOCK)
        w_global = jnp.maximum(jnp.max(jnp.abs(w_t)), 1e-8) / (cls._FP4_MAX * cls._FP8_MAX)
        w_bmax = jnp.maximum(jnp.max(jnp.abs(w_g), axis=-1), 1e-8) / cls._FP4_MAX
        w_bsc = jnp.clip(w_bmax / w_global, cls._FP8_MIN_POS, cls._FP8_MAX).astype(
            jnp.float8_e4m3fn
        )
        w_eff = (w_bsc.astype(jnp.float32) * w_global)[..., None]
        w_fp4 = jnp.clip(w_g / w_eff, -cls._FP4_MAX, cls._FP4_MAX).astype(jnp.float4_e2m1fn)
        w_fp4_u8 = jax.lax.bitcast_convert_type(w_fp4.reshape(n_dim, k_dim // 2, 2), jnp.uint8)
        bias = lin.bias[...].astype(out_dtype) if lin.bias is not None else None
        return cls(
            w_fp4_u8=w_fp4_u8,
            w_block_scale=w_bsc,
            w_global_scale=w_global.astype(jnp.float32),
            bias=bias,
            out_dtype=out_dtype,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        wu8 = self.w_fp4_u8[...]  # (N, K // 2) uint8
        w_bsc = self.w_block_scale[...]  # (N, K // 16) float8_e4m3fn
        w_glob = jnp.squeeze(self.w_global_scale[...]).astype(jnp.float32)
        n_dim = wu8.shape[0]
        k_dim = wu8.shape[1] * 2
        orig_lead = x.shape[:-1]
        x2 = x.reshape(-1, k_dim)

        if x2.shape[0] == 1:
            # Fused single-reduction NVFP4 GEMV for M=1 decode: eliminates 38.4 MB/layer
            # scaled_matmul workspace bloat, avoids FP4 activation quantization error, and
            # cuts HBM traffic ~3.5x vs BF16.
            xg = x2.reshape(1, k_dim // self._BLOCK, self._BLOCK).astype(jnp.float32)
            w_f4 = jax.lax.bitcast_convert_type(wu8, jnp.float4_e2m1fn).reshape(
                n_dim, k_dim // self._BLOCK, self._BLOCK
            )
            y2 = (
                jnp.sum(
                    w_f4.astype(jnp.float32) * w_bsc.astype(jnp.float32)[..., None] * xg,
                    axis=(1, 2),
                )
                * w_glob
            ).astype(self.out_dtype)
            y = y2.reshape(*orig_lead, n_dim)
        else:

            def _cpu_nvfp4() -> jax.Array:
                w_fp4 = jax.lax.bitcast_convert_type(wu8, jnp.float4_e2m1fn).reshape(n_dim, k_dim)
                w_deq = (
                    w_fp4.reshape(n_dim, k_dim // self._BLOCK, self._BLOCK).astype(jnp.float32)
                    * (w_bsc.astype(jnp.float32) * w_glob)[..., None]
                ).reshape(n_dim, k_dim)
                return jax.lax.dot_general(
                    x2.astype(jnp.float32),
                    w_deq,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(self.out_dtype)

            def _accel_nvfp4() -> jax.Array:
                w_fp4 = jax.lax.bitcast_convert_type(wu8, jnp.float4_e2m1fn).reshape(n_dim, k_dim)
                xf = x2.reshape(1, -1, k_dim).astype(jnp.float32)
                # Per-row outer scale decouples B > 1 batch items and H-strip ConvNeXt tiles while
                # _FP8_MIN_POS (2^-9) guarantees x_bsc > 0 in float8_e4m3fn (zero NaNs).
                xg = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / (
                    self._FP4_MAX * self._FP8_MAX
                )
                xg16 = xf.reshape(1, -1, k_dim // self._BLOCK, self._BLOCK)
                xbmax = jnp.maximum(jnp.max(jnp.abs(xg16), axis=-1), 1e-8) / self._FP4_MAX
                x_bsc = jnp.clip(xbmax / xg, self._FP8_MIN_POS, self._FP8_MAX).astype(
                    jnp.float8_e4m3fn
                )
                x_eff = (x_bsc.astype(jnp.float32) * xg)[..., None]
                x_fp4 = jnp.clip(xg16 / x_eff, -self._FP4_MAX, self._FP4_MAX).astype(
                    jnp.float4_e2m1fn
                )
                raw = jax.nn.scaled_matmul(
                    x_fp4.reshape(1, -1, k_dim),
                    w_fp4[None, :, :],
                    x_bsc,
                    w_bsc[None, :, :],
                    preferred_element_type=jnp.bfloat16,
                )
                return (
                    (raw.astype(jnp.float32) * (xg * w_glob))
                    .reshape(-1, n_dim)
                    .astype(self.out_dtype)
                )

            y2 = jax.lax.platform_dependent(cpu=_cpu_nvfp4, default=_accel_nvfp4)
            y = y2.reshape(*orig_lead, n_dim)

        if self.bias is not None:
            b = self.bias[...].astype(self.out_dtype).reshape((1,) * (y.ndim - 1) + (-1,))
            y = y + b
        return y


class QuantizedEmbed(nnx.Module):
    """Per-row quantized Embedding (INT8 or packed-U8 INT4) with tied ``attend`` support.

    Compresses ``embed_tokens`` (622 MB on Ref-2B, 778 MB on Ref-4B) by 2× (8-bit) or 4× (4-bit)
    using 100% standard Safetensors dtypes (``I8`` or packed ``U8``) and pure StableHLO ops.
    """

    def __init__(
        self,
        w_q: jax.Array,
        w_scale: jax.Array,
        bits: int = 8,
        out_dtype: DTypeLike = jnp.bfloat16,
    ):
        if bits not in (4, 8):
            raise ValueError(f"QuantizedEmbed supports bits in (4, 8), got {bits}")
        self.bits = bits
        self.out_dtype = jnp.dtype(out_dtype)
        if bits == 8:
            self.w_q: nnx.Param[jax.Array] | None = nnx.Param(w_q)
            self.w_q4_u8: nnx.Param[jax.Array] | None = None
        else:
            self.w_q = None
            self.w_q4_u8 = nnx.Param(w_q)
        self.w_scale = nnx.Param(w_scale)

    @classmethod
    def from_embed(
        cls,
        emb: nnx.Embed,
        bits: int = 8,
        out_dtype: DTypeLike = jnp.bfloat16,
    ) -> "QuantizedEmbed":
        """Deterministically RTN-quantize an ``nnx.Embed`` table per vocabulary row."""
        w = emb.embedding[...].astype(jnp.float32)  # (V, D)
        v_dim, d_dim = w.shape
        if bits == 8:
            scale_f32 = jnp.maximum(jnp.max(jnp.abs(w), axis=-1, keepdims=True), 1e-8) / 127.0
            w_q = jnp.clip(jnp.round(w / scale_f32), -127.0, 127.0).astype(jnp.int8)
            return cls(w_q=w_q, w_scale=scale_f32.astype(out_dtype), bits=8, out_dtype=out_dtype)
        if bits == 4:
            if d_dim % 2 != 0:
                raise ValueError(f"4-bit QuantizedEmbed requires even dim, got {d_dim}")
            scale_f32 = jnp.maximum(jnp.max(jnp.abs(w), axis=-1, keepdims=True), 1e-8) / 7.0
            w_i4 = jnp.clip(jnp.round(w / scale_f32), -7.0, 7.0).astype(jnp.int4)
            w_u8 = jax.lax.bitcast_convert_type(w_i4.reshape(v_dim, d_dim // 2, 2), jnp.uint8)
            return cls(w_q=w_u8, w_scale=scale_f32.astype(out_dtype), bits=4, out_dtype=out_dtype)
        raise ValueError(f"Unsupported bits={bits}")

    def _dequant_rows(self, q_rows: jax.Array, sc_rows: jax.Array) -> jax.Array:
        if self.bits == 8:
            return (q_rows.astype(self.out_dtype) * sc_rows.astype(self.out_dtype)).astype(
                self.out_dtype
            )
        # 4-bit packed uint8 -> int4 -> out_dtype
        lead = q_rows.shape[:-1]
        d_dim = q_rows.shape[-1] * 2
        i4 = jax.lax.bitcast_convert_type(q_rows, jnp.int4).reshape(*lead, d_dim)
        return (i4.astype(self.out_dtype) * sc_rows.astype(self.out_dtype)).astype(self.out_dtype)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        q_table = self.w_q[...] if self.bits == 8 else self.w_q4_u8[...]  # type: ignore[index]
        return self._dequant_rows(
            _explicit_safe_gather(q_table, inputs),
            _explicit_safe_gather(self.w_scale[...], inputs),
        )

    def attend(self, query: jax.Array) -> jax.Array:
        """Tied ``lm_head`` projection ``(..., D) @ (V, D)^T -> (..., V)`` in float32.

        Uses scale-after-dot fusion so the full ``(V, D)`` embedding table (622–778 MB)
        is never materialized in HBM:
          - For ``M == 1`` decode: single fused ``jnp.sum`` matvec (**0.0 MB** temp VRAM,
            ~1.0–1.2 TB/s, **6.3× faster** than full dequant on 4-bit).
          - For ``M > 1`` prefill/training: chunked-V ``lax.scan`` (**9× lower** temp VRAM).
        """
        q_table = self.w_q[...] if self.bits == 8 else self.w_q4_u8[...]  # type: ignore[index]
        w_scale = self.w_scale[...].astype(jnp.float32)  # (V, 1)
        v_dim = q_table.shape[0]
        d_dim = q_table.shape[1] if self.bits == 8 else q_table.shape[1] * 2
        orig_lead = query.shape[:-1]
        q2 = query.reshape(-1, d_dim)

        if q2.shape[0] == 1:
            if self.bits == 8:
                dots = jnp.sum(
                    q_table.astype(jnp.float32) * q2.astype(jnp.float32),
                    axis=1,
                )
            else:
                i4 = jax.lax.bitcast_convert_type(q_table, jnp.int4)  # (V, D//2, 2)
                q_pair = q2.reshape(1, d_dim // 2, 2).astype(jnp.float32)
                dots = jnp.sum(i4.astype(jnp.float32) * q_pair, axis=(1, 2))
            logits = dots * w_scale.reshape(v_dim)
            return logits.reshape(*orig_lead, v_dim)

        # M > 1: chunk vocabulary dimension when full dequant would exceed 64 MB.
        chunks = (
            next((c for c in (16, 8, 4, 2) if v_dim % c == 0), 1)
            if v_dim * d_dim * 2 > 64_000_000
            else 1
        )
        if chunks > 1:
            vc = v_dim // chunks
            qt_c = q_table.reshape(chunks, vc, -1)
            sc_c = w_scale.reshape(chunks, vc)
            q_cast = q2.astype(self.out_dtype)

            def _chunk_body(carry: None, xs: tuple[jax.Array, jax.Array]) -> tuple[None, jax.Array]:
                w_blk, s_blk = xs
                if self.bits == 8:
                    w_f = w_blk.astype(self.out_dtype)
                else:
                    w_f = (
                        jax.lax.bitcast_convert_type(w_blk, jnp.int4)
                        .reshape(vc, d_dim)
                        .astype(self.out_dtype)
                    )
                dots_blk = jax.lax.dot_general(
                    q_cast,
                    w_f,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                return carry, dots_blk * s_blk[None, :]

            _, out_c = jax.lax.scan(_chunk_body, None, (qt_c, sc_c))  # (chunks, M, vc)
            return jnp.swapaxes(out_c, 0, 1).reshape(*orig_lead, v_dim)

        # Small vocabulary fallback: direct scale-after-dot.
        if self.bits == 8:
            w_f = q_table.astype(self.out_dtype)
        else:
            w_f = (
                jax.lax.bitcast_convert_type(q_table, jnp.int4)
                .reshape(v_dim, d_dim)
                .astype(self.out_dtype)
            )
        dots = jax.lax.dot_general(
            q2.astype(self.out_dtype),
            w_f,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        return (dots * w_scale.reshape(1, v_dim)).reshape(*orig_lead, v_dim)


def _replace_matching_linears(
    module: nnx.Module,
    include_regex: str,
    replacer: Callable[[nnx.Linear], Any],
) -> int:
    pattern = re.compile(include_regex)
    count = 0

    def _walk(obj: nnx.Module | nnx.List, prefix: str) -> None:
        nonlocal count
        if isinstance(obj, nnx.List):
            for idx in range(len(obj)):
                child = obj[idx]
                cpath = f"{prefix}/{idx}" if prefix else str(idx)
                if isinstance(child, nnx.Linear) and pattern.search(cpath):
                    obj[idx] = replacer(child)
                    count += 1
                elif isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child, cpath)
            return

        if isinstance(obj, nnx.Module):
            for attr, child in list(vars(obj).items()):
                if attr.startswith("_"):
                    continue
                cpath = f"{prefix}/{attr}" if prefix else attr
                if isinstance(child, nnx.Linear) and pattern.search(cpath):
                    setattr(obj, attr, replacer(child))
                    count += 1
                elif isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child, cpath)

    _walk(module, "")
    return count


def quantize_linears_int8(
    module: nnx.Module,
    include_regex: str = DEFAULT_REF_QUANT_REGEX,
    mode: str = "w8a8",
    out_dtype: DTypeLike = jnp.float16,
) -> int:
    """In-place replace matching ``nnx.Linear`` submodules with ``QuantizedLinear``."""
    return _replace_matching_linears(
        module,
        include_regex,
        lambda child: QuantizedLinear.from_linear(child, mode=mode, out_dtype=out_dtype),
    )


def quantize_linears_fp8(
    module: nnx.Module,
    include_regex: str = DEFAULT_REF_QUANT_REGEX,
    out_dtype: DTypeLike = jnp.bfloat16,
    act_fp8: bool = True,
) -> int:
    """In-place replace matching ``nnx.Linear`` submodules with ``FP8Linear``."""
    return _replace_matching_linears(
        module,
        include_regex,
        lambda child: FP8Linear.from_linear(child, out_dtype=out_dtype, act_fp8=act_fp8),
    )


def quantize_linears_int4(
    module: nnx.Module,
    include_regex: str = FULL_REF_QUANT_REGEX,
    group_size: int = 128,
    out_dtype: DTypeLike = jnp.float16,
) -> int:
    """In-place replace matching ``nnx.Linear`` submodules with portable W4A16 ``Int4Linear``."""
    return _replace_matching_linears(
        module,
        include_regex,
        lambda child: Int4Linear.from_linear(child, group_size=group_size, out_dtype=out_dtype),
    )


def quantize_linears_mxfp8(
    module: nnx.Module,
    include_regex: str = FULL_REF_QUANT_REGEX,
    out_dtype: DTypeLike = jnp.bfloat16,
) -> int:
    """In-place replace matching ``nnx.Linear`` submodules with Blackwell ``MXFP8Linear``."""
    return _replace_matching_linears(
        module,
        include_regex,
        lambda child: MXFP8Linear.from_linear(child, out_dtype=out_dtype),
    )


def quantize_linears_nvfp4(
    module: nnx.Module,
    include_regex: str = FULL_REF_QUANT_REGEX,
    out_dtype: DTypeLike = jnp.bfloat16,
) -> int:
    """In-place replace matching ``nnx.Linear`` submodules with Blackwell ``NVFP4Linear``."""
    return _replace_matching_linears(
        module,
        include_regex,
        lambda child: NVFP4Linear.from_linear(child, out_dtype=out_dtype),
    )


def quantize_embed(
    module: nnx.Module,
    attr: str = "embed_tokens",
    bits: int = 8,
    out_dtype: DTypeLike = jnp.bfloat16,
) -> None:
    """In-place replace an ``nnx.Embed`` attribute on ``module`` with ``QuantizedEmbed``."""
    child = getattr(module, attr)
    if not isinstance(child, nnx.Embed):
        raise TypeError(f"Expected nnx.Embed at {attr!r}, got {type(child).__name__}")
    setattr(module, attr, QuantizedEmbed.from_embed(child, bits=bits, out_dtype=out_dtype))
