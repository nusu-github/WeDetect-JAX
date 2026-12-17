"""Pure Flax NNX INT8 (W8A8 / W8A16) & FP8 (E4M3FN) quantization for Turing through Blackwell GPUs.

Why dedicated NNX modules for inference quantization:
  1. Qwix 0.1.10 has an upstream bug where ``PtqProvider`` zeroes out ``qvalue`` when
     input/weight dtype is ``jnp.float16`` (verified on JAX 0.12.1 + Qwix 0.1.10).
  2. Rescaling ``int32`` Tensor Core accumulations in ``float32`` before casting to
     ``float16`` eliminates FP16 overflow (max 65504) while exploiting native INT8 IMMA
     Tensor Cores on Turing (SM 7.5, e.g. T4 130 TOPS) through Blackwell (SM 12.0).
  3. ``FP8Linear`` preserves exact Qwix ``*.kernel.array.{qvalue,scale}`` state-dict compatibility
     so Qwix-saved ``*_fp8.safetensors`` checkpoints load directly without dummy PTQ tracing
     and run on both Hopper/Blackwell FP8 Tensor Cores and CPU dequantize fallback.
  4. Emits 100% portable StableHLO ops for Direct PJRT C++ AOT compilation.
"""

import re

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

# Excludes out_proj classifier, embeddings, lm_head, norms, ConvTranspose, and small RoI projectors.
DEFAULT_REF_QUANT_REGEX: str = (
    r"^(layers/\d+/(q_proj|k_proj|v_proj|qkv_proj|o_proj|gate_proj|up_proj|gate_up_proj|down_proj)"
    r"|visual/blocks/\d+/(qkv|proj|mlp_fc1|mlp_fc2))$"
)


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
            y = (acc.astype(jnp.float32) * (a_scale * self.w_scale[...])).astype(self.out_dtype)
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
            y = y + self.bias[...].astype(self.out_dtype)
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
        if self.act_fp8 and jax.default_backend() != "cpu":
            xf = x.astype(jnp.float32)
            a_scale = (
                jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / self._FP8_MAX
            )
            x_q = jnp.clip(xf / a_scale, -self._FP8_MAX, self._FP8_MAX).astype(jnp.float8_e4m3fn)
            acc = jax.lax.dot_general(
                x_q,
                w_q,
                dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            y = (acc * (a_scale * w_scale)).astype(self.out_dtype)
        else:
            w_deq = (w_q.astype(jnp.float32) * w_scale).astype(self.out_dtype)
            y = jax.lax.dot_general(
                x.astype(self.out_dtype),
                w_deq,
                dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(self.out_dtype)

        if self.bias is not None:
            y = y + self.bias[...].astype(self.out_dtype)
        return y


def _replace_matching_linears(
    module: nnx.Module,
    include_regex: str,
    replacer,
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
