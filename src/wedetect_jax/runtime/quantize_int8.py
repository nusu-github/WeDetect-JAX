"""Pure Flax NNX INT8 quantization (W8A8 INT8 Tensor Cores & W8A16 weight-only) for Turing+ GPUs.

Why a dedicated NNX module instead of Qwix PTQ for FP16 Turing targets:
  1. Qwix 0.1.10 has an upstream bug where ``PtqProvider`` zeroes out ``qvalue`` when
     input/weight dtype is ``jnp.float16`` (verified on JAX 0.12.1 + Qwix 0.1.10).
  2. Rescaling ``int32`` Tensor Core accumulations in ``float32`` before casting to
     ``float16`` eliminates FP16 overflow (max 65504) while exploiting native INT8 IMMA
     Tensor Cores on Turing (SM 7.5, e.g. T4 130 TOPS) through Blackwell (SM 12.0).
  3. Emits 100% portable StableHLO ops (zero SM80+ custom calls) for Direct PJRT C++ AOT.
"""

import re

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike


class QuantizedLinear(nnx.Module):
    """Per-channel INT8 Linear supporting W8A8 (INT8 Tensor Cores) and W8A16 (FP16 compute).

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
        # Deterministic RTN symmetric per-channel quantization (127.0 preserves symmetry around 0).
        absmax = jnp.maximum(jnp.max(jnp.abs(w), axis=0, keepdims=True), 1e-8)
        w_scale = (absmax / 127.0).astype(jnp.float32)
        w_q = jnp.clip(jnp.round(w / w_scale), -127.0, 127.0).astype(jnp.int8)
        bias = lin.bias[...].astype(out_dtype) if lin.bias is not None else None
        return cls(w_q=w_q, w_scale=w_scale, bias=bias, mode=mode, out_dtype=out_dtype)

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.mode == "w8a8":
            # Dynamic per-token symmetric INT8 activation quantization -> native INT8xINT8->INT32.
            xf = x.astype(jnp.float32)
            a_scale = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / 127.0
            x_q = jnp.clip(jnp.round(xf / a_scale), -127.0, 127.0).astype(jnp.int8)
            acc = jax.lax.dot_general(
                x_q,
                self.w_q[...],
                dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
                preferred_element_type=jnp.int32,
            )
            # Multiply scales in float32 before downcasting to out_dtype to prevent FP16 overflow.
            y = (acc.astype(jnp.float32) * (a_scale * self.w_scale[...])).astype(self.out_dtype)
        else:
            # W8A16: halving weight HBM bandwidth while keeping full FP16 activation precision.
            # FP16-accumulate HMMA runs at 2x throughput on Turing SM 7.5; BF16 accumulates in FP32.
            acc_dtype = jnp.float16 if self.out_dtype == jnp.float16 else jnp.float32
            w_deq = (self.w_q[...].astype(jnp.float32) * self.w_scale[...]).astype(self.out_dtype)
            y = jax.lax.dot_general(
                x.astype(self.out_dtype),
                w_deq,
                dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
                preferred_element_type=acc_dtype,
            ).astype(self.out_dtype)

        if self.bias is not None:
            y = y + self.bias[...].astype(self.out_dtype)
        return y


def quantize_linears_int8(
    module: nnx.Module,
    include_regex: str,
    mode: str = "w8a8",
    out_dtype: DTypeLike = jnp.float16,
) -> int:
    """In-place replace matching ``nnx.Linear`` submodules with ``QuantizedLinear``.

    Args:
        module: Root Flax NNX module to mutate in-place.
        include_regex: Regex matched against slash-separated module paths
            (e.g. ``r"^(layers|visual/blocks)/.*/(qkv_proj|o_proj|gate_up_proj|down_proj)$"``).
        mode: ``"w8a8"`` (INT8 Tensor Cores) or ``"w8a16"`` (weight-only INT8).
        out_dtype: Compute/output dtype (``jnp.float16`` for Turing, ``jnp.bfloat16`` for SM80+).

    Returns:
        Number of ``nnx.Linear`` layers quantized.
    """
    pattern = re.compile(include_regex)
    count = 0

    def _walk(obj, prefix: str):
        nonlocal count
        if isinstance(obj, nnx.List):
            for idx in range(len(obj)):
                child = obj[idx]
                cpath = f"{prefix}/{idx}" if prefix else str(idx)
                if isinstance(child, nnx.Linear) and pattern.search(cpath):
                    obj[idx] = QuantizedLinear.from_linear(child, mode=mode, out_dtype=out_dtype)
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
                    setattr(
                        obj,
                        attr,
                        QuantizedLinear.from_linear(child, mode=mode, out_dtype=out_dtype),
                    )
                    count += 1
                elif isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child, cpath)

    _walk(module, "")
    return count
