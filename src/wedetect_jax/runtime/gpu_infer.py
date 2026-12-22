"""Multi-generation NVIDIA GPU inference runtime (Turing SM 7.5 through Blackwell SM 12.0).

Provides persistent XLA caching, GPU architecture auto-detection (selecting FP16 +
Turing-chunked attention + W8A8/W8A16 INT8 on SM 7.5 vs cuDNN FlashAttention + BF16/FP8 on
SM 8.9+), unified profile quantization ``quantize_for_profile``, Qwix FP8 PTQ (deterministic
RTN with classifier/norm/embedding exclusion and Qwix 0.1.10 FP16+INT8 bug guard), and
calibrated benchmarking utilities.
"""

import os
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import qwix
from jax.typing import DTypeLike

from wedetect_jax.runtime.quantize_int8 import (
    DEFAULT_REF_QUANT_REGEX,
    quantize_linears_fp8,
    quantize_linears_int8,
)

# Qwix uses slash-or-dot module paths depending on NNX tree traversal; exclude out_proj, embed, norms, convs.
SAFE_QWIX_PTQ_REGEX: str = (
    r".*(layers|visual\.blocks|visual/blocks).*(q_proj|k_proj|v_proj|qkv_proj|o_proj|"
    r"gate_proj|up_proj|gate_up_proj|down_proj|qkv|proj|mlp_fc1|mlp_fc2)$"
)


@dataclass(frozen=True)
class GPUInferenceProfile:
    """Recommended precision, attention, and quantization settings for a CUDA architecture."""

    name: str
    compute_capability: tuple[int, int]
    detector_dtype: DTypeLike
    ref_dtype: DTypeLike
    ref_attn_impl: str
    ref_quant_mode: str  # "w8a8", "w8a16", "fp8", or "none"
    allow_cudnn_fmha: bool


def detect_gpu_profile(force_profile: str | None = None) -> GPUInferenceProfile:
    """Detect the host accelerator (NVIDIA GPU or Cloud TPU) and select the optimal runtime profile."""
    if force_profile == "tpu":
        return GPUInferenceProfile(
            name="tpu_bf16",
            compute_capability=(0, 0),
            detector_dtype=jnp.bfloat16,
            ref_dtype=jnp.bfloat16,
            ref_attn_impl="xla",
            ref_quant_mode="none",
            allow_cudnn_fmha=False,
        )
    if force_profile == "turing":
        return GPUInferenceProfile(
            name="turing_sm75",
            compute_capability=(7, 5),
            detector_dtype=jnp.float16,
            ref_dtype=jnp.float16,
            ref_attn_impl="turing_chunked",
            ref_quant_mode="w8a8",
            allow_cudnn_fmha=False,
        )
    if force_profile == "turing_w8a16":
        return GPUInferenceProfile(
            name="turing_sm75_w8a16",
            compute_capability=(7, 5),
            detector_dtype=jnp.float16,
            ref_dtype=jnp.float16,
            ref_attn_impl="turing_chunked",
            ref_quant_mode="w8a16",
            allow_cudnn_fmha=False,
        )
    if force_profile == "ampere":
        return GPUInferenceProfile(
            name="ampere_sm80",
            compute_capability=(8, 0),
            detector_dtype=jnp.float16,
            ref_dtype=jnp.bfloat16,
            ref_attn_impl="cudnn",
            ref_quant_mode="w8a8",
            allow_cudnn_fmha=True,
        )
    if force_profile in ("hopper", "blackwell"):
        cc_val = (9, 0) if force_profile == "hopper" else (12, 0)
        return GPUInferenceProfile(
            name=f"{force_profile}_sm{cc_val[0]}{cc_val[1]}",
            compute_capability=cc_val,
            detector_dtype=jnp.float16,
            ref_dtype=jnp.bfloat16,
            ref_attn_impl="cudnn",
            ref_quant_mode="fp8",
            allow_cudnn_fmha=True,
        )

    if jax.default_backend() == "tpu":
        dev_kind = str(jax.devices()[0].device_kind).lower().replace(" ", "_")
        return GPUInferenceProfile(
            name=f"tpu_{dev_kind}",
            compute_capability=(0, 0),
            detector_dtype=jnp.bfloat16,
            ref_dtype=jnp.bfloat16,
            ref_attn_impl="xla",
            ref_quant_mode="none",
            allow_cudnn_fmha=False,
        )

    cc: tuple[int, int] = (0, 0)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            major, minor = out.splitlines()[0].strip().split(".")
            cc = (int(major), int(minor))
    except Exception:
        pass

    if cc == (0, 0) or jax.default_backend() == "cpu":
        return GPUInferenceProfile(
            name="cpu_fp32",
            compute_capability=(0, 0),
            detector_dtype=jnp.float32,
            ref_dtype=jnp.float32,
            ref_attn_impl="xla",
            ref_quant_mode="none",
            allow_cudnn_fmha=False,
        )
    if cc < (8, 0):
        return GPUInferenceProfile(
            name=f"turing_sm{cc[0]}{cc[1]}",
            compute_capability=cc,
            detector_dtype=jnp.float16,
            ref_dtype=jnp.float16,
            ref_attn_impl="turing_chunked",
            ref_quant_mode="w8a8",
            allow_cudnn_fmha=False,
        )
    if cc < (8, 9):
        return GPUInferenceProfile(
            name=f"ampere_sm{cc[0]}{cc[1]}",
            compute_capability=cc,
            detector_dtype=jnp.float16,
            ref_dtype=jnp.bfloat16,
            ref_attn_impl="cudnn",
            ref_quant_mode="w8a8",
            allow_cudnn_fmha=True,
        )
    return GPUInferenceProfile(
        name=f"ada_hopper_blackwell_sm{cc[0]}{cc[1]}",
        compute_capability=cc,
        detector_dtype=jnp.float16,
        ref_dtype=jnp.bfloat16,
        ref_attn_impl="cudnn",
        ref_quant_mode="fp8",
        allow_cudnn_fmha=True,
    )


def enable_xla_persistent_cache(
    cache_dir: str | Path | None = None,
) -> Path:
    """Enable persistent XLA compilation caching for sub-second cold restarts."""
    path = Path(
        cache_dir
        if cache_dir is not None
        else os.environ.get("WEDETECT_JAX_CACHE_DIR", ".jax_cache")
    )
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    return path


def _has_float16_params(module: nnx.Module) -> bool:
    for _, leaf in nnx.to_flat_state(nnx.state(module)):
        arr = jnp.asarray(leaf)
        if arr.dtype == jnp.float16:
            return True
    return False


def apply_qwix_fp8_ptq(
    module: nnx.Module,
    sample_args: tuple[Any, ...],
    sample_kwargs: dict[str, Any] | None = None,
    module_path_regex: str = SAFE_QWIX_PTQ_REGEX,
    weight_qtype: str = "float8_e4m3fn",
    act_qtype: str | None = "float8_e4m3fn",
) -> nnx.Module:
    """Apply deterministic RTN FP8 PTQ via Qwix, excluding ``out_proj``/norms/embeddings.

    Guards against Qwix 0.1.10's ``float16 + int8`` zeroing bug by automatically routing
    ``int8`` requests on ``float16`` models to ``quantize_linears_int8``.
    """
    if "int8" in weight_qtype and _has_float16_params(module):
        mode = "w8a8" if act_qtype and "int8" in act_qtype else "w8a16"
        inc_regex = (
            DEFAULT_REF_QUANT_REGEX
            if module_path_regex == SAFE_QWIX_PTQ_REGEX
            else module_path_regex
        )
        quantize_linears_int8(module, include_regex=inc_regex, mode=mode, out_dtype=jnp.float16)
        return module

    rules = [
        qwix.QuantizationRule(
            module_path=module_path_regex,
            weight_qtype=weight_qtype,
            act_qtype=act_qtype,
        )
    ]
    provider = qwix.PtqProvider(rules)
    return qwix.quantize_model(module, provider, *sample_args, **(sample_kwargs or {}))


def quantize_for_profile(
    module: nnx.Module,
    profile: GPUInferenceProfile | str | None = None,
    *,
    quant_mode: str | None = None,
    include_regex: str = DEFAULT_REF_QUANT_REGEX,
) -> tuple[nnx.Module, int]:
    """Deterministically quantize a ``WeDetectRefModel`` in-place for the target GPU profile.

    Returns:
        ``(module, num_quantized_layers)``.
    """
    prof = detect_gpu_profile(profile) if (profile is None or isinstance(profile, str)) else profile
    mode = (quant_mode or prof.ref_quant_mode).lower()
    if mode in ("none", "bf16", "fp16", "fp32", ""):
        return module, 0
    if mode in ("w8a8", "w8a16"):
        n = quantize_linears_int8(
            module, include_regex=include_regex, mode=mode, out_dtype=prof.ref_dtype
        )
        return module, n
    if mode == "fp8":
        if prof.compute_capability != (0, 0) and prof.compute_capability < (8, 9):
            # Fallback to W8A8 INT8 Tensor Cores on < SM 8.9 where FP8 Tensor Cores don't exist.
            n = quantize_linears_int8(
                module, include_regex=include_regex, mode="w8a8", out_dtype=prof.ref_dtype
            )
            return module, n
        n = quantize_linears_fp8(
            module, include_regex=include_regex, out_dtype=prof.ref_dtype, act_fp8=True
        )
        return module, n
    raise ValueError(f"Unsupported quant_mode: {mode!r}")


def benchmark_jax_fn(
    fn: Callable[..., Any],
    args: Sequence[Any],
    warmup: int = 5,
    iters: int = 30,
) -> tuple[dict[str, float], Any]:
    """Benchmark a pure JAX function following the 5 JAX microbenchmarking rules.

    Pre-places inputs on device, separates AOT compilation latency (``compile_ms``),
    runs warmup iterations, annotates timed steps with ``jax.profiler.StepTraceAnnotation``,
    synchronizes outputs via ``jax.block_until_ready``, and reports median/IQR/p95 stats.
    """
    dev_args = tuple(jax.tree.map(jax.device_put, tuple(args)))
    jax.block_until_ready(dev_args)

    jitted = jax.jit(fn)
    t_comp0 = time.perf_counter()
    compiled = jitted.lower(*dev_args).compile()
    compile_ms = (time.perf_counter() - t_comp0) * 1000.0

    out: Any = None
    for _ in range(max(warmup, 0)):
        out = compiled(*dev_args)
        jax.block_until_ready(out)

    n_iters = max(iters, 1)
    times_ms: list[float] = []
    for step_idx in range(n_iters):
        t0 = time.perf_counter()
        with jax.profiler.StepTraceAnnotation("benchmark_step", step_num=step_idx):
            out = compiled(*dev_args)
            jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr_ms = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr_ms, 50))
    p95 = float(np.percentile(arr_ms, 95))
    q75, q25 = np.percentile(arr_ms, [75, 25])
    iqr = float(q75 - q25)
    mean = float(np.mean(arr_ms))
    min_ms = float(np.min(arr_ms))
    return {
        "compile_ms": float(compile_ms),
        "mean_ms": mean,
        "p50_ms": p50,
        "p95_ms": p95,
        "iqr_ms": iqr,
        "min_ms": min_ms,
        "fps": float(1000.0 / max(p50, 1e-9)),
    }, out
