"""Multi-generation NVIDIA GPU inference runtime (Turing SM 7.5 through Blackwell SM 12.0).

Provides persistent XLA caching, GPU architecture auto-detection (selecting FP16 +
Turing-chunked attention + W8A8 INT8 on SM 7.5 vs cuDNN FlashAttention + BF16/FP8 on
SM 8.0+), Qwix FP8 PTQ (deterministic RTN), and calibrated benchmarking utilities.
"""

import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import qwix
from jax.typing import DTypeLike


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
    """Detect the host NVIDIA GPU Compute Capability and select the optimal runtime profile.

    - **Turing (SM 7.5, e.g. Tesla T4, RTX 2080 Ti)**: No native BF16/FP8 Tensor Cores and no
      cuDNN FMHA. Uses native FP16 Tensor Cores, fused Conv+BN detectors, pure-StableHLO
      Q-chunked ViT attention (``turing_chunked``), and W8A8 INT8 Tensor Cores for Ref.
    - **Ampere (SM 8.0/8.6)**: Native BF16/FP16 + cuDNN FlashAttention + W8A8 INT8.
    - **Ada / Hopper / Blackwell (SM 8.9+)**: Native FP16/BF16 + cuDNN FlashAttention + FP8/W8A8.
    """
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
    if force_profile == "ampere":
        return GPUInferenceProfile(
            name="ampere_sm80",
            compute_capability=(8, 0),
            detector_dtype=jnp.float16,
            ref_dtype=jnp.float16,
            ref_attn_impl="cudnn",
            ref_quant_mode="w8a8",
            allow_cudnn_fmha=True,
        )
    if force_profile == "blackwell":
        return GPUInferenceProfile(
            name="blackwell_sm120",
            compute_capability=(12, 0),
            detector_dtype=jnp.float16,
            ref_dtype=jnp.bfloat16,
            ref_attn_impl="cudnn",
            ref_quant_mode="fp8",
            allow_cudnn_fmha=True,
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
            ref_dtype=jnp.float16,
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


def enable_xla_persistent_cache(cache_dir: str | Path = "/content/wedetect-jax/.jax_cache") -> Path:
    """Enable persistent XLA compilation caching for sub-second cold restarts."""
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    return path


def apply_qwix_fp8_ptq(
    module: nnx.Module,
    sample_args: tuple[Any, ...],
    sample_kwargs: dict[str, Any] | None = None,
    module_path_regex: str = ".*",
    weight_qtype: str = "float8_e4m3fn",
    act_qtype: str | None = "float8_e4m3fn",
) -> nnx.Module:
    """Apply deterministic RTN FP8/INT8 PTQ to a Flax NNX module via Qwix.

    Follows late-2026 Qwix inference rules: always deterministic RTN (never Stochastic
    Rounding) during inference.
    """
    rules = [
        qwix.QuantizationRule(
            module_path=module_path_regex,
            weight_qtype=weight_qtype,
            act_qtype=act_qtype,
        )
    ]
    provider = qwix.PtqProvider(rules)
    return qwix.quantize_model(module, provider, *sample_args, **(sample_kwargs or {}))


def benchmark_jax_fn(
    fn: Callable[..., Any],
    args: Sequence[Any],
    warmup: int = 5,
    iters: int = 30,
) -> tuple[dict[str, float], Any]:
    """Compile and benchmark a pure JAX function on GPU with proper warmup & sync."""
    jitted = jax.jit(fn)
    out = None
    for _ in range(warmup):
        out = jitted(*args)
        jax.block_until_ready(out)

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = jitted(*args)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    p50 = times_ms[len(times_ms) // 2]
    mean = sum(times_ms) / len(times_ms)
    return {
        "mean_ms": float(mean),
        "p50_ms": float(p50),
        "min_ms": float(times_ms[0]),
        "fps": float(1000.0 / p50),
    }, out
