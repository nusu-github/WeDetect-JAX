"""NVIDIA Blackwell GPU inference optimization: persistent XLA cache, BF16, and Qwix FP8 PTQ."""

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Sequence, Tuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import qwix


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
    sample_args: Tuple[Any, ...],
    sample_kwargs: Dict[str, Any] | None = None,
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
) -> Tuple[Dict[str, float], Any]:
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
