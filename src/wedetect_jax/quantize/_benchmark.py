"""Synchronized latency and throughput benchmarking utilities for JAX callables and models."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import jax
import numpy as np
from flax import nnx

from wedetect_jax.models._detector import WeDetect
from wedetect_jax.models._uni import WeDetectUni

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Latency and throughput statistics measured for a compiled JAX callable or model.

    Attributes:
        warmup_runs: Number of untimed warmup iterations executed prior to timing.
        timed_runs: Number of timed iterations recorded.
        mean_ms: Arithmetic mean latency in milliseconds.
        median_ms: Median (p50) latency in milliseconds.
        p95_ms: 95th-percentile latency in milliseconds.
        min_ms: Minimum observed latency in milliseconds.
        max_ms: Maximum observed latency in milliseconds.
        throughput_fps: Throughput in samples per second (``batch_size / (mean_ms / 1000)``).
        batch_size: Effective batch size per invocation.
        device: Active JAX device string ``"<platform>:<device_kind>"``.
    """

    warmup_runs: int
    timed_runs: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    throughput_fps: float
    batch_size: int
    device: str


def benchmark_fn(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 3,
    runs: int = 10,
    batch_size: int = 1,
    **kwargs: Any,
) -> BenchmarkResult:
    """Benchmark a JAX callable with explicit ``jax.block_until_ready`` synchronization.

    Args:
        fn: Callable (typically ``@jax.jit``, ``@nnx.jit``, or ``Exported.call``).
        *args: Positional arguments forwarded to ``fn``.
        warmup: Number of untimed warmup calls to trigger compilation and stabilize clocks.
        runs: Number of timed calls (``>= 1``).
        batch_size: Logical batch size processed per call for FPS calculation (``>= 1``).
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        :class:`BenchmarkResult` summarizing millisecond latency and throughput.

    Raises:
        ValueError: If ``warmup < 1``, ``runs < 1``, or ``batch_size < 1``.
    """
    if warmup < 1:
        msg = f"warmup must be >= 1, got {warmup}."
        raise ValueError(msg)
    if runs < 1:
        msg = f"runs must be >= 1, got {runs}."
        raise ValueError(msg)
    if batch_size < 1:
        msg = f"batch_size must be >= 1, got {batch_size}."
        raise ValueError(msg)

    for _ in range(warmup):
        jax.block_until_ready(fn(*args, **kwargs))

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        jax.block_until_ready(out)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = statistics.fmean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    p95_ms = float(np.percentile(np.asarray(latencies_ms, dtype=np.float64), 95))
    min_ms = min(latencies_ms)
    max_ms = max(latencies_ms)
    fps = float(batch_size) / (mean_ms / 1000.0) if mean_ms > 0.0 else float("inf")

    device = jax.devices()[0]
    return BenchmarkResult(
        warmup_runs=warmup,
        timed_runs=runs,
        mean_ms=mean_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        min_ms=min_ms,
        max_ms=max_ms,
        throughput_fps=fps,
        batch_size=batch_size,
        device=f"{device.platform}:{device.device_kind}",
    )


def benchmark_model(
    model: nnx.Module,
    sample_input: jax.Array,
    *,
    text_embeddings: jax.Array | None = None,
    warmup: int = 3,
    runs: int = 10,
) -> BenchmarkResult:
    """Benchmark JIT-compiled eval-mode forward latency of a WeDetect or generic NNX model.

    Splits the NNX module graph once and closes over frozen parameters inside pure
    ``@jax.jit`` so measurements capture compiled accelerator execution rather than
    per-call ``@nnx.jit`` Python graph traversal overhead.

    Args:
        model: Flax NNX module (:class:`WeDetect`, :class:`WeDetectUni`, etc.).
        sample_input: Batched input array of shape ``(B, ...)``.
        text_embeddings: Optional class embeddings for open-vocabulary :class:`WeDetect`.
        warmup: Number of untimed warmup iterations (``>= 1``).
        runs: Number of timed iterations (``>= 1``).

    Returns:
        :class:`BenchmarkResult` summarizing latency and FPS.
    """
    batch_size = sample_input.shape[0] if sample_input.ndim > 0 else 1
    graphdef, state = nnx.split(model)

    if isinstance(model, WeDetect):
        if text_embeddings is not None:

            @jax.jit
            def _step_ov(x: jax.Array, txt: jax.Array) -> tuple[jax.Array, jax.Array]:
                m = cast("WeDetect", nnx.merge(graphdef, state))
                out = m.forward_vision(x, txt, train=False)
                return out.scores, out.bboxes

            return benchmark_fn(
                _step_ov,
                sample_input,
                text_embeddings,
                warmup=warmup,
                runs=runs,
                batch_size=batch_size,
            )

        @jax.jit
        def _step_reparam(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            m = cast("WeDetect", nnx.merge(graphdef, state))
            out = m.forward_vision(x, None, train=False)
            return out.scores, out.bboxes

        return benchmark_fn(
            _step_reparam,
            sample_input,
            warmup=warmup,
            runs=runs,
            batch_size=batch_size,
        )

    if isinstance(model, WeDetectUni):

        @jax.jit
        def _step_uni(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            m = nnx.merge(graphdef, state)
            out = m(x, train=False)
            return out.scores, out.bboxes, out.cls_embeds

        return benchmark_fn(
            _step_uni,
            sample_input,
            warmup=warmup,
            runs=runs,
            batch_size=batch_size,
        )

    @jax.jit
    def _step_generic(x: jax.Array) -> Any:
        m = nnx.merge(graphdef, state)
        return m(x)

    return benchmark_fn(
        _step_generic,
        sample_input,
        warmup=warmup,
        runs=runs,
        batch_size=batch_size,
    )


__all__ = [
    "BenchmarkResult",
    "benchmark_fn",
    "benchmark_model",
]
