"""Runtime optimization helpers for NVIDIA Blackwell GPU and Edge LiteRT inference."""

from wedetect_jax.runtime.gpu_infer import (
    apply_qwix_fp8_ptq,
    benchmark_jax_fn,
    enable_xla_persistent_cache,
)

__all__ = [
    "enable_xla_persistent_cache",
    "apply_qwix_fp8_ptq",
    "benchmark_jax_fn",
]
