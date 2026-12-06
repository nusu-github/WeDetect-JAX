"""Opt-in hardware-specific GPU runtime kernels, strictly isolated from portable exports.

All portable, hardware-agnostic optimizations live in :mod:`wedetect_jax.models` (e.g.
:func:`wedetect_jax.models.optimize_for_inference`) and apply uniformly across CPU, GPU,
TPU, StableHLO, Orbax, and Rust PJRT bundles.

This package provides strictly opt-in CUDA FFI kernels (:attr:`KernelBackend.GPU_CUSTOM`)
for runtime execution on NVIDIA GPUs, automatically bypassed inside
:func:`force_portable_kernels` during export.
"""

from wedetect_jax.kernels._backend import (
    KernelBackend,
    active_kernel_backend,
    force_portable_kernels,
    use_gpu_kernels,
    use_kernel_backend,
)
from wedetect_jax.kernels._dwconv7x7 import dwconv7x7_nhwc, is_gpu_custom_dwconv_available

__all__ = [
    "KernelBackend",
    "active_kernel_backend",
    "dwconv7x7_nhwc",
    "force_portable_kernels",
    "is_gpu_custom_dwconv_available",
    "use_gpu_kernels",
    "use_kernel_backend",
]
