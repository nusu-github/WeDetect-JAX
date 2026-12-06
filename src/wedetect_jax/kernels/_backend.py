"""Kernel backend selection strictly separating portable ops from GPU-only custom kernels.

By default, WeDetect-JAX executes exclusively with :attr:`KernelBackend.PORTABLE`
(standard JAX/XLA/StableHLO ops) so all inference, training, and exports behave
identically across CPU, GPU, TPU, Orbax serving bundles, and raw Rust PJRT executables.

Opt-in hardware-specific acceleration (:attr:`KernelBackend.GPU_CUSTOM`) is scoped via
:func:`use_kernel_backend` / :func:`use_gpu_kernels` or explicit predictor arguments, and
is unconditionally disabled inside :func:`force_portable_kernels` during StableHLO, Orbax,
and PJRT export so exported artifacts never embed non-portable FFI custom calls.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator


class KernelBackend(StrEnum):
    """Execution backend for low-level ConvNeXt operators.

    - ``PORTABLE``: Hardware-agnostic standard JAX/XLA ops (default everywhere; required
      for portable StableHLO/Orbax/PJRT exports across CPU, GPU, and TPU).
    - ``GPU_CUSTOM``: Opt-in NVIDIA CUDA FFI runtime kernels (e.g. shared-memory tiled
      7x7 depthwise convolution) compiled on demand with ``nvcc``. Automatically falls
      back to ``PORTABLE`` when CUDA/``nvcc`` is unavailable or inside export scopes.
    """

    PORTABLE = "portable"
    GPU_CUSTOM = "gpu_custom"


_ACTIVE_KERNEL_BACKEND: ContextVar[KernelBackend] = ContextVar(
    "wedetect_active_kernel_backend",
    default=KernelBackend.PORTABLE,
)


def active_kernel_backend() -> KernelBackend:
    """Return the active :class:`KernelBackend` in the current execution context."""
    return _ACTIVE_KERNEL_BACKEND.get()


@contextmanager
def use_kernel_backend(backend: KernelBackend | str) -> Generator[None]:
    """Temporarily select a :class:`KernelBackend` for traced/eager WeDetect execution."""
    resolved = KernelBackend(backend)
    token = _ACTIVE_KERNEL_BACKEND.set(resolved)
    try:
        yield
    finally:
        _ACTIVE_KERNEL_BACKEND.reset(token)


@contextmanager
def use_gpu_kernels() -> Generator[None]:
    """Opt-in context manager enabling NVIDIA CUDA FFI runtime kernels (non-export)."""
    with use_kernel_backend(KernelBackend.GPU_CUSTOM):
        yield


@contextmanager
def force_portable_kernels() -> Generator[None]:
    """Force :attr:`KernelBackend.PORTABLE` so exports never emit hardware-specific FFI ops."""
    with use_kernel_backend(KernelBackend.PORTABLE):
        yield


__all__ = [
    "KernelBackend",
    "active_kernel_backend",
    "force_portable_kernels",
    "use_gpu_kernels",
    "use_kernel_backend",
]
