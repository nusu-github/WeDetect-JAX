"""Opt-in NVIDIA CUDA FFI 7x7 depthwise convolution with automatic portable fallback.

This module implements hardware-specific GPU acceleration strictly separated from portable
StableHLO/export graphs:
- When :func:`active_kernel_backend` is :attr:`KernelBackend.PORTABLE` (the default) or on
  non-CUDA devices, :func:`dwconv7x7_nhwc` lowers directly to standard
  ``jax.lax.conv_general_dilated``.
- When :attr:`KernelBackend.GPU_CUSTOM` is opted in on a CUDA GPU with ``nvcc`` available,
  the companion CUDA source (``_dwconv7x7_cuda.cu``) is compiled once per GPU/JAX version
  into ``$WEDETECT_JAX_CACHE_DIR/kernels/`` and registered via typed ``jax.ffi`` (API v1).
- Differentiable via ``@jax.custom_vjp`` (reusing the fast CUDA FFI kernel for input
  gradients ``dx`` with spatially flipped 7x7 weights).
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import jax
import jax.ffi
import jax.numpy as jnp

from wedetect_jax.kernels._backend import KernelBackend, active_kernel_backend

_FFI_TARGET_BF16 = "wedetect_dwconv7x7_nhwc_bf16"
_FFI_TARGET_F32 = "wedetect_dwconv7x7_nhwc_f32"
_CUDA_SOURCE_PATH = Path(__file__).with_name("_dwconv7x7_cuda.cu")

# Vectorized 4-channel (bf16x4 / float4) NHWC access requirement in _dwconv7x7_cuda.cu.
_CUDA_CHANNEL_ALIGNMENT: int = 4

_LOCK = threading.Lock()
_LOADED_LIB: ctypes.CDLL | None = None
_INIT_ATTEMPTED: bool = False
_INIT_AVAILABLE: bool = False


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc
    fallback = Path("/usr/local/cuda/bin/nvcc")
    return str(fallback) if fallback.is_file() else None


def _kernel_cache_dir() -> Path:
    base = os.environ.get("WEDETECT_JAX_CACHE_DIR")
    root = Path(base).expanduser() if base else Path.home() / ".cache" / "wedetect_jax"
    return root / "kernels"


def _jaxlib_version() -> str:
    try:
        return importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _has_cuda_device() -> bool:
    try:
        return any(dev.platform in {"gpu", "cuda"} for dev in jax.devices())
    except Exception:
        return False


def _ensure_cuda_ffi_registered() -> bool:
    """Compile (cached) and register the CUDA FFI 7x7 depthwise conv handlers once."""
    global _LOADED_LIB, _INIT_ATTEMPTED, _INIT_AVAILABLE
    if _INIT_ATTEMPTED:
        return _INIT_AVAILABLE

    with _LOCK:
        if _INIT_ATTEMPTED:
            return _INIT_AVAILABLE
        _INIT_ATTEMPTED = True

        if not _has_cuda_device() or not _CUDA_SOURCE_PATH.is_file():
            return False
        nvcc = _find_nvcc()
        if nvcc is None:
            return False

        try:
            ffi_include = jax.ffi.include_dir()
            src_hash = hashlib.sha256(_CUDA_SOURCE_PATH.read_bytes()).hexdigest()[:16]
            dev_kind = jax.devices()[0].device_kind.replace(" ", "_").replace("/", "_")
            cache_dir = _kernel_cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            so_path = cache_dir / f"libdwconv7x7_{src_hash}_{_jaxlib_version()}_{dev_kind}.so"

            if not so_path.is_file():
                fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=".dwconv7x7_", suffix=".so")
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    cmd = [
                        nvcc,
                        "-O3",
                        "-arch=native",
                        "--shared",
                        "-Xcompiler",
                        "-fPIC",
                        "-diag-suppress=940,2473",
                        f"-I{ffi_include}",
                        str(_CUDA_SOURCE_PATH),
                        "-o",
                        str(tmp_path),
                    ]
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                    os.replace(tmp_path, so_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    return False

            lib = ctypes.cdll.LoadLibrary(str(so_path))
            jax.ffi.register_ffi_target(
                _FFI_TARGET_BF16,
                jax.ffi.pycapsule(lib.DwConv7x7NhwcBf16),
                platform="CUDA",
            )
            jax.ffi.register_ffi_target(
                _FFI_TARGET_F32,
                jax.ffi.pycapsule(lib.DwConv7x7NhwcF32),
                platform="CUDA",
            )
            _LOADED_LIB = lib
            _INIT_AVAILABLE = True
        except Exception:
            _INIT_AVAILABLE = False
        return _INIT_AVAILABLE


def is_gpu_custom_dwconv_available() -> bool:
    """Return ``True`` if the CUDA FFI 7x7 depthwise conv kernel is available on this host."""
    return _ensure_cuda_ffi_registered()


def _portable_dwconv7x7(
    x: jax.Array,
    kernel: jax.Array,
    bias: jax.Array | None,
) -> jax.Array:
    """Standard hardware-agnostic XLA/StableHLO 7x7 depthwise convolution."""
    c = x.shape[-1]
    y = jax.lax.conv_general_dilated(
        x,
        kernel.astype(x.dtype),
        window_strides=(1, 1),
        padding=((3, 3), (3, 3)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=c,
    )
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


def _ffi_dwconv7x7_fwd_only(x: jax.Array, kernel: jax.Array, bias: jax.Array) -> jax.Array:
    target = _FFI_TARGET_BF16 if x.dtype == jnp.bfloat16 else _FFI_TARGET_F32
    return jax.ffi.ffi_call(
        target,
        jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x, kernel, bias)


@jax.custom_vjp
def _ffi_dwconv7x7_differentiable(
    x: jax.Array,
    kernel: jax.Array,
    bias: jax.Array,
) -> jax.Array:
    return _ffi_dwconv7x7_fwd_only(x, kernel, bias)


def _ffi_dwconv7x7_fwd(
    x: jax.Array,
    kernel: jax.Array,
    bias: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    return _ffi_dwconv7x7_fwd_only(x, kernel, bias), (x, kernel)


def _ffi_dwconv7x7_bwd(
    res: tuple[jax.Array, jax.Array],
    dy: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    x, kernel = res
    c = x.shape[-1]
    dy_cast = dy.astype(x.dtype)
    zero_bias = jnp.zeros((c,), dtype=x.dtype)
    # Input gradient of stride-1 padding-3 depthwise conv is exact same op with flipped kernel.
    flipped_kernel = jnp.flip(kernel, axis=(0, 1))
    dx = _ffi_dwconv7x7_fwd_only(dy_cast, flipped_kernel, zero_bias)
    # Filter gradient via standard depthwise conv_general_dilated (exact FP32 accumulation).
    # lhs=(B, H, W, C) as batch_group_count=C? Equivalently use VJP of portable conv for dw:
    _, vjp_fn = jax.vjp(
        lambda k: jax.lax.conv_general_dilated(
            x,
            k,
            window_strides=(1, 1),
            padding=((3, 3), (3, 3)),
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            feature_group_count=c,
        ),
        kernel,
    )
    (dk,) = vjp_fn(dy_cast)
    db = jnp.sum(dy_cast.astype(jnp.float32), axis=(0, 1, 2)).astype(kernel.dtype)
    return dx, dk.astype(kernel.dtype), db


_ffi_dwconv7x7_differentiable.defvjp(_ffi_dwconv7x7_fwd, _ffi_dwconv7x7_bwd)


def dwconv7x7_nhwc(
    x: jax.Array,
    kernel: jax.Array,
    bias: jax.Array | None = None,
    *,
    backend: KernelBackend | str | None = None,
) -> jax.Array:
    """Compute NHWC 7x7 depthwise convolution (padding=3, stride=1) with optional GPU FFI kernel.

    Args:
        x: Input NHWC feature map ``(B, H, W, C)``.
        kernel: Depthwise filter weights ``(7, 7, 1, C)``.
        bias: Optional per-channel bias ``(C,)``.
        backend: Optional explicit :class:`KernelBackend` override; defaults to
            :func:`active_kernel_backend`.

    Returns:
        Output NHWC feature map ``(B, H, W, C)``.
    """
    resolved = KernelBackend(backend) if backend is not None else active_kernel_backend()
    can_use_ffi = (
        resolved is KernelBackend.GPU_CUSTOM
        and x.ndim == 4
        and kernel.shape == (7, 7, 1, x.shape[-1])
        and (x.shape[-1] % _CUDA_CHANNEL_ALIGNMENT) == 0
        and x.dtype in (jnp.bfloat16, jnp.float32)
        and _ensure_cuda_ffi_registered()
    )
    if not can_use_ffi:
        return _portable_dwconv7x7(x, kernel, bias)

    c = x.shape[-1]
    w_cast = kernel.astype(x.dtype)
    b_cast = bias.astype(x.dtype) if bias is not None else jnp.zeros((c,), dtype=x.dtype)
    out: Any = _ffi_dwconv7x7_differentiable(x, w_cast, b_cast)
    return out


__all__ = [
    "dwconv7x7_nhwc",
    "is_gpu_custom_dwconv_available",
]
