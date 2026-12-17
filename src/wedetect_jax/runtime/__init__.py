"""Runtime optimization helpers for NVIDIA Turing through Blackwell GPUs and Edge LiteRT."""

from wedetect_jax.runtime.gpu_infer import (
    SAFE_QWIX_PTQ_REGEX,
    GPUInferenceProfile,
    apply_qwix_fp8_ptq,
    benchmark_jax_fn,
    detect_gpu_profile,
    enable_xla_persistent_cache,
    quantize_for_profile,
)
from wedetect_jax.runtime.quantize_int8 import (
    DEFAULT_REF_QUANT_REGEX,
    FP8Linear,
    QuantizedLinear,
    quantize_linears_fp8,
    quantize_linears_int8,
)

__all__ = [
    "DEFAULT_REF_QUANT_REGEX",
    "SAFE_QWIX_PTQ_REGEX",
    "FP8Linear",
    "GPUInferenceProfile",
    "QuantizedLinear",
    "apply_qwix_fp8_ptq",
    "benchmark_jax_fn",
    "detect_gpu_profile",
    "enable_xla_persistent_cache",
    "quantize_for_profile",
    "quantize_linears_fp8",
    "quantize_linears_int8",
]
