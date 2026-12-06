"""Qwix quantization, Python-less StableHLO/Orbax/PJRT export, benchmarking, and profiling.

Canonical import path: ``wedetect_jax.quantize``.
"""

from wedetect_jax.quantize._benchmark import BenchmarkResult, benchmark_fn, benchmark_model
from wedetect_jax.quantize._export import (
    BUNDLE_FORMAT_V1,
    ExportMode,
    OrbaxServingMetadata,
    PjrtBundleMetadata,
    TensorSpec,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    extract_serving_state,
    load_orbax_serving_bundle,
    load_stablehlo,
    save_stablehlo,
)
from wedetect_jax.quantize._profile import enable_compilation_cache, trace_to
from wedetect_jax.quantize._recipes import (
    WEDETECT_SAFE_EXCLUDE_MODULES,
    QuantExecution,
    QuantizationEvalReport,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    evaluate_quantization_quality,
    qat_model,
    quantize_model,
)

__all__ = [
    "BUNDLE_FORMAT_V1",
    "WEDETECT_SAFE_EXCLUDE_MODULES",
    "BenchmarkResult",
    "ExportMode",
    "OrbaxServingMetadata",
    "PjrtBundleMetadata",
    "QuantExecution",
    "QuantRecipe",
    "QuantScheme",
    "QuantizationEvalReport",
    "TensorSpec",
    "UnsupportedQuantizationError",
    "benchmark_fn",
    "benchmark_model",
    "enable_compilation_cache",
    "evaluate_quantization_quality",
    "export_orbax_serving_bundle",
    "export_pjrt_bundle",
    "export_stablehlo",
    "extract_serving_state",
    "load_orbax_serving_bundle",
    "load_stablehlo",
    "qat_model",
    "quantize_model",
    "save_stablehlo",
    "trace_to",
]
