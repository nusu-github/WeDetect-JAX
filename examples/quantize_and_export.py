"""Example: Qwix quantization, benchmarking, and Python-less StableHLO/Orbax/PJRT export.

Usage:
    JAX_PLATFORMS=cpu uv run python examples/quantize_and_export.py --output-dir /tmp/wedetect_exp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.models import WeDetectUni, wedetect_micro_uni_config
from wedetect_jax.quantize import (
    ExportMode,
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    benchmark_model,
    enable_compilation_cache,
    evaluate_quantization_quality,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    quantize_model,
    save_stablehlo,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and export a WeDetect-Uni model.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Export output directory.")
    parser.add_argument(
        "--scheme",
        default=QuantScheme.W8A8.value,
        choices=tuple(s.value for s in QuantScheme),
    )
    args = parser.parse_args()

    enable_compilation_cache()
    cfg = wedetect_micro_uni_config(num_prompts=8)
    model = WeDetectUni(cfg, rngs=nnx.Rngs(0))
    h, w = cfg.img_size
    sample = jax.random.uniform(jax.random.key(0), (1, h, w, 3), dtype=jnp.float32)

    # 1. Qwix PTQ + quality evaluation + benchmark
    recipe = QuantRecipe.wedetect_safe(
        scheme=QuantScheme(args.scheme),
        execution=QuantExecution.AUTO,
    )
    q_model = quantize_model(model, recipe, sample, calibration_inputs=[sample])
    report = evaluate_quantization_quality(model, q_model, [sample])
    print(
        f"Quantization ({args.scheme}): score_mae={report.score_mae:.6f}, "
        f"bbox_mae={report.bbox_mae:.6f}, embed_cos={report.embed_cosine_similarity}"
    )

    base_bench = benchmark_model(model, sample, warmup=1, runs=3)
    q_bench = benchmark_model(q_model, sample, warmup=1, runs=3)
    print(f"Baseline:  {base_bench.mean_ms:.2f} ms ({base_bench.throughput_fps:.1f} FPS)")
    print(f"Quantized: {q_bench.mean_ms:.2f} ms ({q_bench.throughput_fps:.1f} FPS)")

    # 2. Export all 3 Python-less deployment formats
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exported = export_stablehlo(model, mode=ExportMode.WEDETECT_UNI, height=h, width=w)
    stablehlo_path = save_stablehlo(
        exported,
        args.output_dir / "wedetect_uni.stablehlo",
        mlirbc_path=args.output_dir / "wedetect_uni.mlirbc",
    )
    print(f"Saved StableHLO + VHLO -> {stablehlo_path}")

    orbax_meta = export_orbax_serving_bundle(
        model,
        args.output_dir / "wedetect_uni_orbax",
        mode=ExportMode.WEDETECT_UNI,
        height=h,
        width=w,
        model_name="wedetect_micro_uni",
    )
    print(f"Saved Orbax serving bundle ({orbax_meta.num_weight_tensors} tensors)")

    pjrt_meta = export_pjrt_bundle(
        model,
        args.output_dir / "wedetect_uni_pjrt",
        mode=ExportMode.WEDETECT_UNI,
        height=h,
        width=w,
        model_name="wedetect_micro_uni",
    )
    print(
        f"Saved PJRT bundle (format={pjrt_meta.format}, const_args={pjrt_meta.const_args}, "
        f"stripped={pjrt_meta.stripped_ifrt_header_bytes}B)"
    )


if __name__ == "__main__":
    main()
