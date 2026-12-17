"""Direct JAX -> StableHLO -> LiteRT (.tflite) export, quantization, and benchmarking.

Uses ``jax.export`` to emit pure StableHLO MLIR, then invokes ``litert_converter``
in a clean isolated subprocess (avoiding any LLVM/MLIR shared-library symbol collision
with ``jaxlib``) and quantizes via ``ai_edge_quantizer`` / benchmarks via
``ai_edge_litert.interpreter.Interpreter`` (XNNPACK CPU delegate).
"""

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
from jax import export as jexport

_CONVERT_SUBPROC_CODE = r"""
import sys
import litert_converter.converter_api_ext as cae
from litert_converter.mlir import ir, passmanager

mlir_path, out_tflite, sig_name, in_names_csv, out_names_csv = sys.argv[1:6]
in_names = [s for s in in_names_csv.split(",") if s]
out_names = [s for s in out_names_csv.split(",") if s]

ctx = ir.Context()
cae.prepare_mlir_context(ctx)
with ctx:
    with open(mlir_path, "r", encoding="utf-8") as f:
        mod = ir.Module.parse(f.read())
    cae.set_signature(mod.operation, sig_name, in_names, out_names)
    pm = passmanager.PassManager()
    cfg = cae.ConvertToTFLConfig()
    cae.run_convert_to_tfl_passes(mod, pm, cfg)
    cae.export_flatbuffer_to_file(mod.operation, out_tflite)
"""

_QUANT_SUBPROC_CODE = r"""
import sys
import ai_edge_quantizer as aeq

in_tflite, out_tflite, recipe_name = sys.argv[1:4]
qt = aeq.Quantizer(in_tflite)
recipe_fn = getattr(aeq.recipe, recipe_name)
qt.load_quantization_recipe(recipe_fn())
res = qt.quantize()
res.export_model(out_tflite, overwrite=True)
"""

_BENCH_SUBPROC_CODE = r"""
import json, sys, time
import numpy as np
from ai_edge_litert.interpreter import Interpreter

tflite_path, in_npz_path, out_npz_path, warmup, iters, num_threads = sys.argv[1:7]
warmup, iters, num_threads = int(warmup), int(iters), int(num_threads)

interp = Interpreter(model_path=tflite_path, num_threads=num_threads)
interp.allocate_tensors()
in_details = interp.get_input_details()
out_details = interp.get_output_details()

in_data = np.load(in_npz_path)
in_keys = list(in_data.keys())

# Match by tensor name substring or positional order
for idx, det in enumerate(in_details):
    matched = None
    for k in in_keys:
        if k in det["name"]:
            matched = in_data[k]
            break
    if matched is None:
        matched = in_data[in_keys[idx]]
    interp.set_tensor(det["index"], np.ascontiguousarray(matched.astype(det["dtype"])))

for _ in range(warmup):
    interp.invoke()

times = []
for _ in range(iters):
    t0 = time.perf_counter()
    interp.invoke()
    times.append((time.perf_counter() - t0) * 1000.0)

outs = {}
for idx, det in enumerate(out_details):
    outs[f"out_{idx}"] = interp.get_tensor(det["index"])
np.savez(out_npz_path, **outs)

times.sort()
stats = {
    "mean_ms": float(sum(times) / len(times)),
    "p50_ms": float(times[len(times) // 2]),
    "min_ms": float(times[0]),
    "fps": float(1000.0 / times[len(times) // 2]),
    "num_threads": num_threads,
}
print(json.dumps(stats))
"""


def export_jax_fn_to_litert(
    fn: Callable[..., Any],
    input_specs: Sequence[tuple[str, jax.ShapeDtypeStruct]],
    output_names: Sequence[str],
    out_tflite_path: str | Path,
    signature_name: str = "serving_default",
) -> Path:
    """Export a JAX function directly to a LiteRT ``.tflite`` model via StableHLO.

    Args:
        fn: Pure JAX function (weights captured inside closure) to export.
        input_specs: Ordered sequence of ``(name, ShapeDtypeStruct)``.
        output_names: Ordered sequence of output names.
        out_tflite_path: Destination ``.tflite`` path.
        signature_name: FlatBuffer signature name.

    Returns:
        Path to the generated ``.tflite`` file.
    """
    out_path = Path(out_tflite_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    jitted = jax.jit(fn)
    specs = [s for _, s in input_specs]
    exported = jexport.export(jitted, platforms=("cpu",))(*specs)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir", delete=False) as tf:
        tf.write(exported.mlir_module())
        mlir_path = Path(tf.name)

    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                _CONVERT_SUBPROC_CODE,
                str(mlir_path),
                str(out_path),
                signature_name,
                ",".join(n for n, _ in input_specs),
                ",".join(output_names),
            ],
            check=True,
        )
    finally:
        mlir_path.unlink(missing_ok=True)

    return out_path


def quantize_litert_model(
    in_tflite_path: str | Path,
    out_tflite_path: str | Path,
    recipe_name: str = "dynamic_wi8_afp32",
) -> Path:
    """Quantize an FP32 LiteRT ``.tflite`` model using ``ai_edge_quantizer`` recipes.

    Common recipes:
      - ``dynamic_wi8_afp32``: INT8 weights + dynamic per-tensor activation quant (fast XNNPACK).
      - ``weight_only_wi8_afp32``: 8-bit weight compression, FP32 compute (high accuracy).
      - ``weight_only_wi4_afp32``: 4-bit weight compression for ultra-compact edge deployment.
    """
    out_path = Path(out_tflite_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            _QUANT_SUBPROC_CODE,
            str(in_tflite_path),
            str(out_path),
            recipe_name,
        ],
        check=True,
    )
    return out_path


def benchmark_litert_model(
    tflite_path: str | Path,
    inputs: dict[str, np.ndarray],
    warmup: int = 3,
    iters: int = 10,
    num_threads: int = 8,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run and benchmark a ``.tflite`` model via ``ai_edge_litert`` XNNPACK runtime."""
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "in.npz"
        out_npz = Path(td) / "out.npz"
        np.savez(in_npz, **cast(dict[str, Any], inputs))
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _BENCH_SUBPROC_CODE,
                str(tflite_path),
                str(in_npz),
                str(out_npz),
                str(warmup),
                str(iters),
                str(num_threads),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        # Last stdout line is the JSON stats
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
        stats = json.loads(last_line)
        loaded = np.load(out_npz)
        outputs = [loaded[f"out_{i}"] for i in range(len(loaded.files))]
    return stats, outputs
