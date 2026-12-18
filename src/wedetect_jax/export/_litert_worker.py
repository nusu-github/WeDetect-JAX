"""Isolated subprocess worker for StableHLO -> LiteRT conversion, quantization, and XNNPACK benchmarking.

Runs in a separate Python process so ``litert_converter``'s bundled LLVM/MLIR shared library
never collides with ``jaxlib``'s in-process LLVM symbols, while remaining a first-class
typed module checked by Ruff and Pyrefly.
"""

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np


def _load_quantizer_module() -> Any:
    try:
        import litert_quantizer as lq  # type: ignore[import-not-found]

        return lq
    except ImportError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            import ai_edge_quantizer as aeq

        return aeq


def _cmd_convert(args: argparse.Namespace) -> None:
    import litert_converter.converter_api_ext as cae
    from litert_converter.mlir import ir as _ir
    from litert_converter.mlir import passmanager as _pm

    ir = cast(Any, _ir)
    passmanager = cast(Any, _pm)

    in_names = [s for s in args.in_names.split(",") if s]
    out_names = [s for s in args.out_names.split(",") if s]

    ctx = ir.Context()
    cae.prepare_mlir_context(ctx)
    with ctx:
        mlir_text = Path(args.mlir).read_text(encoding="utf-8")
        mod = ir.Module.parse(mlir_text)
        cae.set_signature(mod.operation, args.signature, in_names, out_names)
        pm = passmanager.PassManager()
        cfg = cae.ConvertToTFLConfig()
        if args.strict_qdq:
            cfg.strict_qdq_mode = True
        cae.run_convert_to_tfl_passes(mod, pm, cfg)
        cae.export_flatbuffer_to_file(mod.operation, args.out)


def _load_calib_samples(
    calib_npz_path: str, model_path: str, signature: str = "serving_default"
) -> dict[str, list[dict[str, np.ndarray]]]:
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=model_path, num_threads=4)
    interp.allocate_tensors()
    in_details = interp.get_input_details()

    arc = np.load(calib_npz_path)
    num_samples = int(arc["num_samples"])
    samples: list[dict[str, np.ndarray]] = []
    sig_prefix = f"{signature}_"

    for s_idx in range(num_samples):
        entry: dict[str, np.ndarray] = {}
        sample_keys = sorted(k for k in arc.files if k.startswith(f"s{s_idx}_"))
        for pos, det in enumerate(in_details):
            raw_tname = str(det["name"])
            matched_arr: np.ndarray | None = None
            for k in sample_keys:
                logical_name = k[len(f"s{s_idx}_") :]
                if logical_name in raw_tname:
                    matched_arr = arc[k]
                    break
            if matched_arr is None:
                matched_arr = arc[sample_keys[pos]]
            clean_key = raw_tname
            if clean_key.startswith(sig_prefix):
                clean_key = clean_key[len(sig_prefix) :]
            if ":" in clean_key:
                clean_key = clean_key.split(":", 1)[0]
            entry[clean_key] = np.ascontiguousarray(matched_arr.astype(cast(Any, det["dtype"])))
        samples.append(entry)
    return {signature: samples}


# Protects YOLOWorldHead cls_preds[lvl].proj (256 * 768 = 196,608 elements, holding folded
# BNContrastiveHead) and reg_preds convs (4,096..110,592 elements) in FP32 across Tiny/Base/Large
# while quantizing heavy ConvNeXt Stage 2/3 pwconvs (589K..6.29M) and neck 3x3 convs (>=221K).
_DETECTOR_HEAD_PROTECT_MIN_WEIGHT_ELEMS: int = 200_000


def _add_accurate_detector_wi8(
    qt: Any,
    aeq: Any,
    min_weight_elements: int = _DETECTOR_HEAD_PROTECT_MIN_WEIGHT_ELEMS,
    *,
    dynamic_int8: bool = False,
) -> None:
    """Channelwise INT8 weight quantization protecting DWConv, ConvTranspose, and tiny DFL heads.

    When ``dynamic_int8=True`` (``accurate_qd8_afp32``), emits XNNPACK dynamic-range INT8
    (``compute_precision=INTEGER, explicit_dequantize=False``), avoiding FP32 weight unpacking
    in RAM (~68% lower peak VmHWM RSS) and accelerating CPU inference by ~2.5x-2.9x.
    """
    tfl_op = aeq.recipe.TFLOperationName
    qtyping = aeq.qtyping
    w_cfg = qtyping.TensorQuantizationConfig(
        num_bits=8,
        symmetric=True,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        dtype=qtyping.TensorDataType.INT,
    )
    op_cfg = qtyping.OpQuantizationConfig(
        activation_tensor_config=None,
        weight_tensor_config=w_cfg,
        compute_precision=(
            qtyping.ComputePrecision.INTEGER if dynamic_int8 else qtyping.ComputePrecision.FLOAT
        ),
        explicit_dequantize=not dynamic_int8,
        min_weight_elements=min_weight_elements,
    )
    alg = aeq.recipe.AlgorithmName.MIN_MAX_UNIFORM_QUANT
    # Exclude DEPTHWISE_CONV_2D and CONV_2D_TRANSPOSE and small (<16K/200K elem) DFL 1x1 heads
    qt._recipe_manager.add_quantization_config(".*", tfl_op.FULLY_CONNECTED, op_cfg, alg)
    qt._recipe_manager.add_quantization_config(".*", tfl_op.CONV_2D, op_cfg, alg)


def _add_fp16_weight_only(qt: Any, aeq: Any) -> None:
    """FP16 weight storage for ML Drift mobile GPU & high-precision edge execution."""
    tfl_op = aeq.recipe.TFLOperationName
    qtyping = aeq.qtyping
    w_cfg = qtyping.TensorQuantizationConfig(
        num_bits=16,
        dtype=qtyping.TensorDataType.FLOAT,
        granularity=qtyping.QuantGranularity.TENSORWISE,
    )
    op_cfg = qtyping.OpQuantizationConfig(
        activation_tensor_config=None,
        weight_tensor_config=w_cfg,
        compute_precision=qtyping.ComputePrecision.FLOAT,
        explicit_dequantize=True,
    )
    alg = aeq.algorithm_manager.AlgorithmName.FLOAT_CASTING
    qt._recipe_manager.add_quantization_config(".*", tfl_op.ALL_SUPPORTED, op_cfg, alg)


def _cmd_quantize(args: argparse.Namespace) -> None:
    aeq = _load_quantizer_module()
    tfl_op = aeq.recipe.TFLOperationName
    qt = aeq.Quantizer(args.input)

    recipe = args.recipe
    if recipe == "accurate_wi8_afp32":
        _add_accurate_detector_wi8(
            qt,
            aeq,
            min_weight_elements=_DETECTOR_HEAD_PROTECT_MIN_WEIGHT_ELEMS,
            dynamic_int8=False,
        )
    elif recipe == "accurate_qd8_afp32":
        _add_accurate_detector_wi8(
            qt,
            aeq,
            min_weight_elements=_DETECTOR_HEAD_PROTECT_MIN_WEIGHT_ELEMS,
            dynamic_int8=True,
        )
    elif recipe == "weight_only_fp16":
        _add_fp16_weight_only(qt, aeq)
    elif recipe == "weight_only_wi8_afp32":
        qt.load_quantization_recipe(aeq.recipe.weight_only_wi8_afp32())
    elif recipe == "weight_only_wi4_afp32":
        qt.load_quantization_recipe(aeq.recipe.weight_only_wi4_afp32())
    elif recipe == "text_fc_dyn_wi8":
        qt.add_dynamic_config(".*", tfl_op.FULLY_CONNECTED, num_bits=8)
    elif recipe == "static_wi8_ai8":
        qt.load_quantization_recipe(aeq.recipe.static_wi8_ai8())
    elif recipe == "static_wi8_ai16":
        qt.load_quantization_recipe(aeq.recipe.static_wi8_ai16())
    else:
        recipe_fn = getattr(aeq.recipe, recipe)
        qt.load_quantization_recipe(recipe_fn())

    needs_calib = (
        qt.need_calibration() if callable(qt.need_calibration) else bool(qt.need_calibration)
    )
    if needs_calib:
        if not args.calib_npz:
            raise ValueError(f"Recipe {recipe!r} requires --calib-npz representative samples.")
        calib_data = _load_calib_samples(args.calib_npz, args.input)
        calib_res = qt.calibrate(calib_data, num_threads=args.num_threads)
        res = qt.quantize(calib_res)
    else:
        res = qt.quantize()
    res.export_model(args.out, overwrite=True)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    import re

    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=args.tflite, num_threads=args.num_threads)
    interp.allocate_tensors()
    num_ops = len(interp._get_ops_details())
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()

    in_data = np.load(args.in_npz)
    in_keys = list(in_data.keys())

    for idx, det in enumerate(in_details):
        matched = None
        for k in in_keys:
            if k in det["name"]:
                matched = in_data[k]
                break
        if matched is None:
            matched = in_data[in_keys[idx]]
        interp.set_tensor(det["index"], np.ascontiguousarray(matched.astype(det["dtype"])))

    for _ in range(args.warmup):
        interp.invoke()

    times: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        interp.invoke()
        times.append((time.perf_counter() - t0) * 1000.0)

    outs = {f"out_{idx}": interp.get_tensor(det["index"]) for idx, det in enumerate(out_details)}
    np.savez(args.out_npz, **outs)

    peak_rss_mb = -1.0
    try:
        status_txt = Path("/proc/self/status").read_text(encoding="utf-8")
        m = re.search(r"VmHWM:\s+(\d+)", status_txt)
        if m:
            peak_rss_mb = round(int(m.group(1)) / 1024.0, 1)
    except OSError:
        pass

    times.sort()
    p50 = times[len(times) // 2]
    stats = {
        "mean_ms": float(sum(times) / len(times)),
        "p50_ms": float(p50),
        "min_ms": float(times[0]),
        "fps": float(1000.0 / p50),
        "num_threads": int(args.num_threads),
        "num_ops": num_ops,
        "peak_rss_mb": peak_rss_mb,
    }
    print(json.dumps(stats))


def main() -> None:
    parser = argparse.ArgumentParser(description="LiteRT conversion/quantization/benchmark worker.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("convert")
    p_c.add_argument("--mlir", required=True)
    p_c.add_argument("--out", required=True)
    p_c.add_argument("--signature", default="serving_default")
    p_c.add_argument("--in-names", required=True)
    p_c.add_argument("--out-names", required=True)
    p_c.add_argument("--strict-qdq", action="store_true")

    p_q = sub.add_parser("quantize")
    p_q.add_argument("--input", required=True)
    p_q.add_argument("--out", required=True)
    p_q.add_argument("--recipe", default="accurate_wi8_afp32")
    p_q.add_argument("--calib-npz", default="")
    p_q.add_argument("--num-threads", type=int, default=8)

    p_b = sub.add_parser("benchmark")
    p_b.add_argument("--tflite", required=True)
    p_b.add_argument("--in-npz", required=True)
    p_b.add_argument("--out-npz", required=True)
    p_b.add_argument("--warmup", type=int, default=3)
    p_b.add_argument("--iters", type=int, default=10)
    p_b.add_argument("--num-threads", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "convert":
        _cmd_convert(args)
    elif args.cmd == "quantize":
        _cmd_quantize(args)
    else:
        _cmd_benchmark(args)


if __name__ == "__main__":
    main()
