"""Direct JAX -> StableHLO -> LiteRT (.tflite) export, quantization, and XNNPACK benchmarking.

Uses ``jax.export`` to emit pure StableHLO MLIR, invokes ``wedetect_jax.export._litert_worker``
in a clean isolated subprocess (preventing LLVM/MLIR shared-library symbol collisions with
``jaxlib``), and supports:
  - High-accuracy channelwise ``accurate_wi8_afp32`` (protecting DWConv, ConvTranspose, and tiny
    DFL 1x1 heads so WeDetect-Base/Large retain sub-pixel foreground box & score parity)
  - ``weight_only_fp16`` for Mobile GPU (``ML Drift``) execution
  - Calibrated ``static_wi8_ai8`` / ``static_wi8_ai16`` for Edge NPUs
  - Qwix ``OdmlQatProvider`` -> ``OdmlConversionProvider`` + ``strict_qdq_mode=True`` QAT export
  - 4-bit / 8-bit ``GATHER`` vocabulary compression for all 3 XLM-RoBERTa text towers
    (shrinking ``856.8 MB`` -> ``~185-281 MB`` with ``cos > 0.999``)
  - End-to-end in-graph ``static_padded_nms`` and single-graph ``whole`` (Vision + Text + NMS) ``.tflite``
"""

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import qwix
from jax import export as jexport

from wedetect_jax.models.convnext import ConvNeXtBlock, set_convnext_approx_gelu
from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower, create_roberta_position_ids
from wedetect_jax.postprocess import static_padded_nms

_WORKER_MODULE = "wedetect_jax.export._litert_worker"


def export_jax_fn_to_litert(
    fn: Callable[..., Any],
    input_specs: Sequence[tuple[str, jax.ShapeDtypeStruct]],
    output_names: Sequence[str],
    out_tflite_path: str | Path,
    *,
    signature_name: str = "serving_default",
    strict_qdq_mode: bool = False,
) -> Path:
    """Export a pure JAX function directly to a LiteRT ``.tflite`` FlatBuffer via StableHLO."""
    out_path = Path(out_tflite_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    jitted = jax.jit(fn)
    specs = [s for _, s in input_specs]
    exported = jexport.export(jitted, platforms=("cpu",))(*specs)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir", delete=False) as tf:
        tf.write(exported.mlir_module())
        mlir_path = Path(tf.name)

    cmd = [
        sys.executable,
        "-m",
        _WORKER_MODULE,
        "convert",
        "--mlir",
        str(mlir_path),
        "--out",
        str(out_path),
        "--signature",
        signature_name,
        "--in-names",
        ",".join(n for n, _ in input_specs),
        "--out-names",
        ",".join(output_names),
    ]
    if strict_qdq_mode:
        cmd.append("--strict-qdq")

    try:
        subprocess.run(cmd, check=True)
    finally:
        mlir_path.unlink(missing_ok=True)

    return out_path


def quantize_litert_model(
    in_tflite_path: str | Path,
    out_tflite_path: str | Path,
    recipe_name: str = "accurate_wi8_afp32",
    *,
    calibration_inputs: Sequence[dict[str, np.ndarray]] | None = None,
    num_threads: int = 8,
) -> Path:
    """Quantize an FP32 LiteRT ``.tflite`` model via ``_litert_worker``.

    Supported ``recipe_name`` values:
      - ``accurate_wi8_afp32``: Channelwise INT8 on ``CONV_2D`` + ``FULLY_CONNECTED`` while
        keeping ``DEPTHWISE_CONV_2D``, ``CONV_2D_TRANSPOSE``, and tiny ``<16K`` DFL 1x1 heads
        in float (eliminates Base/Large box & score collapse).
      - ``weight_only_fp16``: FP16 weight storage for ``ML Drift`` mobile GPUs.
      - ``weight_only_wi8_afp32`` / ``weight_only_wi4_afp32``: Full weight-only compression.
      - ``static_wi8_ai8`` / ``static_wi8_ai16``: Calibrated static W8A8/W8A16 for Edge NPUs
        (requires ``calibration_inputs``).
      - ``text_fc_dyn_wi8`` / ``dynamic_wi8_afp32``: Dynamic INT8 Transformer quantization.
    """
    out_path = Path(out_tflite_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable,
            "-m",
            _WORKER_MODULE,
            "quantize",
            "--input",
            str(in_tflite_path),
            "--out",
            str(out_path),
            "--recipe",
            recipe_name,
            "--num-threads",
            str(num_threads),
        ]
        if calibration_inputs:
            calib_npz = Path(td) / "calib.npz"
            payload: dict[str, Any] = {"num_samples": np.asarray(len(calibration_inputs), np.int32)}
            for idx, sample in enumerate(calibration_inputs):
                for k, arr in sample.items():
                    payload[f"s{idx}_{k}"] = np.ascontiguousarray(arr)
            np.savez(calib_npz, **payload)
            cmd += ["--calib-npz", str(calib_npz)]

        subprocess.run(cmd, check=True)
    return out_path


def benchmark_litert_model(
    tflite_path: str | Path,
    inputs: dict[str, np.ndarray],
    warmup: int = 3,
    iters: int = 10,
    num_threads: int = 8,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run and benchmark a ``.tflite`` model via ``ai_edge_litert`` XNNPACK CPU runtime."""
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "in.npz"
        out_npz = Path(td) / "out.npz"
        np.savez(in_npz, **cast(dict[str, Any], inputs))
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                _WORKER_MODULE,
                "benchmark",
                "--tflite",
                str(tflite_path),
                "--in-npz",
                str(in_npz),
                "--out-npz",
                str(out_npz),
                "--warmup",
                str(warmup),
                "--iters",
                str(iters),
                "--num-threads",
                str(num_threads),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
        stats = json.loads(last_line)
        loaded = np.load(out_npz)
        outputs = [loaded[f"out_{i}"] for i in range(len(loaded.files))]
    return stats, outputs


def export_text_tower_to_litert(
    text_model: XLMRobertaTextTower,
    out_tflite_path: str | Path,
    *,
    num_prompts: int = 8,
    seq_len: int = 16,
    embed_bits: Literal[4, 8, 32] = 8,
    quantize_fc: bool = True,
    approx_gelu: bool = True,
) -> Path:
    """Export ``XLMRobertaTextTower`` with 4-bit or 8-bit ``GATHER`` vocabulary compression.

    Compresses the 250,002-row ``word_embeddings`` table from ``768 MB`` (FP32) down to
    ``192 MB`` (8-bit) or ``96 MB`` (4-bit nibble-packed) while preserving ``cos > 0.999``.
    """
    out_path = Path(out_tflite_path)
    orig_approx = [lyr.approx_gelu for lyr in text_model.layers]
    if approx_gelu:
        for lyr in text_model.layers:
            lyr.approx_gelu = True
    w_emb = text_model.embeddings.word_embeddings.embedding[...].astype(jnp.float32)

    if embed_bits == 32:
        fn = lambda ids, m: text_model(ids, m, l2_normalize=True)  # noqa: E731
    elif embed_bits == 8:
        w_sc = jnp.maximum(jnp.max(jnp.abs(w_emb), axis=-1, keepdims=True), 1e-8) / 127.0
        w_q8 = jnp.clip(jnp.round(w_emb / w_sc), -127.0, 127.0).astype(jnp.int8)

        def fn(in_ids: jax.Array, attn_msk: jax.Array) -> jax.Array:
            pos_ids = create_roberta_position_ids(
                in_ids, text_model.cfg.pad_token_id, text_model.cfg.max_position_embeddings
            )
            word = w_q8[in_ids].astype(jnp.float32) * w_sc[in_ids]
            pos = text_model.embeddings.position_embeddings(pos_ids)
            tok_t = text_model.embeddings.token_type_embeddings(jnp.zeros_like(in_ids))
            x = text_model.embeddings.layer_norm(word + pos + tok_t)
            attn_bias = jnp.where(attn_msk.astype(jnp.bool_), 0.0, -1e9).astype(jnp.float32)[
                :, None, None, :
            ]
            for lyr in text_model.layers:
                x = lyr(x, attn_bias)
            cf = text_model.head(x[:, 0, :]).astype(jnp.float32)
            return cf * jax.lax.rsqrt(jnp.sum(cf * cf, axis=-1, keepdims=True) + 1e-12)

    elif embed_bits == 4:
        w_sc4 = jnp.maximum(jnp.max(jnp.abs(w_emb), axis=-1, keepdims=True), 1e-8) / 7.0
        w_q4 = jnp.clip(jnp.round(w_emb / w_sc4), -7.0, 7.0).astype(jnp.int32)
        low = (w_q4[:, 0::2] + 8).astype(jnp.uint8)
        high = (w_q4[:, 1::2] + 8).astype(jnp.uint8)
        w_packed = low + (high * jnp.uint8(16))  # (V, D//2) uint8
        # 256-entry nibble unpack LUT -> lowers to pure TFLite GATHER (zero BitwiseAnd/TF Select!)
        ar256 = jnp.arange(256, dtype=jnp.int32)
        nibble_lut = jnp.stack([(ar256 % 16) - 8, (ar256 // 16) - 8], axis=-1).astype(
            jnp.float32
        )  # (256, 2)

        def fn(in_ids: jax.Array, attn_msk: jax.Array) -> jax.Array:
            pos_ids = create_roberta_position_ids(
                in_ids, text_model.cfg.pad_token_id, text_model.cfg.max_position_embeddings
            )
            g_bytes = w_packed[in_ids].astype(jnp.int32)  # (K, L, D//2)
            unpacked = nibble_lut[g_bytes].reshape(in_ids.shape[0], in_ids.shape[1], w_emb.shape[1])
            word = unpacked * w_sc4[in_ids]
            pos = text_model.embeddings.position_embeddings(pos_ids)
            tok_t = text_model.embeddings.token_type_embeddings(jnp.zeros_like(in_ids))
            x = text_model.embeddings.layer_norm(word + pos + tok_t)
            attn_bias = jnp.where(attn_msk.astype(jnp.bool_), 0.0, -1e9).astype(jnp.float32)[
                :, None, None, :
            ]
            for lyr in text_model.layers:
                x = lyr(x, attn_bias)
            cf = text_model.head(x[:, 0, :]).astype(jnp.float32)
            return cf * jax.lax.rsqrt(jnp.sum(cf * cf, axis=-1, keepdims=True) + 1e-12)
    else:
        raise ValueError(f"Unsupported embed_bits={embed_bits}")

    specs = [
        ("input_ids", jax.ShapeDtypeStruct((num_prompts, seq_len), jnp.int32)),
        ("attention_mask", jax.ShapeDtypeStruct((num_prompts, seq_len), jnp.int32)),
    ]
    try:
        if not quantize_fc:
            return export_jax_fn_to_litert(fn, specs, ["txt_feats"], out_path)

        with tempfile.TemporaryDirectory() as td:
            tmp_fp32 = Path(td) / "text_tmp.tflite"
            export_jax_fn_to_litert(fn, specs, ["txt_feats"], tmp_fp32)
            return quantize_litert_model(tmp_fp32, out_path, recipe_name="text_fc_dyn_wi8")
    finally:
        for lyr, prev in zip(text_model.layers, orig_approx, strict=True):
            lyr.approx_gelu = prev


def _snapshot_convnext_approx_gelu(module: nnx.Module) -> list[tuple[ConvNeXtBlock, bool]]:
    pairs: list[tuple[ConvNeXtBlock, bool]] = []

    def _walk(obj: nnx.Module | nnx.List) -> None:
        if isinstance(obj, ConvNeXtBlock):
            pairs.append((obj, obj.approx_gelu))
            return
        if isinstance(obj, nnx.List):
            for item in obj:
                if isinstance(item, (nnx.Module, nnx.List)):
                    _walk(item)
            return
        if isinstance(obj, nnx.Module):
            for attr, child in vars(obj).items():
                if not attr.startswith("_") and isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child)

    _walk(module)
    return pairs


def export_vision_with_nms_to_litert(
    vision_model: WeDetectVisionTower | WeDetectProposalTower,
    out_tflite_path: str | Path,
    *,
    num_classes: int = 8,
    score_thr: float = 0.25,
    iou_thr: float = 0.7,
    pre_nms_topk: int = 1024,
    max_dets: int = 100,
    quantize_recipe: str | None = "accurate_qd8_afp32",
    approx_gelu: bool = True,
) -> Path:
    """Export an end-to-end ``.tflite`` with in-graph ``static_padded_nms`` (zero host NMS)."""
    img_size = vision_model.cfg.img_size
    orig_vis_approx = _snapshot_convnext_approx_gelu(vision_model)
    if approx_gelu:
        set_convnext_approx_gelu(vision_model, True)

    if isinstance(vision_model, WeDetectVisionTower):

        def _fn(image: jax.Array, txt_feats: jax.Array) -> tuple[jax.Array, ...]:
            boxes, scores = vision_model(image, txt_feats, normalize_text=False)
            b, s, lbl, v = static_padded_nms(
                boxes[0],
                scores[0],
                iou_thr=iou_thr,
                score_thr=score_thr,
                pre_nms_topk=pre_nms_topk,
                max_dets=max_dets,
                unroll_loop=True,
            )
            return b, s, lbl, v.astype(jnp.int32)

        specs = [
            ("image", jax.ShapeDtypeStruct((1, img_size, img_size, 3), jnp.float32)),
            ("txt_feats", jax.ShapeDtypeStruct((1, num_classes, 768), jnp.float32)),
        ]
    else:

        def _fn_uni(image: jax.Array) -> tuple[jax.Array, ...]:
            scores, boxes, _ = vision_model(image)
            obj_scores = jnp.max(scores[0], axis=-1, keepdims=True)
            b, s, lbl, v = static_padded_nms(
                boxes[0],
                obj_scores,
                iou_thr=iou_thr,
                score_thr=score_thr,
                pre_nms_topk=pre_nms_topk,
                max_dets=max_dets,
                unroll_loop=True,
            )
            return b, s, lbl, v.astype(jnp.int32)

        _fn = _fn_uni  # type: ignore[assignment]
        specs = [("image", jax.ShapeDtypeStruct((1, img_size, img_size, 3), jnp.float32))]

    out_names = ["det_bboxes", "det_scores", "det_labels", "det_valid"]
    out_path = Path(out_tflite_path)
    try:
        if quantize_recipe is None:
            return export_jax_fn_to_litert(_fn, specs, out_names, out_path)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "e2e_fp32.tflite"
            export_jax_fn_to_litert(_fn, specs, out_names, tmp)
            return quantize_litert_model(tmp, out_path, recipe_name=quantize_recipe)
    finally:
        for blk, prev in orig_vis_approx:
            blk.approx_gelu = prev


def export_whole_ov_to_litert(
    vision_model: WeDetectVisionTower,
    text_model: XLMRobertaTextTower,
    out_tflite_path: str | Path,
    *,
    num_classes: int = 8,
    seq_len: int = 16,
    score_thr: float = 0.25,
    iou_thr: float = 0.7,
    max_dets: int = 100,
    quantize_recipe: str | None = "accurate_qd8_afp32",
    approx_gelu: bool = True,
) -> Path:
    """Export unified ``--mode whole`` ``.tflite`` taking ``(image, input_ids, attention_mask)``."""
    img_size = vision_model.cfg.img_size
    orig_vis_approx = _snapshot_convnext_approx_gelu(vision_model)
    orig_txt_approx = [lyr.approx_gelu for lyr in text_model.layers]
    if approx_gelu:
        set_convnext_approx_gelu(vision_model, True)
        for lyr in text_model.layers:
            lyr.approx_gelu = True
    w_emb = text_model.embeddings.word_embeddings.embedding[...].astype(jnp.float32)
    w_sc = jnp.maximum(jnp.max(jnp.abs(w_emb), axis=-1, keepdims=True), 1e-8) / 127.0
    w_q8 = jnp.clip(jnp.round(w_emb / w_sc), -127.0, 127.0).astype(jnp.int8)

    def _whole_fn(
        image: jax.Array, in_ids: jax.Array, attn_msk: jax.Array
    ) -> tuple[jax.Array, ...]:
        pos_ids = create_roberta_position_ids(
            in_ids, text_model.cfg.pad_token_id, text_model.cfg.max_position_embeddings
        )
        word = w_q8[in_ids].astype(jnp.float32) * w_sc[in_ids]
        pos = text_model.embeddings.position_embeddings(pos_ids)
        tok_t = text_model.embeddings.token_type_embeddings(jnp.zeros_like(in_ids))
        x = text_model.embeddings.layer_norm(word + pos + tok_t)
        attn_bias = jnp.where(attn_msk.astype(jnp.bool_), 0.0, -1e9).astype(jnp.float32)[
            :, None, None, :
        ]
        for lyr in text_model.layers:
            x = lyr(x, attn_bias)
        cf = text_model.head(x[:, 0, :]).astype(jnp.float32)
        txt_feats = (cf * jax.lax.rsqrt(jnp.sum(cf * cf, axis=-1, keepdims=True) + 1e-12))[
            None, :, :
        ]
        boxes, scores = vision_model(image, txt_feats, normalize_text=False)
        b, s, lbl, v = static_padded_nms(
            boxes[0],
            scores[0],
            iou_thr=iou_thr,
            score_thr=score_thr,
            pre_nms_topk=1024,
            max_dets=max_dets,
            unroll_loop=True,
        )
        return b, s, lbl, v.astype(jnp.int32)

    specs = [
        ("image", jax.ShapeDtypeStruct((1, img_size, img_size, 3), jnp.float32)),
        ("input_ids", jax.ShapeDtypeStruct((num_classes, seq_len), jnp.int32)),
        ("attention_mask", jax.ShapeDtypeStruct((num_classes, seq_len), jnp.int32)),
    ]
    out_names = ["det_bboxes", "det_scores", "det_labels", "det_valid"]
    out_path = Path(out_tflite_path)
    try:
        if quantize_recipe is None:
            return export_jax_fn_to_litert(_whole_fn, specs, out_names, out_path)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "whole_fp32.tflite"
            export_jax_fn_to_litert(_whole_fn, specs, out_names, tmp)
            return quantize_litert_model(tmp, out_path, recipe_name=quantize_recipe)
    finally:
        for blk, prev in orig_vis_approx:
            blk.approx_gelu = prev
        for lyr, prev_t in zip(text_model.layers, orig_txt_approx, strict=True):
            lyr.approx_gelu = prev_t


def export_odml_qat_to_litert(
    qat_module: nnx.Module,
    rules: Sequence[qwix.QuantizationRule],
    call_fn: Callable[..., Any],
    sample_args: tuple[Any, ...],
    input_specs: Sequence[tuple[str, jax.ShapeDtypeStruct]],
    output_names: Sequence[str],
    out_tflite_path: str | Path,
) -> Path:
    """Convert a Qwix ``OdmlQatProvider`` trained NNX module to QDQ ``.tflite`` (``strict_qdq_mode``)."""
    _, qat_state = nnx.split(qat_module)
    q_params = nnx.to_pure_dict(qat_state.filter(nnx.Param))
    q_stats = nnx.to_pure_dict(qat_state.filter(qwix.QuantStat))
    conv_provider = qwix.OdmlConversionProvider(list(rules), q_params, q_stats)
    converted = qwix.quantize_model(qat_module, conv_provider, *sample_args)
    return export_jax_fn_to_litert(
        lambda *xs: call_fn(converted, *xs),
        input_specs,
        output_names,
        out_tflite_path,
        strict_qdq_mode=True,
    )
