#!/usr/bin/env python3
"""Export & benchmark ALL WeDetect LiteRT (.tflite) edge models with verified accuracy.

Exports and benchmarks:
  1. ``WeDetect-Tiny / Base / Large`` Vision Towers:
     - ``*_fp32.tflite`` (reference)
     - ``*_fp16.tflite`` (2x compressed for ``ML Drift`` Mobile GPU)
     - ``*_wi8.tflite`` (3.8x compressed ``accurate_wi8_afp32``, fixing the old 58px/0.91 collapse!)
     - ``wedetect_tiny_vision_npu_w8a8.tflite`` (calibrated ``static_wi8_ai8`` for Edge NPUs)
     - ``wedetect_tiny_vision_e2e_nms_wi8.tflite`` (in-graph ``static_padded_nms`` end-to-end model)
  2. ``WeDetect-Base-Uni / Large-Uni`` Proposal Towers (``*_fp32.tflite`` + ``*_wi8.tflite``)
  3. ALL 3 ``XLM-RoBERTa`` Text Towers (``tiny_text``, ``base_text``, ``large_text``):
     - ``*_wi8_g8.tflite`` (8-bit ``GATHER`` + INT8 Transformer, ``~281 MB`` vs ``856.8 MB``)
     - ``*_wi8_g4.tflite`` (4-bit ``GATHER`` + INT8 Transformer, ``~185 MB`` vs ``856.8 MB``)
"""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.export.export_litert import (
    benchmark_litert_model,
    export_jax_fn_to_litert,
    export_text_tower_to_litert,
    export_vision_with_nms_to_litert,
    quantize_litert_model,
)
from wedetect_jax.models.convnext import set_convnext_approx_gelu
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil
from wedetect_jax.weights import (
    load_proposal_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_WD = ROOT / "checkpoints_jax/wedetect"
OUT_DIR = ROOT / "exports/litert"


def _load_calib_images(img_size: int) -> list[np.ndarray]:
    paths = [
        ROOT / "assets/demo.jpeg",
        ROOT / "assets/examples/1.jpg",
        ROOT / "assets/examples/2.jpg",
        ROOT / "assets/examples/3.png",
    ]
    arrs: list[np.ndarray] = []
    for p in paths:
        if p.is_file():
            with Image.open(p) as im:
                nhwc, _, _, _ = letterbox_pil(im.convert("RGB"), (img_size, img_size))
                arrs.append(nhwc)
    return arrs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove broken legacy *_wi8_dyn.tflite files so exports/litert stays clean
    for old_p in OUT_DIR.glob("*_wi8_dyn.tflite"):
        old_p.unlink(missing_ok=True)

    img_pil = Image.open(ROOT / "assets/demo.jpeg").convert("RGB")
    prompts = ["鞋", "床", "人", "椅子", "桌子", "画", "灯", "枕头"]
    num_classes = len(prompts)

    report: dict = {"runtime": "ai_edge_litert (XNNPACK CPU / ML Drift / NPU)", "models": {}}

    # 1. WeDetect Vision Towers (Tiny / Base / Large)
    for variant in ["tiny", "base", "large"]:
        img_size = 1280 if variant == "large" else 640
        lang_var = "large" if variant == "large" else "base"
        img_nhwc, _, _, _ = letterbox_pil(img_pil, (img_size, img_size))

        ids, mask = tokenize_xlmr_prompts(prompts, lang_var, fixed_length=16)
        txt_model = load_text_safetensors(
            lang_var, CKPT_WD / f"wedetect_{variant}_text_jax.safetensors"
        )
        txt_feats = np.asarray(
            jax.jit(lambda i, m, tm=txt_model: tm(i, m, l2_normalize=True))(
                jnp.asarray(ids), jnp.asarray(mask)
            )
        )[None, :, :]
        del txt_model

        vis = load_vision_safetensors(
            variant,
            CKPT_WD / f"wedetect_{variant}_vision_jax.safetensors",
            dtype=jnp.float32,
            fused=True,
        )
        vis_fn = lambda im, t, m=vis: m(im, t, normalize_text=False)  # noqa: E731
        jax_boxes_dev, jax_scores_dev = jax.jit(vis_fn)(
            jnp.asarray(img_nhwc), jnp.asarray(txt_feats)
        )
        jax_boxes = np.asarray(jax_boxes_dev)
        jax_scores = np.asarray(jax_scores_dev)
        fg_mask = np.max(jax_scores[0], axis=-1) >= 0.25

        # Use native TFLite `GELU` op (approx_gelu=True) so LiteRT avoids 47-op erf expansion
        # and XNNPACK delegate graph breaks (~2.5x-2.9x CPU speedup & -68% peak RAM).
        # Use a fresh closure so jax.jit traces the updated approx_gelu=True attribute.
        set_convnext_approx_gelu(vis, True)
        vis_export_fn = lambda im, t, m=vis: m(im, t, normalize_text=False)  # noqa: E731
        fp32_path = OUT_DIR / f"wedetect_{variant}_vision_fp32.tflite"
        t0 = time.perf_counter()
        export_jax_fn_to_litert(
            vis_export_fn,
            input_specs=[
                ("image", jax.ShapeDtypeStruct((1, img_size, img_size, 3), jnp.float32)),
                ("txt_feats", jax.ShapeDtypeStruct((1, num_classes, 768), jnp.float32)),
            ],
            output_names=["bboxes", "scores"],
            out_tflite_path=fp32_path,
        )
        t_exp = time.perf_counter() - t0

        iters = 3 if variant == "large" else 10
        warmup = 1 if variant == "large" else 3
        st_fp32, outs_fp32 = benchmark_litert_model(
            fp32_path, {"image": img_nhwc, "txt_feats": txt_feats}, warmup=warmup, iters=iters
        )
        lrt_boxes, lrt_scores = (
            (outs_fp32[0], outs_fp32[1])
            if outs_fp32[0].shape[-1] == 4
            else (outs_fp32[1], outs_fp32[0])
        )
        fp32_fg_box_diff = float(np.max(np.abs(jax_boxes[0, fg_mask] - lrt_boxes[0, fg_mask])))
        fp32_score_diff = float(np.max(np.abs(jax_scores - lrt_scores)))

        # Accurate XNNPACK QD8 dynamic INT8 (protects DWConv, ConvTranspose, and tiny DFL heads)
        wi8_path = OUT_DIR / f"wedetect_{variant}_vision_wi8.tflite"
        quantize_litert_model(fp32_path, wi8_path, recipe_name="accurate_qd8_afp32")
        st_wi8, outs_wi8 = benchmark_litert_model(
            wi8_path, {"image": img_nhwc, "txt_feats": txt_feats}, warmup=warmup, iters=iters
        )
        b_q, s_q = (
            (outs_wi8[0], outs_wi8[1]) if outs_wi8[0].shape[-1] == 4 else (outs_wi8[1], outs_wi8[0])
        )
        wi8_fg_box_diff = float(np.max(np.abs(jax_boxes[0, fg_mask] - b_q[0, fg_mask])))
        wi8_score_diff = float(np.max(np.abs(jax_scores - s_q)))
        nms_q = host_batched_nms(b_q[0], s_q[0], score_thr=0.3, iou_thr=0.7)
        dets_q = [
            (prompts[int(lbl)], round(float(s), 3))
            for lbl, s in zip(nms_q["labels"][:6], nms_q["scores"][:6], strict=True)
        ]

        # FP16 weight export for ML Drift Mobile GPU
        fp16_path = OUT_DIR / f"wedetect_{variant}_vision_fp16.tflite"
        quantize_litert_model(fp32_path, fp16_path, recipe_name="weight_only_fp16")

        entry: dict = {
            "img_size": img_size,
            "export_sec": round(t_exp, 1),
            "fp32": {
                "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
                **st_fp32,
                "fg_box_max_diff_px": round(fp32_fg_box_diff, 4),
                "score_max_diff": round(fp32_score_diff, 5),
            },
            "fp16_ml_drift": {
                "size_mb": round(fp16_path.stat().st_size / 1e6, 2),
            },
            "accurate_wi8": {
                "size_mb": round(wi8_path.stat().st_size / 1e6, 2),
                **st_wi8,
                "fg_box_max_diff_px": round(wi8_fg_box_diff, 4),
                "score_max_diff": round(wi8_score_diff, 5),
                "demo_dets": dets_q,
            },
        }

        if variant == "tiny":
            # Also export calibrated static W8A8 NPU model and end-to-end in-graph NMS model
            calib_imgs = _load_calib_images(img_size)
            calib_samples = [{"image": im_c, "txt_feats": txt_feats} for im_c in calib_imgs]
            npu_path = OUT_DIR / "wedetect_tiny_vision_npu_w8a8.tflite"
            quantize_litert_model(
                fp32_path, npu_path, recipe_name="static_wi8_ai8", calibration_inputs=calib_samples
            )
            e2e_path = OUT_DIR / "wedetect_tiny_vision_e2e_nms_wi8.tflite"
            export_vision_with_nms_to_litert(
                vis, e2e_path, num_classes=num_classes, score_thr=0.3, iou_thr=0.7, max_dets=50
            )
            st_e2e, outs_e2e = benchmark_litert_model(
                e2e_path, {"image": img_nhwc, "txt_feats": txt_feats}, warmup=2, iters=5
            )
            valid_cnt = int(
                np.sum([o for o in outs_e2e if o.ndim == 1 and o.dtype == np.int32][-1])
            )
            entry["npu_static_w8a8"] = {"size_mb": round(npu_path.stat().st_size / 1e6, 2)}
            entry["e2e_with_nms_wi8"] = {
                "size_mb": round(e2e_path.stat().st_size / 1e6, 2),
                **st_e2e,
                "demo_valid_dets": valid_cnt,
            }

        report["models"][f"wedetect_{variant}_vision"] = entry
        print(
            f"[LITERT] WeDetect-{variant:5s} | "
            f"FP32: {entry['fp32']['size_mb']}MB, {st_fp32['p50_ms']:.1f}ms | "
            f"FP16: {entry['fp16_ml_drift']['size_mb']}MB | "
            f"WI8: {entry['accurate_wi8']['size_mb']}MB, {st_wi8['p50_ms']:.1f}ms, "
            f"FG_box_diff={wi8_fg_box_diff:.2f}px, score_diff={wi8_score_diff:.3f}, dets={dets_q[:3]}"
        )
        del vis

    # 2. WeDetect-Uni Proposal Towers (Base-Uni & Large-Uni)
    for variant in ["base", "large"]:
        img_size = 1280 if variant == "large" else 640
        img_nhwc, _, _, _ = letterbox_pil(img_pil, (img_size, img_size))
        uni = load_proposal_safetensors(
            variant,
            CKPT_WD / f"wedetect_{variant}_uni_jax.safetensors",
            dtype=jnp.float32,
            fused=True,
        )
        uni_fn = lambda im, m=uni: m(im)  # noqa: E731
        jax_s_dev, jax_b_dev, _ = jax.jit(uni_fn)(jnp.asarray(img_nhwc))
        jax_s, jax_b = np.asarray(jax_s_dev), np.asarray(jax_b_dev)
        fg_u = np.max(jax_s[0], axis=-1) >= 0.20

        set_convnext_approx_gelu(uni, True)
        uni_export_fn = lambda im, m=uni: m(im)  # noqa: E731
        fp32_path = OUT_DIR / f"wedetect_{variant}_uni_fp32.tflite"
        export_jax_fn_to_litert(
            uni_export_fn,
            input_specs=[("image", jax.ShapeDtypeStruct((1, img_size, img_size, 3), jnp.float32))],
            output_names=["scores", "bboxes", "embeds"],
            out_tflite_path=fp32_path,
        )
        wi8_path = OUT_DIR / f"wedetect_{variant}_uni_wi8.tflite"
        quantize_litert_model(fp32_path, wi8_path, recipe_name="accurate_qd8_afp32")

        iters = 3 if variant == "large" else 10
        warmup = 1 if variant == "large" else 3
        st_fp32, outs_fp32 = benchmark_litert_model(
            fp32_path, {"image": img_nhwc}, warmup=warmup, iters=iters
        )
        st_wi8, outs_wi8 = benchmark_litert_model(
            wi8_path, {"image": img_nhwc}, warmup=warmup, iters=iters
        )

        lrt_s = next(o for o in outs_fp32 if o.shape[-1] == 256)
        lrt_sq = next(o for o in outs_wi8 if o.shape[-1] == 256)
        lrt_bq = next(o for o in outs_wi8 if o.shape[-1] == 4)
        fg_box_diff_u = float(np.max(np.abs(jax_b[0, fg_u] - lrt_bq[0, fg_u])))
        sq_diff = float(np.max(np.abs(jax_s - lrt_sq)))

        report["models"][f"wedetect_{variant}_uni"] = {
            "img_size": img_size,
            "fp32": {
                "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
                **st_fp32,
                "score_max_diff": float(np.max(np.abs(jax_s - lrt_s))),
            },
            "accurate_wi8": {
                "size_mb": round(wi8_path.stat().st_size / 1e6, 2),
                **st_wi8,
                "fg_box_max_diff_px": round(fg_box_diff_u, 4),
                "score_max_diff": round(sq_diff, 5),
            },
        }
        print(
            f"[LITERT] WeDetect-{variant:5s}-Uni | "
            f"FP32: {fp32_path.stat().st_size / 1e6:.1f}MB, {st_fp32['p50_ms']:.1f}ms | "
            f"WI8: {wi8_path.stat().st_size / 1e6:.1f}MB, {st_wi8['p50_ms']:.1f}ms, "
            f"FG_box_diff={fg_box_diff_u:.2f}px, score_diff={sq_diff:.3f}"
        )
        del uni

    # 3. ALL 3 XLM-RoBERTa Text Towers (tiny_text, base_text, large_text) with 8-bit & 4-bit GATHER!
    for variant in ["tiny", "base", "large"]:
        lang_var = "large" if variant == "large" else "base"
        ids, mask = tokenize_xlmr_prompts(prompts, lang_var, fixed_length=16)
        txt_model = load_text_safetensors(
            lang_var, CKPT_WD / f"wedetect_{variant}_text_jax.safetensors"
        )
        jax_txt = np.asarray(
            jax.jit(lambda i, m, tm=txt_model: tm(i, m, l2_normalize=True))(
                jnp.asarray(ids), jnp.asarray(mask)
            )
        )

        g8_path = OUT_DIR / f"wedetect_{variant}_text_wi8_g8.tflite"
        export_text_tower_to_litert(
            txt_model, g8_path, num_prompts=num_classes, seq_len=16, embed_bits=8
        )
        st_g8, outs_g8 = benchmark_litert_model(
            g8_path, {"input_ids": ids, "attention_mask": mask}, warmup=2, iters=10
        )
        cos_g8 = float(np.min(np.sum(jax_txt * outs_g8[0], axis=-1)))

        g4_path = OUT_DIR / f"wedetect_{variant}_text_wi8_g4.tflite"
        export_text_tower_to_litert(
            txt_model, g4_path, num_prompts=num_classes, seq_len=16, embed_bits=4
        )
        st_g4, outs_g4 = benchmark_litert_model(
            g4_path, {"input_ids": ids, "attention_mask": mask}, warmup=2, iters=10
        )
        cos_g4 = float(np.min(np.sum(jax_txt * outs_g4[0], axis=-1)))

        report["models"][f"wedetect_{variant}_text"] = {
            "wi8_gather8": {
                "size_mb": round(g8_path.stat().st_size / 1e6, 2),
                **st_g8,
                "min_cosine_sim": round(cos_g8, 6),
            },
            "wi8_gather4": {
                "size_mb": round(g4_path.stat().st_size / 1e6, 2),
                **st_g4,
                "min_cosine_sim": round(cos_g4, 6),
            },
        }
        print(
            f"[LITERT] WeDetect-{variant:5s}-Text | "
            f"G8: {g8_path.stat().st_size / 1e6:.1f}MB ({st_g8['p50_ms']:.1f}ms, cos={cos_g8:.5f}) | "
            f"G4: {g4_path.stat().st_size / 1e6:.1f}MB ({st_g4['p50_ms']:.1f}ms, cos={cos_g4:.5f})"
        )
        del txt_model

    out_json = OUT_DIR / "benchmarks_litert.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved LiteRT benchmarks -> {out_json}")


if __name__ == "__main__":
    main()
