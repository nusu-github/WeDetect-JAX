"""Export WeDetect (tiny/base/large) & WeDetect-Uni (base/large) to LiteRT (.tflite) and benchmark."""

import json
import time
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from wedetect_jax.export.export_litert import (
    benchmark_litert_model,
    export_jax_fn_to_litert,
    quantize_litert_model,
)
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil
from wedetect_jax.weights.convert_wedetect import (
    load_proposal_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path("/content/wedetect-jax")
CKPT_WD = ROOT / "checkpoints_jax/wedetect"
OUT_DIR = ROOT / "exports/litert"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_pil = Image.open(ROOT / "assets/demo.jpeg").convert("RGB")
    prompts = ["鞋", "床", "人", "椅子", "桌子", "画", "灯", "枕头"]
    num_classes = len(prompts)

    report = {"runtime": "ai_edge_litert (XNNPACK CPU)", "models": {}}

    # 1. WeDetect Vision Towers (Tiny / Base / Large): FP32 + INT8 dynamic-range .tflite
    for variant in ["tiny", "base", "large"]:
        img_size = 1280 if variant == "large" else 640
        lang_var = "large" if variant == "large" else "base"
        img_nhwc, _, _, _ = letterbox_pil(img_pil, (img_size, img_size))

        tok = cast(
            Any,
            AutoTokenizer.from_pretrained(str(ROOT / f"assets/tokenizers/xlm-roberta-{lang_var}")),
        )
        enc = tok(text=prompts, return_tensors="np", padding=True)
        txt_model = load_text_safetensors(
            lang_var, CKPT_WD / f"wedetect_{variant}_text_jax.safetensors"
        )
        txt_feats = np.asarray(
            jax.jit(lambda ids, m, tm=txt_model: tm(ids, m, l2_normalize=True))(
                jnp.asarray(enc["input_ids"], dtype=jnp.int32),
                jnp.asarray(enc["attention_mask"], dtype=jnp.int32),
            )
        )[None, :, :]  # (1, K, 768)
        del txt_model

        vis = load_vision_safetensors(
            variant, CKPT_WD / f"wedetect_{variant}_vision_jax.safetensors", fused=True
        )
        vis_fn = lambda im, t, m=vis: m(im, t, normalize_text=False)  # noqa: E731
        jax_boxes, jax_scores = jax.jit(vis_fn)(jnp.asarray(img_nhwc), jnp.asarray(txt_feats))
        jax_boxes, jax_scores = np.asarray(jax_boxes), np.asarray(jax_scores)

        fp32_path = OUT_DIR / f"wedetect_{variant}_vision_fp32.tflite"
        t0 = time.perf_counter()
        export_jax_fn_to_litert(
            vis_fn,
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
            fp32_path,
            {"image": img_nhwc, "txt_feats": txt_feats},
            warmup=warmup,
            iters=iters,
            num_threads=8,
        )
        # Identify boxes vs scores by trailing dim (4 vs K)
        lrt_boxes, lrt_scores = (
            (outs_fp32[0], outs_fp32[1])
            if outs_fp32[0].shape[-1] == 4
            else (outs_fp32[1], outs_fp32[0])
        )
        fp32_box_diff = float(np.max(np.abs(jax_boxes - lrt_boxes)))
        fp32_score_diff = float(np.max(np.abs(jax_scores - lrt_scores)))

        # Quantize to INT8 (dynamic_wi8_afp32)
        int8_path = OUT_DIR / f"wedetect_{variant}_vision_wi8_dyn.tflite"
        quantize_litert_model(fp32_path, int8_path, recipe_name="dynamic_wi8_afp32")
        st_int8, outs_int8 = benchmark_litert_model(
            int8_path,
            {"image": img_nhwc, "txt_feats": txt_feats},
            warmup=warmup,
            iters=iters,
            num_threads=8,
        )
        lrt_boxes_q, lrt_scores_q = (
            (outs_int8[0], outs_int8[1])
            if outs_int8[0].shape[-1] == 4
            else (outs_int8[1], outs_int8[0])
        )
        int8_score_diff = float(np.max(np.abs(jax_scores - lrt_scores_q)))
        nms_q = host_batched_nms(lrt_boxes_q[0], lrt_scores_q[0], score_thr=0.3, iou_thr=0.7)
        dets_q = [
            (prompts[int(lbl)], round(float(s), 3))
            for lbl, s in zip(nms_q["labels"][:5], nms_q["scores"][:5], strict=True)
        ]

        report["models"][f"wedetect_{variant}_vision"] = {
            "img_size": img_size,
            "export_sec": round(t_exp, 1),
            "fp32": {
                "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
                **st_fp32,
                "box_max_diff": fp32_box_diff,
                "score_max_diff": fp32_score_diff,
            },
            "int8_dynamic": {
                "size_mb": round(int8_path.stat().st_size / 1e6, 2),
                **st_int8,
                "score_max_diff": int8_score_diff,
                "demo_dets": dets_q,
            },
        }
        print(
            f"[LITERT] WeDetect-{variant:5s} | "
            f"FP32: {fp32_path.stat().st_size / 1e6:.1f}MB, {st_fp32['p50_ms']:.1f}ms ({st_fp32['fps']:.1f} FPS), score_diff={fp32_score_diff:.2e} | "
            f"INT8: {int8_path.stat().st_size / 1e6:.1f}MB, {st_int8['p50_ms']:.1f}ms ({st_int8['fps']:.1f} FPS), dets={dets_q[:3]}"
        )
        del vis

    # 2. WeDetect-Uni / Anything Proposal Towers (Base-Uni & Large-Uni)
    for variant in ["base", "large"]:
        img_size = 1280 if variant == "large" else 640
        img_nhwc, _, _, _ = letterbox_pil(img_pil, (img_size, img_size))
        uni = load_proposal_safetensors(
            variant, CKPT_WD / f"wedetect_{variant}_uni_jax.safetensors", fused=True
        )
        uni_fn = lambda im, m=uni: m(im)  # noqa: E731
        jax_s, _jax_b, _jax_e = jax.jit(uni_fn)(jnp.asarray(img_nhwc))
        jax_s = np.asarray(jax_s)

        fp32_path = OUT_DIR / f"wedetect_{variant}_uni_fp32.tflite"
        export_jax_fn_to_litert(
            uni_fn,
            input_specs=[("image", jax.ShapeDtypeStruct((1, img_size, img_size, 3), jnp.float32))],
            output_names=["scores", "bboxes", "embeds"],
            out_tflite_path=fp32_path,
        )
        int8_path = OUT_DIR / f"wedetect_{variant}_uni_wi8_dyn.tflite"
        quantize_litert_model(fp32_path, int8_path, recipe_name="dynamic_wi8_afp32")

        iters = 3 if variant == "large" else 10
        warmup = 1 if variant == "large" else 3
        st_fp32, outs_fp32 = benchmark_litert_model(
            fp32_path, {"image": img_nhwc}, warmup=warmup, iters=iters, num_threads=8
        )
        st_int8, _ = benchmark_litert_model(
            int8_path, {"image": img_nhwc}, warmup=warmup, iters=iters, num_threads=8
        )

        # Match scores by shape[-1]==256
        lrt_s = next(o for o in outs_fp32 if o.shape[-1] == 256)
        s_diff = float(np.max(np.abs(jax_s - lrt_s)))
        report["models"][f"wedetect_{variant}_uni"] = {
            "img_size": img_size,
            "fp32": {
                "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
                **st_fp32,
                "score_max_diff": s_diff,
            },
            "int8_dynamic": {"size_mb": round(int8_path.stat().st_size / 1e6, 2), **st_int8},
        }
        print(
            f"[LITERT] WeDetect-{variant:5s}-Uni | "
            f"FP32: {fp32_path.stat().st_size / 1e6:.1f}MB, {st_fp32['p50_ms']:.1f}ms, score_diff={s_diff:.2e} | "
            f"INT8: {int8_path.stat().st_size / 1e6:.1f}MB, {st_int8['p50_ms']:.1f}ms"
        )
        del uni

    # 3. XLM-RoBERTa Text Tower (Base, fixed seq_len=16 for edge open-vocab prompts)
    tok = cast(Any, AutoTokenizer.from_pretrained(str(ROOT / "assets/tokenizers/xlm-roberta-base")))
    enc = tok(
        text=prompts, return_tensors="np", padding="max_length", max_length=16, truncation=True
    )
    txt_model = load_text_safetensors("base", CKPT_WD / "wedetect_base_text_jax.safetensors")
    jax_txt = np.asarray(
        jax.jit(lambda ids, m: txt_model(ids, m, l2_normalize=True))(
            jnp.asarray(enc["input_ids"], dtype=jnp.int32),
            jnp.asarray(enc["attention_mask"], dtype=jnp.int32),
        )
    )
    txt_fp32 = OUT_DIR / "wedetect_base_text_fp32.tflite"
    export_jax_fn_to_litert(
        lambda ids, m: txt_model(ids, m, l2_normalize=True),
        input_specs=[
            ("input_ids", jax.ShapeDtypeStruct((num_classes, 16), jnp.int32)),
            ("attention_mask", jax.ShapeDtypeStruct((num_classes, 16), jnp.int32)),
        ],
        output_names=["txt_feats"],
        out_tflite_path=txt_fp32,
    )
    txt_int8 = OUT_DIR / "wedetect_base_text_wi8_dyn.tflite"
    quantize_litert_model(txt_fp32, txt_int8, recipe_name="dynamic_wi8_afp32")
    st_tf32, outs_t = benchmark_litert_model(
        txt_fp32,
        {
            "input_ids": enc["input_ids"].astype(np.int32),
            "attention_mask": enc["attention_mask"].astype(np.int32),
        },
        warmup=2,
        iters=10,
        num_threads=8,
    )
    st_ti8, _ = benchmark_litert_model(
        txt_int8,
        {
            "input_ids": enc["input_ids"].astype(np.int32),
            "attention_mask": enc["attention_mask"].astype(np.int32),
        },
        warmup=2,
        iters=10,
        num_threads=8,
    )
    t_diff = float(np.max(np.abs(jax_txt - outs_t[0])))
    report["models"]["wedetect_base_text"] = {
        "fp32": {"size_mb": round(txt_fp32.stat().st_size / 1e6, 2), **st_tf32, "max_diff": t_diff},
        "int8_dynamic": {"size_mb": round(txt_int8.stat().st_size / 1e6, 2), **st_ti8},
    }
    print(
        f"[LITERT] XLM-RoBERTa-Base Text | "
        f"FP32: {txt_fp32.stat().st_size / 1e6:.1f}MB, {st_tf32['p50_ms']:.1f}ms, max_diff={t_diff:.2e} | "
        f"INT8: {txt_int8.stat().st_size / 1e6:.1f}MB, {st_ti8['p50_ms']:.1f}ms"
    )

    out_json = OUT_DIR / "benchmarks_litert.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved LiteRT benchmarks -> {out_json}")


if __name__ == "__main__":
    main()
