#!/usr/bin/env python3
"""Real-dataset COCO val2017 mAP verification for Edge LiteRT (.tflite INT8 + 4-bit LUT) & Direct C++ PJRT.

Evaluates on a deterministic N-image slice of real COCO ``val2017`` (default 500 images, 80 classes):
  1. JAX GPU FP16 reference (exact baseline on the same N images)
  2. Edge LiteRT INT8 Vision (``accurate_wi8_afp32``) + 4-bit LUT XLM-RoBERTa Text (``*_wi8_g4.tflite``)
     running across parallel isolated XNNPACK CPU worker processes
  3. Zero-Python C++20 Direct PJRT AOT binary (``cpp_pjrt/wedetect_pjrt_runner``) numerical & detection parity
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _discover_cuda_pjrt_plugin() -> Path:
    """Locate xla_cuda_plugin.so from WEDETECT_PJRT_PLUGIN or the active Python env."""
    env_path = os.environ.get("WEDETECT_PJRT_PLUGIN")
    if env_path:
        return Path(env_path)
    spec = importlib.util.find_spec("jax_plugins")
    if spec and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            matches = sorted(Path(base).glob("**/xla_cuda_plugin.so"))
            if matches:
                return matches[0]
    return Path("xla_cuda_plugin.so")


def _litert_worker_main(worker_json_path: str) -> None:
    """Isolated non-JAX worker running ai_edge_litert XNNPACK on a shard of COCO val2017 images."""
    # Import pure NumPy postprocessing without initializing GPU JAX backend
    import os

    from ai_edge_litert.interpreter import Interpreter

    os.environ["JAX_PLATFORMS"] = "cpu"
    from wedetect_jax.data.vocab import COCO_ID_MAP
    from wedetect_jax.eval.coco_eval import xyxy_to_xywh_list
    from wedetect_jax.postprocess import host_batched_nms, letterbox_pil, rescale_bboxes

    cfg = json.loads(Path(worker_json_path).read_text(encoding="utf-8"))
    vis_tflite = cfg["vis_tflite"]
    txt_feats = np.load(cfg["txt_npy"]).astype(np.float32)  # (1, 80, 768)
    img_size = int(cfg["img_size"])
    num_threads = int(cfg["num_threads"])
    records = cfg["records"]  # list of [img_id, img_path]

    interp = Interpreter(model_path=vis_tflite, num_threads=num_threads)
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()

    img_idx = next(
        d["index"] for d in in_details if tuple(d["shape"]) == (1, img_size, img_size, 3)
    )
    txt_idx = next(d["index"] for d in in_details if d["index"] != img_idx)
    box_idx = next(d["index"] for d in out_details if d["shape"][-1] == 4)
    scr_idx = next(d["index"] for d in out_details if d["shape"][-1] == 80)

    interp.set_tensor(txt_idx, np.ascontiguousarray(txt_feats))
    dets: list[dict[str, Any]] = []

    for img_id, img_path in records:
        with Image.open(img_path) as raw_im:
            rgb = raw_im.convert("RGB")
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (img_size, img_size))
        interp.set_tensor(img_idx, np.ascontiguousarray(nhwc, dtype=np.float32))
        interp.invoke()
        raw_b = interp.get_tensor(box_idx)[0]
        raw_s = interp.get_tensor(scr_idx)[0]

        boxes_np = rescale_bboxes(raw_b, ratio, offset, ori)
        nms = host_batched_nms(
            boxes_np,
            raw_s,
            iou_thr=0.7,
            score_thr=0.001,
            pre_nms_topk=30000,
            max_dets=300,
        )
        for box, sc, lb in zip(nms["bboxes"], nms["scores"], nms["labels"], strict=True):
            dets.append(
                {
                    "image_id": int(img_id),
                    "category_id": COCO_ID_MAP[int(lb)],
                    "bbox": xyxy_to_xywh_list(box),
                    "score": float(sc),
                }
            )

    Path(cfg["out_json"]).write_text(json.dumps(dets), encoding="utf-8")


def _encode_80_coco_prompts_via_litert_4bit(text_tflite: Path, lang_var: str) -> np.ndarray:
    """Encode all 80 COCO Chinese prompts through the 4-bit LUT XLM-RoBERTa .tflite in 10x8 chunks."""
    from wedetect_jax.data.vocab import load_class_texts
    from wedetect_jax.export.export_litert import benchmark_litert_model
    from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts

    prompts = [syns[0] for syns in load_class_texts("coco_zh")]
    assert len(prompts) == 80
    chunks: list[np.ndarray] = []
    for start in range(0, 80, 8):
        ids, mask = tokenize_xlmr_prompts(prompts[start : start + 8], lang_var, fixed_length=16)
        _st, outs = benchmark_litert_model(
            text_tflite,
            {"input_ids": ids, "attention_mask": mask},
            warmup=0,
            iters=1,
            num_threads=8,
        )
        chunks.append(outs[0].astype(np.float32))
    return np.concatenate(chunks, axis=0)[None, :, :]  # (1, 80, 768)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--litert-shard-worker":
        _litert_worker_main(sys.argv[2])
        return

    parser = argparse.ArgumentParser(
        description="Evaluate Edge LiteRT & Direct PJRT on real COCO val2017."
    )
    parser.add_argument("--ann-file", default="datasets/coco/annotations/instances_val2017.json")
    parser.add_argument("--img-dir", default="datasets/coco/val2017")
    parser.add_argument("--plugin", default=None, help="Path to xla_cuda_plugin.so")
    parser.add_argument("--num-images", type=int, default=500)
    parser.add_argument("--num-procs", type=int, default=12)
    parser.add_argument("--threads-per-proc", type=int, default=4)
    parser.add_argument("--save-metrics", default="exports/benchmarks_real/deploy_coco_parity.json")
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp
    from pycocotools.coco import COCO  # type: ignore[import-untyped]

    from wedetect_jax.config import WeDetectConfig
    from wedetect_jax.eval import (
        encode_coco_text_prompts,
        evaluate_coco_predictions,
        run_coco_val_eval,
    )
    from wedetect_jax.export.export_litert import export_jax_fn_to_litert, quantize_litert_model
    from wedetect_jax.export.export_pjrt import export_nnx_module_for_pjrt, run_pjrt_cpp_binary
    from wedetect_jax.models.convnext import set_convnext_approx_gelu
    from wedetect_jax.postprocess import letterbox_pil
    from wedetect_jax.runtime import enable_xla_persistent_cache
    from wedetect_jax.weights import (
        load_text_safetensors,
        load_vision_safetensors,
        save_nnx_safetensors,
    )

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    coco_gt = COCO(args.ann_file)
    img_ids = sorted(coco_gt.getImgIds())
    if args.num_images > 0:
        img_ids = img_ids[: args.num_images]
    img_root = Path(args.img_dir)
    records: list[tuple[int, str]] = [
        (iid, str(img_root / coco_gt.loadImgs([iid])[0]["file_name"])) for iid in img_ids
    ]

    report: dict[str, Any] = {"num_coco_val2017_images": len(img_ids), "variants": {}}
    runner_bin = ROOT / "cpp_pjrt/wedetect_pjrt_runner"
    plugin_so = Path(args.plugin) if args.plugin else _discover_cuda_pjrt_plugin()

    for variant in ("tiny", "base", "large"):
        cfg = WeDetectConfig.from_variant(variant)
        vis_ckpt = ROOT / f"checkpoints_jax/wedetect/wedetect_{variant}_vision_jax.safetensors"
        txt_ckpt = ROOT / f"checkpoints_jax/wedetect/wedetect_{variant}_text_jax.safetensors"

        # 1. JAX GPU FP16 Baseline on the exact N images
        txt_jax_model = load_text_safetensors(cfg.language_variant, txt_ckpt, dtype=jnp.float32)
        txt_feats_jax = encode_coco_text_prompts(txt_jax_model, lang="zh")
        vis_fp16_sf = (
            ROOT / f"checkpoints_jax/wedetect/wedetect_{variant}_vision_jax_fused_fp16.safetensors"
        )
        vis_fp16 = load_vision_safetensors(
            variant,
            vis_fp16_sf if vis_fp16_sf.is_file() else vis_ckpt,
            dtype=jnp.float16,
            fused=True,
        )
        jax_metrics, _ = run_coco_val_eval(
            vis_fp16,
            txt_feats_jax,
            args.ann_file,
            args.img_dir,
            dtype=jnp.float16,
            num_images=args.num_images,
            quiet=True,
        )

        # 2. 4-bit LUT XLM-RoBERTa Text Tower (.tflite) + Native GELU + QD8 Vision (.tflite accurate_qd8_afp32)
        txt_g4_tflite = ROOT / f"exports/litert/wedetect_{variant}_text_wi8_g4.tflite"
        txt_feats_lrt = _encode_80_coco_prompts_via_litert_4bit(txt_g4_tflite, cfg.language_variant)
        txt_cos = float(
            np.min(
                np.sum(np.asarray(txt_feats_jax[0], dtype=np.float32) * txt_feats_lrt[0], axis=-1)
            )
        )

        vis_fp32 = load_vision_safetensors(variant, vis_ckpt, dtype=jnp.float32, fused=True)
        set_convnext_approx_gelu(vis_fp32, True)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fp32_tflite = td_path / f"wedetect_{variant}_coco80_fp32.tflite"
            wi8_tflite = td_path / f"wedetect_{variant}_coco80_qd8.tflite"
            export_jax_fn_to_litert(
                lambda im, tf, m=vis_fp32: m(im, tf, normalize_text=False),
                input_specs=[
                    (
                        "image",
                        jax.ShapeDtypeStruct((1, cfg.img_size, cfg.img_size, 3), jnp.float32),
                    ),
                    ("txt_feats", jax.ShapeDtypeStruct((1, 80, 768), jnp.float32)),
                ],
                output_names=["bboxes", "scores"],
                out_tflite_path=fp32_tflite,
            )
            quantize_litert_model(fp32_tflite, wi8_tflite, recipe_name="accurate_qd8_afp32")
            wi8_mb = round(wi8_tflite.stat().st_size / 1e6, 2)
            txt_g4_mb = round(txt_g4_tflite.stat().st_size / 1e6, 2)

            txt_npy = td_path / "txt_feats_lrt.npy"
            np.save(txt_npy, txt_feats_lrt)

            # Fan out across args.num_procs isolated XNNPACK subprocesses
            shards = [
                records[i :: args.num_procs]
                for i in range(args.num_procs)
                if records[i :: args.num_procs]
            ]
            procs: list[subprocess.Popen[str]] = []
            out_jsons: list[Path] = []
            t0 = time.perf_counter()
            for s_idx, shard in enumerate(shards):
                out_j = td_path / f"dets_{s_idx}.json"
                cfg_j = td_path / f"worker_{s_idx}.json"
                out_jsons.append(out_j)
                cfg_j.write_text(
                    json.dumps(
                        {
                            "vis_tflite": str(wi8_tflite),
                            "txt_npy": str(txt_npy),
                            "img_size": cfg.img_size,
                            "num_threads": args.threads_per_proc,
                            "records": shard,
                            "out_json": str(out_j),
                        }
                    ),
                    encoding="utf-8",
                )
                procs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--litert-shard-worker",
                            str(cfg_j),
                        ],
                        text=True,
                    )
                )
            for pr in procs:
                rc = pr.wait()
                if rc != 0:
                    raise RuntimeError(f"LiteRT shard worker exited with {rc}")
            lrt_dt = time.perf_counter() - t0

            lrt_dets: list[dict[str, Any]] = []
            for oj in out_jsons:
                lrt_dets.extend(json.loads(oj.read_text(encoding="utf-8")))

            lrt_metrics = evaluate_coco_predictions(
                coco_gt, lrt_dets, quiet=True, evaluated_img_ids=img_ids
            )

            # 3. Zero-Python C++20 Direct PJRT AOT binary check on real COCO val2017 image
            first_im = Image.open(records[0][1]).convert("RGB")
            nhwc_0, _, _, _ = letterbox_pil(first_im, (cfg.img_size, cfg.img_size))
            pjrt_dir = td_path / f"pjrt_{variant}_coco80"
            pjrt_sf = (
                vis_fp16_sf
                if vis_fp16_sf.is_file()
                else save_nnx_safetensors(
                    vis_fp16, td_path / f"wedetect_{variant}_vision_jax_fused_fp16.safetensors"
                )
            )
            exp_info = export_nnx_module_for_pjrt(
                vis_fp16,
                lambda m, im, tf: m(im, tf, normalize_text=False),
                safetensors_path=pjrt_sf,
                sample_inputs=[
                    ("image", jnp.asarray(nhwc_0, dtype=jnp.float16)),
                    ("txt_feats", txt_feats_jax.astype(jnp.float16)),
                ],
                output_names=["bboxes", "scores"],
                out_dir=pjrt_dir,
                model_name=f"wedetect_{variant}_coco80",
            )
            aot_file = pjrt_dir / f"wedetect_{variant}_coco80_sm120.pjrt"
            run_pjrt_cpp_binary(
                runner_bin,
                plugin_so,
                exp_info["manifest"],
                vhlo_path=exp_info["vhlo"],
                save_aot_path=aot_file,
                warmup=1,
                iters=2,
            )
            pjrt_stdout = run_pjrt_cpp_binary(
                runner_bin,
                plugin_so,
                exp_info["manifest"],
                aot_path=aot_file,
                warmup=3,
                iters=20,
            )
            max_pjrt_diff = 0.0
            pjrt_boxes: np.ndarray | None = None
            pjrt_scores: np.ndarray | None = None
            gold_boxes: np.ndarray | None = None
            gold_scores: np.ndarray | None = None
            for pjrt_out_p, gold_arr in zip(
                exp_info["pjrt_out_paths"], exp_info["jax_outputs"], strict=True
            ):
                got = np.frombuffer(pjrt_out_p.read_bytes(), dtype=gold_arr.dtype).reshape(
                    gold_arr.shape
                )
                if gold_arr.shape[-1] == 4:
                    pjrt_boxes = got.astype(np.float32)
                    gold_boxes = gold_arr.astype(np.float32)
                else:
                    pjrt_scores = got.astype(np.float32)
                    gold_scores = gold_arr.astype(np.float32)
                max_pjrt_diff = max(
                    max_pjrt_diff,
                    float(np.max(np.abs(got.astype(np.float32) - gold_arr.astype(np.float32)))),
                )
            assert (
                pjrt_boxes is not None
                and pjrt_scores is not None
                and gold_boxes is not None
                and gold_scores is not None
            )
            fg_m = np.max(gold_scores[0], axis=-1) >= 0.25
            fg_box_diff = (
                float(np.max(np.abs(pjrt_boxes[0, fg_m] - gold_boxes[0, fg_m])))
                if bool(np.any(fg_m))
                else 0.0
            )
            score_diff = float(np.max(np.abs(pjrt_scores - gold_scores)))

        print(
            f"[{variant.upper()} | COCO val2017 N={len(img_ids)}] "
            f"JAX GPU FP16 mAP={jax_metrics['mAP'] * 100:.2f}% (AP50={jax_metrics['mAP_50'] * 100:.2f}%) | "
            f"LiteRT GELU+QD8 ({wi8_mb}MB) + 4-bit Text ({txt_g4_mb}MB) mAP={lrt_metrics['mAP'] * 100:.2f}% "
            f"(AP50={lrt_metrics['mAP_50'] * 100:.2f}%, delta={((lrt_metrics['mAP'] - jax_metrics['mAP']) * 100):+.2f} AP, "
            f"txt_cos={txt_cos:.5f}, {lrt_dt:.1f}s) | "
            f"C++ Direct PJRT fg_box_diff={fg_box_diff:.4f}px score_diff={score_diff:.5f}"
        )
        report["variants"][variant] = {
            "jax_gpu_fp16": jax_metrics,
            "litert_wi8_plus_4bit_text": {
                **lrt_metrics,
                "recipe": "approx_gelu + accurate_qd8_afp32",
                "vision_wi8_size_mb": wi8_mb,
                "text_wi8_g4_size_mb": txt_g4_mb,
                "text_min_cosine_sim_80cls": round(txt_cos, 6),
                "delta_mAP_vs_jax_fp16": round(lrt_metrics["mAP"] - jax_metrics["mAP"], 5),
                "eval_wall_seconds": round(lrt_dt, 2),
            },
            "cpp_direct_pjrt_sm120": {
                "score_max_abs_diff_vs_jax_fp16": round(score_diff, 6),
                "fg_box_max_abs_diff_px": round(fg_box_diff, 6),
                "all_anchor_box_max_abs_diff_px": round(max_pjrt_diff, 6),
                "runner_output": pjrt_stdout.strip(),
            },
        }

    out_p = ROOT / args.save_metrics
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved deployment COCO parity report -> {out_p}")


if __name__ == "__main__":
    main()
