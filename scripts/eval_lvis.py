#!/usr/bin/env python3
"""Evaluate WeDetect on LVIS v1 minival / val (Federated Fixed-AP & AP_r / AP_c / AP_f)."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.eval import encode_lvis_text_prompts, run_lvis_val_eval
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.weights import load_text_safetensors, load_vision_safetensors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LVIS v1 Federated Fixed-AP evaluator for WeDetect JAX."
    )
    parser.add_argument("--variant", choices=["tiny", "base", "large"], default="base")
    parser.add_argument(
        "--ann-file", required=True, help="Path to lvis_v1_minival_inserted_image_name.json"
    )
    parser.add_argument("--img-dir", required=True, help="Path to coco/ or coco/val2017/ directory")
    parser.add_argument("--vision-checkpoint", default="")
    parser.add_argument("--text-checkpoint", default="")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    parser.add_argument("--score-thr", type=float, default=0.0001)
    parser.add_argument("--iou-thr", type=float, default=0.7)
    parser.add_argument("--max-dets", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--num-images", type=int, default=0)
    parser.add_argument(
        "--standard-ap",
        action="store_true",
        help="Disable Fixed-AP (cap 300/img instead of 10k/cat)",
    )
    parser.add_argument("--save-metrics", default="")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()
    if args.dtype == "auto":
        dtype = prof.detector_dtype
    elif args.dtype == "float16":
        dtype = jnp.float16
    elif args.dtype == "bfloat16":
        dtype = jnp.bfloat16
    else:
        dtype = jnp.float32

    cfg = WeDetectConfig.from_variant(args.variant)
    vis_ckpt = (
        Path(args.vision_checkpoint)
        if args.vision_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_vision_jax.safetensors"
    )
    txt_ckpt = (
        Path(args.text_checkpoint)
        if args.text_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_text_jax.safetensors"
    )

    txt_model = load_text_safetensors(cfg.language_variant, txt_ckpt, dtype=jnp.float32)
    txt_feats = encode_lvis_text_prompts(txt_model, lang=args.lang)  # type: ignore[arg-type]
    vis_model = load_vision_safetensors(args.variant, vis_ckpt, dtype=dtype, fused=True)

    bs = min(args.batch_size, 16) if args.variant == "large" else args.batch_size
    metrics, _dets = run_lvis_val_eval(
        vis_model,
        txt_feats,
        args.ann_file,
        args.img_dir,
        dtype=dtype,
        score_thr=args.score_thr,
        iou_thr=args.iou_thr,
        max_dets=args.max_dets,
        batch_size=bs,
        num_workers=args.num_workers,
        num_images=args.num_images,
        fixed_ap=not args.standard_ap,
    )
    print(f"LVIS Results ({args.variant}, fixed_ap={not args.standard_ap}): {metrics}")
    if args.save_metrics:
        p = Path(args.save_metrics)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
