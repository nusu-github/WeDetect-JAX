#!/usr/bin/env python3
"""Evaluate WeDetect-Uni class-agnostic proposal recall (AR@100, AR@300) on COCO, LVIS, or PACO."""

import argparse
from pathlib import Path

import jax.numpy as jnp

from wedetect_jax.eval import run_proposal_recall_eval
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.weights import load_proposal_safetensors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="WeDetect-Uni proposal AR@100 / AR@300 evaluator.")
    parser.add_argument("--variant", choices=["base", "large"], default="base")
    parser.add_argument("--dataset", choices=["coco", "lvis", "paco"], default="coco")
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    parser.add_argument("--iou-thr-nms", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-images", type=int, default=0)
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

    ckpt = (
        Path(args.checkpoint)
        if args.checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_uni_jax.safetensors"
    )
    uni_model = load_proposal_safetensors(args.variant, ckpt, dtype=dtype, fused=True)
    bs = min(args.batch_size, 16) if args.variant == "large" else args.batch_size
    res = run_proposal_recall_eval(
        uni_model,
        args.ann_file,
        args.img_dir,
        dtype=dtype,
        proposal_nums=(100, 300),
        iou_thr_nms=args.iou_thr_nms,
        batch_size=bs,
        num_images=args.num_images,
    )
    print(
        f"[{args.dataset} | WeDetect-Uni-{args.variant}] "
        f"AR@100={res['AR@100']:.4f} AR@300={res['AR@300']:.4f} "
        f"R@100@0.5={res['R@100@0.5']:.4f} R@300@0.5={res['R@300@0.5']:.4f} "
        f"({res['fps']} FPS)"
    )
    if args.save_metrics:
        import json

        serializable = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in res.items()}
        p = Path(args.save_metrics)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
