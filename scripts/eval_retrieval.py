#!/usr/bin/env python3
"""Historical data object retrieval CLI: `extract` (.npz embeddings) and `metric` (P/R/F1)."""

import argparse
from pathlib import Path

import jax.numpy as jnp

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.eval import evaluate_retrieval_archive, extract_retrieval_embeddings
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.weights import load_proposal_safetensors, load_text_safetensors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WeDetect-Uni Object Retrieval extract & metric CLI."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract top-300 proposal + text embeddings to .npz")
    p_ext.add_argument("--variant", choices=["base", "large"], default="base")
    p_ext.add_argument("--dataset", choices=["coco", "lvis"], default="coco")
    p_ext.add_argument("--ann-file", required=True)
    p_ext.add_argument("--img-dir", required=True)
    p_ext.add_argument("--uni-checkpoint", default="")
    p_ext.add_argument("--text-checkpoint", default="")
    p_ext.add_argument("--output", required=True, help="Output .npz path")
    p_ext.add_argument("--num-images", type=int, default=0)

    p_met = sub.add_parser("metric", help="Compute per-class and Macro Precision/Recall/F1")
    p_met.add_argument("--archive", required=True, help="Extracted .npz archive path")
    p_met.add_argument("--dataset", choices=["coco", "lvis"], default="coco")
    p_met.add_argument("--ann-file", required=True)
    p_met.add_argument("--threshold", type=float, default=0.2)
    p_met.add_argument("--save-metrics", default="")

    args = parser.parse_args()

    if args.cmd == "extract":
        enable_xla_persistent_cache(ROOT / ".jax_cache")
        prof = detect_gpu_profile()
        cfg = WeDetectConfig.from_variant(args.variant)
        uni_ckpt = (
            Path(args.uni_checkpoint)
            if args.uni_checkpoint
            else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_uni_jax.safetensors"
        )
        txt_ckpt = (
            Path(args.text_checkpoint)
            if args.text_checkpoint
            else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_text_jax.safetensors"
        )
        uni = load_proposal_safetensors(
            args.variant, uni_ckpt, dtype=prof.detector_dtype, fused=True
        )
        txt = load_text_safetensors(cfg.language_variant, txt_ckpt, dtype=jnp.float32)
        bs = 16 if args.variant == "large" else 32
        out = extract_retrieval_embeddings(
            uni,
            txt,
            args.ann_file,
            args.img_dir,
            args.output,
            dataset=args.dataset,
            dtype=prof.detector_dtype,
            batch_size=bs,
            num_images=args.num_images,
        )
        print(f"Saved retrieval archive to {out}")
    else:
        res = evaluate_retrieval_archive(
            args.archive,
            args.ann_file,
            dataset=args.dataset,
            threshold=args.threshold,
        )
        print(
            f"[{args.dataset} Retrieval @ thr={args.threshold}] "
            f"Macro P={res['macro_precision']:.4f} R={res['macro_recall']:.4f} "
            f"F1={res['macro_f1']:.4f} ({res['num_evaluated_classes']} classes)"
        )
        if args.save_metrics:
            import json

            summary = {
                "dataset": args.dataset,
                "threshold": args.threshold,
                "macro_precision": res["macro_precision"],
                "macro_recall": res["macro_recall"],
                "macro_f1": res["macro_f1"],
                "num_evaluated_classes": res["num_evaluated_classes"],
            }
            p = Path(args.save_metrics)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
