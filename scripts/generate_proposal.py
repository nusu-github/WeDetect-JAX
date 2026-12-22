#!/usr/bin/env python3
"""Extract class-agnostic object proposals using WeDetect-Uni (pure JAX port of generate_proposal.py)."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.postprocess import extract_uni_proposals, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.vis import plot_bounding_boxes
from wedetect_jax.weights import load_proposal_safetensors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate WeDetect-Uni universal object proposals."
    )
    parser.add_argument("--variant", choices=["base", "large"], default="base")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--image", required=True, help="Image file or directory of images")
    parser.add_argument("--num-proposals", type=int, default=100)
    parser.add_argument("--iou-thr", type=float, default=0.7)
    parser.add_argument("--score-thr", type=float, default=0.0)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--visualize", default="", help="Optional output image path")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()
    dtype = prof.detector_dtype
    ckpt = (
        Path(args.checkpoint)
        if args.checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_uni_jax.safetensors"
    )
    uni = load_proposal_safetensors(args.variant, ckpt, dtype=dtype, fused=True)
    img_size = uni.cfg.img_size
    fwd = jax.jit(lambda im: uni(im))

    src = Path(args.image)
    paths = (
        sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        if src.is_dir()
        else [src]
    )

    all_results: dict[str, dict[str, list]] = {}

    def _flush_proposal_item(
        img_path: Path,
        rgb_im: Image.Image | None,
        sc_dev: jax.Array,
        bx_dev: jax.Array,
        ratio: float,
        offset: tuple[float, float],
        ori: tuple[int, int],
    ) -> None:
        sc_h, bx_h = jax.device_get((sc_dev[0], bx_dev[0]))
        props = extract_uni_proposals(
            scores=np.asarray(sc_h),
            bboxes=np.asarray(bx_h),
            iou_thr=args.iou_thr,
            score_thr=args.score_thr,
            max_dets=args.num_proposals,
        )
        bboxes = rescale_bboxes(props["bboxes"], ratio, offset, ori)
        all_results[img_path.name] = {
            "bboxes": np.round(bboxes, 2).tolist(),
            "scores": np.round(props["scores"], 4).tolist(),
        }
        top_sc = float(props["scores"][0]) if props["scores"].size else 0.0
        print(f"[{img_path.name}] Extracted {bboxes.shape[0]} proposals (top score={top_sc:.3f})")
        if rgb_im is not None:
            vis = plot_bounding_boxes(rgb_im, bboxes, scores=props["scores"])
            Path(args.visualize).parent.mkdir(parents=True, exist_ok=True)
            vis.save(args.visualize)
            print(f"Saved proposal visualization to {args.visualize}")

    keep_rgb = bool(args.visualize and len(paths) == 1)
    pending: (
        tuple[
            Path,
            Image.Image | None,
            jax.Array,
            jax.Array,
            float,
            tuple[float, float],
            tuple[int, int],
        ]
        | None
    ) = None
    for p in paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (img_size, img_size))
        sc, bx, _ = fwd(jnp.asarray(nhwc, dtype=dtype))
        if pending is not None:
            _flush_proposal_item(*pending)
        pending = (p, rgb if keep_rgb else None, sc, bx, ratio, offset, ori)
    if pending is not None:
        _flush_proposal_item(*pending)

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"Saved proposals JSON to {out_p}")


if __name__ == "__main__":
    main()
