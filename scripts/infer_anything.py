#!/usr/bin/env python3
"""Standalone Prompt-Free WeDetect-Anything CLI (4,585 classes, variant-matched embedding bank)."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.data.vocab import PROMPT_FREE_VOCAB_ZH, load_prompt_free_bank
from wedetect_jax.postprocess import (
    letterbox_pil,
    proposal_nms_and_vocab_match,
    rescale_bboxes,
)
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.vis import plot_bounding_boxes
from wedetect_jax.weights import load_proposal_safetensors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure JAX WeDetect-Anything prompt-free detector.")
    parser.add_argument("--variant", choices=["base", "large"], default="large")
    parser.add_argument("--image", default=str(ROOT / "assets/demo.jpeg"))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--vocab-bank", default="", help="Optional custom .npy embedding bank")
    parser.add_argument("--prop-thr", type=float, default=0.1)
    parser.add_argument("--score-thr", type=float, default=0.25)
    parser.add_argument("--iou-thr", type=float, default=0.7)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--output", default="", help="Optional path to save annotated image")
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

    with Image.open(args.image) as im:
        rgb = im.convert("RGB")
    nhwc, ratio, offset, ori = letterbox_pil(rgb, (img_size, img_size))
    scores, boxes, embeds = jax.jit(lambda x: uni(x))(jnp.asarray(nhwc, dtype=dtype))
    scales_dev, biases_dev = uni.get_level_scale_bias_arrays()
    scales = tuple(float(v) for v in np.asarray(jax.device_get(scales_dev)).tolist())
    biases = tuple(float(v) for v in np.asarray(jax.device_get(biases_dev)).tolist())
    grid = (25600, 6400, 1600) if args.variant == "large" else (6400, 1600, 400)
    text_bank = np.load(args.vocab_bank) if args.vocab_bank else load_prompt_free_bank(args.variant)

    res = proposal_nms_and_vocab_match(
        np.asarray(scores[0]),
        np.asarray(boxes[0]),
        np.asarray(embeds[0]),
        text_bank,
        grid_sizes=grid,
        level_scales=scales,  # type: ignore[arg-type]
        level_biases=biases,  # type: ignore[arg-type]
        prop_score_thr=args.prop_thr,
        iou_thr=args.iou_thr,
        max_proposals=args.topk,
        match_thr=args.score_thr,
    )
    rescaled = rescale_bboxes(res["bboxes"], ratio, offset, ori)
    labels_str = [
        PROMPT_FREE_VOCAB_ZH[int(lbl)] if int(lbl) < len(PROMPT_FREE_VOCAB_ZH) else str(int(lbl))
        for lbl in res["labels"]
    ]
    for box, sc, lb in zip(rescaled, res["scores"], labels_str, strict=True):
        print(f"  {lb:10s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}")

    if args.output:
        vis = plot_bounding_boxes(rgb, rescaled, labels=labels_str, scores=res["scores"])
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.output)
        print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
