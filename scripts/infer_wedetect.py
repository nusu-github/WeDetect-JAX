#!/usr/bin/env python3
"""Standalone Open-Vocabulary WeDetect inference CLI (Chinese & English prompts + simsun.ttc)."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.vis import plot_bounding_boxes
from wedetect_jax.weights import load_text_safetensors, load_vision_safetensors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure JAX WeDetect Open-Vocabulary inference.")
    parser.add_argument("--variant", choices=["tiny", "base", "large"], default="base")
    parser.add_argument("--image", default=str(ROOT / "assets/demo.jpeg"))
    parser.add_argument("--text", default="鞋,床,人,椅子,桌子,画,灯,枕头")
    parser.add_argument("--vision-checkpoint", default="")
    parser.add_argument("--text-checkpoint", default="")
    parser.add_argument("--score-thr", type=float, default=0.25)
    parser.add_argument("--iou-thr", type=float, default=0.7)
    parser.add_argument("--output", default="", help="Optional path to save annotated image")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()
    dtype = prof.detector_dtype
    cfg = WeDetectConfig.from_variant(args.variant)

    prompts = [p.strip() for p in args.text.split(",") if p.strip()]
    ids, mask = tokenize_xlmr_prompts(prompts, lang_variant=cfg.language_variant)

    txt_ckpt = (
        Path(args.text_checkpoint)
        if args.text_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_text_jax.safetensors"
    )
    vis_ckpt = (
        Path(args.vision_checkpoint)
        if args.vision_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_vision_jax.safetensors"
    )

    txt_model = load_text_safetensors(cfg.language_variant, txt_ckpt, dtype=jnp.float32)
    txt_feats = jax.jit(lambda i, m: txt_model(i, m, l2_normalize=True))(
        jnp.asarray(ids), jnp.asarray(mask)
    )[None, :, :]

    vis_model = load_vision_safetensors(args.variant, vis_ckpt, dtype=dtype, fused=True)
    with Image.open(args.image) as im:
        rgb = im.convert("RGB")
    nhwc, ratio, offset, ori = letterbox_pil(rgb, (cfg.img_size, cfg.img_size))
    boxes, scores = jax.jit(lambda x, t: vis_model(x, t, normalize_text=False))(
        jnp.asarray(nhwc, dtype=dtype), txt_feats.astype(dtype)
    )
    nms = host_batched_nms(
        np.asarray(boxes[0]),
        np.asarray(scores[0]),
        iou_thr=args.iou_thr,
        score_thr=args.score_thr,
    )
    rescaled = rescale_bboxes(nms["bboxes"], ratio, offset, ori)
    labels_str = [prompts[int(lbl)] for lbl in nms["labels"]]
    for box, sc, lb in zip(rescaled, nms["scores"], labels_str, strict=True):
        print(f"  {lb:10s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}")

    if args.output:
        vis = plot_bounding_boxes(rgb, rescaled, labels=labels_str, scores=nms["scores"])
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.output)
        print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
