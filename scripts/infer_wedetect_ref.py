#!/usr/bin/env python3
"""Standalone 2-stage WeDetect-Uni -> WeDetect-Ref CLI (Referring Detection + Generative Region VLM)."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.eval import CachedRefGrounder
from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs
from wedetect_jax.models.qwen3_vl_ref import generate_text
from wedetect_jax.postprocess import extract_uni_proposals, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.vis import plot_bounding_boxes
from wedetect_jax.weights import load_proposal_safetensors, load_ref_safetensors

ROOT = Path(__file__).resolve().parents[1]


def _default_ref_ckpt(variant: str, compute_capability: tuple[int, int]) -> Path:
    ref_dir = ROOT / "checkpoints_jax/ref"
    w4 = ref_dir / f"wedetect_ref_{variant}_jax_fused_w4a16_fp16.safetensors"
    fp8 = ref_dir / f"wedetect_ref_{variant}_jax_fused_fp8.safetensors"
    bf16 = ref_dir / f"wedetect_ref_{variant}_jax_bf16.safetensors"
    cands = (w4, bf16, fp8) if compute_capability < (8, 9) else (fp8, bf16, w4)
    for p in cands:
        if p.is_file():
            return p
    return bf16


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pure JAX WeDetect-Ref (Referring Grounding & Generative Region VLM)."
    )
    parser.add_argument("--variant", choices=["2b", "4b"], default="2b")
    parser.add_argument("--uni-variant", choices=["base", "large"], default="large")
    parser.add_argument("--ref-checkpoint", default="")
    parser.add_argument("--uni-checkpoint", default="")
    parser.add_argument("--image", default=str(ROOT / "assets/demo.jpeg"))
    parser.add_argument("--query", default="bed")
    parser.add_argument("--caption", default="")
    parser.add_argument("--score-thre", type=float, default=-1.0)
    parser.add_argument(
        "--generative",
        action="store_true",
        help="Run generative region VLM (qwen3vl_grounding.py) instead of referring classifier",
    )
    parser.add_argument(
        "--boxes",
        default="",
        help="Optional explicit semicolon-separated xyxy boxes 'x1,y1,x2,y2;...' for <object> tokens",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--kv-quant",
        choices=["none", "fp8", "int8"],
        default="none",
        help="Optional 2x smaller per-token-head KV cache quantization for generative decode",
    )
    parser.add_argument("--output", default="", help="Optional output visualization path")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()

    with Image.open(args.image) as im:
        rgb = im.convert("RGB")

    if args.boxes:
        proposals = np.array(
            [[float(v) for v in b.split(",")] for b in args.boxes.split(";") if b.strip()],
            dtype=np.float32,
        ).reshape(-1, 4)
    else:
        uni_ckpt = (
            Path(args.uni_checkpoint)
            if args.uni_checkpoint
            else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.uni_variant}_uni_jax.safetensors"
        )
        uni = load_proposal_safetensors(
            args.uni_variant, uni_ckpt, dtype=prof.detector_dtype, fused=True
        )
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (uni.cfg.img_size, uni.cfg.img_size))
        sc, bx, _ = jax.jit(lambda x: uni(x))(jnp.asarray(nhwc, dtype=prof.detector_dtype))
        props = extract_uni_proposals(
            scores=np.asarray(sc[0]), bboxes=np.asarray(bx[0]), score_thr=0.0, max_dets=100
        )
        proposals = rescale_bboxes(props["bboxes"], ratio, offset, ori)

    ref_ckpt = (
        Path(args.ref_checkpoint)
        if args.ref_checkpoint
        else _default_ref_ckpt(args.variant, prof.compute_capability)
    )
    ref_model = load_ref_safetensors(
        args.variant,
        ref_ckpt,
        dtype=prof.ref_dtype,
        attn_impl=prof.ref_attn_impl,  # type: ignore[arg-type]
        prune_last_layer=not args.generative,
    )

    if args.generative:
        num_obj_tokens = args.query.count("<object>")
        if num_obj_tokens > proposals.shape[0]:
            raise ValueError(
                f"Query contains {num_obj_tokens} <object> tokens, "
                f"but only {proposals.shape[0]} proposals were provided/found."
            )
        gen_boxes = (
            proposals[:num_obj_tokens] if num_obj_tokens > 0 else np.zeros((0, 4), np.float32)
        )
        prep = prepare_ref_inputs(
            image=rgb,
            proposals_xyxy=gen_boxes,
            query=args.query,
            mode="generative",
        )
        text, _ = generate_text(
            ref_model,
            prep,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            kv_quant=args.kv_quant,
        )
        print(f"[WeDetect-Ref-{args.variant} Generative]\nPrompt: {args.query}\nResponse: {text}")
        if args.output and gen_boxes.shape[0] > 0:
            vis = plot_bounding_boxes(
                rgb, gen_boxes, labels=[f"<object #{i}>" for i in range(gen_boxes.shape[0])]
            )
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            vis.save(args.output)
        return

    grounder = CachedRefGrounder(ref_model)
    scores = grounder.score_queries_on_image(
        rgb, proposals, [args.query], captions=[args.caption or None]
    )[0]

    if proposals.shape[0] == 0:
        pred_boxes = proposals
        pred_scores = scores
    elif args.score_thre < 0.0:
        best_idx = int(np.argmax(scores))
        pred_boxes = proposals[best_idx : best_idx + 1]
        pred_scores = scores[best_idx : best_idx + 1]
    else:
        keep = scores > args.score_thre
        pred_boxes = proposals[keep]
        pred_scores = scores[keep]

    for b, s in zip(pred_boxes, pred_scores, strict=True):
        print(f"  [{args.query}] score={float(s):.3f} | xyxy={np.round(b, 1).tolist()}")

    if args.output:
        vis = plot_bounding_boxes(
            rgb,
            pred_boxes,
            labels=[args.query] * pred_boxes.shape[0],
            scores=pred_scores,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.output)
        print(f"Saved visualization to {args.output}")


if __name__ == "__main__":
    main()
