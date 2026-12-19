#!/usr/bin/env python3
"""Unified pure-JAX inference CLI for WeDetect, WeDetect-Uni, WeDetect-Anything, and WeDetect-Ref."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.data.vocab import PROMPT_FREE_VOCAB_ZH, load_prompt_free_bank
from wedetect_jax.eval import CachedRefGrounder
from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs
from wedetect_jax.models.qwen3_vl_ref import generate_text
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.postprocess import (
    extract_uni_proposals,
    host_batched_nms,
    letterbox_pil,
    proposal_nms_and_vocab_match,
    rescale_bboxes,
)
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.vis import plot_bounding_boxes
from wedetect_jax.weights import (
    load_proposal_safetensors,
    load_ref_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path(__file__).resolve().parents[1]


def _resolve_dtype(dtype_arg: str, default_dtype: object) -> jnp.dtype:
    if dtype_arg == "auto":
        return jnp.dtype(default_dtype)  # type: ignore[arg-type]
    if dtype_arg == "float16":
        return jnp.dtype(jnp.float16)
    if dtype_arg == "bfloat16":
        return jnp.dtype(jnp.bfloat16)
    return jnp.dtype(jnp.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified pure JAX WeDetect family CLI.")
    parser.add_argument(
        "--mode",
        choices=["wedetect", "uni", "anything", "ref", "ref-gen"],
        default="wedetect",
    )
    parser.add_argument(
        "--variant",
        choices=["tiny", "base", "large", "2b", "4b"],
        default="base",
    )
    parser.add_argument("--uni-variant", choices=["base", "large"], default="large")
    parser.add_argument("--image", default=str(ROOT / "assets/demo.jpeg"))
    parser.add_argument("--text", default="鞋,床,人,椅子,桌子,画,灯,枕头")
    parser.add_argument("--query", default="bed")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", default="", help="Optional path to save annotated image")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()

    with Image.open(args.image) as im:
        img_pil = im.convert("RGB")

    if args.mode == "wedetect":
        det_var = args.variant if args.variant in ("tiny", "base", "large") else "base"
        dtype = _resolve_dtype(args.dtype, prof.detector_dtype)
        cfg = WeDetectConfig.from_variant(det_var)
        prompts = [p.strip() for p in args.text.split(",") if p.strip()]
        ids, mask = tokenize_xlmr_prompts(prompts, lang_variant=cfg.language_variant)

        txt_model = load_text_safetensors(
            cfg.language_variant,
            ROOT / f"checkpoints_jax/wedetect/wedetect_{det_var}_text_jax.safetensors",
            dtype=jnp.float32,
        )
        txt_feats = jax.jit(lambda i, m: txt_model(i, m, l2_normalize=True))(
            jnp.asarray(ids), jnp.asarray(mask)
        )[None, :, :]

        vis_model = load_vision_safetensors(
            det_var,
            ROOT / f"checkpoints_jax/wedetect/wedetect_{det_var}_vision_jax.safetensors",
            dtype=dtype,
            fused=True,
        )
        img_nhwc, ratio, offset, ori_shape = letterbox_pil(img_pil, (cfg.img_size, cfg.img_size))
        boxes, scores = jax.jit(lambda im, t: vis_model(im, t, normalize_text=False))(
            jnp.asarray(img_nhwc, dtype=dtype), txt_feats.astype(dtype)
        )
        nms = host_batched_nms(
            np.asarray(boxes[0]), np.asarray(scores[0]), score_thr=args.score_thr
        )
        rescaled = rescale_bboxes(nms["bboxes"], ratio, offset, ori_shape)
        labels_str = [prompts[int(lb)] for lb in nms["labels"]]
        for box, sc, lb in zip(rescaled, nms["scores"], labels_str, strict=True):
            print(f"  {lb:10s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}")
        if args.output:
            vis = plot_bounding_boxes(img_pil, rescaled, labels=labels_str, scores=nms["scores"])
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            vis.save(args.output)
        return

    if args.mode in ("uni", "anything"):
        det_var = args.variant if args.variant in ("base", "large") else "large"
        dtype = _resolve_dtype(args.dtype, prof.detector_dtype)
        uni = load_proposal_safetensors(
            det_var,
            ROOT / f"checkpoints_jax/wedetect/wedetect_{det_var}_uni_jax.safetensors",
            dtype=dtype,
            fused=True,
        )
        img_nhwc, ratio, offset, ori_shape = letterbox_pil(
            img_pil, (uni.cfg.img_size, uni.cfg.img_size)
        )
        scores, boxes, embeds = jax.jit(lambda im: uni(im))(jnp.asarray(img_nhwc, dtype=dtype))

        if args.mode == "uni":
            props = extract_uni_proposals(
                scores=np.asarray(scores[0]),
                bboxes=np.asarray(boxes[0]),
                score_thr=0.0,
                max_dets=100,
            )
            rescaled = rescale_bboxes(props["bboxes"], ratio, offset, ori_shape)
            for box, sc in zip(rescaled[:15], props["scores"][:15], strict=True):
                print(f"  proposal   | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}")
            if args.output:
                vis = plot_bounding_boxes(img_pil, rescaled[:30], scores=props["scores"][:30])
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                vis.save(args.output)
            return

        scales_dev, biases_dev = uni.get_level_scale_bias_arrays()
        scales = tuple(float(v) for v in np.asarray(jax.device_get(scales_dev)).tolist())
        biases = tuple(float(v) for v in np.asarray(jax.device_get(biases_dev)).tolist())
        grid = (25600, 6400, 1600) if det_var == "large" else (6400, 1600, 400)
        text_bank = load_prompt_free_bank(det_var)
        res = proposal_nms_and_vocab_match(
            np.asarray(scores[0]),
            np.asarray(boxes[0]),
            np.asarray(embeds[0]),
            text_bank,
            grid_sizes=grid,
            level_scales=scales,  # type: ignore[arg-type]
            level_biases=biases,  # type: ignore[arg-type]
            match_thr=args.score_thr,
        )
        rescaled = rescale_bboxes(res["bboxes"], ratio, offset, ori_shape)
        labels_str = [PROMPT_FREE_VOCAB_ZH[int(lb)] for lb in res["labels"]]
        for box, sc, lb in zip(rescaled[:20], res["scores"][:20], labels_str[:20], strict=True):
            print(f"  {lb:10s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}")
        if args.output:
            vis = plot_bounding_boxes(img_pil, rescaled, labels=labels_str, scores=res["scores"])
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            vis.save(args.output)
        return

    # mode in ("ref", "ref-gen")
    ref_var = args.variant if args.variant in ("2b", "4b") else "2b"
    det_dtype = prof.detector_dtype
    ref_dtype = _resolve_dtype(args.dtype, prof.ref_dtype)

    uni = load_proposal_safetensors(
        args.uni_variant,
        ROOT / f"checkpoints_jax/wedetect/wedetect_{args.uni_variant}_uni_jax.safetensors",
        dtype=det_dtype,
        fused=True,
    )
    nhwc, ratio, offset, ori_shape = letterbox_pil(img_pil, (uni.cfg.img_size, uni.cfg.img_size))
    u_sc, u_bx, _ = jax.jit(lambda im: uni(im))(jnp.asarray(nhwc, dtype=det_dtype))
    props = extract_uni_proposals(
        scores=np.asarray(u_sc[0]), bboxes=np.asarray(u_bx[0]), score_thr=0.0, max_dets=100
    )
    proposals = rescale_bboxes(props["bboxes"], ratio, offset, ori_shape)

    ref_dir = ROOT / "checkpoints_jax/ref"
    w4 = ref_dir / f"wedetect_ref_{ref_var}_jax_fused_w4a16_fp16.safetensors"
    fp8 = ref_dir / f"wedetect_ref_{ref_var}_jax_fused_fp8.safetensors"
    bf16 = ref_dir / f"wedetect_ref_{ref_var}_jax_bf16.safetensors"
    cands = (w4, bf16, fp8) if prof.compute_capability < (8, 9) else (fp8, bf16, w4)
    ref_ckpt = next((p for p in cands if p.is_file()), bf16)
    ref_model = load_ref_safetensors(
        ref_var,
        ref_ckpt,
        dtype=ref_dtype,
        attn_impl=prof.ref_attn_impl,  # type: ignore[arg-type]
        fused_proj=True,
        prune_last_layer=(args.mode == "ref"),
    )

    if args.mode == "ref-gen":
        n_obj = args.query.count("<object>")
        if n_obj > proposals.shape[0]:
            raise ValueError(
                f"Query contains {n_obj} <object> tokens, "
                f"but only {proposals.shape[0]} proposals were found."
            )
        gen_boxes = proposals[:n_obj] if n_obj > 0 else np.zeros((0, 4), dtype=np.float32)
        prep = prepare_ref_inputs(
            image=img_pil,
            proposals_xyxy=gen_boxes,
            query=args.query,
            mode="generative",
        )
        response, _ = generate_text(ref_model, prep, max_new_tokens=args.max_new_tokens)
        print(f"  [WeDetect-Ref-{ref_var} Gen] {response}")
        if args.output and gen_boxes.shape[0] > 0:
            vis = plot_bounding_boxes(
                img_pil, gen_boxes, labels=[f"<object #{i}>" for i in range(gen_boxes.shape[0])]
            )
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            vis.save(args.output)
        return

    grounder = CachedRefGrounder(ref_model)
    ref_scores = grounder.score_queries_on_image(img_pil, proposals, [args.query])[0]
    keep = ref_scores >= args.score_thr
    if not np.any(keep) and proposals.shape[0] > 0:
        top1 = int(np.argmax(ref_scores))
        pred_boxes = proposals[top1 : top1 + 1]
        pred_scores = ref_scores[top1 : top1 + 1]
    else:
        pred_boxes = proposals[keep]
        pred_scores = ref_scores[keep]

    for box, sc in zip(pred_boxes, pred_scores, strict=True):
        print(f"  {args.query:16s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}")
    if args.output:
        vis = plot_bounding_boxes(
            img_pil,
            pred_boxes,
            labels=[args.query] * pred_boxes.shape[0],
            scores=pred_scores,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.output)


if __name__ == "__main__":
    main()
