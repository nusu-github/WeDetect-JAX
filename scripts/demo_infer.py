"""Unified pure-JAX inference CLI for WeDetect, WeDetect-Anything (Uni), and WeDetect-Ref."""

import argparse
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from wedetect_jax.postprocess import (
    host_batched_nms,
    letterbox_pil,
    proposal_nms_and_vocab_match,
    rescale_bboxes,
)
from wedetect_jax.runtime.gpu_infer import enable_xla_persistent_cache
from wedetect_jax.weights.convert_wedetect import (
    load_proposal_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path("/content/wedetect-jax")


def main():
    parser = argparse.ArgumentParser(description="Pure JAX WeDetect inference demo.")
    parser.add_argument("--mode", choices=["wedetect", "anything"], default="wedetect")
    parser.add_argument("--variant", choices=["tiny", "base", "large"], default="base")
    parser.add_argument("--image", default=str(ROOT / "assets/demo.jpeg"))
    parser.add_argument("--text", default="鞋,床,人,椅子,桌子,画")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--score-thr", type=float, default=0.3)
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    img_size = 1280 if args.variant == "large" else 640
    img_pil = Image.open(args.image).convert("RGB")
    img_nhwc, ratio, offset, ori_shape = letterbox_pil(img_pil, (img_size, img_size))

    if args.mode == "wedetect":
        prompts = [p.strip() for p in args.text.split(",") if p.strip()]
        lang_var = "large" if args.variant == "large" else "base"
        tok = cast(
            Any,
            AutoTokenizer.from_pretrained(str(ROOT / f"assets/tokenizers/xlm-roberta-{lang_var}")),
        )
        enc = tok(text=prompts, return_tensors="np", padding=True)

        txt_model = load_text_safetensors(
            lang_var,
            ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_text_jax.safetensors",
        )
        txt_feats = jax.jit(lambda ids, m: txt_model(ids, m, l2_normalize=True))(
            jnp.asarray(enc["input_ids"], dtype=jnp.int32),
            jnp.asarray(enc["attention_mask"], dtype=jnp.int32),
        )[None, :, :]

        vis_model = load_vision_safetensors(
            args.variant,
            ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_vision_jax.safetensors",
            dtype=dtype,
        )
        boxes, scores = jax.jit(lambda im, t: vis_model(im, t, normalize_text=False))(
            jnp.asarray(img_nhwc, dtype=dtype), txt_feats.astype(dtype)
        )
        nms = host_batched_nms(
            np.asarray(boxes[0]), np.asarray(scores[0]), score_thr=args.score_thr
        )
        rescaled = rescale_bboxes(nms["bboxes"], ratio, offset, ori_shape)
        for box, sc, lb in zip(rescaled, nms["scores"], nms["labels"], strict=True):
            print(
                f"  {prompts[int(lb)]:8s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}"
            )
    else:
        import sys

        sys.path.insert(0, str(ROOT / "assets"))
        from prompt_free_vocab import prompt_free_name

        uni = load_proposal_safetensors(
            args.variant,
            ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_uni_jax.safetensors",
            dtype=dtype,
        )
        scores, boxes, embeds = jax.jit(lambda im: uni(im))(jnp.asarray(img_nhwc, dtype=dtype))
        scales, biases = uni.get_level_scale_bias()
        grid = (25600, 6400, 1600) if args.variant == "large" else (6400, 1600, 400)
        text_bank = np.load(ROOT / "assets/prompt_free.npy")
        res = proposal_nms_and_vocab_match(
            np.asarray(scores[0]),
            np.asarray(boxes[0]),
            np.asarray(embeds[0]),
            text_bank,
            grid_sizes=grid,
            level_scales=scales,
            level_biases=biases,
            match_thr=args.score_thr,
        )
        rescaled = rescale_bboxes(res["bboxes"], ratio, offset, ori_shape)
        for box, sc, lb in zip(rescaled[:15], res["scores"][:15], res["labels"][:15], strict=True):
            print(
                f"  {prompt_free_name[int(lb)]:10s} | score={float(sc):.3f} | xyxy={np.round(box, 1).tolist()}"
            )


if __name__ == "__main__":
    main()
