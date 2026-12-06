"""Example: End-to-end Referring Expression Comprehension with WeDetect-Uni + WeDetect-Ref.

Usage:
    JAX_PLATFORMS=cpu uv run python examples/infer_wedetect_ref.py --model micro --query "red car"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from flax import nnx
from PIL import Image

from wedetect_jax.inference import WeDetectRefPredictor, WeDetectUniPredictor, draw_detections
from wedetect_jax.models import WeDetectUni, wedetect_micro_uni_config
from wedetect_jax.ref import WeDetectRef, wedetect_ref_micro_config
from wedetect_jax.types import Precision


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WeDetect-Ref referring comprehension.")
    parser.add_argument(
        "--model",
        default="micro",
        choices=("micro", "wedetect_ref_2b", "wedetect_ref_4b"),
    )
    parser.add_argument("--image", default=None, type=Path)
    parser.add_argument("--query", default="the person standing on the left", type=str)
    parser.add_argument("--ref-weights", default=None, type=Path)
    parser.add_argument("--uni-weights", default=None, type=Path)
    parser.add_argument("--tokenizer", default=None, type=Path)
    parser.add_argument("--output", default=None, type=Path)
    args = parser.parse_args()

    image = (
        Image.open(args.image).convert("RGB")
        if args.image is not None
        else Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8), mode="RGB")
    )

    if args.model == "micro":
        ref_model = WeDetectRef(wedetect_ref_micro_config(), rngs=nnx.Rngs(0))
        uni_model = WeDetectUni(wedetect_micro_uni_config(num_prompts=4), rngs=nnx.Rngs(1))
        uni_pred = WeDetectUniPredictor(uni_model, score_thr=0.0, keep_top_k=5)
        predictor = WeDetectRefPredictor(
            ref_model,
            proposal_predictor=uni_pred,
            min_pixels=16 * 16,
            max_pixels=32 * 32,
        )
        result = predictor.predict(
            image,
            args.query,
            proposal_thr=0.0,
            max_proposals=4,
            score_thr=0.0,
            top_k=3,
            do_resize=False,
        )
    else:
        predictor = WeDetectRefPredictor.from_pretrained(
            args.model,
            ref_weights_path=args.ref_weights,
            uni_weights_path=args.uni_weights,
            tokenizer_path=args.tokenizer,
            precision=Precision.BFLOAT16,
        )
        result = predictor.predict(image, args.query, score_thr=0.3, top_k=5)

    print(
        f"Query {result.query!r} -> {result.boxes.shape[0]} match(es), "
        f"top scores={result.scores[:3].round(4)}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        draw_detections(image, result.boxes, result.scores, class_names=(args.query,)).save(
            args.output
        )
        print(f"Saved visualization -> {args.output}")


if __name__ == "__main__":
    main()
