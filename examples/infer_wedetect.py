"""Example: Open-vocabulary and reparameterized WeDetect inference in pure JAX.

Usage:
    JAX_PLATFORMS=cpu uv run python examples/infer_wedetect.py --model micro
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from PIL import Image

from wedetect_jax.backbones import XLMRobertaTokenizer
from wedetect_jax.inference import WeDetectPredictor, draw_detections
from wedetect_jax.models import WeDetect, wedetect_micro_config
from wedetect_jax.types import Precision


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WeDetect open-vocabulary inference.")
    parser.add_argument(
        "--model",
        default="micro",
        choices=("micro", "wedetect_tiny", "wedetect_base", "wedetect_large"),
        help="Model variant ('micro' runs synthetically without downloading weights).",
    )
    parser.add_argument("--image", default=None, type=Path, help="Optional input image path.")
    parser.add_argument("--weights", default=None, type=Path, help="Optional local weights path.")
    parser.add_argument("--tokenizer", default=None, type=Path, help="XLM-RoBERTa tokenizer dir.")
    parser.add_argument(
        "--classes",
        default="person,car,dog,bicycle",
        type=str,
        help="Comma-separated open-vocabulary class prompts.",
    )
    parser.add_argument("--reparameterize", action="store_true", help="Fuse prompts into 1x1 conv.")
    parser.add_argument("--output", default=None, type=Path, help="Optional output PNG path.")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    image = (
        Image.open(args.image).convert("RGB")
        if args.image is not None
        else Image.fromarray(np.full((128, 160, 3), 120, dtype=np.uint8), mode="RGB")
    )

    if args.model == "micro":
        cfg = wedetect_micro_config(include_text=False)
        model = WeDetect(cfg, rngs=nnx.Rngs(0))
        predictor = WeDetectPredictor(model, score_thr=0.05)
        txt_emb = jax.random.normal(
            jax.random.key(0), (len(class_names), cfg.embed_dims), dtype=jnp.float32
        )
        if args.reparameterize:
            predictor = predictor.reparameterize(txt_emb, class_names=class_names)
            result = predictor.predict(image)
        else:
            result = predictor.predict(image, text_embeddings=txt_emb, class_names=class_names)
    else:
        predictor = WeDetectPredictor.from_pretrained(
            args.model,
            weights_path=args.weights,
            tokenizer_path=args.tokenizer,
            precision=Precision.FLOAT32,
        )
        if args.tokenizer is None:
            msg = "Provide --tokenizer pointing to xlm-roberta-{base,large} for pretrained models."
            raise ValueError(msg)
        if predictor.tokenizer is None:
            predictor = WeDetectPredictor(
                predictor.model,
                tokenizer=XLMRobertaTokenizer.from_pretrained(args.tokenizer),
            )
        if args.reparameterize:
            predictor = predictor.reparameterize(class_names)
            result = predictor.predict(image)
        else:
            result = predictor.predict(image, texts=class_names)

    print(f"Found {result.boxes.shape[0]} detection(s): top labels={result.label_names[:5]}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        draw_detections(
            image,
            result.boxes,
            result.scores,
            result.labels,
            class_names=result.class_names,
        ).save(args.output)
        print(f"Saved visualization -> {args.output}")


if __name__ == "__main__":
    main()
