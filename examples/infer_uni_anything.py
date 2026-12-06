"""Example: WeDetect-Uni proposals, historical retrieval, and prompt-free WeDetect-Anything.

Usage:
    JAX_PLATFORMS=cpu uv run python examples/infer_uni_anything.py --model micro
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from PIL import Image

from wedetect_jax.inference import (
    WeDetectAnythingPredictor,
    WeDetectUniPredictor,
    draw_detections,
)
from wedetect_jax.models import WeDetectUni, wedetect_micro_uni_config
from wedetect_jax.types import Precision


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WeDetect-Uni and WeDetect-Anything.")
    parser.add_argument(
        "--model",
        default="micro",
        choices=("micro", "wedetect_base_uni", "wedetect_large_uni"),
    )
    parser.add_argument("--image", default=None, type=Path)
    parser.add_argument("--weights", default=None, type=Path)
    parser.add_argument("--vocab-embeddings", default=None, type=Path)
    parser.add_argument("--output", default=None, type=Path)
    args = parser.parse_args()

    image = (
        Image.open(args.image).convert("RGB")
        if args.image is not None
        else Image.fromarray(np.full((128, 160, 3), 100, dtype=np.uint8), mode="RGB")
    )

    if args.model == "micro":
        cfg = wedetect_micro_uni_config(num_prompts=8)
        uni_model = WeDetectUni(cfg, rngs=nnx.Rngs(0))
        uni_pred = WeDetectUniPredictor(uni_model, score_thr=0.0, keep_top_k=20)
        vocab_names = ("person", "bicycle", "car", "dog", "chair", "laptop")
        raw = jax.random.normal(
            jax.random.key(42), (len(vocab_names), cfg.embed_dims), dtype=jnp.float32
        )
        vocab_emb: np.ndarray = np.asarray(
            raw / jnp.maximum(jnp.linalg.norm(raw, axis=-1, keepdims=True), 1e-12),
            dtype=np.float32,
        )
    else:
        uni_pred = WeDetectUniPredictor.from_pretrained(
            args.model,
            weights_path=args.weights,
            precision=Precision.FLOAT32,
        )
        if args.vocab_embeddings is None:
            msg = "Provide --vocab-embeddings (.npy) when using pretrained WeDetect-Uni."
            raise ValueError(msg)
        vocab_emb = np.load(args.vocab_embeddings)
        vocab_names = tuple(f"vocab_{i}" for i in range(vocab_emb.shape[0]))

    proposals = uni_pred.extract_proposals(image)
    print(
        f"Extracted {proposals.boxes.shape[0]} proposals; embeds shape={proposals.embeddings.shape}"
    )

    # Historical object retrieval without re-running the vision tower:
    image_scores = WeDetectUniPredictor.compute_retrieval_scores(proposals, vocab_emb)
    print(f"Historical image-level retrieval scores (first 6): {image_scores[:6].round(4)}")

    # Prompt-free WeDetect-Anything:
    anything = WeDetectAnythingPredictor(
        uni_pred,
        vocab_emb,
        class_names=vocab_names,
        proposal_thr=0.0 if args.model == "micro" else 0.1,
        match_thr=0.0 if args.model == "micro" else 0.4,
    )
    det = anything.predict(image)
    print(f"WeDetect-Anything matched {det.boxes.shape[0]} object(s)")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        draw_detections(image, det.boxes, det.scores, det.labels, class_names=det.class_names).save(
            args.output
        )
        print(f"Saved visualization -> {args.output}")


if __name__ == "__main__":
    main()
