"""Example: Explicit-sharding WeDetect training with Grain data loading and Orbax v1 checkpoints.

Usage:
    JAX_PLATFORMS=cpu uv run python examples/train_wedetect.py --steps 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.data import (
    DetectionAugmentConfig,
    DetectionDatasetConfig,
    SyntheticDetectionDataSource,
    build_detection_iter_dataset,
)
from wedetect_jax.models import WeDetect, wedetect_micro_config
from wedetect_jax.training import (
    CheckpointConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    WeDetectTrainer,
    create_data_parallel_sharding,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a micro WeDetect model on synthetic data.")
    parser.add_argument("--steps", default=4, type=int, help="Number of optimization steps.")
    parser.add_argument("--batch-size", default=2, type=int, help="Global batch size.")
    parser.add_argument("--num-classes", default=4, type=int, help="Number of detection classes.")
    parser.add_argument(
        "--checkpoint-dir",
        default=Path("/tmp/wedetect_train_ckpts"),
        type=Path,
        help="Orbax v1 checkpoint directory.",
    )
    args = parser.parse_args()

    model_cfg = wedetect_micro_config(include_text=False)
    model = WeDetect(model_cfg, rngs=nnx.Rngs(0))

    source = SyntheticDetectionDataSource(
        num_samples=max(8, args.batch_size * 4),
        image_size=model_cfg.img_size,
        num_classes=args.num_classes,
    )
    ds_cfg = DetectionDatasetConfig(
        batch_size=args.batch_size,
        num_epochs=None,
        seed=0,
        augment=DetectionAugmentConfig(image_size=model_cfg.img_size),
    )
    train_iter = iter(build_detection_iter_dataset(ds_cfg, source=source))

    ckpt_cfg = CheckpointConfig(
        directory=args.checkpoint_dir,
        save_interval_steps=max(1, args.steps // 2),
        max_to_keep=2,
        enable_async=False,
        use_ocdbt=False,
    )
    train_cfg = TrainingConfig(
        num_steps=args.steps,
        eval_interval_steps=0,
        log_interval_steps=1,
        optimizer=OptimizerConfig(lr=1e-3, weight_decay=0.01),
        scheduler=SchedulerConfig(warmup_steps=1),
        checkpoint=ckpt_cfg,
    )

    sharding = create_data_parallel_sharding(explicit=True)
    text_embeddings = jax.random.normal(
        jax.random.key(0),
        (args.num_classes, model_cfg.embed_dims),
        dtype=jnp.float32,
    )
    trainer = WeDetectTrainer(model, train_cfg, sharding=sharding)
    result = trainer.train(train_iter, text_embeddings=text_embeddings)
    print(f"Completed {result.final_step} steps; loss history={result.loss_history}")


if __name__ == "__main__":
    main()
