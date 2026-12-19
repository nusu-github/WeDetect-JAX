#!/usr/bin/env python3
"""Train / fine-tune WeDetect in pure JAX 0.12 + Flax NNX + Optax + Orbax v1 + Grain + Shardy.

Supports all 4 upstream WeDetect training paradigms:
  1. ``ov_full``: Open-Vocabulary full tuning (Vision + 0.01x Text LR)
  2. ``ov_mask_refine``: Open-Vocabulary full tuning with 1000-vertex polygon mask-refine
  3. ``closed_set``: Closed-set vision-only detector with learnable class prompts (+ optional MLP adapter)
  4. ``uni_prompt`` / ``uni_prompt_head`` / ``uni_prompt_head_neck``: WeDetect-Uni universal proposal tuning
"""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import get_args

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from wedetect_jax.config import WeDetectConfig, XLMRobertaConfig
from wedetect_jax.data.vocab import load_class_texts
from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower
from wedetect_jax.training import (
    COCOGrainSource,
    WeDetectTrainMode,
    WeDetectTrainPair,
    build_wedetect_grain_iterator,
    build_wedetect_optimizer,
    make_data_mesh,
    make_wedetect_train_step,
    replicate_nnx_on_mesh,
    restore_orbax_v1_checkpoint,
    save_orbax_v1_checkpoint,
    shard_batch_on_mesh,
)
from wedetect_jax.weights import (
    load_proposal_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
    save_nnx_safetensors,
)


def _make_synthetic_source(
    img_size: int,
    num_classes: int,
    is_open_vocab: bool,
    num_samples: int = 16,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    items: list[dict[str, np.ndarray]] = []
    for _ in range(num_samples):
        img = rng.uniform(0.0, 1.0, size=(img_size, img_size, 3)).astype(np.float32)
        gt_b = np.zeros((16, 4), dtype=np.float32)
        gt_l = np.zeros((16,), dtype=np.int32)
        gt_v = np.zeros((16,), dtype=bool)
        gt_b[0] = np.array([img_size * 0.2, img_size * 0.2, img_size * 0.7, img_size * 0.7])
        gt_l[0] = 0
        gt_v[0] = True
        rec: dict[str, np.ndarray] = {
            "images": img,
            "gt_bboxes": gt_b,
            "gt_labels": gt_l,
            "gt_valid_mask": gt_v,
        }
        if is_open_vocab:
            ids = np.ones((num_classes, 16), dtype=np.int32)
            ids[:, 0] = 0
            ids[:, 1] = np.arange(num_classes, dtype=np.int32) % 100 + 5
            ids[:, 2] = 2
            mask = (ids != 1).astype(np.int32)
            rec["text_input_ids"] = ids
            rec["text_attention_mask"] = mask
        items.append(rec)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure JAX WeDetect trainer (all 4 modes).")
    parser.add_argument(
        "--mode",
        type=str,
        default="ov_full",
        choices=list(get_args(WeDetectTrainMode)),
    )
    parser.add_argument("--variant", type=str, default="base", choices=["tiny", "base", "large"])
    parser.add_argument("--vision-checkpoint", type=str, default="")
    parser.add_argument("--text-checkpoint", type=str, default="")
    parser.add_argument("--ann-file", type=str, default="")
    parser.add_argument("--img-dir", type=str, default="")
    parser.add_argument("--class-texts", type=str, default="coco_zh")
    parser.add_argument(
        "--num-classes",
        type=int,
        default=0,
        help="Number of classes/prompts (0 -> 256 for uni_*, 80 otherwise).",
    )
    parser.add_argument("--img-size", type=int, default=0)
    parser.add_argument("--batch-size-per-device", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--close-mosaic-epochs", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--use-mlp-adapter", action="store_true")
    parser.add_argument("--freeze-text", action="store_true")
    parser.add_argument(
        "--remat", action="store_true", help="Enable nnx.remat gradient checkpointing."
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default="work_dirs/wedetect_jax")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    mode: WeDetectTrainMode = args.mode  # type: ignore[assignment]
    is_open_vocab = mode in ("ov_full", "ov_mask_refine")
    is_uni = mode.startswith("uni_")

    mesh = make_data_mesh()
    num_devs = len(mesh.devices)
    global_batch = args.batch_size_per_device * num_devs

    cfg = WeDetectConfig.from_variant(args.variant)
    img_size = args.img_size if args.img_size > 0 else cfg.img_size
    if img_size != cfg.img_size:
        cfg = replace(cfg, img_size=img_size)
    num_classes = args.num_classes if args.num_classes > 0 else (256 if is_uni else 80)

    with jax.set_mesh(mesh):
        if is_open_vocab:
            if args.vision_checkpoint:
                vis = load_vision_safetensors(
                    cfg, args.vision_checkpoint, dtype=jnp.float32, fused=False
                )
            else:
                vis = WeDetectVisionTower(cfg, fused=False, rngs=nnx.Rngs(0))
            if args.text_checkpoint:
                txt = load_text_safetensors(
                    cfg.language_variant, args.text_checkpoint, dtype=jnp.float32
                )
            else:
                tcfg = (
                    XLMRobertaConfig.large()
                    if cfg.language_variant == "large"
                    else XLMRobertaConfig.base()
                )
                txt = XLMRobertaTextTower(tcfg, rngs=nnx.Rngs(1))
            train_pair = WeDetectTrainPair(vision=vis, text=txt)
        else:
            if args.vision_checkpoint:
                prop = load_proposal_safetensors(
                    cfg,
                    args.vision_checkpoint,
                    dtype=jnp.float32,
                    fused=False,
                    use_mlp_adapter=args.use_mlp_adapter,
                    num_prompts=num_classes,
                )
            else:
                prop = WeDetectProposalTower(
                    cfg,
                    fused=False,
                    use_mlp_adapter=args.use_mlp_adapter,
                    num_prompts=num_classes,
                    rngs=nnx.Rngs(0),
                )
            train_pair = WeDetectTrainPair(vision=prop, text=None)
        if args.remat:
            train_pair.vision.backbone.use_remat = True

        if args.synthetic_smoke:
            syn = _make_synthetic_source(
                img_size, num_classes, is_open_vocab, max(16, global_batch * 2)
            )
            steps_per_epoch = max(len(syn) // global_batch, 1)
            total_steps = args.max_steps if args.max_steps > 0 else 4
            grain_iter = build_wedetect_grain_iterator(syn, batch_size=global_batch)
            stage2_source = None
        else:
            if not args.ann_file or not args.img_dir:
                raise ValueError(
                    "--ann-file and --img-dir are required unless --synthetic-smoke is set."
                )
            ctexts = (
                load_class_texts(args.class_texts)
                if not Path(args.class_texts).is_file()
                else load_class_texts("coco_zh")
            )
            if Path(args.class_texts).is_file():
                import json

                with open(args.class_texts, encoding="utf-8") as fp:
                    ctexts = json.load(fp)

            src_stage1 = COCOGrainSource(
                args.ann_file,
                args.img_dir,
                class_texts=ctexts if is_open_vocab else None,
                img_scale=(img_size, img_size),
                max_num_samples=num_classes,
                use_mask_refine=(mode == "ov_mask_refine"),
                class_agnostic=(is_uni and num_classes == 1),
                close_mosaic=False,
            )
            stage2_source = COCOGrainSource(
                args.ann_file,
                args.img_dir,
                class_texts=ctexts if is_open_vocab else None,
                img_scale=(img_size, img_size),
                max_num_samples=num_classes,
                use_mask_refine=(mode == "ov_mask_refine"),
                class_agnostic=(is_uni and num_classes == 1),
                close_mosaic=True,
            )
            steps_per_epoch = max(len(src_stage1) // global_batch, 1)
            total_steps = (
                args.max_steps if args.max_steps > 0 else steps_per_epoch * max(args.epochs, 1)
            )
            grain_iter = None

        optimizer, _, lr_sched = build_wedetect_optimizer(
            train_pair,
            mode=mode,
            base_lr=args.lr,
            weight_decay=args.weight_decay,
            global_batch_size=global_batch,
            total_steps=total_steps,
            warmup_steps=min(args.warmup_steps, max(total_steps // 2, 1)),
            freeze_text=args.freeze_text,
        )

        replicate_nnx_on_mesh(train_pair, mesh)
        replicate_nnx_on_mesh(optimizer, mesh)

        out_dir = Path(args.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        switch_step = max(args.epochs - args.close_mosaic_epochs, 0) * steps_per_epoch
        start_step = 0
        if args.resume and (out_dir / "orbax").exists():
            from orbax.checkpoint.experimental import v1 as ocp

            with ocp.training.Checkpointer(str(out_dir / "orbax")) as ckptr:
                resume_step = ckptr.latest.step if ckptr.latest is not None else 0
            in_stage2 = stage2_source is not None and (
                args.close_mosaic_epochs >= args.epochs or resume_step >= switch_step
            )
            if stage2_source is not None and in_stage2:
                grain_iter = build_wedetect_grain_iterator(stage2_source, batch_size=global_batch)
                switched_mosaic = True
            else:
                if grain_iter is None:
                    grain_iter = build_wedetect_grain_iterator(src_stage1, batch_size=global_batch)
                switched_mosaic = False
            start_step = restore_orbax_v1_checkpoint(
                out_dir / "orbax", train_pair, optimizer, grain_iterator=grain_iter
            )
        else:
            if stage2_source is not None and args.close_mosaic_epochs >= args.epochs:
                grain_iter = build_wedetect_grain_iterator(stage2_source, batch_size=global_batch)
                switched_mosaic = True
            else:
                if grain_iter is None:
                    grain_iter = build_wedetect_grain_iterator(src_stage1, batch_size=global_batch)
                switched_mosaic = False

        step_fn = make_wedetect_train_step(
            mode=mode, num_classes=num_classes, global_batch_size=global_batch
        )

        for step in range(start_step + 1, total_steps + 1):
            if not switched_mosaic and stage2_source is not None and step > switch_step:
                grain_iter = build_wedetect_grain_iterator(stage2_source, batch_size=global_batch)
                switched_mosaic = True

            host_batch = next(grain_iter)
            dev_batch = shard_batch_on_mesh(host_batch, mesh)
            metrics = step_fn(train_pair, optimizer, dev_batch)

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                m_host = jax.device_get(metrics)
                cur_lr = float(jax.device_get(lr_sched(step - 1)))
                print(
                    f"[step {step}/{total_steps}] lr={cur_lr:.3e} "
                    f"loss={float(m_host.loss_total):.4f} "
                    f"(cls={float(m_host.loss_cls):.4f}, bbox={float(m_host.loss_bbox):.4f}, "
                    f"dfl={float(m_host.loss_dfl):.4f}) grad_norm={float(m_host.grad_norm):.3f}"
                )

            if step % args.save_every == 0 or step == total_steps:
                save_orbax_v1_checkpoint(
                    out_dir / "orbax", step, train_pair, optimizer, grain_iterator=grain_iter
                )

        if (
            mode == "closed_set"
            and isinstance(train_pair.vision, WeDetectProposalTower)
            and train_pair.vision.adapter is None
        ):
            emb = train_pair.vision.embeddings[...]
            norm = jnp.maximum(jnp.linalg.norm(emb, axis=-1, keepdims=True), 1e-12)
            train_pair.vision.embeddings[...] = emb / norm

        save_nnx_safetensors(
            train_pair.vision, out_dir / f"wedetect_{args.variant}_{mode}_vision.safetensors"
        )
        if train_pair.text is not None:
            save_nnx_safetensors(
                train_pair.text, out_dir / f"wedetect_{args.variant}_{mode}_text.safetensors"
            )


if __name__ == "__main__":
    main()
