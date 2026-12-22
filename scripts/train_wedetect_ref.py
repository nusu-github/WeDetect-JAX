#!/usr/bin/env python3
"""Train / fine-tune WeDetect-Ref (Stage 1, Stage 2, Stage 3) in pure JAX 0.12 + Flax NNX + Shardy.

Supports:
  - Stage 1 (``--stage 1``): Multi-scale RoI/FPN/Projectors alignment pretraining (``lr=1e-3``)
  - Stage 2 (``--stage 2``): Generative Region VLM SFT (``lr=1e-5``, freeze visual)
  - Stage 3 (``--stage 3``): Single-pass Referring Grounding SFT (``out_proj`` 10x ``lr=1e-4``)
  - Optional ``--use-lora`` (``nnx.LoRALinear``), ``--grad-accum-steps``, and Orbax v1 resume.
"""

import argparse
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.config import Qwen3VLRefConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs, smart_resize
from wedetect_jax.models.qwen3_vl_ref import WeDetectRefModel
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.training import (
    RefSFTGrainSource,
    build_ref_grain_iterator,
    build_ref_optimizer,
    make_data_mesh,
    make_ref_train_step,
    replicate_nnx_on_mesh,
    restore_orbax_v1_checkpoint,
    save_orbax_v1_checkpoint,
    shard_batch_on_mesh,
)
from wedetect_jax.weights import load_ref_safetensors, save_nnx_safetensors


def _make_synthetic_ref_source(
    stage: Literal[1, 2, 3],
    resized_hw: tuple[int, int] = (128, 128),
    pad_proposals_to: int = 8,
    pad_seq_to: int = 128,
    num_samples: int = 8,
) -> list[dict[str, np.ndarray]]:
    img = Image.new("RGB", (128, 128), (110, 140, 170))
    boxes = np.array([[10.0, 10.0, 80.0, 80.0], [20.0, 20.0, 60.0, 60.0]], dtype=np.float32)
    items: list[dict[str, np.ndarray]] = []
    for _ in range(num_samples):
        if stage == 3:
            prep = prepare_ref_inputs(
                image=img,
                proposals_xyxy=boxes,
                query="a blue square",
                mode="referring",
                resized_hw=resized_hw,
                pad_proposals_to=pad_proposals_to,
                pad_seq_to=pad_seq_to,
            )
            tgt = np.zeros((pad_proposals_to,), dtype=np.float32)
            tgt[0] = 0.9
            items.append(
                {
                    "input_ids": prep["input_ids"][0],
                    "attention_mask": prep["attention_mask"][0],
                    "pixel_values": prep["pixel_values"],
                    "interp_indices": prep["interp_indices"],
                    "interp_weights": prep["interp_weights"],
                    "vision_pos_ids": prep["vision_pos_ids"],
                    "text_pos_ids": prep["text_pos_ids"][:, 0, :],
                    "bboxes": prep["bboxes"],
                    "proposal_valid_mask": prep["proposal_valid_mask"],
                    "target_scores": tgt,
                    "ori_wh": prep["ori_wh"],
                    "image_token_indices": prep["image_token_indices"],
                    "object_token_indices": prep["object_token_indices"],
                }
            )
        else:
            prep = prepare_ref_inputs(
                image=img,
                proposals_xyxy=boxes[:1],
                query="Describe <object>.",
                assistant_response="A blue region.",
                mode="generative",
                resized_hw=resized_hw,
                pad_proposals_to=pad_proposals_to,
                pad_seq_to=pad_seq_to,
            )
            items.append(
                {
                    "input_ids": prep["input_ids"][0],
                    "attention_mask": prep["attention_mask"][0],
                    "pixel_values": prep["pixel_values"],
                    "interp_indices": prep["interp_indices"],
                    "interp_weights": prep["interp_weights"],
                    "vision_pos_ids": prep["vision_pos_ids"],
                    "text_pos_ids": prep["text_pos_ids"][:, 0, :],
                    "bboxes": prep["bboxes"],
                    "ori_wh": prep["ori_wh"],
                    "image_token_indices": prep["image_token_indices"],
                    "object_token_indices": prep["object_token_indices"],
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure JAX WeDetect-Ref Stage 1-3 SFT trainer.")
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--variant", type=str, default="2b", choices=["2b", "4b"])
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--dataset-json", type=str, default="")
    parser.add_argument("--proposals-json", type=str, default="")
    parser.add_argument("--data-folder", type=str, default="")
    parser.add_argument("--resized-h", type=int, default=640)
    parser.add_argument("--resized-w", type=int, default=640)
    parser.add_argument("--pad-proposals-to", type=int, default=100)
    parser.add_argument("--pad-seq-to", type=int, default=1024)
    parser.add_argument("--batch-size-per-device", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--unfreeze-vision", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument(
        "--remat", action="store_true", help="Enable nnx.remat gradient checkpointing."
    )
    parser.add_argument(
        "--attn-impl",
        choices=["auto", "cudnn", "turing_chunked", "xla"],
        default="auto",
        help="Attention backend ('auto' follows detect_gpu_profile()).",
    )
    parser.add_argument(
        "--param-dtype",
        choices=["auto", "float32", "bfloat16", "float16"],
        default="auto",
        help="Master parameter dtype ('auto' uses float32 when compute dtype is float16).",
    )
    parser.add_argument("--cache-dir", type=str, default=".jax_cache")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default="work_dirs/wedetect_ref_jax")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.cache_dir:
        enable_xla_persistent_cache(args.cache_dir)

    stage: Literal[1, 2, 3] = args.stage  # type: ignore[assignment]
    prof = detect_gpu_profile()
    attn_impl = prof.ref_attn_impl if args.attn_impl == "auto" else args.attn_impl
    dtype_map = {
        "float32": jnp.float32,
        "bfloat16": jnp.bfloat16,
        "float16": jnp.float16,
    }
    if args.param_dtype == "auto":
        master_param_dtype = (
            jnp.float32 if jnp.dtype(prof.ref_dtype) == jnp.float16 else prof.ref_dtype
        )
    else:
        master_param_dtype = dtype_map[args.param_dtype]
    mesh = make_data_mesh()
    global_batch = args.batch_size_per_device * len(mesh.devices)

    resized_hw = (128, 128) if args.synthetic_smoke else (args.resized_h, args.resized_w)
    h_bar, w_bar = smart_resize(resized_hw[0], resized_hw[1], factor=32, min_pixels=32 * 32)
    grid_hm = h_bar // 32
    grid_wm = w_bar // 32

    import flax.nnx as nnx

    with jax.set_mesh(mesh):
        if args.synthetic_smoke and not args.checkpoint:
            cfg = Qwen3VLRefConfig(
                variant="tiny-smoke",
                vision=Qwen3VLVisionConfig(
                    depth=2,
                    hidden_size=64,
                    intermediate_size=128,
                    num_heads=4,
                    out_hidden_size=64,
                    deepstack_visual_indexes=(0, 1),
                ),
                text=Qwen3VLTextConfig(
                    vocab_size=152000,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                    mrope_section=(4, 2, 2),
                ),
            )
            smoke_p_dt = jnp.float32 if args.param_dtype == "auto" else master_param_dtype
            model = WeDetectRefModel(
                cfg, dtype=jnp.float32, param_dtype=smoke_p_dt, rngs=nnx.Rngs(0)
            )
        elif args.checkpoint:
            model = load_ref_safetensors(
                args.variant,
                args.checkpoint,
                dtype=prof.ref_dtype,
                attn_impl=attn_impl,  # type: ignore[arg-type]
                fused_proj=False,
                prune_last_layer=(stage == 3),
                param_dtype=master_param_dtype,
            )
        else:
            cfg = Qwen3VLRefConfig.from_variant(args.variant)
            model = WeDetectRefModel(
                cfg,
                dtype=prof.ref_dtype,
                param_dtype=master_param_dtype,
                attn_impl=attn_impl,  # type: ignore[arg-type]
                prune_last_layer=(stage == 3),
                use_remat=args.remat,
                rngs=nnx.Rngs(0),
            )
        if args.remat:
            model.use_remat = True
            model.visual.use_remat = True

        if args.synthetic_smoke:
            src = _make_synthetic_ref_source(
                stage=stage,
                resized_hw=resized_hw,
                pad_proposals_to=8,
                pad_seq_to=128,
                num_samples=max(8, global_batch * 2),
            )
            total_steps = args.max_steps if args.max_steps > 0 else 4
            grain_iter = build_ref_grain_iterator(src, batch_size=global_batch)
        else:
            if not args.dataset_json:
                raise ValueError("--dataset-json is required unless --synthetic-smoke is set.")
            ref_src = RefSFTGrainSource(
                args.dataset_json,
                args.data_folder,
                stage=stage,
                proposals_json=args.proposals_json or None,
                resized_hw=resized_hw,
                pad_proposals_to=args.pad_proposals_to,
                pad_seq_to=args.pad_seq_to,
            )
            steps_per_epoch = max(len(ref_src) // global_batch, 1)
            total_steps = (
                args.max_steps if args.max_steps > 0 else steps_per_epoch * max(args.epochs, 1)
            )
            grain_iter = build_ref_grain_iterator(
                ref_src,
                batch_size=global_batch,
                num_workers=args.num_workers,
                num_threads=args.num_threads,
            )

        optimizer, lr_sched = build_ref_optimizer(
            model,
            stage=stage,
            base_lr=(None if args.lr < 0.0 else args.lr),
            weight_decay=args.weight_decay,
            total_steps=total_steps,
            warmup_ratio=args.warmup_ratio,
            grad_accum_steps=args.grad_accum_steps,
            freeze_vision=not args.unfreeze_vision,
            use_lora=args.use_lora,
            lora_rank=args.lora_rank,
        )

        replicate_nnx_on_mesh(model, mesh)
        replicate_nnx_on_mesh(optimizer, mesh)

        out_dir = Path(args.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        orbax_dir = out_dir / "orbax"
        start_step = 0
        from orbax.checkpoint import v1 as ocp

        step_fn = make_ref_train_step(stage=stage, grid_hm=grid_hm, grid_wm=grid_wm)
        try:
            with ocp.training.Checkpointer(str(orbax_dir)) as ckptr:
                if args.resume and ckptr.latest is not None:
                    start_step = restore_orbax_v1_checkpoint(
                        orbax_dir,
                        model,
                        optimizer,
                        grain_iterator=grain_iter,
                        checkpointer=ckptr,
                    )

                for step in range(start_step + 1, total_steps + 1):
                    host_batch = next(grain_iter)
                    dev_batch = shard_batch_on_mesh(host_batch, mesh)
                    metrics = step_fn(model, optimizer, dev_batch)

                    if step == 1 or step % args.log_every == 0 or step == total_steps:
                        m_host = jax.device_get(metrics)
                        opt_step = (step - 1) // max(args.grad_accum_steps, 1)
                        cur_lr = float(jax.device_get(lr_sched(opt_step)))
                        print(
                            f"[Stage {stage} step {step}/{total_steps}] lr={cur_lr:.3e} "
                            f"loss={float(m_host.loss_total):.4f} grad_norm={float(m_host.grad_norm):.3f}"
                        )

                    if step % args.save_every == 0 or step == total_steps:
                        save_orbax_v1_checkpoint(
                            orbax_dir,
                            step,
                            model,
                            optimizer,
                            grain_iterator=grain_iter,
                            checkpointer=ckptr,
                            async_save=True,
                        )
        finally:
            if hasattr(grain_iter, "close"):
                grain_iter.close()

        save_nnx_safetensors(
            model, out_dir / f"wedetect_ref_{args.variant}_stage{stage}.safetensors"
        )


if __name__ == "__main__":
    main()
