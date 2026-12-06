"""End-to-end tests for WeDetect-JAX training configs, optimizers, EMA, steps, and Orbax resume."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from orbax.checkpoint.experimental import v1 as ocp_v1

from wedetect_jax.data import (
    DetectionAugmentConfig,
    DetectionDatasetConfig,
    GrainIteratorCheckpointable,
    SyntheticDetectionDataSource,
    build_detection_dataset,
)
from wedetect_jax.losses import DetectionLossConfig
from wedetect_jax.models import WeDetect, build_wedetect, build_wedetect_uni
from wedetect_jax.ref import WeDetectRef, WeDetectRefGrounding, wedetect_ref_micro_config
from wedetect_jax.training import (
    CheckpointConfig,
    DataParallelMesh,
    EMAState,
    LRScheduleType,
    OptimizerConfig,
    SchedulerConfig,
    TrainingCheckpointer,
    TrainingConfig,
    TrainingMode,
    TrainState,
    TrainStepMetrics,
    WeDetectRefTrainer,
    WeDetectTrainer,
    WeDetectUniTrainer,
    apply_ema,
    build_lr_schedule,
    build_optimizer,
    create_data_parallel_sharding,
    effective_ema_decay,
    ema_model,
    init_ema,
    inspect_param_groups,
    load_training_config,
    save_training_config,
    update_ema,
    wedetect_eval_step,
    wedetect_ref_grounding_train_step,
    wedetect_train_step,
)
from wedetect_jax.types import Precision

if TYPE_CHECKING:
    from pathlib import Path


def _synthetic_detection_batch(
    *,
    batch_size: int = 2,
    img_size: int = 64,
    max_boxes: int = 4,
    num_classes: int = 4,
    embed_dims: int = 32,
    seed: int = 0,
) -> dict[str, jax.Array]:
    """Create a deterministic detection batch sized for positive TAL matches at step 0."""
    rng = np.random.default_rng(seed)
    images = np.full((batch_size, img_size, img_size, 3), 0.15, dtype=np.float32)
    gt_bboxes = np.zeros((batch_size, max_boxes, 4), dtype=np.float32)
    gt_labels = np.zeros((batch_size, max_boxes), dtype=np.int32)
    gt_mask = np.zeros((batch_size, max_boxes), dtype=np.bool_)

    palette = np.array(
        [
            [0.95, 0.2, 0.2],
            [0.2, 0.95, 0.2],
            [0.2, 0.2, 0.95],
            [0.95, 0.95, 0.2],
        ],
        dtype=np.float32,
    )
    # Box covers most of the 64x64 frame so stride-8/16/32 DFL priors achieve positive CIoU
    # immediately at step 0 (reg_max=16 initializes mean edge distance to 7.5 * stride).
    x1, y1, x2, y2 = 6, 6, img_size - 6, img_size - 6
    for b in range(batch_size):
        cls_id = b % num_classes
        images[b, y1:y2, x1:x2] = palette[cls_id]
        gt_bboxes[b, 0] = (float(x1), float(y1), float(x2), float(y2))
        gt_labels[b, 0] = cls_id
        gt_mask[b, 0] = True

    raw_emb = rng.standard_normal((num_classes, embed_dims)).astype(np.float32)
    raw_emb /= np.maximum(np.linalg.norm(raw_emb, axis=-1, keepdims=True), 1e-12)
    return {
        "image": jnp.asarray(images),
        "gt_bboxes": jnp.asarray(gt_bboxes),
        "gt_labels": jnp.asarray(gt_labels),
        "gt_mask": jnp.asarray(gt_mask),
        "text_embeddings": jnp.asarray(raw_emb),
    }


def _synthetic_ref_batch(
    *,
    batch_size: int = 2,
    grid_h: int = 4,
    grid_w: int = 4,
    num_proposals: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Build deterministic micro WeDetect-Ref inputs for Stage 3 and Stage 1/2 tests."""
    cfg = wedetect_ref_micro_config()
    vcfg = cfg.vision_config
    key_pix, key_tok = jax.random.split(jax.random.key(seed))
    patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
    num_patches = grid_h * grid_w
    num_img_tokens = num_patches // vcfg.spatial_merge_unit

    pixel_values = jax.random.normal(
        key_pix, (batch_size, num_patches, patch_dim), dtype=jnp.float32
    )
    prefix = jnp.array([1, 2], dtype=jnp.int32)
    vis_start = jnp.array([cfg.vision_start_token_id], dtype=jnp.int32)
    img_toks = jnp.full((num_img_tokens,), cfg.image_token_id, dtype=jnp.int32)
    vis_end = jnp.array([cfg.vision_end_token_id], dtype=jnp.int32)
    query = jax.random.randint(key_tok, (3,), minval=10, maxval=80, dtype=jnp.int32)
    obj_toks = jnp.full((num_proposals,), cfg.object_token_id, dtype=jnp.int32)
    seq = jnp.concatenate((prefix, vis_start, img_toks, vis_end, query, obj_toks))
    input_ids = jnp.broadcast_to(seq[None, :], (batch_size, seq.shape[0]))
    attention_mask = jnp.ones_like(input_ids, dtype=jnp.int32)

    labels = jnp.full_like(input_ids, -100)
    labels = labels.at[:, -num_proposals:].set(
        jnp.broadcast_to(
            jnp.arange(15, 15 + num_proposals, dtype=jnp.int32),
            (batch_size, num_proposals),
        )
    )

    ori_w = float((grid_w // vcfg.spatial_merge_size) * vcfg.patch_stride)
    ori_h = float((grid_h // vcfg.spatial_merge_size) * vcfg.patch_stride)
    base_boxes = jnp.array(
        [
            [0.0, 0.0, ori_w, ori_h],
            [ori_w * 0.1, ori_h * 0.2, ori_w * 0.8, ori_h * 0.9],
            [ori_w * 0.25, ori_h * 0.15, ori_w * 0.75, ori_h * 0.65],
        ][:num_proposals],
        dtype=jnp.float32,
    )
    bboxes = jnp.broadcast_to(base_boxes[None, :, :], (batch_size, num_proposals, 4))
    ori_shapes = jnp.broadcast_to(jnp.array([[ori_w, ori_h]], dtype=jnp.float32), (batch_size, 2))
    proposal_targets = jnp.broadcast_to(
        jnp.array([[0.9, 0.0, 0.7]], dtype=jnp.float32)[:, :num_proposals],
        (batch_size, num_proposals),
    )
    proposal_mask = jnp.ones((batch_size, num_proposals), dtype=jnp.bool_)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": (1, grid_h, grid_w),
        "bboxes": bboxes,
        "ori_shapes": ori_shapes,
        "proposal_targets": proposal_targets,
        "proposal_mask": proposal_mask,
        "labels": labels,
    }


def test_yaml_training_config_round_trip_and_validation(tmp_path: Path) -> None:
    cfg = TrainingConfig(
        mode=TrainingMode.REF_STAGE3,
        optimizer=OptimizerConfig(
            lr=1e-4,
            weight_decay=0.05,
            grad_clip_norm=10.0,
            text_lr_mult=0.01,
            vision_lr_mult=0.1,
            out_proj_lr_mult=10.0,
            freeze_vision=True,
            freeze_text=False,
            freeze_backbone=False,
            grad_accum_steps=2,
        ),
        scheduler=SchedulerConfig(
            schedule=LRScheduleType.COSINE,
            warmup_steps=50,
            warmup_start_factor=0.001,
            min_lr_ratio=0.01,
            total_steps=500,
        ),
        checkpoint=CheckpointConfig(
            directory=str(tmp_path / "ckpts"),
            save_interval_steps=25,
            max_to_keep=2,
            enable_async=False,
            resume=True,
            use_ocdbt=False,
        ),
        loss=DetectionLossConfig(cls_weight=0.5, bbox_weight=7.5, dfl_weight=0.375),
        num_steps=500,
        eval_interval_steps=50,
        eval_max_batches=4,
        log_interval_steps=10,
        seed=123,
        ema_enabled=True,
        ema_decay=0.995,
        ema_warmup_steps=20,
        focal_alpha=0.25,
        focal_gamma=2.0,
        precision=Precision.BFLOAT16,
    )

    yaml_path = tmp_path / "train_cfg.yaml"
    save_training_config(cfg, yaml_path)
    loaded = load_training_config(yaml_path)
    assert loaded == cfg

    lin_sched = build_lr_schedule(
        SchedulerConfig(schedule=LRScheduleType.LINEAR, warmup_steps=10, min_lr_ratio=0.001),
        lr=1e-3,
        total_steps=100,
    )
    assert float(np.asarray(lin_sched(0))) == pytest.approx(1e-6, rel=1e-4)
    assert float(np.asarray(lin_sched(10))) == pytest.approx(1e-3, rel=1e-4)
    assert float(np.asarray(lin_sched(100))) == pytest.approx(1e-6, rel=1e-4)

    cos_sched = build_lr_schedule(
        SchedulerConfig(schedule=LRScheduleType.COSINE, warmup_steps=10, min_lr_ratio=0.01),
        lr=1e-3,
        total_steps=100,
        lr_mult=0.1,
    )
    assert float(np.asarray(cos_sched(10))) == pytest.approx(1e-4, rel=1e-4)
    assert float(np.asarray(cos_sched(100))) == pytest.approx(1e-6, rel=1e-4)

    with pytest.raises(ValueError, match="lr must be positive"):
        OptimizerConfig(lr=0.0)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        OptimizerConfig(grad_accum_steps=0)
    with pytest.raises(FileNotFoundError):
        load_training_config(tmp_path / "missing.yaml")


def test_optimizer_param_groups_freezing_lr_mult_and_grad_accum() -> None:
    model = build_wedetect("micro", rngs=nnx.Rngs(0))
    opt_cfg = OptimizerConfig(
        lr=1e-3,
        weight_decay=0.05,
        text_lr_mult=0.01,
        freeze_backbone=True,
        freeze_text=False,
    )
    groups = inspect_param_groups(model, opt_cfg)
    assert "frozen" in groups
    assert all(p.startswith("image_model.") for p in groups["frozen"])
    assert any(p.startswith("text_model.") for p in groups["text_decay"])
    assert any("logit_scale" in p for p in groups["default_no_decay"])
    assert not any("logit_scale" in p for p in groups.get("default_decay", []))

    ref_model = WeDetectRef(wedetect_ref_micro_config(), rngs=nnx.Rngs(0))
    ref_groups = inspect_param_groups(
        ref_model,
        OptimizerConfig(lr=1e-4, vision_lr_mult=0.1, out_proj_lr_mult=10.0),
    )
    assert any("visual" in p for p in ref_groups["vision_decay"])
    assert any("out_proj.kernel" in p for p in ref_groups["out_proj_decay"])
    assert any("out_proj.bias" in p for p in ref_groups["out_proj_no_decay"])

    # Verify MultiSteps(grad_accum_steps=2) micro-step behavior cleanly and quickly.
    class _TinyLinear(nnx.Module):
        def __init__(self, *, rngs: nnx.Rngs) -> None:
            self.proj = nnx.Linear(4, 2, rngs=rngs)

        def __call__(self, x: jax.Array) -> jax.Array:
            return self.proj(x)

    tiny_mod = _TinyLinear(rngs=nnx.Rngs(0))
    accum_tx = build_optimizer(
        tiny_mod,
        TrainingConfig(
            optimizer=OptimizerConfig(lr=1e-2, grad_accum_steps=2),
            scheduler=SchedulerConfig(schedule=LRScheduleType.CONSTANT, warmup_steps=0),
            num_steps=4,
        ),
    )
    accum_opt = nnx.Optimizer(tiny_mod, accum_tx, wrt=nnx.Param)
    x_tiny = jnp.ones((2, 4), dtype=jnp.float32)

    @nnx.jit
    def _tiny_step(m: _TinyLinear, opt: nnx.Optimizer[_TinyLinear], x: jax.Array) -> jax.Array:
        def _loss(mod: _TinyLinear) -> jax.Array:
            return jnp.mean(mod(x) ** 2)

        loss, grads = nnx.value_and_grad(_loss)(m)
        opt.update(m, grads)
        return loss

    for step in range(1, 5):
        w_before = np.asarray(tiny_mod.proj.kernel[...]).copy()
        _tiny_step(tiny_mod, accum_opt, x_tiny)
        w_after = np.asarray(tiny_mod.proj.kernel[...])
        if step % 2 == 1:
            np.testing.assert_array_equal(w_after, w_before)
        else:
            assert not np.array_equal(w_after, w_before)

    # Verify WeDetect open-vocab live text_model + frozen backbone updates only active params.
    cfg = TrainingConfig(
        mode=TrainingMode.OPEN_VOCAB,
        optimizer=OptimizerConfig(
            lr=1e-3,
            weight_decay=0.05,
            grad_clip_norm=10.0,
            text_lr_mult=0.01,
            freeze_backbone=True,
        ),
        scheduler=SchedulerConfig(schedule=LRScheduleType.CONSTANT, warmup_steps=0),
        num_steps=2,
    )
    tx = build_optimizer(model, cfg)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    batch = _synthetic_detection_batch(batch_size=2, img_size=64)
    text_ids = jnp.array([[0, 10, 2], [0, 11, 2], [0, 12, 2], [0, 13, 2]], dtype=jnp.int32)
    text_mask = jnp.ones_like(text_ids)

    backbone_init = [
        np.asarray(leaf).copy() for leaf in jax.tree.leaves(nnx.state(model.image_model, nnx.Param))
    ]
    head_init = [
        np.asarray(leaf).copy() for leaf in jax.tree.leaves(nnx.state(model.bbox_head, nnx.Param))
    ]
    for _ in range(2):
        metrics, _ = wedetect_train_step(
            model,
            optimizer,
            None,
            batch["image"],
            batch["gt_bboxes"],
            batch["gt_labels"],
            batch["gt_mask"],
            text_input_ids=text_ids,
            text_attention_mask=text_mask,
            ema_decay=0.0,
        )
        assert bool(jnp.isfinite(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.grad_norm))

    backbone_final = [
        np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(model.image_model, nnx.Param))
    ]
    head_final = [
        np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(model.bbox_head, nnx.Param))
    ]
    for before, after in zip(backbone_init, backbone_final, strict=True):
        np.testing.assert_array_equal(after, before)
    assert any(not np.array_equal(a, b) for a, b in zip(head_init, head_final, strict=True))


@pytest.fixture(scope="module")
def shared_training_runtime() -> tuple[
    DataParallelMesh, WeDetect, Any, OptimizerConfig, SchedulerConfig
]:
    """Share one mesh, GraphDef template, and Optax transform to reuse compiled XLA HLO."""
    mesh = create_data_parallel_sharding()
    opt_cfg = OptimizerConfig(lr=1e-3, weight_decay=0.05, grad_clip_norm=10.0)
    sched = SchedulerConfig(schedule=LRScheduleType.COSINE, warmup_steps=1, total_steps=12)
    base_model = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(19))
    tx = build_optimizer(
        base_model,
        TrainingConfig(optimizer=opt_cfg, scheduler=sched, num_steps=12),
    )
    return mesh, base_model, tx, opt_cfg, sched


def _clone_wedetect_with_seed(base_model: WeDetect, seed: int) -> WeDetect:
    """Clone ``base_model`` with its static GraphDef and deep-copied non-aliased arrays."""
    graphdef, base_state = nnx.split(base_model)
    if seed == 19:
        return nnx.merge(graphdef, jax.tree.map(jnp.copy, base_state))
    fresh = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(seed))
    return nnx.merge(graphdef, jax.tree.map(jnp.copy, nnx.state(fresh)))


def test_wedetect_train_step_reduces_loss_single_trace_donation_and_closed_set(
    shared_training_runtime: tuple[
        DataParallelMesh, WeDetect, Any, OptimizerConfig, SchedulerConfig
    ],
) -> None:
    shared_mesh, base_model, shared_tx, opt_cfg, sched = shared_training_runtime
    model = _clone_wedetect_with_seed(base_model, seed=7)
    cfg = TrainingConfig(
        mode=TrainingMode.OPEN_VOCAB,
        optimizer=opt_cfg,
        scheduler=sched,
        num_steps=12,
    )
    optimizer = nnx.Optimizer(model, shared_tx, wrt=nnx.Param)
    ema_state = init_ema(model)
    shared_mesh.replicate_module(model)
    shared_mesh.replicate_module(optimizer)
    ema_state = shared_mesh.replicate_state(ema_state)
    raw_batch = _synthetic_detection_batch(batch_size=2, img_size=64, seed=1)
    batch = shared_mesh.shard_batch(raw_batch, replicated_keys={"text_embeddings"})

    # Verify HLO buffer donation on wedetect_train_step (executable reused by Orbax tests).
    lowered = wedetect_train_step.lower(
        model,
        optimizer,
        ema_state,
        batch["image"],
        batch["gt_bboxes"],
        batch["gt_labels"],
        batch["gt_mask"],
        text_embeddings=batch["text_embeddings"],
        loss_config=cfg.loss,
        ema_decay=shared_mesh.replicate_state(jnp.asarray(0.9, dtype=jnp.float32)),
    )
    compiled = lowered.compile()
    hlo_text = compiled.as_text()
    assert hlo_text is not None
    assert "input_output_alias" in hlo_text
    mem = compiled.memory_analysis()
    assert mem is not None
    assert mem.alias_size_in_bytes > 0

    # Verify single trace via chex.assert_max_traces(n=1) across 10 steps and loss reduction.
    def _step_body(
        m: WeDetect,
        opt: nnx.Optimizer[WeDetect],
        ema: EMAState,
        imgs: jax.Array,
        boxes: jax.Array,
        labels: jax.Array,
        mask: jax.Array,
        txt: jax.Array,
        decay: jax.Array,
    ) -> tuple[TrainStepMetrics, EMAState | None]:
        return wedetect_train_step(
            m,
            opt,
            ema,
            imgs,
            boxes,
            labels,
            mask,
            text_embeddings=txt,
            loss_config=cfg.loss,
            ema_decay=decay,
        )

    traced_step: Any = nnx.jit(
        chex.assert_max_traces(_step_body, n=1),
        donate_argnames=("m", "opt", "ema"),
    )

    losses: list[float] = []
    for step in range(1, 11):
        decay = shared_mesh.replicate_state(effective_ema_decay(0.9, step))
        metrics, next_ema = traced_step(
            model,
            optimizer,
            ema_state,
            batch["image"],
            batch["gt_bboxes"],
            batch["gt_labels"],
            batch["gt_mask"],
            batch["text_embeddings"],
            decay,
        )
        assert next_ema is not None
        ema_state = next_ema
        assert bool(jnp.isfinite(metrics.total_loss))
        assert bool(jnp.isfinite(metrics.grad_norm))
        losses.append(float(metrics.total_loss))

    assert losses[0] > 1.0
    assert losses[-1] < losses[0]
    assert int(np.asarray(ema_state.step)) == 10

    eval_live = wedetect_eval_step(
        model,
        batch["image"],
        batch["gt_bboxes"],
        batch["gt_labels"],
        batch["gt_mask"],
        text_embeddings=batch["text_embeddings"],
        loss_config=cfg.loss,
    )
    eval_ema = wedetect_eval_step(
        ema_model(model, ema_state),
        batch["image"],
        batch["gt_bboxes"],
        batch["gt_labels"],
        batch["gt_mask"],
        text_embeddings=batch["text_embeddings"],
        loss_config=cfg.loss,
    )
    assert bool(jnp.isfinite(eval_live.total_loss))
    assert bool(jnp.isfinite(eval_ema.total_loss))

    # Closed-set reparameterized WeDetect trains cleanly without text_embeddings.
    rep_model = model.reparameterize(raw_batch["text_embeddings"])
    rep_opt = nnx.Optimizer(rep_model, build_optimizer(rep_model, cfg), wrt=nnx.Param)
    rep_metrics, _ = wedetect_train_step(
        rep_model,
        rep_opt,
        None,
        raw_batch["image"],
        raw_batch["gt_bboxes"],
        raw_batch["gt_labels"],
        raw_batch["gt_mask"],
        loss_config=cfg.loss,
        ema_decay=0.0,
    )
    assert bool(jnp.isfinite(rep_metrics.total_loss))


def test_wedetect_uni_prompt_only_training_freezes_vision_and_updates_embeddings(
    tmp_path: Path,
) -> None:
    model = build_wedetect_uni("micro-uni", num_prompts=8, rngs=nnx.Rngs(3))
    cfg = TrainingConfig(
        mode=TrainingMode.UNI_PROMPT,
        optimizer=OptimizerConfig(
            lr=5e-2,
            weight_decay=0.05,
            freeze_vision=True,
            grad_clip_norm=10.0,
        ),
        scheduler=SchedulerConfig(schedule=LRScheduleType.CONSTANT, warmup_steps=0),
        checkpoint=CheckpointConfig(
            directory=tmp_path / "uni_ckpts",
            save_interval_steps=8,
            enable_async=False,
            resume=False,
            use_ocdbt=False,
        ),
        num_steps=8,
        ema_enabled=True,
        ema_decay=0.9,
    )
    vision_before = [
        np.asarray(leaf).copy()
        for sub in (model.image_model, model.neck, model.bbox_head)
        for leaf in jax.tree.leaves(nnx.state(sub, nnx.Param))
    ]
    prompt_before = np.asarray(model.embeddings[...]).copy()

    batch = _synthetic_detection_batch(batch_size=2, img_size=64, seed=4)
    batches = [
        {
            "image": np.asarray(batch["image"]),
            "gt_bboxes": np.asarray(batch["gt_bboxes"]),
            "gt_labels": np.asarray(batch["gt_labels"]),
            "gt_mask": np.asarray(batch["gt_mask"]),
        }
        for _ in range(8)
    ]

    trainer = WeDetectUniTrainer(model, cfg)
    result = trainer.train(batches)
    assert result.final_step == 8
    assert result.loss_history[-1][1] < result.loss_history[0][1]

    vision_after = [
        np.asarray(leaf)
        for sub in (model.image_model, model.neck, model.bbox_head)
        for leaf in jax.tree.leaves(nnx.state(sub, nnx.Param))
    ]
    for before, after in zip(vision_before, vision_after, strict=True):
        np.testing.assert_array_equal(after, before)

    prompt_after = np.asarray(model.embeddings[...])
    assert not np.allclose(prompt_before, prompt_after)


def test_wedetect_ref_stage3_and_grounding_training_steps(tmp_path: Path) -> None:
    ref_cfg = wedetect_ref_micro_config()
    ref_batch = _synthetic_ref_batch(batch_size=2, grid_h=4, grid_w=4, num_proposals=3, seed=5)

    # 1. Stage 3 referring focal loss with frozen vision encoder + 10x out_proj LR.
    ref_model = WeDetectRef(ref_cfg, rngs=nnx.Rngs(11))
    stage3_cfg = TrainingConfig(
        mode=TrainingMode.REF_STAGE3,
        optimizer=OptimizerConfig(
            lr=1e-3,
            weight_decay=0.05,
            vision_lr_mult=0.1,
            out_proj_lr_mult=10.0,
            freeze_vision=True,
            grad_clip_norm=10.0,
        ),
        scheduler=SchedulerConfig(schedule=LRScheduleType.CONSTANT, warmup_steps=0),
        checkpoint=CheckpointConfig(
            directory=tmp_path / "ref_s3_ckpts",
            save_interval_steps=6,
            enable_async=False,
            resume=False,
            use_ocdbt=False,
        ),
        num_steps=6,
        ema_enabled=True,
        ema_decay=0.9,
    )
    visual_before = [
        np.asarray(leaf).copy()
        for leaf in jax.tree.leaves(nnx.state(ref_model.model.visual, nnx.Param))
    ]
    out_proj_before = np.asarray(ref_model.out_proj.kernel[...]).copy()

    trainer = WeDetectRefTrainer(ref_model, stage3_cfg)
    result = trainer.train([ref_batch] * 6)
    assert result.final_step == 6
    assert all(np.isfinite(loss) for _, loss in result.loss_history)
    assert result.loss_history[-1][1] < result.loss_history[0][1]

    visual_after = [
        np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(ref_model.model.visual, nnx.Param))
    ]
    for before, after in zip(visual_before, visual_after, strict=True):
        np.testing.assert_array_equal(after, before)
    assert not np.allclose(out_proj_before, np.asarray(ref_model.out_proj.kernel[...]))

    # 2. Stage 1/2 LM cross-entropy training on WeDetectRefGrounding.
    grounding_model = WeDetectRefGrounding(ref_cfg, rngs=nnx.Rngs(13))
    grounding_cfg = TrainingConfig(
        mode=TrainingMode.REF_GROUNDING,
        optimizer=OptimizerConfig(lr=3e-3, weight_decay=0.01, freeze_vision=True),
        scheduler=SchedulerConfig(schedule=LRScheduleType.CONSTANT, warmup_steps=0),
        num_steps=6,
    )
    grounding_opt = nnx.Optimizer(
        grounding_model, build_optimizer(grounding_model, grounding_cfg), wrt=nnx.Param
    )
    grounding_losses: list[float] = []
    for _ in range(6):
        g_metrics, _ = wedetect_ref_grounding_train_step(
            grounding_model,
            grounding_opt,
            None,
            ref_batch["input_ids"],
            ref_batch["labels"],
            pixel_values=ref_batch["pixel_values"],
            image_grid_thw=ref_batch["image_grid_thw"],
            bboxes=ref_batch["bboxes"],
            ori_shapes=ref_batch["ori_shapes"],
            attention_mask=ref_batch["attention_mask"],
            ema_decay=0.0,
        )
        assert bool(jnp.isfinite(g_metrics.total_loss))
        assert float(g_metrics.num_valid) > 0.0
        grounding_losses.append(float(g_metrics.total_loss))
    assert grounding_losses[-1] < grounding_losses[0]


def test_ema_functional_update_and_apply() -> None:
    model = build_wedetect_uni("micro-uni", num_prompts=4, rngs=nnx.Rngs(0))
    ema = init_ema(model)
    assert int(np.asarray(ema.step)) == 0
    orig_prompts = np.asarray(model.embeddings[...]).copy()

    new_prompts = orig_prompts + 2.0
    model.embeddings[...] = jnp.asarray(new_prompts)
    np.testing.assert_allclose(np.asarray(ema.state["embeddings"][...]), orig_prompts, atol=1e-6)

    next_ema = update_ema(ema, model, decay=0.75)
    assert int(np.asarray(next_ema.step)) == 1
    expected = 0.75 * orig_prompts + 0.25 * new_prompts
    np.testing.assert_allclose(
        np.asarray(next_ema.state["embeddings"][...]),
        expected,
        atol=1e-5,
    )

    cloned = ema_model(model, next_ema)
    np.testing.assert_allclose(np.asarray(cloned.embeddings[...]), expected, atol=1e-5)
    np.testing.assert_allclose(np.asarray(model.embeddings[...]), new_prompts, atol=1e-5)

    apply_ema(model, next_ema)
    np.testing.assert_allclose(np.asarray(model.embeddings[...]), expected, atol=1e-5)


@pytest.mark.parametrize("use_ocdbt", [True, False])
def test_orbax_v1_and_grain_checkpoint_save_and_exact_resume_parity(
    tmp_path: Path,
    use_ocdbt: bool,
    shared_training_runtime: tuple[
        DataParallelMesh, WeDetect, Any, OptimizerConfig, SchedulerConfig
    ],
) -> None:
    shared_mesh, base_model, shared_tx, opt_cfg, sched = shared_training_runtime
    source = SyntheticDetectionDataSource(
        num_samples=12,
        image_size=(64, 64),
        num_classes=4,
        min_boxes=1,
        max_boxes=3,
        seed=5,
        multi_granularity=False,
    )
    # Match max_num_boxes=4 with earlier tests so XLA reuses the compiled training executable.
    aug = DetectionAugmentConfig(image_size=(64, 64), max_num_boxes=4, enable_augment=False)
    data_cfg = DetectionDatasetConfig(
        batch_size=2,
        seed=9,
        shuffle=True,
        num_epochs=None,
        augment=aug,
        num_threads=0,
        prefetch_buffer_size=0,
    )
    ckpt_dir = tmp_path / f"orbax_ckpts_ocdbt_{use_ocdbt}"
    trace_dir = tmp_path / f"xprof_trace_{use_ocdbt}"
    text_embeddings = jnp.asarray(np.eye(4, 32, dtype=np.float32), dtype=jnp.float32)

    def _make_cfg(num_steps: int, *, directory: Path, resume: bool) -> TrainingConfig:
        return TrainingConfig(
            mode=TrainingMode.OPEN_VOCAB,
            optimizer=opt_cfg,
            scheduler=sched,
            checkpoint=CheckpointConfig(
                directory=directory,
                save_interval_steps=2,
                max_to_keep=2,
                enable_async=False,
                resume=resume,
                use_ocdbt=use_ocdbt,
            ),
            num_steps=num_steps,
            eval_interval_steps=2 if num_steps == 2 else 0,
            eval_max_batches=1,
            seed=19,
            ema_enabled=True,
            ema_decay=0.95,
        )

    # 1. Train for 2 steps and save composite Orbax v1 + Grain checkpoint.
    model_a = _clone_wedetect_with_seed(base_model, seed=19)
    val_iter = build_detection_dataset(
        DetectionDatasetConfig(
            batch_size=2,
            seed=9,
            shuffle=False,
            num_epochs=1,
            augment=aug,
            num_threads=0,
            prefetch_buffer_size=0,
        ),
        source=source,
    )
    cfg_2 = _make_cfg(2, directory=ckpt_dir, resume=True)
    res_a = WeDetectTrainer(
        model_a,
        cfg_2,
        sharding=shared_mesh,
        optimizer=nnx.Optimizer(model_a, shared_tx, wrt=nnx.Param),
    ).train(
        build_detection_dataset(data_cfg, source=source),
        text_embeddings=text_embeddings,
        val_data=val_iter,
        trace_dir=trace_dir if not use_ocdbt else None,
    )
    assert res_a.final_step == 2
    assert res_a.last_checkpoint_step == 2
    assert len(res_a.loss_history) == 2
    assert len(res_a.eval_history) == 1

    if not use_ocdbt:
        trace_files = [p for p in trace_dir.rglob("*") if p.is_file()]
        assert trace_files, f"Expected XProf trace files under {trace_dir}"

    # 2. Restore into a completely fresh state + Grain iterator and verify bit-exact parity.
    fresh_model = _clone_wedetect_with_seed(base_model, seed=999)
    fresh_opt = nnx.Optimizer(fresh_model, shared_tx, wrt=nnx.Param)
    fresh_state = TrainState(
        model=fresh_model,
        optimizer=fresh_opt,
        ema_state=init_ema(fresh_model),
        step=0,
        rng_key=jax.random.key(999),
    )
    fresh_iter = build_detection_dataset(data_cfg, source=source)
    assert isinstance(GrainIteratorCheckpointable(fresh_iter), ocp_v1.StatefulCheckpointable)
    ref_iter = build_detection_dataset(data_cfg, source=source)
    for _ in range(2):
        next(ref_iter)

    with TrainingCheckpointer(cfg_2.checkpoint) as ckpt:
        restored_step = ckpt.restore(fresh_state, data_iter=fresh_iter)

    assert restored_step == 2
    assert fresh_state.step == 2
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(fresh_state.rng_key)),
        np.asarray(jax.random.key_data(res_a.train_state.rng_key)),
    )

    def _to_np(leaf: jax.Array) -> np.ndarray:
        if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return np.asarray(jax.random.key_data(leaf))
        return np.asarray(leaf)

    for expected, actual in zip(
        jax.tree.leaves(nnx.state(res_a.train_state.model)),
        jax.tree.leaves(nnx.state(fresh_state.model)),
        strict=True,
    ):
        np.testing.assert_array_equal(_to_np(actual), _to_np(expected))
    for expected, actual in zip(
        jax.tree.leaves(nnx.state(res_a.train_state.optimizer)),
        jax.tree.leaves(nnx.state(fresh_state.optimizer)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert res_a.train_state.ema_state is not None
    assert fresh_state.ema_state is not None
    assert int(np.asarray(fresh_state.ema_state.step)) == int(
        np.asarray(res_a.train_state.ema_state.step)
    )
    for expected, actual in zip(
        jax.tree.leaves(res_a.train_state.ema_state.state),
        jax.tree.leaves(fresh_state.ema_state.state),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    expected_batch = next(ref_iter)
    actual_batch = next(fresh_iter)
    for key in ("image", "gt_bboxes", "gt_labels", "gt_mask"):
        np.testing.assert_array_equal(actual_batch[key], expected_batch[key])

    # 3. Resume trainer from step 2 -> 4 and verify exact parity vs uninterrupted 4-step run.
    resumed_model = _clone_wedetect_with_seed(base_model, seed=777)
    resumed_res = WeDetectTrainer(
        resumed_model,
        _make_cfg(4, directory=ckpt_dir, resume=True),
        sharding=shared_mesh,
        optimizer=nnx.Optimizer(resumed_model, shared_tx, wrt=nnx.Param),
    ).train(
        build_detection_dataset(data_cfg, source=source),
        text_embeddings=text_embeddings,
    )
    assert [s for s, _ in resumed_res.loss_history] == [3, 4]

    if not use_ocdbt:
        unint_model = _clone_wedetect_with_seed(base_model, seed=19)
        unint_res = WeDetectTrainer(
            unint_model,
            _make_cfg(4, directory=tmp_path / "uninterrupted", resume=False),
            sharding=shared_mesh,
            optimizer=nnx.Optimizer(unint_model, shared_tx, wrt=nnx.Param),
        ).train(
            build_detection_dataset(data_cfg, source=source),
            text_embeddings=text_embeddings,
        )
        np.testing.assert_allclose(
            [v for _, v in resumed_res.loss_history],
            [v for _, v in unint_res.loss_history[2:]],
            rtol=1e-5,
            atol=1e-5,
        )
        # Default GPU cuDNN conv-backward kernels use non-deterministic atomicAdd (~5e-5
        # AdamW parameter jitter across steps unless --xla_gpu_deterministic_ops=true).
        param_tol = 1e-4 if jax.default_backend() == "gpu" else 1e-5
        for expected, actual in zip(
            jax.tree.leaves(nnx.state(unint_res.train_state.model, nnx.Param)),
            jax.tree.leaves(nnx.state(resumed_res.train_state.model, nnx.Param)),
            strict=True,
        ):
            np.testing.assert_allclose(
                np.asarray(actual), np.asarray(expected), rtol=param_tol, atol=param_tol
            )
