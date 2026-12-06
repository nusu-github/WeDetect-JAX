"""Pure, sans-I/O Optax builders and donated JIT train/eval steps for WeDetect-JAX.

All training steps follow ``J-SANS-IO-STEP``: pure JAX array computations with buffer
donation (``donate_argnames``) and automatic ``AxisType.Explicit`` SPMD support via
``jax.sharding.auto_axes``, cleanly decoupled from Grain/Orbax/logging I/O.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

from wedetect_jax.losses import (
    DetectionLossBreakdown,
    DetectionLossConfig,
    lm_cross_entropy_loss,
    sigmoid_focal_loss,
    wedetect_detection_loss,
)
from wedetect_jax.models import WeDetect, WeDetectTrainOutput, WeDetectUni
from wedetect_jax.training._config import (
    LRScheduleType,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
)
from wedetect_jax.training._ema import EMAState, update_ema

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from wedetect_jax.ref import WeDetectRef, WeDetectRefGrounding

_DEFAULT_LOSS_CONFIG = DetectionLossConfig()


def _explicit_mesh_for(arr: jax.Array) -> AbstractMesh | None:
    """Return ``arr``'s ``AbstractMesh`` if any axis uses ``AxisType.Explicit``."""
    sharding = jax.typeof(arr).sharding
    mesh = getattr(sharding, "mesh", None)
    if mesh is not None and any(axis_type is AxisType.Explicit for axis_type in mesh.axis_types):
        return mesh
    return None


def _run_auto_axes[TIn, TOut](
    fn: Callable[[TIn], TOut],
    arg: TIn,
    *,
    out_sharding: Any,
) -> TOut:
    """Invoke ``jax.sharding.auto_axes`` with a typed callable wrapper."""
    wrapped = cast("Callable[[TIn], TOut]", jax.sharding.auto_axes(fn, out_sharding=out_sharding))
    return wrapped(arg)


def build_lr_schedule(
    scheduler: SchedulerConfig,
    *,
    lr: float,
    total_steps: int,
    lr_mult: float = 1.0,
) -> optax.Schedule:
    """Build an Optax warmup + linear/cosine/constant learning-rate schedule.

    Matches upstream WeDetect ``LinearLR`` warmup (``warmup_start_factor -> 1.0``)
    followed by linear or cosine decay down to ``min_lr_ratio * peak_lr``.
    """
    peak_lr = float(lr) * float(lr_mult)
    total = max(1, scheduler.total_steps if scheduler.total_steps is not None else total_steps)
    warmup = min(scheduler.warmup_steps, max(0, total - 1))
    init_lr = peak_lr * scheduler.warmup_start_factor
    end_lr = peak_lr * scheduler.min_lr_ratio
    decay_steps = max(1, total - warmup)

    if scheduler.schedule is LRScheduleType.CONSTANT:
        decay_sched: optax.Schedule = optax.constant_schedule(peak_lr)
    elif scheduler.schedule is LRScheduleType.COSINE:
        decay_sched = optax.cosine_decay_schedule(
            init_value=peak_lr,
            decay_steps=decay_steps,
            alpha=scheduler.min_lr_ratio,
        )
    else:
        # Upstream WeDetect default: smooth linear decay from peak_lr -> end_lr.
        decay_sched = optax.linear_schedule(
            init_value=peak_lr,
            end_value=end_lr,
            transition_steps=decay_steps,
        )

    if warmup > 0:
        warmup_sched = optax.linear_schedule(
            init_value=init_lr,
            end_value=peak_lr,
            transition_steps=warmup,
        )
        return optax.join_schedules(schedules=[warmup_sched, decay_sched], boundaries=[warmup])
    return decay_sched


def _extract_path_parts(path: tuple[Any, ...]) -> tuple[str, ...]:
    """Normalize a JAX PyTree key path into clean lowercase-friendly attribute strings."""
    parts: list[str] = []
    for elem in path:
        if hasattr(elem, "key"):
            parts.append(str(elem.key))
        elif hasattr(elem, "name"):
            name = str(elem.name)
            if name != "value":
                parts.append(name)
        elif hasattr(elem, "idx"):
            parts.append(str(elem.idx))
        else:
            parts.append(str(elem))
    return tuple(parts)


def _is_no_decay_param(parts: tuple[str, ...], leaf: Any, opt_cfg: OptimizerConfig) -> bool:
    """Return ``True`` for ``logit_scale``, biases, norms, and ``<= 1D`` parameters."""
    if not opt_cfg.exclude_weight_decay_1d:
        return False
    ndim = getattr(leaf, "ndim", 2)
    if ndim <= 1:
        return True
    if "logit_scale" in parts or "bias" in parts:
        return True
    return any("norm" in segment.lower() for segment in parts)


def _classify_param_leaf(path: tuple[Any, ...], leaf: Any, opt_cfg: OptimizerConfig) -> str:
    """Assign each NNX parameter leaf to its ``optax.multi_transform`` group label."""
    parts = _extract_path_parts(path)
    root = parts[0] if parts else ""

    # 1. Determine LR multiplier group and freezing policy by module hierarchy.
    group: str
    if root == "image_model":
        if opt_cfg.freeze_backbone or opt_cfg.freeze_vision:
            return "frozen"
        group = "default"
    elif root in {"neck", "bbox_head"}:
        if opt_cfg.freeze_vision:
            return "frozen"
        group = "default"
    elif root == "text_model" or "text_model" in parts:
        if opt_cfg.freeze_text:
            return "frozen"
        group = "text"
    elif root == "embeddings":
        # WeDetect-Uni learnable prompt bank stays trainable during prompt tuning.
        group = "default"
    elif "visual" in parts:
        if opt_cfg.freeze_vision or opt_cfg.freeze_backbone:
            return "frozen"
        group = "vision"
    elif "language_model" in parts:
        if opt_cfg.freeze_text:
            return "frozen"
        group = "default"
    elif "out_proj" in parts:
        group = "out_proj"
    else:
        group = "default"

    suffix = "no_decay" if _is_no_decay_param(parts, leaf, opt_cfg) else "decay"
    return f"{group}_{suffix}"


def inspect_param_groups(
    model: nnx.Module,
    config: TrainingConfig | OptimizerConfig,
) -> dict[str, list[str]]:
    """Return parameter path strings grouped by their ``optax.multi_transform`` labels.

    Useful for verifying freezing and LR-multiplier assignments before training.
    """
    opt_cfg = config.optimizer if isinstance(config, TrainingConfig) else config
    params = nnx.state(model, nnx.Param)
    grouped: dict[str, list[str]] = {}

    def _visit(path: tuple[Any, ...], leaf: Any) -> None:
        label = _classify_param_leaf(path, leaf, opt_cfg)
        key = ".".join(_extract_path_parts(path))
        grouped.setdefault(label, []).append(key)

    jax.tree_util.tree_map_with_path(_visit, params)
    return grouped


def build_optimizer(
    model: nnx.Module,
    config: TrainingConfig | OptimizerConfig,
    *,
    scheduler: SchedulerConfig | None = None,
    total_steps: int | None = None,
) -> optax.GradientTransformation:
    """Build the declarative Optax transformation for WeDetect / WeDetect-Uni / WeDetect-Ref.

    Combines:
    - Parameter freezing via ``optax.set_to_zero()`` (applied before global-norm clipping so
      frozen gradients never inflate the clipping norm).
    - Global gradient norm clipping via ``optax.clip_by_global_norm``.
    - Per-group AdamW via ``optax.multi_transform`` with upstream LR multipliers
      (``text_lr_mult=0.01``, ``vision_lr_mult=0.1``, ``out_proj_lr_mult=10.0``) and zero
      weight decay on ``logit_scale``, biases, norm scales, and ``<= 1D`` parameters.
    - Micro-batch gradient accumulation via ``optax.MultiSteps`` when ``grad_accum_steps > 1``.

    Args:
        model: Target Flax NNX module (validated as ``nnx.Module``).
        config: Either a full :class:`TrainingConfig` or an :class:`OptimizerConfig`.
        scheduler: Optional :class:`SchedulerConfig` override when ``config`` is
            :class:`OptimizerConfig`.
        total_steps: Optional optimization step count override.

    Returns:
        Configured :class:`optax.GradientTransformation`.
    """
    if not isinstance(model, nnx.Module):
        msg = f"model must be a flax.nnx.Module, got {type(model).__name__}."
        raise TypeError(msg)

    if isinstance(config, TrainingConfig):
        opt_cfg = config.optimizer
        sched_cfg = scheduler if scheduler is not None else config.scheduler
        resolved_steps = total_steps if total_steps is not None else config.num_steps
    else:
        opt_cfg = config
        sched_cfg = scheduler if scheduler is not None else SchedulerConfig(warmup_steps=0)
        resolved_steps = (
            total_steps
            if total_steps is not None
            else (sched_cfg.total_steps if sched_cfg.total_steps is not None else 1000)
        )

    effective_steps = max(1, resolved_steps // opt_cfg.grad_accum_steps)
    lr_mults = {
        "default": 1.0,
        "text": opt_cfg.text_lr_mult,
        "vision": opt_cfg.vision_lr_mult,
        "out_proj": opt_cfg.out_proj_lr_mult,
    }

    group_transforms: dict[Hashable, optax.GradientTransformation] = {
        "frozen": optax.set_to_zero(),
    }
    for group_name, mult in lr_mults.items():
        group_sched = build_lr_schedule(
            sched_cfg,
            lr=opt_cfg.lr,
            total_steps=effective_steps,
            lr_mult=mult,
        )
        group_transforms[f"{group_name}_decay"] = optax.adamw(
            learning_rate=group_sched,
            b1=opt_cfg.b1,
            b2=opt_cfg.b2,
            eps=opt_cfg.eps,
            weight_decay=opt_cfg.weight_decay,
        )
        group_transforms[f"{group_name}_no_decay"] = optax.adamw(
            learning_rate=group_sched,
            b1=opt_cfg.b1,
            b2=opt_cfg.b2,
            eps=opt_cfg.eps,
            weight_decay=0.0,
        )

    def _label_active_or_frozen(params: Any) -> Any:
        return jax.tree_util.tree_map_with_path(
            lambda p, leaf: (
                "frozen" if _classify_param_leaf(p, leaf, opt_cfg) == "frozen" else "active"
            ),
            params,
        )

    def _label_full(params: Any) -> Any:
        return jax.tree_util.tree_map_with_path(
            lambda p, leaf: _classify_param_leaf(p, leaf, opt_cfg),
            params,
        )

    # Prune multi_transform branches to labels actually present in `model` so XLA
    # does not trace empty AdamW subgraphs for unused towers (e.g. Ref groups on WeDetect).
    present_labels: set[str] = set(jax.tree.leaves(_label_full(nnx.state(model, nnx.Param))))
    active_group_transforms: dict[Hashable, optax.GradientTransformation] = {
        k: v for k, v in group_transforms.items() if k in present_labels
    }
    if not active_group_transforms:
        active_group_transforms["frozen"] = optax.set_to_zero()

    transforms: list[optax.GradientTransformation] = []
    if "frozen" in present_labels:
        transforms.append(
            optax.multi_transform(
                {"frozen": optax.set_to_zero(), "active": optax.identity()},
                _label_active_or_frozen,
            )
        )
    if opt_cfg.grad_clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(opt_cfg.grad_clip_norm))
    transforms.append(optax.multi_transform(active_group_transforms, _label_full))

    tx: optax.GradientTransformation = optax.chain(*transforms)
    if opt_cfg.grad_accum_steps > 1:
        return optax.MultiSteps(
            tx, every_k_schedule=opt_cfg.grad_accum_steps
        ).gradient_transformation()
    return tx


class TrainStepMetrics(NamedTuple):
    """Scalar metrics returned by detection and proposal training steps.

    Attributes:
        total_loss: Combined BCE + CIoU + DFL scalar loss.
        loss_cls: Weighted classification BCE loss.
        loss_bbox: Weighted box CIoU loss.
        loss_dfl: Weighted Distribution Focal Loss.
        num_positives: Total number of task-aligned positive anchors in the batch.
        grad_norm: Global L2 gradient norm prior to clipping.
        ema_decay: Scalar EMA decay applied during this step.
    """

    total_loss: jax.Array
    loss_cls: jax.Array
    loss_bbox: jax.Array
    loss_dfl: jax.Array
    num_positives: jax.Array
    grad_norm: jax.Array
    ema_decay: jax.Array


class RefTrainStepMetrics(NamedTuple):
    """Scalar metrics returned by WeDetect-Ref Stage 1/2/3 training steps.

    Attributes:
        total_loss: Scalar focal loss (Stage 3) or masked LM cross-entropy (Stage 1/2).
        grad_norm: Global L2 gradient norm prior to clipping.
        ema_decay: Scalar EMA decay applied during this step.
        num_valid: Count of valid supervised proposals (Stage 3) or tokens (Stage 1/2).
    """

    total_loss: jax.Array
    grad_norm: jax.Array
    ema_decay: jax.Array
    num_valid: jax.Array


def _flatten_train_outputs(
    out: WeDetectTrainOutput,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Flatten per-level ``WeDetectTrainOutput`` tuples into ``(B, N, ...)`` loss inputs."""
    cls_flat = jnp.concatenate(
        [lvl.reshape(lvl.shape[0], -1, lvl.shape[-1]) for lvl in out.cls_scores],
        axis=1,
    )
    box_flat = jnp.concatenate(
        [lvl.reshape(lvl.shape[0], -1, 4) for lvl in out.bbox_preds],
        axis=1,
    )
    dist_flat = jnp.concatenate(list(out.bbox_dist_preds), axis=1)
    return cls_flat, box_flat, dist_flat


def _gather_object_proposal_logits(
    logits: jax.Array,
    input_ids: jax.Array,
    *,
    object_token_id: int,
    num_proposals: int,
) -> tuple[jax.Array, jax.Array]:
    """Statically gather the first ``num_proposals`` ``<object>`` token logits per sample.

    Uses strictly decreasing position keys with ``jax.lax.top_k`` so gathered proposals
    preserve exact left-to-right token order with zero dynamic shapes inside ``@jax.jit``.

    Args:
        logits: Per-token logits of shape ``(B, S, 1)`` or ``(B, S)``.
        input_ids: Token IDs of shape ``(B, S)``.
        object_token_id: Special ``<object>`` placeholder token ID.
        num_proposals: Static proposal count ``M``.

    Returns:
        Tuple ``(proposal_logits [B, M], valid_slots [B, M])``.
    """
    logits_bs = logits[..., 0] if logits.ndim == 3 else logits
    seq_len = input_ids.shape[1]
    obj_mask = input_ids == object_token_id
    # Larger key for earlier positions guarantees top_k returns indices in left-to-right order.
    desc_keys = jnp.arange(seq_len, 0, -1, dtype=jnp.int32)[None, :]
    masked_keys = jnp.where(obj_mask, desc_keys, jnp.int32(0))
    top_vals, top_indices = jax.lax.top_k(masked_keys, num_proposals)
    gathered = jnp.take_along_axis(logits_bs, top_indices, axis=1)
    valid_slots = top_vals > 0
    return gathered, valid_slots


@nnx.jit(
    donate_argnames=("model", "optimizer", "ema_state"),
    static_argnames=("loss_config", "normalize_text"),
)
def wedetect_train_step(
    model: WeDetect,
    optimizer: nnx.Optimizer[WeDetect],
    ema_state: EMAState | None,
    images: jax.Array,
    gt_bboxes: jax.Array,
    gt_labels: jax.Array,
    gt_mask: jax.Array,
    *,
    text_embeddings: jax.Array | None = None,
    text_input_ids: jax.Array | None = None,
    text_attention_mask: jax.Array | None = None,
    loss_config: DetectionLossConfig = _DEFAULT_LOSS_CONFIG,
    ema_decay: float | jax.Array = 0.999,
    normalize_text: bool = True,
) -> tuple[TrainStepMetrics, EMAState | None]:
    """Execute one donated, JIT-compiled ``WeDetect`` training step.

    Supports all three detection training modes:
    - Open-vocabulary with live ``text_model``: pass ``text_input_ids`` (and optional
      ``text_attention_mask``) so gradients flow through both vision and language towers.
    - Open-vocabulary with precomputed embeddings: pass ``text_embeddings`` ``(K, C)`` or
      ``(B, K, C)``.
    - Closed-set reparameterized ``WeDetect`` (``RepBNContrastiveHead``): leave both
      ``text_embeddings`` and ``text_input_ids`` as ``None``.

    Args:
        model: Live :class:`WeDetect` module updated in-place.
        optimizer: Flax ``nnx.Optimizer`` updated in-place.
        ema_state: Optional shadow :class:`EMAState` (donated; use returned state).
        images: RGB NHWC batch ``(B, H, W, 3)`` scaled to ``[0, 1]``.
        gt_bboxes: Padded ground-truth ``xyxy`` boxes ``(B, M, 4)``.
        gt_labels: Padded ground-truth class indices ``(B, M)``.
        gt_mask: Valid ground-truth boolean/float mask ``(B, M)``.
        text_embeddings: Optional precomputed class embeddings ``(K, C)`` or ``(B, K, C)``.
        text_input_ids: Optional tokenized class prompt IDs ``(K, L)`` for live text encoding.
        text_attention_mask: Optional attention mask ``(K, L)`` for ``text_input_ids``.
        loss_config: Static frozen :class:`DetectionLossConfig`.
        ema_decay: Scalar EMA decay rate for this step.
        normalize_text: Whether to L2-normalize class embeddings inside the contrastive head.

    Returns:
        Tuple ``(metrics, next_ema_state)``.
    """
    explicit_mesh = _explicit_mesh_for(images)
    model_graphdef, model_state = nnx.split(model)
    opt_graphdef, opt_state = nnx.split(optimizer)

    def _run_step(
        args: tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
            float | jax.Array,
        ],
    ) -> tuple[
        nnx.State,
        nnx.State,
        EMAState | None,
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        (
            cur_model_state,
            cur_opt_state,
            cur_ema_state,
            batch_images,
            batch_gt_bboxes,
            batch_gt_labels,
            batch_gt_mask,
            txt_embeds,
            txt_ids,
            txt_mask,
            decay,
        ) = args
        mod = nnx.merge(model_graphdef, cur_model_state)
        opt = nnx.merge(opt_graphdef, cur_opt_state)

        def _loss_fn(m: WeDetect) -> tuple[jax.Array, DetectionLossBreakdown]:
            resolved_text = (
                m.encode_text(txt_ids, txt_mask, train=True, normalize=normalize_text)
                if txt_ids is not None
                else txt_embeds
            )
            out = m.forward_train(
                batch_images,
                resolved_text,
                train=True,
                normalize_text=normalize_text,
            )
            cls_flat, box_flat, dist_flat = _flatten_train_outputs(out)
            breakdown = wedetect_detection_loss(
                cls_scores=cls_flat,
                bbox_preds=box_flat,
                bbox_dist_preds=dist_flat,
                gt_bboxes=batch_gt_bboxes,
                gt_labels=batch_gt_labels,
                gt_mask=batch_gt_mask,
                priors=out.priors,
                strides=out.strides,
                config=loss_config,
                bbox_preds_are_distances=True,
            )
            return breakdown.total_loss, breakdown

        (_, breakdown), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
        grad_norm = optax.tree.norm(grads)
        opt.update(mod, grads)

        decay_arr = jnp.asarray(decay, dtype=jnp.float32)
        next_ema = update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
        raw_metrics = (
            breakdown.total_loss,
            breakdown.loss_cls,
            breakdown.loss_bbox,
            breakdown.loss_dfl,
            breakdown.num_positives,
            grad_norm,
            decay_arr,
        )
        return nnx.state(mod), nnx.state(opt), next_ema, raw_metrics

    packed_args = (
        model_state,
        opt_state,
        ema_state,
        images,
        gt_bboxes,
        gt_labels,
        gt_mask,
        text_embeddings,
        text_input_ids,
        text_attention_mask,
        ema_decay,
    )
    if explicit_mesh is not None:
        replicated = NamedSharding(explicit_mesh, PartitionSpec())
        out_sharding = (
            jax.tree.map(lambda _: replicated, model_state),
            jax.tree.map(lambda _: replicated, opt_state),
            jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
            (replicated,) * 7,
        )
        with jax.sharding.use_abstract_mesh(explicit_mesh):
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                _run_step,
                packed_args,
                out_sharding=out_sharding,
            )
    else:
        new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

    nnx.update(model, new_model_state)
    nnx.update(optimizer, new_opt_state)
    return TrainStepMetrics(*raw_metrics), next_ema


@nnx.jit(
    donate_argnames=("model", "optimizer", "ema_state"),
    static_argnames=("loss_config", "normalize_prompts", "class_agnostic", "train_bn"),
)
def wedetect_uni_train_step(
    model: WeDetectUni,
    optimizer: nnx.Optimizer[WeDetectUni],
    ema_state: EMAState | None,
    images: jax.Array,
    gt_bboxes: jax.Array,
    gt_mask: jax.Array,
    *,
    gt_labels: jax.Array | None = None,
    loss_config: DetectionLossConfig = _DEFAULT_LOSS_CONFIG,
    ema_decay: float | jax.Array = 0.999,
    normalize_prompts: bool = True,
    class_agnostic: bool = True,
    train_bn: bool = True,
) -> tuple[TrainStepMetrics, EMAState | None]:
    """Execute one donated, JIT-compiled ``WeDetectUni`` proposal training step.

    Trains either the learnable objectness ``embeddings`` alone (when ``freeze_vision=True``)
    or jointly with the neck/head/backbone against class-agnostic GT targets (all object labels
    mapped to prompt ``0`` when ``class_agnostic=True``).
    """
    explicit_mesh = _explicit_mesh_for(images)
    model_graphdef, model_state = nnx.split(model)
    opt_graphdef, opt_state = nnx.split(optimizer)

    def _run_step(
        args: tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array | None,
            float | jax.Array,
        ],
    ) -> tuple[
        nnx.State,
        nnx.State,
        EMAState | None,
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        (
            cur_model_state,
            cur_opt_state,
            cur_ema_state,
            batch_images,
            batch_gt_bboxes,
            batch_gt_mask,
            batch_gt_labels,
            decay,
        ) = args
        mod = nnx.merge(model_graphdef, cur_model_state)
        opt = nnx.merge(opt_graphdef, cur_opt_state)

        effective_labels = (
            jnp.zeros(batch_gt_bboxes.shape[:2], dtype=jnp.int32)
            if (class_agnostic or batch_gt_labels is None)
            else batch_gt_labels
        )

        def _loss_fn(m: WeDetectUni) -> tuple[jax.Array, DetectionLossBreakdown]:
            out = m.forward_train(
                batch_images,
                train=train_bn,
                normalize_prompts=normalize_prompts,
            )
            cls_flat, box_flat, dist_flat = _flatten_train_outputs(out)
            breakdown = wedetect_detection_loss(
                cls_scores=cls_flat,
                bbox_preds=box_flat,
                bbox_dist_preds=dist_flat,
                gt_bboxes=batch_gt_bboxes,
                gt_labels=effective_labels,
                gt_mask=batch_gt_mask,
                priors=out.priors,
                strides=out.strides,
                config=loss_config,
                bbox_preds_are_distances=True,
            )
            return breakdown.total_loss, breakdown

        (_, breakdown), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
        grad_norm = optax.tree.norm(grads)
        opt.update(mod, grads)

        decay_arr = jnp.asarray(decay, dtype=jnp.float32)
        next_ema = update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
        raw_metrics = (
            breakdown.total_loss,
            breakdown.loss_cls,
            breakdown.loss_bbox,
            breakdown.loss_dfl,
            breakdown.num_positives,
            grad_norm,
            decay_arr,
        )
        return nnx.state(mod), nnx.state(opt), next_ema, raw_metrics

    packed_args = (
        model_state,
        opt_state,
        ema_state,
        images,
        gt_bboxes,
        gt_mask,
        gt_labels,
        ema_decay,
    )
    if explicit_mesh is not None:
        replicated = NamedSharding(explicit_mesh, PartitionSpec())
        out_sharding = (
            jax.tree.map(lambda _: replicated, model_state),
            jax.tree.map(lambda _: replicated, opt_state),
            jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
            (replicated,) * 7,
        )
        with jax.sharding.use_abstract_mesh(explicit_mesh):
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                _run_step,
                packed_args,
                out_sharding=out_sharding,
            )
    else:
        new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

    nnx.update(model, new_model_state)
    nnx.update(optimizer, new_opt_state)
    return TrainStepMetrics(*raw_metrics), next_ema


@nnx.jit(
    donate_argnames=("model", "optimizer", "ema_state"),
    static_argnames=("image_grid_thw", "focal_alpha", "focal_gamma"),
)
def wedetect_ref_train_step(
    model: WeDetectRef,
    optimizer: nnx.Optimizer[WeDetectRef],
    ema_state: EMAState | None,
    input_ids: jax.Array,
    pixel_values: jax.Array,
    bboxes: jax.Array,
    proposal_targets: jax.Array,
    *,
    image_grid_thw: tuple[int, int, int],
    proposal_mask: jax.Array | None = None,
    ori_shapes: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    position_ids: jax.Array | None = None,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    ema_decay: float | jax.Array = 0.999,
) -> tuple[RefTrainStepMetrics, EMAState | None]:
    """Execute one donated, JIT-compiled Stage 3 referring focal-loss step on ``WeDetectRef``.

    Gathers ``out_proj`` logits at ``<object>`` placeholder positions using static-shape
    ``top_k`` indexing and optimizes soft-IoU :func:`sigmoid_focal_loss`.
    """
    explicit_mesh = _explicit_mesh_for(input_ids)
    model_graphdef, model_state = nnx.split(model)
    opt_graphdef, opt_state = nnx.split(optimizer)
    object_token_id = model.config.object_token_id
    num_proposals = bboxes.shape[1]

    def _run_step(
        args: tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
            float | jax.Array,
        ],
    ) -> tuple[
        nnx.State,
        nnx.State,
        EMAState | None,
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        (
            cur_model_state,
            cur_opt_state,
            cur_ema_state,
            batch_ids,
            batch_pix,
            batch_boxes,
            batch_targets,
            batch_prop_mask,
            batch_ori,
            batch_attn_mask,
            batch_pos_ids,
            decay,
        ) = args
        mod = nnx.merge(model_graphdef, cur_model_state)
        opt = nnx.merge(opt_graphdef, cur_opt_state)
        packed_pix = (
            batch_pix.reshape(-1, batch_pix.shape[-1]) if batch_pix.ndim == 3 else batch_pix
        )

        def _loss_fn(m: WeDetectRef) -> tuple[jax.Array, jax.Array]:
            out = m(
                batch_ids,
                pixel_values=packed_pix,
                image_grid_thw=image_grid_thw,
                bboxes=batch_boxes,
                ori_shapes=batch_ori,
                attention_mask=batch_attn_mask,
                position_ids=batch_pos_ids,
            )
            prop_logits, valid_slots = _gather_object_proposal_logits(
                out.logits,
                batch_ids,
                object_token_id=object_token_id,
                num_proposals=num_proposals,
            )
            eff_mask = (
                valid_slots if batch_prop_mask is None else (valid_slots & (batch_prop_mask > 0))
            )
            loss = sigmoid_focal_loss(
                prop_logits,
                batch_targets,
                alpha=focal_alpha,
                gamma=focal_gamma,
                mask=eff_mask,
            )
            num_valid = jnp.sum(eff_mask.astype(jnp.float32))
            return loss, num_valid

        (loss, num_valid), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
        grad_norm = optax.tree.norm(grads)
        opt.update(mod, grads)

        decay_arr = jnp.asarray(decay, dtype=jnp.float32)
        next_ema = update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
        return nnx.state(mod), nnx.state(opt), next_ema, (loss, grad_norm, decay_arr, num_valid)

    packed_args = (
        model_state,
        opt_state,
        ema_state,
        input_ids,
        pixel_values,
        bboxes,
        proposal_targets,
        proposal_mask,
        ori_shapes,
        attention_mask,
        position_ids,
        ema_decay,
    )
    if explicit_mesh is not None:
        replicated = NamedSharding(explicit_mesh, PartitionSpec())
        out_sharding = (
            jax.tree.map(lambda _: replicated, model_state),
            jax.tree.map(lambda _: replicated, opt_state),
            jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
            (replicated,) * 4,
        )
        with jax.sharding.use_abstract_mesh(explicit_mesh):
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                _run_step,
                packed_args,
                out_sharding=out_sharding,
            )
    else:
        new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

    nnx.update(model, new_model_state)
    nnx.update(optimizer, new_opt_state)
    return RefTrainStepMetrics(*raw_metrics), next_ema


@nnx.jit(
    donate_argnames=("model", "optimizer", "ema_state"),
    static_argnames=("image_grid_thw", "ignore_index", "shift_labels"),
)
def wedetect_ref_grounding_train_step(
    model: WeDetectRefGrounding,
    optimizer: nnx.Optimizer[WeDetectRefGrounding],
    ema_state: EMAState | None,
    input_ids: jax.Array,
    labels: jax.Array,
    *,
    pixel_values: jax.Array | None = None,
    image_grid_thw: tuple[int, int, int] | None = None,
    bboxes: jax.Array | None = None,
    ori_shapes: jax.Array | None = None,
    attention_mask: jax.Array | None = None,
    position_ids: jax.Array | None = None,
    ignore_index: int = -100,
    shift_labels: bool = True,
    ema_decay: float | jax.Array = 0.999,
) -> tuple[RefTrainStepMetrics, EMAState | None]:
    """Execute one donated, JIT-compiled Stage 1/2 LM cross-entropy step on
    ``WeDetectRefGrounding``.
    """
    explicit_mesh = _explicit_mesh_for(input_ids)
    model_graphdef, model_state = nnx.split(model)
    opt_graphdef, opt_state = nnx.split(optimizer)

    def _run_step(
        args: tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            jax.Array,
            jax.Array,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
            float | jax.Array,
        ],
    ) -> tuple[
        nnx.State,
        nnx.State,
        EMAState | None,
        tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]:
        (
            cur_model_state,
            cur_opt_state,
            cur_ema_state,
            batch_ids,
            batch_labels,
            batch_pix,
            batch_boxes,
            batch_ori,
            batch_attn_mask,
            batch_pos_ids,
            decay,
        ) = args
        mod = nnx.merge(model_graphdef, cur_model_state)
        opt = nnx.merge(opt_graphdef, cur_opt_state)
        packed_pix = (
            batch_pix.reshape(-1, batch_pix.shape[-1])
            if (batch_pix is not None and batch_pix.ndim == 3)
            else batch_pix
        )

        def _loss_fn(m: WeDetectRefGrounding) -> tuple[jax.Array, jax.Array]:
            out = m(
                batch_ids,
                pixel_values=packed_pix,
                image_grid_thw=image_grid_thw,
                bboxes=batch_boxes,
                ori_shapes=batch_ori,
                attention_mask=batch_attn_mask,
                position_ids=batch_pos_ids,
            )
            loss = lm_cross_entropy_loss(
                out.logits,
                batch_labels,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
            )
            effective_labels = batch_labels[..., 1:] if shift_labels else batch_labels
            num_valid = jnp.sum((effective_labels != ignore_index).astype(jnp.float32))
            return loss, num_valid

        (loss, num_valid), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
        grad_norm = optax.tree.norm(grads)
        opt.update(mod, grads)

        decay_arr = jnp.asarray(decay, dtype=jnp.float32)
        next_ema = update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
        return nnx.state(mod), nnx.state(opt), next_ema, (loss, grad_norm, decay_arr, num_valid)

    packed_args = (
        model_state,
        opt_state,
        ema_state,
        input_ids,
        labels,
        pixel_values,
        bboxes,
        ori_shapes,
        attention_mask,
        position_ids,
        ema_decay,
    )
    if explicit_mesh is not None:
        replicated = NamedSharding(explicit_mesh, PartitionSpec())
        out_sharding = (
            jax.tree.map(lambda _: replicated, model_state),
            jax.tree.map(lambda _: replicated, opt_state),
            jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
            (replicated,) * 4,
        )
        with jax.sharding.use_abstract_mesh(explicit_mesh):
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                _run_step,
                packed_args,
                out_sharding=out_sharding,
            )
    else:
        new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

    nnx.update(model, new_model_state)
    nnx.update(optimizer, new_opt_state)
    return RefTrainStepMetrics(*raw_metrics), next_ema


@nnx.jit(static_argnames=("loss_config", "normalize_text", "class_agnostic"))
def wedetect_eval_step(
    model: WeDetect | WeDetectUni,
    images: jax.Array,
    gt_bboxes: jax.Array,
    gt_labels: jax.Array,
    gt_mask: jax.Array,
    *,
    text_embeddings: jax.Array | None = None,
    text_input_ids: jax.Array | None = None,
    text_attention_mask: jax.Array | None = None,
    loss_config: DetectionLossConfig = _DEFAULT_LOSS_CONFIG,
    normalize_text: bool = True,
    class_agnostic: bool = False,
) -> DetectionLossBreakdown:
    """Pure JIT deterministic evaluation loss step for ``WeDetect`` and ``WeDetectUni``."""
    explicit_mesh = _explicit_mesh_for(images)
    model_graphdef, model_state = nnx.split(model)

    def _run_eval(
        args: tuple[
            nnx.State,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array | None,
            jax.Array | None,
            jax.Array | None,
        ],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        (
            cur_state,
            batch_images,
            batch_boxes,
            batch_labels,
            batch_mask,
            txt_embeds,
            txt_ids,
            txt_mask,
        ) = args
        mod = nnx.merge(model_graphdef, cur_state)
        if isinstance(mod, WeDetectUni):
            out = mod.forward_train(
                batch_images,
                train=False,
                normalize_prompts=normalize_text,
            )
            eff_labels = jnp.zeros_like(batch_labels) if class_agnostic else batch_labels
        else:
            resolved_text = (
                mod.encode_text(txt_ids, txt_mask, train=False, normalize=normalize_text)
                if txt_ids is not None
                else txt_embeds
            )
            out = mod.forward_train(
                batch_images,
                resolved_text,
                train=False,
                normalize_text=normalize_text,
            )
            eff_labels = batch_labels

        cls_flat, box_flat, dist_flat = _flatten_train_outputs(out)
        bd = wedetect_detection_loss(
            cls_scores=cls_flat,
            bbox_preds=box_flat,
            bbox_dist_preds=dist_flat,
            gt_bboxes=batch_boxes,
            gt_labels=eff_labels,
            gt_mask=batch_mask,
            priors=out.priors,
            strides=out.strides,
            config=loss_config,
            bbox_preds_are_distances=True,
        )
        return (bd.total_loss, bd.loss_cls, bd.loss_bbox, bd.loss_dfl, bd.num_positives)

    packed = (
        model_state,
        images,
        gt_bboxes,
        gt_labels,
        gt_mask,
        text_embeddings,
        text_input_ids,
        text_attention_mask,
    )
    if explicit_mesh is not None:
        replicated = NamedSharding(explicit_mesh, PartitionSpec())
        with jax.sharding.use_abstract_mesh(explicit_mesh):
            raw = _run_auto_axes(_run_eval, packed, out_sharding=(replicated,) * 5)
        return DetectionLossBreakdown(*raw)

    return DetectionLossBreakdown(*_run_eval(packed))


def make_wedetect_train_step(
    model: WeDetect,
    optimizer: nnx.Optimizer[WeDetect],
    *,
    loss_config: DetectionLossConfig = _DEFAULT_LOSS_CONFIG,
    normalize_text: bool = True,
) -> Callable[..., tuple[nnx.State, nnx.State, EMAState | None, TrainStepMetrics]]:
    """Build a pure ``@jax.jit`` donated ``WeDetect`` step avoiding per-step ``@nnx.jit`` overhead.

    Captures ``(model_graphdef, opt_graphdef)`` once so training loops operate directly on
    split ``(model_state, opt_state, ema_state)`` PyTrees without traversing ~2,400 NNX
    nodes in Python every step.
    """
    model_graphdef, _ = nnx.split(model)
    opt_graphdef, _ = nnx.split(optimizer)

    @jax.jit(donate_argnums=(0, 1, 2))
    def _pure_step(
        model_state: nnx.State,
        opt_state: nnx.State,
        ema_state: EMAState | None,
        images: jax.Array,
        gt_bboxes: jax.Array,
        gt_labels: jax.Array,
        gt_mask: jax.Array,
        text_embeddings: jax.Array | None = None,
        text_input_ids: jax.Array | None = None,
        text_attention_mask: jax.Array | None = None,
        ema_decay: float | jax.Array = 0.999,
    ) -> tuple[nnx.State, nnx.State, EMAState | None, TrainStepMetrics]:
        explicit_mesh = _explicit_mesh_for(images)

        def _run_step(
            args: tuple[
                nnx.State,
                nnx.State,
                EMAState | None,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
                float | jax.Array,
            ],
        ) -> tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            (
                cur_model_state,
                cur_opt_state,
                cur_ema_state,
                batch_images,
                batch_gt_bboxes,
                batch_gt_labels,
                batch_gt_mask,
                txt_embeds,
                txt_ids,
                txt_mask,
                decay,
            ) = args
            mod = nnx.merge(model_graphdef, cur_model_state)
            opt = nnx.merge(opt_graphdef, cur_opt_state)

            def _loss_fn(m: WeDetect) -> tuple[jax.Array, DetectionLossBreakdown]:
                resolved_text = (
                    m.encode_text(txt_ids, txt_mask, train=True, normalize=normalize_text)
                    if txt_ids is not None
                    else txt_embeds
                )
                out = m.forward_train(
                    batch_images,
                    resolved_text,
                    train=True,
                    normalize_text=normalize_text,
                )
                cls_flat, box_flat, dist_flat = _flatten_train_outputs(out)
                breakdown = wedetect_detection_loss(
                    cls_scores=cls_flat,
                    bbox_preds=box_flat,
                    bbox_dist_preds=dist_flat,
                    gt_bboxes=batch_gt_bboxes,
                    gt_labels=batch_gt_labels,
                    gt_mask=batch_gt_mask,
                    priors=out.priors,
                    strides=out.strides,
                    config=loss_config,
                    bbox_preds_are_distances=True,
                )
                return breakdown.total_loss, breakdown

            (_, breakdown), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
            grad_norm = optax.tree.norm(grads)
            opt.update(mod, grads)

            decay_arr = jnp.asarray(decay, dtype=jnp.float32)
            next_ema = (
                update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
            )
            raw_metrics = (
                breakdown.total_loss,
                breakdown.loss_cls,
                breakdown.loss_bbox,
                breakdown.loss_dfl,
                breakdown.num_positives,
                grad_norm,
                decay_arr,
            )
            return nnx.state(mod), nnx.state(opt), next_ema, raw_metrics

        packed_args = (
            model_state,
            opt_state,
            ema_state,
            images,
            gt_bboxes,
            gt_labels,
            gt_mask,
            text_embeddings,
            text_input_ids,
            text_attention_mask,
            ema_decay,
        )
        if explicit_mesh is not None:
            replicated = NamedSharding(explicit_mesh, PartitionSpec())
            out_sharding = (
                jax.tree.map(lambda _: replicated, model_state),
                jax.tree.map(lambda _: replicated, opt_state),
                jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
                (replicated,) * 7,
            )
            with jax.sharding.use_abstract_mesh(explicit_mesh):
                new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                    _run_step,
                    packed_args,
                    out_sharding=out_sharding,
                )
        else:
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

        return new_model_state, new_opt_state, next_ema, TrainStepMetrics(*raw_metrics)

    return _pure_step


def make_wedetect_uni_train_step(
    model: WeDetectUni,
    optimizer: nnx.Optimizer[WeDetectUni],
    *,
    loss_config: DetectionLossConfig = _DEFAULT_LOSS_CONFIG,
    normalize_prompts: bool = True,
    class_agnostic: bool = True,
    train_bn: bool = True,
) -> Callable[..., tuple[nnx.State, nnx.State, EMAState | None, TrainStepMetrics]]:
    """Build a pure ``@jax.jit`` donated ``WeDetectUni`` training step."""
    model_graphdef, _ = nnx.split(model)
    opt_graphdef, _ = nnx.split(optimizer)

    @jax.jit(donate_argnums=(0, 1, 2))
    def _pure_step(
        model_state: nnx.State,
        opt_state: nnx.State,
        ema_state: EMAState | None,
        images: jax.Array,
        gt_bboxes: jax.Array,
        gt_mask: jax.Array,
        gt_labels: jax.Array | None = None,
        ema_decay: float | jax.Array = 0.999,
    ) -> tuple[nnx.State, nnx.State, EMAState | None, TrainStepMetrics]:
        explicit_mesh = _explicit_mesh_for(images)

        def _run_step(
            args: tuple[
                nnx.State,
                nnx.State,
                EMAState | None,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array | None,
                float | jax.Array,
            ],
        ) -> tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            (
                cur_model_state,
                cur_opt_state,
                cur_ema_state,
                batch_images,
                batch_gt_bboxes,
                batch_gt_mask,
                batch_gt_labels,
                decay,
            ) = args
            mod = nnx.merge(model_graphdef, cur_model_state)
            opt = nnx.merge(opt_graphdef, cur_opt_state)
            effective_labels = (
                jnp.zeros(batch_gt_bboxes.shape[:2], dtype=jnp.int32)
                if (class_agnostic or batch_gt_labels is None)
                else batch_gt_labels
            )

            def _loss_fn(m: WeDetectUni) -> tuple[jax.Array, DetectionLossBreakdown]:
                out = m.forward_train(
                    batch_images,
                    train=train_bn,
                    normalize_prompts=normalize_prompts,
                )
                cls_flat, box_flat, dist_flat = _flatten_train_outputs(out)
                breakdown = wedetect_detection_loss(
                    cls_scores=cls_flat,
                    bbox_preds=box_flat,
                    bbox_dist_preds=dist_flat,
                    gt_bboxes=batch_gt_bboxes,
                    gt_labels=effective_labels,
                    gt_mask=batch_gt_mask,
                    priors=out.priors,
                    strides=out.strides,
                    config=loss_config,
                    bbox_preds_are_distances=True,
                )
                return breakdown.total_loss, breakdown

            (_, breakdown), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
            grad_norm = optax.tree.norm(grads)
            opt.update(mod, grads)

            decay_arr = jnp.asarray(decay, dtype=jnp.float32)
            next_ema = (
                update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
            )
            raw_metrics = (
                breakdown.total_loss,
                breakdown.loss_cls,
                breakdown.loss_bbox,
                breakdown.loss_dfl,
                breakdown.num_positives,
                grad_norm,
                decay_arr,
            )
            return nnx.state(mod), nnx.state(opt), next_ema, raw_metrics

        packed_args = (
            model_state,
            opt_state,
            ema_state,
            images,
            gt_bboxes,
            gt_mask,
            gt_labels,
            ema_decay,
        )
        if explicit_mesh is not None:
            replicated = NamedSharding(explicit_mesh, PartitionSpec())
            out_sharding = (
                jax.tree.map(lambda _: replicated, model_state),
                jax.tree.map(lambda _: replicated, opt_state),
                jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
                (replicated,) * 7,
            )
            with jax.sharding.use_abstract_mesh(explicit_mesh):
                new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                    _run_step,
                    packed_args,
                    out_sharding=out_sharding,
                )
        else:
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

        return new_model_state, new_opt_state, next_ema, TrainStepMetrics(*raw_metrics)

    return _pure_step


def make_wedetect_ref_train_step(
    model: WeDetectRef,
    optimizer: nnx.Optimizer[WeDetectRef],
    *,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> Callable[..., tuple[nnx.State, nnx.State, EMAState | None, RefTrainStepMetrics]]:
    """Build a pure ``@jax.jit`` donated Stage 3 ``WeDetectRef`` training step."""
    model_graphdef, _ = nnx.split(model)
    opt_graphdef, _ = nnx.split(optimizer)
    object_token_id = model.config.object_token_id

    @jax.jit(donate_argnums=(0, 1, 2), static_argnames=("image_grid_thw",))
    def _pure_step(
        model_state: nnx.State,
        opt_state: nnx.State,
        ema_state: EMAState | None,
        input_ids: jax.Array,
        pixel_values: jax.Array,
        bboxes: jax.Array,
        proposal_targets: jax.Array,
        *,
        image_grid_thw: tuple[int, int, int],
        proposal_mask: jax.Array | None = None,
        ori_shapes: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        ema_decay: float | jax.Array = 0.999,
    ) -> tuple[nnx.State, nnx.State, EMAState | None, RefTrainStepMetrics]:
        explicit_mesh = _explicit_mesh_for(input_ids)
        num_proposals = bboxes.shape[1]

        def _run_step(
            args: tuple[
                nnx.State,
                nnx.State,
                EMAState | None,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
                float | jax.Array,
            ],
        ) -> tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            (
                cur_model_state,
                cur_opt_state,
                cur_ema_state,
                batch_ids,
                batch_pix,
                batch_boxes,
                batch_targets,
                batch_prop_mask,
                batch_ori,
                batch_attn_mask,
                batch_pos_ids,
                decay,
            ) = args
            mod = nnx.merge(model_graphdef, cur_model_state)
            opt = nnx.merge(opt_graphdef, cur_opt_state)
            packed_pix = (
                batch_pix.reshape(-1, batch_pix.shape[-1]) if batch_pix.ndim == 3 else batch_pix
            )

            def _loss_fn(m: WeDetectRef) -> tuple[jax.Array, jax.Array]:
                out = m(
                    batch_ids,
                    pixel_values=packed_pix,
                    image_grid_thw=image_grid_thw,
                    bboxes=batch_boxes,
                    ori_shapes=batch_ori,
                    attention_mask=batch_attn_mask,
                    position_ids=batch_pos_ids,
                )
                prop_logits, valid_slots = _gather_object_proposal_logits(
                    out.logits,
                    batch_ids,
                    object_token_id=object_token_id,
                    num_proposals=num_proposals,
                )
                eff_mask = (
                    valid_slots
                    if batch_prop_mask is None
                    else (valid_slots & (batch_prop_mask > 0))
                )
                loss = sigmoid_focal_loss(
                    prop_logits,
                    batch_targets,
                    alpha=focal_alpha,
                    gamma=focal_gamma,
                    mask=eff_mask,
                )
                num_valid = jnp.sum(eff_mask.astype(jnp.float32))
                return loss, num_valid

            (loss, num_valid), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
            grad_norm = optax.tree.norm(grads)
            opt.update(mod, grads)

            decay_arr = jnp.asarray(decay, dtype=jnp.float32)
            next_ema = (
                update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
            )
            return nnx.state(mod), nnx.state(opt), next_ema, (loss, grad_norm, decay_arr, num_valid)

        packed_args = (
            model_state,
            opt_state,
            ema_state,
            input_ids,
            pixel_values,
            bboxes,
            proposal_targets,
            proposal_mask,
            ori_shapes,
            attention_mask,
            position_ids,
            ema_decay,
        )
        if explicit_mesh is not None:
            replicated = NamedSharding(explicit_mesh, PartitionSpec())
            out_sharding = (
                jax.tree.map(lambda _: replicated, model_state),
                jax.tree.map(lambda _: replicated, opt_state),
                jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
                (replicated,) * 4,
            )
            with jax.sharding.use_abstract_mesh(explicit_mesh):
                new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                    _run_step,
                    packed_args,
                    out_sharding=out_sharding,
                )
        else:
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

        return new_model_state, new_opt_state, next_ema, RefTrainStepMetrics(*raw_metrics)

    return _pure_step


def make_wedetect_ref_grounding_train_step(
    model: WeDetectRefGrounding,
    optimizer: nnx.Optimizer[WeDetectRefGrounding],
    *,
    ignore_index: int = -100,
    shift_labels: bool = True,
) -> Callable[..., tuple[nnx.State, nnx.State, EMAState | None, RefTrainStepMetrics]]:
    """Build a pure ``@jax.jit`` donated Stage 1/2 ``WeDetectRefGrounding`` training step."""
    model_graphdef, _ = nnx.split(model)
    opt_graphdef, _ = nnx.split(optimizer)

    @jax.jit(donate_argnums=(0, 1, 2), static_argnames=("image_grid_thw",))
    def _pure_step(
        model_state: nnx.State,
        opt_state: nnx.State,
        ema_state: EMAState | None,
        input_ids: jax.Array,
        labels: jax.Array,
        *,
        pixel_values: jax.Array | None = None,
        image_grid_thw: tuple[int, int, int] | None = None,
        bboxes: jax.Array | None = None,
        ori_shapes: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        ema_decay: float | jax.Array = 0.999,
    ) -> tuple[nnx.State, nnx.State, EMAState | None, RefTrainStepMetrics]:
        explicit_mesh = _explicit_mesh_for(input_ids)

        def _run_step(
            args: tuple[
                nnx.State,
                nnx.State,
                EMAState | None,
                jax.Array,
                jax.Array,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
                float | jax.Array,
            ],
        ) -> tuple[
            nnx.State,
            nnx.State,
            EMAState | None,
            tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            (
                cur_model_state,
                cur_opt_state,
                cur_ema_state,
                batch_ids,
                batch_labels,
                batch_pix,
                batch_boxes,
                batch_ori,
                batch_attn_mask,
                batch_pos_ids,
                decay,
            ) = args
            mod = nnx.merge(model_graphdef, cur_model_state)
            opt = nnx.merge(opt_graphdef, cur_opt_state)
            packed_pix = (
                batch_pix.reshape(-1, batch_pix.shape[-1])
                if (batch_pix is not None and batch_pix.ndim == 3)
                else batch_pix
            )

            def _loss_fn(m: WeDetectRefGrounding) -> tuple[jax.Array, jax.Array]:
                out = m(
                    batch_ids,
                    pixel_values=packed_pix,
                    image_grid_thw=image_grid_thw,
                    bboxes=batch_boxes,
                    ori_shapes=batch_ori,
                    attention_mask=batch_attn_mask,
                    position_ids=batch_pos_ids,
                )
                loss = lm_cross_entropy_loss(
                    out.logits,
                    batch_labels,
                    ignore_index=ignore_index,
                    shift_labels=shift_labels,
                )
                effective_labels = batch_labels[..., 1:] if shift_labels else batch_labels
                num_valid = jnp.sum((effective_labels != ignore_index).astype(jnp.float32))
                return loss, num_valid

            (loss, num_valid), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(mod)
            grad_norm = optax.tree.norm(grads)
            opt.update(mod, grads)

            decay_arr = jnp.asarray(decay, dtype=jnp.float32)
            next_ema = (
                update_ema(cur_ema_state, mod, decay_arr) if cur_ema_state is not None else None
            )
            return nnx.state(mod), nnx.state(opt), next_ema, (loss, grad_norm, decay_arr, num_valid)

        packed_args = (
            model_state,
            opt_state,
            ema_state,
            input_ids,
            labels,
            pixel_values,
            bboxes,
            ori_shapes,
            attention_mask,
            position_ids,
            ema_decay,
        )
        if explicit_mesh is not None:
            replicated = NamedSharding(explicit_mesh, PartitionSpec())
            out_sharding = (
                jax.tree.map(lambda _: replicated, model_state),
                jax.tree.map(lambda _: replicated, opt_state),
                jax.tree.map(lambda _: replicated, ema_state) if ema_state is not None else None,
                (replicated,) * 4,
            )
            with jax.sharding.use_abstract_mesh(explicit_mesh):
                new_model_state, new_opt_state, next_ema, raw_metrics = _run_auto_axes(
                    _run_step,
                    packed_args,
                    out_sharding=out_sharding,
                )
        else:
            new_model_state, new_opt_state, next_ema, raw_metrics = _run_step(packed_args)

        return new_model_state, new_opt_state, next_ema, RefTrainStepMetrics(*raw_metrics)

    return _pure_step


def make_wedetect_eval_step(
    model: WeDetect | WeDetectUni,
    *,
    loss_config: DetectionLossConfig = _DEFAULT_LOSS_CONFIG,
    normalize_text: bool = True,
    class_agnostic: bool = False,
) -> Callable[..., DetectionLossBreakdown]:
    """Build a closed-over pure ``@jax.jit`` deterministic evaluation loss step."""
    model_graphdef, model_state = nnx.split(model)

    @jax.jit
    def _pure_eval(
        images: jax.Array,
        gt_bboxes: jax.Array,
        gt_labels: jax.Array,
        gt_mask: jax.Array,
        text_embeddings: jax.Array | None = None,
        text_input_ids: jax.Array | None = None,
        text_attention_mask: jax.Array | None = None,
    ) -> DetectionLossBreakdown:
        explicit_mesh = _explicit_mesh_for(images)

        def _run_eval(
            args: tuple[
                nnx.State,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array | None,
                jax.Array | None,
                jax.Array | None,
            ],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            (
                cur_state,
                batch_images,
                batch_boxes,
                batch_labels,
                batch_mask,
                txt_embeds,
                txt_ids,
                txt_mask,
            ) = args
            mod = nnx.merge(model_graphdef, cur_state)
            if isinstance(mod, WeDetectUni):
                out = mod.forward_train(
                    batch_images,
                    train=False,
                    normalize_prompts=normalize_text,
                )
                eff_labels = jnp.zeros_like(batch_labels) if class_agnostic else batch_labels
            else:
                resolved_text = (
                    mod.encode_text(txt_ids, txt_mask, train=False, normalize=normalize_text)
                    if txt_ids is not None
                    else txt_embeds
                )
                out = mod.forward_train(
                    batch_images,
                    resolved_text,
                    train=False,
                    normalize_text=normalize_text,
                )
                eff_labels = batch_labels

            cls_flat, box_flat, dist_flat = _flatten_train_outputs(out)
            bd = wedetect_detection_loss(
                cls_scores=cls_flat,
                bbox_preds=box_flat,
                bbox_dist_preds=dist_flat,
                gt_bboxes=batch_boxes,
                gt_labels=eff_labels,
                gt_mask=batch_mask,
                priors=out.priors,
                strides=out.strides,
                config=loss_config,
                bbox_preds_are_distances=True,
            )
            return (bd.total_loss, bd.loss_cls, bd.loss_bbox, bd.loss_dfl, bd.num_positives)

        packed = (
            model_state,
            images,
            gt_bboxes,
            gt_labels,
            gt_mask,
            text_embeddings,
            text_input_ids,
            text_attention_mask,
        )
        if explicit_mesh is not None:
            replicated = NamedSharding(explicit_mesh, PartitionSpec())
            with jax.sharding.use_abstract_mesh(explicit_mesh):
                raw = _run_auto_axes(_run_eval, packed, out_sharding=(replicated,) * 5)
            return DetectionLossBreakdown(*raw)

        return DetectionLossBreakdown(*_run_eval(packed))

    return _pure_eval
