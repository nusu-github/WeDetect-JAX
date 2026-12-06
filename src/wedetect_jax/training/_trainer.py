"""High-level WeDetect, WeDetect-Uni, and WeDetect-Ref training loop orchestrators."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import grain
import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.ref import WeDetectRef, WeDetectRefGrounding
from wedetect_jax.training._checkpoint import TrainingCheckpointer, TrainState
from wedetect_jax.training._ema import EMAState, effective_ema_decay, ema_model, init_ema
from wedetect_jax.training._sharding import DataParallelMesh, create_data_parallel_sharding
from wedetect_jax.training._steps import (
    RefTrainStepMetrics,
    TrainStepMetrics,
    build_optimizer,
    make_wedetect_eval_step,
    make_wedetect_ref_grounding_train_step,
    make_wedetect_ref_train_step,
    make_wedetect_train_step,
    make_wedetect_uni_train_step,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from wedetect_jax.models import WeDetect, WeDetectUni
    from wedetect_jax.training._config import TrainingConfig

_DETECTION_BATCH_KEYS = ("image", "gt_bboxes", "gt_labels", "gt_mask")
_REF_ARRAY_KEYS = (
    "input_ids",
    "pixel_values",
    "bboxes",
    "proposals",
    "proposal_targets",
    "proposal_mask",
    "ori_shapes",
    "attention_mask",
    "position_ids",
    "labels",
)


@dataclass(slots=True)
class TrainResult[M: nnx.Module]:
    """Summary returned by trainer ``train()`` methods.

    Attributes:
        final_step: Last completed optimization step.
        loss_history: List of ``(step, total_loss)`` pairs recorded during training.
        eval_history: List of ``(step, metrics_dict)`` validation snapshots.
        last_checkpoint_step: Latest committed Orbax checkpoint step, or ``None``.
        train_state: Final :class:`TrainState` after training completes.
    """

    final_step: int
    loss_history: list[tuple[int, float]]
    eval_history: list[tuple[int, dict[str, float]]]
    last_checkpoint_step: int | None
    train_state: TrainState[M]


def _is_grain_iterator(obj: Any) -> bool:
    """Return ``True`` when ``obj`` is a checkpointable Grain ``DatasetIterator``."""
    return isinstance(obj, grain.DatasetIterator) or (
        hasattr(obj, "get_state") and hasattr(obj, "set_state")
    )


def _as_batch_iterator(
    data: grain.DatasetIterator[Any] | Iterable[dict[str, Any]],
) -> tuple[Iterator[dict[str, Any]], grain.DatasetIterator[Any] | None]:
    """Normalize a Grain iterator or iterable into ``(iterator, checkpointable_iter_or_none)``."""
    if _is_grain_iterator(data):
        grain_it = cast("grain.DatasetIterator[Any]", data)
        return grain_it, grain_it
    it = iter(data)
    if _is_grain_iterator(it):
        return it, cast("grain.DatasetIterator[Any]", it)
    return it, None


def _flush_pending_losses(
    pending: list[tuple[int, jax.Array]],
    history: list[tuple[int, float]],
) -> None:
    """Materialize buffered device loss scalars to host floats without per-step sync."""
    if not pending:
        return
    history.extend((step, float(loss_arr)) for step, loss_arr in pending)
    pending.clear()


def _init_trainer_state[M: nnx.Module](
    model: M,
    config: TrainingConfig,
    *,
    sharding: DataParallelMesh | None,
    optimizer: nnx.Optimizer[M] | None,
    ema_state: EMAState | None,
) -> tuple[DataParallelMesh, TrainState[M]]:
    """Create replicated :class:`TrainState` and :class:`DataParallelMesh`."""
    mesh = sharding if sharding is not None else create_data_parallel_sharding()
    opt = (
        optimizer
        if optimizer is not None
        else nnx.Optimizer(model, build_optimizer(model, config), wrt=nnx.Param)
    )
    ema: EMAState | None
    if ema_state is not None:
        ema = ema_state
    elif config.ema_enabled:
        ema = init_ema(model)
    else:
        ema = None

    mesh.replicate_module(model)
    mesh.replicate_module(opt)
    if ema is not None:
        ema = mesh.replicate_state(ema)

    rng_key = jax.random.key(config.seed)
    return mesh, TrainState(model=model, optimizer=opt, ema_state=ema, step=0, rng_key=rng_key)


class WeDetectTrainer:
    """High-level trainer for ``WeDetect`` (open-vocabulary and closed-set detection).

    Orchestrates :class:`DataParallelMesh` (``AxisType.Explicit``), ``nnx.Optimizer``,
    functional :class:`EMAState`, Grain ``DatasetIterator``, Orbax v1
    :class:`TrainingCheckpointer` (save + resume), and XProf ``StepTraceAnnotation``.

    Args:
        model: Live :class:`WeDetect` Flax NNX module.
        config: Frozen :class:`TrainingConfig`.
        sharding: Optional :class:`DataParallelMesh` (defaults to all available devices).
        optimizer: Optional pre-built ``nnx.Optimizer[WeDetect]``.
        ema_state: Optional pre-initialized :class:`EMAState`.
    """

    def __init__(
        self,
        model: WeDetect,
        config: TrainingConfig,
        *,
        sharding: DataParallelMesh | None = None,
        optimizer: nnx.Optimizer[WeDetect] | None = None,
        ema_state: EMAState | None = None,
    ) -> None:
        self.config = config
        self.sharding, self.train_state = _init_trainer_state(
            model,
            config,
            sharding=sharding,
            optimizer=optimizer,
            ema_state=ema_state,
        )

    def evaluate(
        self,
        val_batches: Iterable[dict[str, Any]],
        *,
        text_embeddings: jax.Array | None = None,
        text_input_ids: jax.Array | None = None,
        text_attention_mask: jax.Array | None = None,
        max_batches: int | None = None,
        use_ema: bool = True,
        normalize_text: bool = True,
    ) -> dict[str, float]:
        """Compute mean detection validation losses across ``val_batches``."""
        eval_mod = (
            ema_model(self.train_state.model, self.train_state.ema_state)
            if (use_ema and self.train_state.ema_state is not None)
            else self.train_state.model
        )
        rep_txt_emb = (
            self.sharding.replicate_state(jnp.asarray(text_embeddings))
            if text_embeddings is not None
            else None
        )
        rep_txt_ids = (
            self.sharding.replicate_state(jnp.asarray(text_input_ids))
            if text_input_ids is not None
            else None
        )
        rep_txt_mask = (
            self.sharding.replicate_state(jnp.asarray(text_attention_mask))
            if text_attention_mask is not None
            else None
        )

        eval_step = make_wedetect_eval_step(
            eval_mod,
            loss_config=self.config.loss,
            normalize_text=normalize_text,
            class_agnostic=False,
        )
        pending_breakdowns: list[Any] = []
        for idx, raw_batch in enumerate(val_batches):
            if max_batches is not None and idx >= max_batches:
                break
            sharded = self.sharding.shard_batch(
                {k: raw_batch[k] for k in _DETECTION_BATCH_KEYS if k in raw_batch}
            )
            pending_breakdowns.append(
                eval_step(
                    sharded["image"],
                    sharded["gt_bboxes"],
                    sharded["gt_labels"],
                    sharded["gt_mask"],
                    rep_txt_emb,
                    rep_txt_ids,
                    rep_txt_mask,
                )
            )

        count = len(pending_breakdowns)
        if count == 0:
            msg = "Validation iterable yielded zero batches."
            raise ValueError(msg)
        totals = {"total_loss": 0.0, "loss_cls": 0.0, "loss_bbox": 0.0, "loss_dfl": 0.0}
        for breakdown in pending_breakdowns:
            totals["total_loss"] += float(breakdown.total_loss)
            totals["loss_cls"] += float(breakdown.loss_cls)
            totals["loss_bbox"] += float(breakdown.loss_bbox)
            totals["loss_dfl"] += float(breakdown.loss_dfl)
        return {k: v / float(count) for k, v in totals.items()}

    def train(
        self,
        train_data: grain.DatasetIterator[Any] | Iterable[dict[str, Any]],
        *,
        text_embeddings: jax.Array | None = None,
        text_input_ids: jax.Array | None = None,
        text_attention_mask: jax.Array | None = None,
        val_data: Iterable[dict[str, Any]] | None = None,
        num_steps: int | None = None,
        normalize_text: bool = True,
        step_callback: Callable[[int, TrainStepMetrics], None] | None = None,
        trace_dir: str | Path | None = None,
        dataset_factory: Callable[[], Iterable[dict[str, Any]]] | None = None,
    ) -> TrainResult[WeDetect]:
        """Run the ``WeDetect`` training loop with Orbax v1 checkpointing and XProf tracing."""
        target_steps = self.config.num_steps if num_steps is None else num_steps
        train_iter, grain_iter = _as_batch_iterator(train_data)

        rep_txt_emb = (
            self.sharding.replicate_state(jnp.asarray(text_embeddings))
            if text_embeddings is not None
            else None
        )
        rep_txt_ids = (
            self.sharding.replicate_state(jnp.asarray(text_input_ids))
            if text_input_ids is not None
            else None
        )
        rep_txt_mask = (
            self.sharding.replicate_state(jnp.asarray(text_attention_mask))
            if text_attention_mask is not None
            else None
        )

        loss_history: list[tuple[int, float]] = []
        eval_history: list[tuple[int, dict[str, float]]] = []
        last_ckpt_step: int | None = None

        with ExitStack() as stack:
            checkpointer = stack.enter_context(TrainingCheckpointer(self.config.checkpoint))
            if self.config.checkpoint.resume and checkpointer.latest_step is not None:
                last_ckpt_step = checkpointer.restore(self.train_state, data_iter=grain_iter)

            if trace_dir is not None:
                trace_path = Path(trace_dir)
                trace_path.mkdir(parents=True, exist_ok=True)
                stack.enter_context(jax.profiler.trace(str(trace_path)))

            start_step = self.train_state.step
            pure_step = make_wedetect_train_step(
                self.train_state.model,
                self.train_state.optimizer,
                loss_config=self.config.loss,
                normalize_text=normalize_text,
            )
            model_state = nnx.state(self.train_state.model)
            opt_state = nnx.state(self.train_state.optimizer)
            pending_losses: list[tuple[int, jax.Array]] = []
            log_interval = max(1, self.config.log_interval_steps)

            try:
                for step in range(start_step + 1, target_steps + 1):
                    with jax.profiler.StepTraceAnnotation("train", step_num=step):
                        try:
                            raw_batch = next(train_iter)
                        except StopIteration:
                            if dataset_factory is None:
                                raise
                            train_iter, grain_iter = _as_batch_iterator(dataset_factory())
                            raw_batch = next(train_iter)

                        sharded = self.sharding.shard_batch(
                            {k: raw_batch[k] for k in _DETECTION_BATCH_KEYS if k in raw_batch}
                        )
                        ema_decay = self.sharding.replicate_state(
                            effective_ema_decay(
                                self.config.ema_decay,
                                step,
                                warmup_steps=self.config.ema_warmup_steps,
                            )
                            if self.config.ema_enabled
                            else jnp.asarray(0.0, dtype=jnp.float32)
                        )
                        model_state, opt_state, next_ema, metrics = pure_step(
                            model_state,
                            opt_state,
                            self.train_state.ema_state,
                            sharded["image"],
                            sharded["gt_bboxes"],
                            sharded["gt_labels"],
                            sharded["gt_mask"],
                            rep_txt_emb,
                            rep_txt_ids,
                            rep_txt_mask,
                            ema_decay,
                        )
                        self.train_state.ema_state = next_ema
                        self.train_state.step = step
                        pending_losses.append((step, metrics.total_loss))

                    if step_callback is not None:
                        _flush_pending_losses(pending_losses, loss_history)
                        step_callback(step, metrics)
                    elif step % log_interval == 0 or step == target_steps:
                        _flush_pending_losses(pending_losses, loss_history)

                    need_eval = (
                        val_data is not None
                        and self.config.eval_interval_steps > 0
                        and (step % self.config.eval_interval_steps == 0 or step == target_steps)
                    )
                    need_ckpt = checkpointer.should_save(step) or step == target_steps
                    if need_eval or need_ckpt:
                        nnx.update(self.train_state.model, model_state)
                        nnx.update(self.train_state.optimizer, opt_state)

                    if need_eval and val_data is not None:
                        val_metrics = self.evaluate(
                            val_data,
                            text_embeddings=text_embeddings,
                            text_input_ids=text_input_ids,
                            text_attention_mask=text_attention_mask,
                            max_batches=self.config.eval_max_batches,
                            normalize_text=normalize_text,
                        )
                        eval_history.append((step, val_metrics))

                    if need_ckpt and checkpointer.save(
                        step,
                        self.train_state,
                        data_iter=grain_iter,
                        force=(step == target_steps),
                    ):
                        last_ckpt_step = step
            finally:
                _flush_pending_losses(pending_losses, loss_history)
                nnx.update(self.train_state.model, model_state)
                nnx.update(self.train_state.optimizer, opt_state)

            checkpointer.wait_until_finished()

        return TrainResult(
            final_step=self.train_state.step,
            loss_history=loss_history,
            eval_history=eval_history,
            last_checkpoint_step=last_ckpt_step,
            train_state=self.train_state,
        )


class WeDetectUniTrainer:
    """High-level trainer for ``WeDetectUni`` (prompt tuning and full proposal fine-tuning).

    Args:
        model: Live :class:`WeDetectUni` Flax NNX module.
        config: Frozen :class:`TrainingConfig`.
        sharding: Optional :class:`DataParallelMesh`.
        optimizer: Optional pre-built ``nnx.Optimizer[WeDetectUni]``.
        ema_state: Optional pre-initialized :class:`EMAState`.
    """

    def __init__(
        self,
        model: WeDetectUni,
        config: TrainingConfig,
        *,
        sharding: DataParallelMesh | None = None,
        optimizer: nnx.Optimizer[WeDetectUni] | None = None,
        ema_state: EMAState | None = None,
    ) -> None:
        self.config = config
        self.sharding, self.train_state = _init_trainer_state(
            model,
            config,
            sharding=sharding,
            optimizer=optimizer,
            ema_state=ema_state,
        )

    def train(
        self,
        train_data: grain.DatasetIterator[Any] | Iterable[dict[str, Any]],
        *,
        val_data: Iterable[dict[str, Any]] | None = None,
        num_steps: int | None = None,
        normalize_prompts: bool = True,
        class_agnostic: bool = True,
        train_bn: bool | None = None,
        step_callback: Callable[[int, TrainStepMetrics], None] | None = None,
        trace_dir: str | Path | None = None,
        dataset_factory: Callable[[], Iterable[dict[str, Any]]] | None = None,
    ) -> TrainResult[WeDetectUni]:
        """Run the ``WeDetectUni`` training loop with Orbax v1 checkpointing and XProf tracing."""
        target_steps = self.config.num_steps if num_steps is None else num_steps
        resolved_train_bn = (
            (not self.config.optimizer.freeze_vision) if train_bn is None else train_bn
        )
        train_iter, grain_iter = _as_batch_iterator(train_data)

        loss_history: list[tuple[int, float]] = []
        eval_history: list[tuple[int, dict[str, float]]] = []
        last_ckpt_step: int | None = None

        with ExitStack() as stack:
            checkpointer = stack.enter_context(TrainingCheckpointer(self.config.checkpoint))
            if self.config.checkpoint.resume and checkpointer.latest_step is not None:
                last_ckpt_step = checkpointer.restore(self.train_state, data_iter=grain_iter)

            if trace_dir is not None:
                trace_path = Path(trace_dir)
                trace_path.mkdir(parents=True, exist_ok=True)
                stack.enter_context(jax.profiler.trace(str(trace_path)))

            start_step = self.train_state.step
            pure_step = make_wedetect_uni_train_step(
                self.train_state.model,
                self.train_state.optimizer,
                loss_config=self.config.loss,
                normalize_prompts=normalize_prompts,
                class_agnostic=class_agnostic,
                train_bn=resolved_train_bn,
            )
            model_state = nnx.state(self.train_state.model)
            opt_state = nnx.state(self.train_state.optimizer)
            pending_losses: list[tuple[int, jax.Array]] = []
            log_interval = max(1, self.config.log_interval_steps)

            try:
                for step in range(start_step + 1, target_steps + 1):
                    with jax.profiler.StepTraceAnnotation("train", step_num=step):
                        try:
                            raw_batch = next(train_iter)
                        except StopIteration:
                            if dataset_factory is None:
                                raise
                            train_iter, grain_iter = _as_batch_iterator(dataset_factory())
                            raw_batch = next(train_iter)

                        sharded = self.sharding.shard_batch(
                            {k: raw_batch[k] for k in _DETECTION_BATCH_KEYS if k in raw_batch}
                        )
                        ema_decay = self.sharding.replicate_state(
                            effective_ema_decay(
                                self.config.ema_decay,
                                step,
                                warmup_steps=self.config.ema_warmup_steps,
                            )
                            if self.config.ema_enabled
                            else jnp.asarray(0.0, dtype=jnp.float32)
                        )
                        model_state, opt_state, next_ema, metrics = pure_step(
                            model_state,
                            opt_state,
                            self.train_state.ema_state,
                            sharded["image"],
                            sharded["gt_bboxes"],
                            sharded["gt_mask"],
                            sharded.get("gt_labels"),
                            ema_decay,
                        )
                        self.train_state.ema_state = next_ema
                        self.train_state.step = step
                        pending_losses.append((step, metrics.total_loss))

                    if step_callback is not None:
                        _flush_pending_losses(pending_losses, loss_history)
                        step_callback(step, metrics)
                    elif step % log_interval == 0 or step == target_steps:
                        _flush_pending_losses(pending_losses, loss_history)

                    need_eval = (
                        val_data is not None
                        and self.config.eval_interval_steps > 0
                        and (step % self.config.eval_interval_steps == 0 or step == target_steps)
                    )
                    need_ckpt = checkpointer.should_save(step) or step == target_steps
                    if need_eval or need_ckpt:
                        nnx.update(self.train_state.model, model_state)
                        nnx.update(self.train_state.optimizer, opt_state)

                    if need_eval and val_data is not None:
                        eval_mod = (
                            ema_model(self.train_state.model, self.train_state.ema_state)
                            if self.train_state.ema_state is not None
                            else self.train_state.model
                        )
                        eval_step = make_wedetect_eval_step(
                            eval_mod,
                            loss_config=self.config.loss,
                            normalize_text=normalize_prompts,
                            class_agnostic=class_agnostic,
                        )
                        pending_val: list[Any] = []
                        for idx, raw_val in enumerate(val_data):
                            if (
                                self.config.eval_max_batches is not None
                                and idx >= self.config.eval_max_batches
                            ):
                                break
                            val_sharded = self.sharding.shard_batch(
                                {k: raw_val[k] for k in _DETECTION_BATCH_KEYS if k in raw_val}
                            )
                            gt_lbls = val_sharded.get(
                                "gt_labels",
                                jnp.zeros(val_sharded["gt_bboxes"].shape[:2], dtype=jnp.int32),
                            )
                            pending_val.append(
                                eval_step(
                                    val_sharded["image"],
                                    val_sharded["gt_bboxes"],
                                    gt_lbls,
                                    val_sharded["gt_mask"],
                                )
                            )
                        if pending_val:
                            totals = {
                                "total_loss": 0.0,
                                "loss_cls": 0.0,
                                "loss_bbox": 0.0,
                                "loss_dfl": 0.0,
                            }
                            for breakdown in pending_val:
                                totals["total_loss"] += float(breakdown.total_loss)
                                totals["loss_cls"] += float(breakdown.loss_cls)
                                totals["loss_bbox"] += float(breakdown.loss_bbox)
                                totals["loss_dfl"] += float(breakdown.loss_dfl)
                            eval_history.append(
                                (step, {k: v / float(len(pending_val)) for k, v in totals.items()})
                            )

                    if need_ckpt and checkpointer.save(
                        step,
                        self.train_state,
                        data_iter=grain_iter,
                        force=(step == target_steps),
                    ):
                        last_ckpt_step = step
            finally:
                _flush_pending_losses(pending_losses, loss_history)
                nnx.update(self.train_state.model, model_state)
                nnx.update(self.train_state.optimizer, opt_state)

            checkpointer.wait_until_finished()

        return TrainResult(
            final_step=self.train_state.step,
            loss_history=loss_history,
            eval_history=eval_history,
            last_checkpoint_step=last_ckpt_step,
            train_state=self.train_state,
        )


class WeDetectRefTrainer[R: WeDetectRef | WeDetectRefGrounding]:
    """High-level trainer for ``WeDetectRef`` (Stage 3) and ``WeDetectRefGrounding`` (Stage 1/2).

    Automatically dispatches between :func:`wedetect_ref_train_step` (focal loss on
    :class:`WeDetectRef`) and :func:`wedetect_ref_grounding_train_step` (masked LM
    cross-entropy on :class:`WeDetectRefGrounding`).

    Args:
        model: Live :class:`WeDetectRef` or :class:`WeDetectRefGrounding` module.
        config: Frozen :class:`TrainingConfig`.
        sharding: Optional :class:`DataParallelMesh`.
        optimizer: Optional pre-built ``nnx.Optimizer``.
        ema_state: Optional pre-initialized :class:`EMAState`.
    """

    def __init__(
        self,
        model: R,
        config: TrainingConfig,
        *,
        sharding: DataParallelMesh | None = None,
        optimizer: nnx.Optimizer[R] | None = None,
        ema_state: EMAState | None = None,
    ) -> None:
        self.config = config
        self.sharding, self.train_state = _init_trainer_state(
            model,
            config,
            sharding=sharding,
            optimizer=optimizer,
            ema_state=ema_state,
        )

    def train(
        self,
        train_data: grain.DatasetIterator[Any] | Iterable[dict[str, Any]],
        *,
        image_grid_thw: tuple[int, int, int] | None = None,
        num_steps: int | None = None,
        step_callback: Callable[[int, RefTrainStepMetrics], None] | None = None,
        trace_dir: str | Path | None = None,
        dataset_factory: Callable[[], Iterable[dict[str, Any]]] | None = None,
    ) -> TrainResult[R]:
        """Run the ``WeDetectRef`` / ``WeDetectRefGrounding`` training loop."""
        target_steps = self.config.num_steps if num_steps is None else num_steps
        train_iter, grain_iter = _as_batch_iterator(train_data)

        loss_history: list[tuple[int, float]] = []
        eval_history: list[tuple[int, dict[str, float]]] = []
        last_ckpt_step: int | None = None

        with ExitStack() as stack:
            checkpointer = stack.enter_context(TrainingCheckpointer(self.config.checkpoint))
            if self.config.checkpoint.resume and checkpointer.latest_step is not None:
                last_ckpt_step = checkpointer.restore(self.train_state, data_iter=grain_iter)

            if trace_dir is not None:
                trace_path = Path(trace_dir)
                trace_path.mkdir(parents=True, exist_ok=True)
                stack.enter_context(jax.profiler.trace(str(trace_path)))

            start_step = self.train_state.step
            model = self.train_state.model
            is_grounding = isinstance(model, WeDetectRefGrounding)
            pure_step: Any = (
                make_wedetect_ref_grounding_train_step(
                    model,
                    cast("Any", self.train_state.optimizer),
                    ignore_index=self.config.ignore_index,
                    shift_labels=self.config.shift_lm_labels,
                )
                if is_grounding
                else make_wedetect_ref_train_step(
                    cast("WeDetectRef", model),
                    cast("Any", self.train_state.optimizer),
                    focal_alpha=self.config.focal_alpha,
                    focal_gamma=self.config.focal_gamma,
                )
            )
            model_state = nnx.state(self.train_state.model)
            opt_state = nnx.state(self.train_state.optimizer)
            pending_losses: list[tuple[int, jax.Array]] = []
            log_interval = max(1, self.config.log_interval_steps)

            try:
                for step in range(start_step + 1, target_steps + 1):
                    with jax.profiler.StepTraceAnnotation("train", step_num=step):
                        try:
                            raw_batch = next(train_iter)
                        except StopIteration:
                            if dataset_factory is None:
                                raise
                            train_iter, grain_iter = _as_batch_iterator(dataset_factory())
                            raw_batch = next(train_iter)

                        step_grid = (
                            tuple(int(v) for v in raw_batch["image_grid_thw"])
                            if "image_grid_thw" in raw_batch
                            else image_grid_thw
                        )
                        grid_thw: tuple[int, int, int] | None = (
                            (step_grid[0], step_grid[1], step_grid[2])
                            if step_grid is not None
                            else None
                        )
                        array_batch = {
                            k: raw_batch[k]
                            for k in _REF_ARRAY_KEYS
                            if k in raw_batch and raw_batch[k] is not None
                        }
                        sharded = self.sharding.shard_batch(array_batch)
                        ema_decay = self.sharding.replicate_state(
                            effective_ema_decay(
                                self.config.ema_decay,
                                step,
                                warmup_steps=self.config.ema_warmup_steps,
                            )
                            if self.config.ema_enabled
                            else jnp.asarray(0.0, dtype=jnp.float32)
                        )

                        if is_grounding:
                            model_state, opt_state, next_ema, metrics = pure_step(
                                model_state,
                                opt_state,
                                self.train_state.ema_state,
                                sharded["input_ids"],
                                sharded["labels"],
                                pixel_values=sharded.get("pixel_values"),
                                image_grid_thw=grid_thw,
                                bboxes=sharded.get("bboxes", sharded.get("proposals")),
                                ori_shapes=sharded.get("ori_shapes"),
                                attention_mask=sharded.get("attention_mask"),
                                position_ids=sharded.get("position_ids"),
                                ema_decay=ema_decay,
                            )
                        else:
                            if grid_thw is None:
                                msg = (
                                    "image_grid_thw must be supplied as an argument or batch key "
                                    "for Stage 3 WeDetectRef training."
                                )
                                raise ValueError(msg)
                            ref_boxes = (
                                sharded["bboxes"] if "bboxes" in sharded else sharded["proposals"]
                            )
                            model_state, opt_state, next_ema, metrics = pure_step(
                                model_state,
                                opt_state,
                                self.train_state.ema_state,
                                sharded["input_ids"],
                                sharded["pixel_values"],
                                ref_boxes,
                                sharded["proposal_targets"],
                                image_grid_thw=grid_thw,
                                proposal_mask=sharded.get("proposal_mask"),
                                ori_shapes=sharded.get("ori_shapes"),
                                attention_mask=sharded.get("attention_mask"),
                                position_ids=sharded.get("position_ids"),
                                ema_decay=ema_decay,
                            )

                        self.train_state.ema_state = next_ema
                        self.train_state.step = step
                        pending_losses.append((step, metrics.total_loss))

                    if step_callback is not None:
                        _flush_pending_losses(pending_losses, loss_history)
                        step_callback(step, metrics)
                    elif step % log_interval == 0 or step == target_steps:
                        _flush_pending_losses(pending_losses, loss_history)

                    if checkpointer.should_save(step) or step == target_steps:
                        nnx.update(self.train_state.model, model_state)
                        nnx.update(self.train_state.optimizer, opt_state)
                        if checkpointer.save(
                            step,
                            self.train_state,
                            data_iter=grain_iter,
                            force=(step == target_steps),
                        ):
                            last_ckpt_step = step
            finally:
                _flush_pending_losses(pending_losses, loss_history)
                nnx.update(self.train_state.model, model_state)
                nnx.update(self.train_state.optimizer, opt_state)

            checkpointer.wait_until_finished()

        return TrainResult(
            final_step=self.train_state.step,
            loss_history=loss_history,
            eval_history=eval_history,
            last_checkpoint_step=last_ckpt_step,
            train_state=self.train_state,
        )
