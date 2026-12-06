"""Orbax v1 composite checkpointing for model, optimizer, EMA, RNG, and Grain iterators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from flax import nnx
from orbax.checkpoint.experimental import v1 as ocp_v1

from wedetect_jax.data import GrainIteratorCheckpointable
from wedetect_jax.training._ema import EMAState

if TYPE_CHECKING:
    from types import TracebackType

    import grain

    from wedetect_jax.training._config import CheckpointConfig


@dataclass(slots=True)
class TrainState[M: nnx.Module]:
    """Mutable container holding live WeDetect-JAX training state.

    Attributes:
        model: Live Flax NNX module (``WeDetect``, ``WeDetectUni``, ``WeDetectRef``,
            or ``WeDetectRefGrounding``).
        optimizer: Flax ``nnx.Optimizer`` tracking Optax state over ``nnx.Param``.
        ema_state: Optional deep-copied shadow :class:`EMAState`.
        step: Completed optimization step count.
        rng_key: Typed PRNG key created via ``jax.random.key`` for outer loop randomness.
    """

    model: M
    optimizer: nnx.Optimizer[M]
    ema_state: EMAState | None
    step: int
    rng_key: jax.Array


def _normalize_checkpoint_dir(raw: epath.PathLike) -> epath.Path:
    """Convert ``raw`` to an ``etils.epath.Path``, resolving local filesystem paths only."""
    path = epath.Path(raw)
    if "://" in str(path):
        return path
    return path.resolve()


class TrainingCheckpointer:
    """Atomic, asynchronous Orbax v1 composite checkpointer for WeDetect-JAX training state.

    Saves and restores:
    - ``model``: full ``nnx.state(model)`` (``Param``, ``BatchStat``, and dropout RNG state).
    - ``optimizer``: full ``nnx.state(optimizer)`` (Optax moments and step counters).
    - ``ema``: optional shadow EMA ``nnx.State`` when EMA is enabled.
    - ``data_iter``: optional Grain ``DatasetIterator`` via :class:`GrainIteratorCheckpointable`.
    - ``meta``: JSON metadata carrying ``step``, ``ema_step``, and typed ``rng_key`` data
      serialized via ``jax.random.key_data`` / restored via ``jax.random.wrap_key_data``.

    Args:
        config: Frozen :class:`CheckpointConfig`.
    """

    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        self.directory = _normalize_checkpoint_dir(config.directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        registry = ocp_v1.handlers.local_registry()
        registry.add(ocp_v1.handlers.JsonHandler, checkpointable_name="meta")

        context = ocp_v1.Context()
        context.array.saving = ocp_v1.options.ArrayOptions.Saving(use_ocdbt=config.use_ocdbt)
        context.checkpointables.registry = registry

        save_policy = cast(
            "ocp_v1.training.save_decision_policies.SaveDecisionPolicy",
            ocp_v1.training.save_decision_policies.FixedIntervalPolicy(config.save_interval_steps),
        )
        preservation_policy = cast(
            "ocp_v1.training.preservation_policies.PreservationPolicy",
            ocp_v1.training.preservation_policies.LatestN(config.max_to_keep),
        )
        self._checkpointer = ocp_v1.training.Checkpointer(
            self.directory,
            context=context,
            save_decision_policy=save_policy,
            preservation_policy=preservation_policy,
        )

    def __enter__(self) -> TrainingCheckpointer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def latest_step(self) -> int | None:
        """Latest committed checkpoint step on disk, or ``None`` if empty."""
        latest = self._checkpointer.latest
        return None if latest is None else latest.step

    def all_steps(self) -> list[int]:
        """Sorted list of all committed checkpoint steps on disk."""
        return [ckpt.step for ckpt in self._checkpointer.checkpoints]

    def should_save(self, step: int) -> bool:
        """Return whether ``step`` satisfies the configured save interval."""
        return self._checkpointer.should_save(step)

    def wait_until_finished(self) -> None:
        """Block until any asynchronous Orbax background save completes."""
        self._checkpointer.wait()

    def close(self) -> None:
        """Flush pending saves and close the underlying Orbax v1 checkpointer."""
        self._checkpointer.wait()
        self._checkpointer.close()

    def save(
        self,
        step: int,
        train_state: TrainState[Any],
        data_iter: grain.DatasetIterator[Any] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Save a composite checkpoint at ``step``.

        Args:
            step: Optimization step number.
            train_state: Live :class:`TrainState`.
            data_iter: Optional Grain iterator to checkpoint alongside model state.
            force: Save even if ``step`` is not on ``save_interval_steps``.

        Returns:
            ``True`` if a checkpoint save was initiated, ``False`` otherwise.
        """
        key_data = np.asarray(jax.random.key_data(train_state.rng_key), dtype=np.uint32).tolist()
        meta: dict[str, Any] = {
            "step": step,
            "rng_key_data": key_data,
        }
        checkpointables: dict[str, Any] = {
            "model": nnx.state(train_state.model),
            "optimizer": nnx.state(train_state.optimizer),
            "meta": meta,
        }
        if train_state.ema_state is not None:
            checkpointables["ema"] = train_state.ema_state.state
            meta["ema_step"] = int(np.asarray(train_state.ema_state.step))
        if data_iter is not None:
            checkpointables["data_iter"] = GrainIteratorCheckpointable(data_iter)

        if self.config.enable_async:
            response = self._checkpointer.save_checkpointables_async(
                step=step,
                checkpointables=checkpointables,
                force=force,
            )
            return response is not None
        return self._checkpointer.save_checkpointables(
            step=step,
            checkpointables=checkpointables,
            force=force,
        )

    def restore(
        self,
        train_state: TrainState[Any],
        data_iter: grain.DatasetIterator[Any] | None = None,
        *,
        step: int | None = None,
    ) -> int:
        """Restore a composite checkpoint into ``train_state`` (and optional ``data_iter``).

        Args:
            train_state: Target :class:`TrainState` updated in-place.
            data_iter: Optional Grain iterator restored in-place.
            step: Explicit step to restore; defaults to :attr:`latest_step`.

        Returns:
            Restored step number (``0`` if no checkpoint exists when ``step is None``).

        Raises:
            FileNotFoundError: If an explicit ``step`` was requested that does not exist.
        """
        target_step = self.latest_step if step is None else step
        if target_step is None:
            return 0
        if target_step not in self.all_steps():
            msg = f"Checkpoint step {target_step} not found in '{self.directory}'."
            raise FileNotFoundError(msg)

        abstract_checkpointables: dict[str, Any] = {
            "model": nnx.state(train_state.model),
            "optimizer": nnx.state(train_state.optimizer),
            "meta": None,
        }
        if train_state.ema_state is not None:
            abstract_checkpointables["ema"] = train_state.ema_state.state
        if data_iter is not None:
            abstract_checkpointables["data_iter"] = GrainIteratorCheckpointable(data_iter)

        restored = self._checkpointer.load_checkpointables(
            step=target_step,
            abstract_checkpointables=abstract_checkpointables,
        )

        nnx.update(train_state.model, restored["model"])
        nnx.update(train_state.optimizer, restored["optimizer"])

        meta = restored["meta"]
        restored_step = int(meta.get("step", target_step))
        train_state.step = restored_step

        if train_state.ema_state is not None and "ema" in restored:
            ema_step_val = int(meta.get("ema_step", restored_step))
            step_dtype = train_state.ema_state.step.dtype
            ema_step_arr = jnp.asarray(ema_step_val, dtype=step_dtype)
            prev_sharding = getattr(train_state.ema_state.step, "sharding", None)
            if prev_sharding is not None:
                ema_step_arr = jax.device_put(ema_step_arr, prev_sharding)
            train_state.ema_state = EMAState(state=restored["ema"], step=ema_step_arr)

        if "rng_key_data" in meta:
            key_arr = jnp.asarray(meta["rng_key_data"], dtype=jnp.uint32)
            train_state.rng_key = jax.random.wrap_key_data(key_arr)
        return restored_step
