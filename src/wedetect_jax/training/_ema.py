"""Pure-functional Exponential Moving Average (EMA) utilities for Flax NNX models."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx


class EMAState(NamedTuple):
    """Pure-functional JAX PyTree holding EMA shadow parameters and update step count.

    Attributes:
        state: Deep-copied :class:`flax.nnx.State` holding ``Param`` and ``BatchStat`` arrays.
        step: Scalar ``int32`` counter tracking completed EMA updates.
    """

    state: nnx.State
    step: jax.Array


def init_ema(model: nnx.Module) -> EMAState:
    """Create a deep-copied :class:`EMAState` mirroring all ``Param`` and ``BatchStat`` leaves.

    Uses ``nnx.split`` and ``jnp.copy`` so EMA buffers never alias live model arrays
    donated to ``nnx.jit(donate_argnames=...)``.

    Args:
        model: Flax NNX module to mirror.

    Returns:
        Initialized :class:`EMAState` at ``step=0``.
    """
    _, tracked_state, _ = nnx.split(model, (nnx.Param, nnx.BatchStat), ...)
    return EMAState(
        state=jax.tree.map(jnp.copy, tracked_state),
        step=jnp.asarray(0, dtype=jnp.int32),
    )


def effective_ema_decay(
    decay: float,
    step: jax.Array | int,
    *,
    warmup_steps: int = 0,
) -> jax.Array:
    """Compute effective EMA decay at ``step``, applying optional warmup ramp.

    Args:
        decay: Target EMA decay rate in ``[0, 1)``.
        step: Current optimization step.
        warmup_steps: When ``> 0``, ramps decay via ``min(decay, (1 + step) / (10 + step))``
            over the warmup phase.

    Returns:
        Scalar ``float32`` effective decay rate.
    """
    target = jnp.asarray(decay, dtype=jnp.float32)
    if warmup_steps <= 0:
        return target
    step_f = jnp.asarray(step, dtype=jnp.float32)
    ramp = (1.0 + step_f) / (10.0 + step_f)
    return jnp.minimum(target, ramp)


def update_ema(
    ema_state: EMAState,
    model: nnx.Module,
    decay: float | jax.Array,
) -> EMAState:
    """Compute the next :class:`EMAState` via ``decay * ema + (1 - decay) * current``.

    Pure functional (zero side-effects inside ``@jax.jit`` / ``@nnx.jit``). Floating-point
    leaves are exponentially smoothed; non-floating leaves are copied from ``model``.

    Args:
        ema_state: Current shadow :class:`EMAState`.
        model: Live module containing updated ``Param`` and ``BatchStat`` leaves.
        decay: Scalar EMA decay rate in ``[0, 1)``.

    Returns:
        Updated :class:`EMAState` with incremented ``step`` and matching PyTree structure.
    """
    _, current_state, _ = nnx.split(model, (nnx.Param, nnx.BatchStat), ...)
    decay_arr = jnp.asarray(decay, dtype=jnp.float32)

    def _blend(ema_leaf: jax.Array, cur_leaf: jax.Array) -> jax.Array:
        if jnp.issubdtype(ema_leaf.dtype, jnp.floating):
            d = decay_arr.astype(ema_leaf.dtype)
            one_minus_d = jnp.asarray(1.0, dtype=ema_leaf.dtype) - d
            return d * ema_leaf + one_minus_d * cur_leaf.astype(ema_leaf.dtype)
        return cur_leaf

    next_state = jax.tree.map(_blend, ema_state.state, current_state)
    next_step = ema_state.step + jnp.asarray(1, dtype=ema_state.step.dtype)
    return EMAState(state=next_state, step=next_step)


def apply_ema(model: nnx.Module, ema_state: EMAState) -> None:
    """Overwrite ``model``'s ``Param`` and ``BatchStat`` leaves in-place from ``ema_state``.

    Copies arrays via ``jnp.copy`` to avoid buffer aliasing with ``ema_state``.
    """
    nnx.update(model, jax.tree.map(jnp.copy, ema_state.state))


def ema_model[M: nnx.Module](model: M, ema_state: EMAState) -> M:
    """Return a non-destructive cloned copy of ``model`` with ``ema_state`` installed.

    Args:
        model: Source Flax NNX module (left unmodified).
        ema_state: Shadow :class:`EMAState` to install into the copy.

    Returns:
        Independent module copy of type ``M`` holding EMA weights and batch statistics.
    """
    graphdef, full_state = nnx.split(model)
    cloned: M = nnx.merge(graphdef, jax.tree.map(jnp.copy, full_state))
    apply_ema(cloned, ema_state)
    return cloned
