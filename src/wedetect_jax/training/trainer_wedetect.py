"""Shardy distributed trainer & Orbax v1 checkpointing for WeDetect (all 4 modes).

Adheres strictly to JAX 2026 standards:
  - ``jax.make_mesh(..., axis_types=(AxisType.Explicit,))`` Shardy data parallelism
  - Pure ``@nnx.jit`` training step returning device ``TrainMetrics`` (``J-SANS-IO-STEP``,
    ``J-ASYNC-HOTPATH``: zero ``.item()``, ``float()``, or ``print()`` inside JIT)
  - ``orbax.checkpoint.experimental.v1.training.Checkpointer`` atomic model + Grain state save/load
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import flax.nnx as nnx
import grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.training.losses import yolo_world_loss
from wedetect_jax.training.optim import (
    WeDetectTrainMode,
    WeDetectTrainPair,
    get_wedetect_freeze_flags,
)
from wedetect_jax.types import TrainMetrics


def make_data_mesh(num_devices: int | None = None) -> Mesh:
    """Create a 1D ``('data',)`` Shardy mesh with ``AxisType.Explicit``."""
    devs = jax.devices()
    n = len(devs) if num_devices is None else min(num_devices, len(devs))
    return jax.make_mesh((n,), ("data",), axis_types=(AxisType.Explicit,), devices=devs[:n])


def replicate_nnx_on_mesh(obj: Any, mesh: Mesh) -> None:
    """Replicate all array leaves of an NNX Module or Optimizer across ``mesh``."""
    rep = NamedSharding(mesh, P())
    st = nnx.state(obj)
    nnx.update(obj, jax.tree.map(lambda a: jax.device_put(a, rep), st))


def shard_batch_on_mesh(batch: dict[str, np.ndarray], mesh: Mesh) -> dict[str, jax.Array]:
    """Place a host NumPy batch onto ``mesh`` sharded along leading ``'data'`` axis."""
    out: dict[str, jax.Array] = {}
    for k, v in batch.items():
        arr = np.asarray(v)
        spec = P("data", *([None] * (arr.ndim - 1))) if arr.ndim >= 1 else P()
        out[k] = jax.device_put(jnp.asarray(arr), NamedSharding(mesh, spec))
    return out


def make_wedetect_train_step(
    *,
    mode: WeDetectTrainMode,
    num_classes: int,
    global_batch_size: int,
    donate_state: bool = True,
) -> Callable[[WeDetectTrainPair, nnx.Optimizer, dict[str, jax.Array]], TrainMetrics]:
    """Build a pure ``@nnx.jit`` training step for any WeDetect training mode.

    When ``donate_state=True`` (default), ``train_pair`` and ``optimizer`` buffers are donated
    in-place via ``donate_argnums=(0, 1)``, avoiding duplicate parameter + AdamW moment copies
    in GPU VRAM during each update step.
    """
    freeze_flags = get_wedetect_freeze_flags(mode)
    is_open_vocab = mode in ("ov_full", "ov_mask_refine")

    @nnx.jit(donate_argnums=(0, 1) if donate_state else ())
    def _train_step(
        train_pair: WeDetectTrainPair,
        optimizer: nnx.Optimizer,
        batch: dict[str, jax.Array],
    ) -> TrainMetrics:
        images = batch["images"]
        gt_bboxes = batch["gt_bboxes"]
        gt_labels = batch["gt_labels"]
        gt_valid = batch["gt_valid_mask"]

        def _loss_fn(
            pair: WeDetectTrainPair,
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            if is_open_vocab:
                assert pair.text is not None, "Open-vocabulary training requires `pair.text`."
                assert isinstance(pair.vision, WeDetectVisionTower)
                txt_ids = batch["text_input_ids"]  # (B, K, L)
                txt_mask = batch["text_attention_mask"]  # (B, K, L)
                msh = jax.typeof(txt_ids).sharding.mesh
                if not msh.empty:
                    gdef_t, t_state = nnx.split(pair.text)
                    pure_t = nnx.to_pure_dict(t_state)
                    auto_txt = cast(Any, jax.sharding.auto_axes)(
                        lambda pst, ids, msk: jax.vmap(
                            lambda ids_k, m_k: nnx.merge(gdef_t, pst)(ids_k, m_k, l2_normalize=True)
                        )(ids, msk),
                        out_sharding=NamedSharding(msh, P("data", None, None)),
                    )
                    txt_feats = auto_txt(pure_t, txt_ids, txt_mask)
                else:
                    txt_feats = jax.vmap(
                        lambda ids_k, m_k: pair.text(ids_k, m_k, l2_normalize=True)  # type: ignore[union-attr]
                    )(txt_ids, txt_mask)
                preds = pair.vision.forward_train(
                    images,
                    txt_feats,
                    normalize_text=False,
                    freeze_backbone=freeze_flags["freeze_backbone"],
                    freeze_neck=freeze_flags["freeze_neck"],
                    freeze_head=freeze_flags["freeze_head"],
                )
            else:
                assert isinstance(pair.vision, WeDetectProposalTower)
                preds = pair.vision.forward_train(
                    images,
                    normalize_prompts=(mode == "closed_set"),
                    freeze_backbone=freeze_flags["freeze_backbone"],
                    freeze_neck=freeze_flags["freeze_neck"],
                    freeze_head=freeze_flags["freeze_head"],
                    freeze_prompt=freeze_flags["freeze_prompt"],
                )

            total, parts, _ = yolo_world_loss(
                preds,
                gt_bboxes=gt_bboxes,
                gt_labels=gt_labels,
                gt_valid_mask=gt_valid,
                num_classes=num_classes,
                global_batch_size=global_batch_size,
            )
            return total, parts

        (_, parts), grads = nnx.value_and_grad(_loss_fn, has_aux=True)(train_pair)
        gnorm = optax.global_norm(grads)
        optimizer.update(train_pair, grads)
        return TrainMetrics(
            loss_total=parts["loss_total"],
            loss_cls=parts["loss_cls"],
            loss_bbox=parts["loss_bbox"],
            loss_dfl=parts["loss_dfl"],
            grad_norm=gnorm,
        )

    return _train_step


def save_orbax_v1_checkpoint(
    ckpt_dir: str | Path,
    step: int,
    module: nnx.Module,
    optimizer: nnx.Optimizer,
    grain_iterator: grain.DatasetIterator | None = None,
) -> Path:
    """Atomically save NNX model + optimizer state via ``orbax.checkpoint.experimental.v1``."""
    from orbax.checkpoint.experimental import v1 as ocp

    root = Path(ckpt_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    model_flat = {
        ".".join(str(p) for p in path): jnp.asarray(leaf)
        for path, leaf in nnx.to_flat_state(nnx.state(module))
    }
    opt_flat = {
        ".".join(str(p) for p in path): jnp.asarray(leaf)
        for path, leaf in nnx.to_flat_state(nnx.state(optimizer))
    }
    payload = {
        "step": jnp.asarray(step, dtype=jnp.int32),
        "model": model_flat,
        "optimizer": opt_flat,
    }
    with ocp.training.Checkpointer(str(root)) as ckptr:
        ckptr.save(step, payload)
        ckptr.wait()

    if grain_iterator is not None:
        state_file = root / f"grain_state_step_{step}.json"
        raw_state = grain_iterator.get_state()
        if isinstance(raw_state, bytes):
            state_file.write_bytes(raw_state)
        else:
            state_file.write_text(json.dumps(raw_state), encoding="utf-8")
    return root


def restore_orbax_v1_checkpoint(
    ckpt_dir: str | Path,
    module: nnx.Module,
    optimizer: nnx.Optimizer,
    *,
    step: int | None = None,
    grain_iterator: grain.DatasetIterator | None = None,
) -> int:
    """Restore NNX model + optimizer (+ optional Grain iterator) from Orbax v1 checkpoint."""
    from orbax.checkpoint.experimental import v1 as ocp

    root = Path(ckpt_dir).resolve()
    model_paths = {
        ".".join(str(p) for p in path): (path, jnp.asarray(leaf))
        for path, leaf in nnx.to_flat_state(nnx.state(module))
    }
    opt_paths = {
        ".".join(str(p) for p in path): (path, jnp.asarray(leaf))
        for path, leaf in nnx.to_flat_state(nnx.state(optimizer))
    }
    abstract_payload = {
        "step": jnp.asarray(0, dtype=jnp.int32),
        "model": {k: v[1] for k, v in model_paths.items()},
        "optimizer": {k: v[1] for k, v in opt_paths.items()},
    }

    with ocp.training.Checkpointer(str(root)) as ckptr:
        target_step = ckptr.latest.step if (step is None and ckptr.latest is not None) else step
        if target_step is None:
            raise FileNotFoundError(f"No Orbax v1 checkpoints found in {root}")
        restored = ckptr.load(target_step, abstract_payload)

    nnx.update(
        module,
        nnx.from_flat_state([(model_paths[k][0], v) for k, v in restored["model"].items()]),
    )
    nnx.update(
        optimizer,
        nnx.from_flat_state([(opt_paths[k][0], v) for k, v in restored["optimizer"].items()]),
    )

    if grain_iterator is not None:
        state_file = root / f"grain_state_step_{target_step}.json"
        if state_file.is_file():
            expects_bytes = isinstance(grain_iterator.get_state(), bytes)
            if expects_bytes:
                grain_iterator.set_state(state_file.read_bytes())
            else:
                txt = state_file.read_text(encoding="utf-8")
                grain_iterator.set_state(json.loads(txt))

    return int(jax.device_get(restored["step"]))
