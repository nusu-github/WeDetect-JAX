"""Multi-device AxisType.Explicit SPMD sharding and 1-device vs 2-device parity tests."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import numpy as np
import pytest
from jax.sharding import AxisType, PartitionSpec

from wedetect_jax.training import (
    DataParallelMesh,
    create_data_parallel_sharding,
    data_sharding,
    is_explicit_mesh,
    replicated_sharding,
    shard_batch,
)


def test_data_parallel_mesh_explicit_and_auto_apis() -> None:
    mesh = create_data_parallel_sharding()
    assert isinstance(mesh, DataParallelMesh)
    assert mesh.num_devices >= 1
    assert mesh.is_explicit is True
    assert is_explicit_mesh(mesh) is True
    assert is_explicit_mesh(mesh.mesh) is True
    assert mesh.mesh.axis_types == (AxisType.Explicit,)
    assert mesh.replicated_sharding == replicated_sharding(mesh)
    assert mesh.data_sharding == data_sharding(mesh)

    auto_mesh = DataParallelMesh.create(explicit=False)
    assert auto_mesh.is_explicit is False
    assert is_explicit_mesh(auto_mesh) is False
    assert auto_mesh.mesh.axis_types == (AxisType.Auto,)

    batch = {
        "image": np.zeros((mesh.num_devices * 2, 16, 16, 3), dtype=np.float32),
        "text_embeddings": np.zeros((4, 32), dtype=np.float32),
        "weight": np.asarray(1.0, dtype=np.float32),
    }
    sharded = shard_batch(mesh, batch, replicated_keys={"text_embeddings"})
    assert is_explicit_mesh(sharded["image"]) is True
    assert jax.typeof(sharded["image"]).sharding.spec == PartitionSpec("data", None, None, None)
    assert jax.typeof(sharded["text_embeddings"]).sharding.spec == PartitionSpec(None, None)
    assert jax.typeof(sharded["weight"]).sharding.spec == PartitionSpec()

    local_sharded = mesh.shard_process_local_batch(batch, replicated_keys={"text_embeddings"})
    assert jax.typeof(local_sharded["image"]).sharding.spec == PartitionSpec(
        "data", None, None, None
    )
    assert jax.typeof(local_sharded["text_embeddings"]).sharding.spec == PartitionSpec(None, None)
    assert jax.typeof(local_sharded["weight"]).sharding.spec == PartitionSpec()

    with pytest.raises(ValueError, match="At least one JAX device"):
        create_data_parallel_sharding(devices=[])


_TWO_DEVICE_PARITY_SCRIPT = """
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import AxisType, PartitionSpec

from wedetect_jax.losses import DetectionLossConfig
from wedetect_jax.models import build_wedetect, build_wedetect_uni
from wedetect_jax.training import (
    LRScheduleType,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    build_optimizer,
    create_data_parallel_sharding,
    init_ema,
    is_explicit_mesh,
    replicate_module,
    wedetect_eval_step,
    wedetect_train_step,
    wedetect_uni_train_step,
)

all_devices = jax.devices()
assert len(all_devices) == 2, f"Expected 2 simulated CPU devices, got {len(all_devices)}"

mesh_1d = create_data_parallel_sharding(devices=[all_devices[0]])
mesh_2d = create_data_parallel_sharding(devices=all_devices)
assert mesh_1d.num_devices == 1
assert mesh_2d.num_devices == 2
assert is_explicit_mesh(mesh_1d)
assert is_explicit_mesh(mesh_2d)
assert mesh_2d.mesh.axis_types == (AxisType.Explicit,)

# Shared deterministic batch of global size B=2 (1 sample per device on 2 devices).
rng = np.random.default_rng(7)
images = rng.uniform(0.0, 1.0, size=(2, 64, 64, 3)).astype(np.float32)
gt_bboxes = np.array(
    [
        [[6.0, 6.0, 58.0, 58.0], [0.0, 0.0, 0.0, 0.0]],
        [[8.0, 8.0, 56.0, 56.0], [0.0, 0.0, 0.0, 0.0]],
    ],
    dtype=np.float32,
)
gt_labels = np.array([[0, 0], [1, 0]], dtype=np.int32)
gt_mask = np.array([[True, False], [True, False]])
text_emb = rng.standard_normal((4, 32)).astype(np.float32)
text_emb /= np.linalg.norm(text_emb, axis=-1, keepdims=True)

raw_batch = {
    "image": images,
    "gt_bboxes": gt_bboxes,
    "gt_labels": gt_labels,
    "gt_mask": gt_mask,
    "text_embeddings": text_emb,
}

# Use eps=1e-5 in the parity test so near-zero float32 gradient rounding noise (~1e-7)
# across 2-device all-reduce order is not amplified by Adam's 1 / eps denominator.
cfg = TrainingConfig(
    optimizer=OptimizerConfig(lr=5e-4, weight_decay=0.05, eps=1e-5, grad_clip_norm=10.0),
    scheduler=SchedulerConfig(schedule=LRScheduleType.CONSTANT, warmup_steps=0),
    loss=DetectionLossConfig(),
    num_steps=4,
)

# --- 1. WeDetect 1-device vs 2-device Explicit Sharding numerical parity ---
def run_wedetect(mesh):
    model = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(42))
    opt = nnx.Optimizer(model, build_optimizer(model, cfg), wrt=nnx.Param)
    ema = init_ema(model)
    replicate_module(mesh, model)
    replicate_module(mesh, opt)
    ema = mesh.replicate_state(ema)
    batch = mesh.shard_batch(raw_batch, replicated_keys={"text_embeddings"})
    assert jax.typeof(batch["image"]).sharding.spec == PartitionSpec("data", None, None, None)
    assert jax.typeof(batch["image"]).sharding.mesh.axis_types == (AxisType.Explicit,)
    shards = batch["image"].addressable_shards
    assert len(shards) == mesh.num_devices
    assert all(s.data.shape == (2 // mesh.num_devices, 64, 64, 3) for s in shards)

    metrics_list = []
    for _ in range(2):
        metrics, ema = wedetect_train_step(
            model,
            opt,
            ema,
            batch["image"],
            batch["gt_bboxes"],
            batch["gt_labels"],
            batch["gt_mask"],
            text_embeddings=batch["text_embeddings"],
            loss_config=cfg.loss,
            ema_decay=jnp.asarray(0.9, dtype=jnp.float32),
        )
        metrics_list.append(metrics)
    eval_out = wedetect_eval_step(
        model,
        batch["image"],
        batch["gt_bboxes"],
        batch["gt_labels"],
        batch["gt_mask"],
        text_embeddings=batch["text_embeddings"],
        loss_config=cfg.loss,
    )
    return model, ema, metrics_list, eval_out

m1, ema1, met1, ev1 = run_wedetect(mesh_1d)
m2, ema2, met2, ev2 = run_wedetect(mesh_2d)

metric_fields = ("total_loss", "loss_cls", "loss_bbox", "loss_dfl", "num_positives", "grad_norm")
for step_idx, (a, b) in enumerate(zip(met1, met2, strict=True)):
    for field_name in metric_fields:
        np.testing.assert_allclose(
            float(getattr(b, field_name)),
            float(getattr(a, field_name)),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"WeDetect step {step_idx} mismatch on {field_name}",
        )

np.testing.assert_allclose(float(ev2.total_loss), float(ev1.total_loss), rtol=1e-4, atol=1e-4)

for p1, p2 in zip(
    jax.tree.leaves(nnx.state(m1, (nnx.Param, nnx.BatchStat))),
    jax.tree.leaves(nnx.state(m2, (nnx.Param, nnx.BatchStat))),
    strict=True,
):
    np.testing.assert_allclose(np.asarray(p2), np.asarray(p1), rtol=1e-4, atol=1e-4)

for e1, e2 in zip(
    jax.tree.leaves(ema1.state),
    jax.tree.leaves(ema2.state),
    strict=True,
):
    np.testing.assert_allclose(np.asarray(e2), np.asarray(e1), rtol=1e-4, atol=1e-4)

# --- 2. WeDetectUni 1-device vs 2-device Explicit Sharding numerical parity ---
def run_wedetect_uni(mesh):
    model = build_wedetect_uni("micro-uni", num_prompts=8, rngs=nnx.Rngs(99))
    opt = nnx.Optimizer(model, build_optimizer(model, cfg), wrt=nnx.Param)
    ema = init_ema(model)
    replicate_module(mesh, model)
    replicate_module(mesh, opt)
    ema = mesh.replicate_state(ema)
    batch = mesh.shard_batch(
        {k: raw_batch[k] for k in ("image", "gt_bboxes", "gt_labels", "gt_mask")}
    )
    metrics, ema = wedetect_uni_train_step(
        model,
        opt,
        ema,
        batch["image"],
        batch["gt_bboxes"],
        batch["gt_mask"],
        gt_labels=batch["gt_labels"],
        loss_config=cfg.loss,
        ema_decay=jnp.asarray(0.9, dtype=jnp.float32),
    )
    return model, ema, metrics

u1, uema1, umet1 = run_wedetect_uni(mesh_1d)
u2, uema2, umet2 = run_wedetect_uni(mesh_2d)

for field_name in metric_fields:
    np.testing.assert_allclose(
        float(getattr(umet2, field_name)),
        float(getattr(umet1, field_name)),
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"WeDetectUni mismatch on {field_name}",
    )

for p1, p2 in zip(
    jax.tree.leaves(nnx.state(u1, (nnx.Param, nnx.BatchStat))),
    jax.tree.leaves(nnx.state(u2, (nnx.Param, nnx.BatchStat))),
    strict=True,
):
    np.testing.assert_allclose(np.asarray(p2), np.asarray(p1), rtol=1e-4, atol=1e-4)
"""


def test_explicit_sharding_two_device_cpu_parity_wedetect_and_uni() -> None:
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    proc = subprocess.run(
        [sys.executable, "-c", _TWO_DEVICE_PARITY_SCRIPT],
        env=env,
        check=False,
        capture_output=True,
    )
    assert proc.returncode == 0, (
        f"2-device CPU Explicit Sharding parity subprocess failed:\n"
        f"STDOUT:\n{proc.stdout.decode()}\nSTDERR:\n{proc.stderr.decode()}"
    )
