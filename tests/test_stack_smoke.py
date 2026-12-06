"""Full-stack behavioral smoke tests for the WeDetect-JAX environment."""

from pathlib import Path

import grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from flax import nnx

from wedetect_jax.types import Precision


class _TinyDetectionHead(nnx.Module):
    """Minimal NHWC conv block for stack and buffer-donation verification."""

    def __init__(self, channels: int, *, rngs: nnx.Rngs) -> None:
        self.layers = nnx.List(
            [
                nnx.Conv(channels, channels, kernel_size=(3, 3), padding="SAME", rngs=rngs),
                nnx.Conv(channels, 4, kernel_size=(1, 1), padding="SAME", rngs=rngs),
            ]
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        h = nnx.silu(self.layers[0](x))
        return self.layers[1](h)


def test_jax_execution_and_precision_types() -> None:
    devices = jax.devices()
    platform = devices[0].platform
    assert platform in {"cpu", "gpu", "tpu"}

    @jax.jit
    def conv_nhwc(x: jax.Array, w: jax.Array) -> jax.Array:
        return jax.lax.conv_general_dilated(
            x,
            w,
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )

    expected_dtypes = {
        Precision.FLOAT32: jnp.float32,
        Precision.FLOAT16: jnp.float16,
        Precision.BFLOAT16: jnp.bfloat16,
    }
    key_x, key_w = jax.random.split(jax.random.key(0))
    for precision, expected_dtype in expected_dtypes.items():
        dtype = precision.to_dtype()
        assert dtype == expected_dtype
        x = jax.random.normal(key_x, (2, 16, 16, 3), dtype=dtype)
        w = jax.random.normal(key_w, (3, 3, 3, 4), dtype=dtype)
        y = conv_nhwc(x, w)
        assert y.shape == (2, 16, 16, 4)
        assert y.dtype == dtype
        assert y.device.platform == platform
        assert bool(jnp.all(jnp.isfinite(y)))


@pytest.mark.gpu
def test_jax_gpu_device_available() -> None:
    devices = jax.devices()
    assert devices[0].platform == "gpu"


def test_flax_nnx_and_optax_donated_training_reduces_loss() -> None:
    model = _TinyDetectionHead(channels=4, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(3e-2), wrt=nnx.Param)

    x = jax.random.normal(jax.random.key(1), (4, 16, 16, 4))
    target = x * 0.5

    @nnx.jit(donate_argnames=("model", "optimizer"))
    def train_step(
        model: _TinyDetectionHead,
        optimizer: nnx.Optimizer,
        batch_x: jax.Array,
        batch_y: jax.Array,
    ) -> jax.Array:
        def loss_fn(m: _TinyDetectionHead) -> jax.Array:
            preds = m(batch_x)
            return jnp.mean((preds - batch_y) ** 2)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    losses = [float(train_step(model, optimizer, x, target)) for _ in range(30)]
    assert losses[-1] < losses[0] * 0.5
    param_leaves = jax.tree.leaves(nnx.state(model, nnx.Param))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in param_leaves)


def test_grain_and_orbax_composite_checkpoint_roundtrip(tmp_path: Path) -> None:
    def make_dataset() -> grain.IterDataset:
        return grain.MapDataset.source(list(range(20))).seed(seed=42).shuffle().to_iter_dataset()

    ds_iter = iter(make_dataset())
    for _ in range(3):
        next(ds_iter)

    model = _TinyDetectionHead(channels=4, rngs=nnx.Rngs(7))
    saved_state = nnx.state(model)
    saved_arrays = [np.asarray(leaf) for leaf in jax.tree.leaves(saved_state)]

    ckpt_dir = tmp_path / "ckpt"
    with ocp.CheckpointManager(ckpt_dir) as mngr:
        mngr.save(
            step=3,
            args=ocp.args.Composite(
                model=ocp.args.StandardSave(saved_state),
                data_iter=grain.checkpoint.CheckpointSave(ds_iter),
            ),
            force=True,
        )
        mngr.wait_until_finished()

    fresh_model = _TinyDetectionHead(channels=4, rngs=nnx.Rngs(99))
    fresh_iter = iter(make_dataset())

    with ocp.CheckpointManager(ckpt_dir) as mngr:
        restored = mngr.restore(
            step=3,
            args=ocp.args.Composite(
                model=ocp.args.StandardRestore(nnx.state(fresh_model)),
                data_iter=grain.checkpoint.CheckpointRestore(fresh_iter),
            ),
        )

    nnx.update(fresh_model, restored["model"])
    restored_arrays = [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.state(fresh_model))]
    for expected, actual in zip(saved_arrays, restored_arrays, strict=True):
        np.testing.assert_array_equal(actual, expected)

    expected_next = [next(ds_iter) for _ in range(5)]
    actual_next = [next(fresh_iter) for _ in range(5)]
    assert actual_next == expected_next
