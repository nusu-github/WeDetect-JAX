"""Numerical parity tests for ConvNeXtBlock and ConvNeXt vs upstream PyTorch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.backbones import (
    ConvNeXt,
    ConvNeXtBlock,
    convnext_micro_config,
    convnext_tiny_config,
)

torch = pytest.importorskip("torch")

from tests.parity._torch_refs import (  # noqa: E402
    TorchConvNeXtCustom,
    cleanup_memory,
    copy_convnext,
    copy_convnext_block,
    load_upstream_anything_models,
    max_abs_diff,
    nchw_to_nhwc,
    nhwc_to_nchw,
    randomize_module_params,
)

pytestmark = pytest.mark.parity


def test_convnext_block_forward_and_backward_parity() -> None:
    """Verify ConvNeXtBlock forward and backward gradients vs upstream Block."""
    torch.manual_seed(0)
    up = load_upstream_anything_models()
    dim = 32
    pt_blk = up.Block(dim=dim, drop_path=0.0, layer_scale_init_value=1e-6)
    randomize_module_params(pt_blk, seed=10)
    pt_blk.eval()

    jx_blk = ConvNeXtBlock(
        dim=dim, drop_path_rate=0.0, layer_scale_init_value=1e-6, rngs=nnx.Rngs(0)
    )
    copy_convnext_block(pt_blk, jx_blk)

    rng = np.random.default_rng(1)
    x_nhwc = rng.standard_normal((2, 16, 20, dim), dtype=np.float32)
    w_loss = rng.standard_normal((2, 16, 20, dim), dtype=np.float32)

    # PyTorch forward + backward
    x_pt = torch.from_numpy(nhwc_to_nchw(x_nhwc)).requires_grad_(True)
    w_pt = torch.from_numpy(nhwc_to_nchw(w_loss))
    y_pt = pt_blk(x_pt)
    loss_pt = (y_pt * w_pt).mean()
    loss_pt.backward()

    # JAX forward + backward
    def loss_fn(model: ConvNeXtBlock, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = model(x, deterministic=True)
        return jnp.mean(y * jnp.asarray(w_loss)), y

    (loss_jx, y_jx), (grads_jx, dx_jx) = nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
        jx_blk, jnp.asarray(x_nhwc)
    )

    fwd_diff = max_abs_diff(y_jx, nchw_to_nhwc(y_pt.detach().numpy()))
    dx_diff = max_abs_diff(dx_jx, nchw_to_nhwc(x_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    dw_diff = max_abs_diff(
        grads_jx.dwconv.kernel[...],
        np.transpose(pt_blk.dwconv.weight.grad.detach().numpy(), (2, 3, 1, 0)),
    )
    pw1_diff = max_abs_diff(
        grads_jx.pwconv1.kernel[...],
        pt_blk.pwconv1.weight.grad.detach().numpy().T,
    )
    gamma_diff = max_abs_diff(grads_jx.gamma[...], pt_blk.gamma.grad.detach().numpy())

    print(
        f"[parity] ConvNeXtBlock: fwd={fwd_diff:.3e}, dx={dx_diff:.3e}, "
        f"dwconv={dw_diff:.3e}, pwconv1={pw1_diff:.3e}, gamma={gamma_diff:.3e}"
    )
    assert fwd_diff < 1e-5
    assert dx_diff < 1e-5
    assert dw_diff < 1e-5
    assert pw1_diff < 1e-5
    assert gamma_diff < 1e-5
    assert abs(float(loss_jx) - float(loss_pt.item())) < 1e-5

    cleanup_memory()


@pytest.mark.parametrize("train_mode", [False, True])
def test_convnext_micro_forward_and_backward_parity(train_mode: bool) -> None:
    """Verify full ConvNeXt-Micro (c1..c4) forward & backward parity in eval and train modes."""
    torch.manual_seed(2)
    cfg = convnext_micro_config(drop_path_rate=0.0)
    pt_bb = TorchConvNeXtCustom(depths=cfg.depths, dims=cfg.dims)
    randomize_module_params(pt_bb, seed=20)
    pt_bb.train(train_mode)

    jx_bb = ConvNeXt(cfg, rngs=nnx.Rngs(2))
    copy_convnext(pt_bb, jx_bb)

    rng = np.random.default_rng(22)
    x_nhwc = rng.standard_normal((2, 64, 96, 3), dtype=np.float32)

    x_pt = torch.from_numpy(nhwc_to_nchw(x_nhwc)).requires_grad_(True)
    pt_outs = pt_bb(x_pt)
    loss_pt = sum((o * o).mean() for o in pt_outs)
    loss_pt.backward()  # type: ignore[union-attr]

    @nnx.jit
    def step_fn(
        model: ConvNeXt, x: jax.Array
    ) -> tuple[tuple[jax.Array, tuple[jax.Array, ...]], tuple[nnx.State, jax.Array]]:
        def loss_fn(m: ConvNeXt, inp: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
            outs = m(inp, train=train_mode)
            loss = sum(jnp.mean(o * o) for o in outs)
            return loss, outs  # type: ignore[return-value]

        return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(model, x)

    (loss_jx, jx_outs), (grads_jx, dx_jx) = step_fn(jx_bb, jnp.asarray(x_nhwc))

    assert len(jx_outs) == len(pt_outs) == 4
    stage_diffs = []
    for i, (pt_o, jx_o) in enumerate(zip(pt_outs, jx_outs, strict=True)):
        pt_nhwc = nchw_to_nhwc(pt_o.detach().numpy())
        assert np.asarray(jx_o).shape == pt_nhwc.shape, f"Stage {i} shape mismatch"
        diff = max_abs_diff(jx_o, pt_nhwc)
        stage_diffs.append(diff)
        assert diff < 1e-4, f"Stage {i} forward diff {diff:.3e}"

    dx_diff = max_abs_diff(dx_jx, nchw_to_nhwc(x_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    stem_w_diff = max_abs_diff(
        grads_jx.downsample_layers[0].layers[0].kernel[...],
        np.transpose(pt_bb.downsample_layers[0][0].weight.grad.detach().numpy(), (2, 3, 1, 0)),
    )
    last_gamma_diff = max_abs_diff(
        grads_jx.stages[3][0].gamma[...],
        pt_bb.stages[3][0].gamma.grad.detach().numpy(),
    )
    mode_tag = "train" if train_mode else "eval"
    print(
        f"[parity] ConvNeXt-micro ({mode_tag}): max_stage_fwd={max(stage_diffs):.3e}, "
        f"dx={dx_diff:.3e}, stem_w={stem_w_diff:.3e}, last_gamma={last_gamma_diff:.3e}"
    )
    assert dx_diff < 1e-4
    assert stem_w_diff < 1e-4
    assert last_gamma_diff < 1e-4
    assert abs(float(loss_jx) - float(loss_pt.item())) < 1e-4  # type: ignore[union-attr]

    cleanup_memory()


@pytest.mark.parametrize("train_mode", [False, True])
def test_convnext_tiny_forward_and_backward_parity(train_mode: bool) -> None:
    """Verify official ConvNeXt-Tiny (depths 3,3,9,3; dims 96..768) forward & backward parity."""
    torch.manual_seed(3)
    up = load_upstream_anything_models()
    pt_bb = up.ConvNeXt("tiny")
    randomize_module_params(pt_bb, seed=30)
    pt_bb.train(train_mode)

    jx_bb = ConvNeXt(convnext_tiny_config(drop_path_rate=0.0), rngs=nnx.Rngs(3))
    copy_convnext(pt_bb, jx_bb)

    rng = np.random.default_rng(33)
    x_nhwc = rng.standard_normal((1, 128, 128, 3), dtype=np.float32)

    x_pt = torch.from_numpy(nhwc_to_nchw(x_nhwc)).requires_grad_(True)
    pt_outs = pt_bb(x_pt)
    loss_pt = sum((o * o).mean() for o in pt_outs)
    loss_pt.backward()  # type: ignore[union-attr]

    @nnx.jit
    def step_fn(
        model: ConvNeXt, x: jax.Array
    ) -> tuple[tuple[jax.Array, tuple[jax.Array, ...]], tuple[nnx.State, jax.Array]]:
        def loss_fn(m: ConvNeXt, inp: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
            outs = m(inp, train=train_mode)
            loss = sum(jnp.mean(o * o) for o in outs)
            return loss, outs  # type: ignore[return-value]

        return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(model, x)

    (loss_jx, jx_outs), (grads_jx, dx_jx) = step_fn(jx_bb, jnp.asarray(x_nhwc))

    stage_diffs = []
    for i, (pt_o, jx_o) in enumerate(zip(pt_outs, jx_outs, strict=True)):
        pt_nhwc = nchw_to_nhwc(pt_o.detach().numpy())
        assert np.asarray(jx_o).shape == pt_nhwc.shape
        diff = max_abs_diff(jx_o, pt_nhwc)
        stage_diffs.append(diff)
        assert diff < 1e-4, f"ConvNeXt-Tiny stage {i} diff={diff:.3e}"

    dx_diff = max_abs_diff(dx_jx, nchw_to_nhwc(x_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    stem_w_diff = max_abs_diff(
        grads_jx.downsample_layers[0].layers[0].kernel[...],
        np.transpose(pt_bb.downsample_layers[0][0].weight.grad.detach().numpy(), (2, 3, 1, 0)),
    )
    mode_tag = "train" if train_mode else "eval"
    print(
        f"[parity] ConvNeXt-tiny ({mode_tag}): max_stage_fwd={max(stage_diffs):.3e}, "
        f"dx={dx_diff:.3e}, stem_w={stem_w_diff:.3e}"
    )
    assert dx_diff < 1e-4
    assert stem_w_diff < 1e-4
    assert abs(float(loss_jx) - float(loss_pt.item())) < 1e-4  # type: ignore[union-attr]

    cleanup_memory()
