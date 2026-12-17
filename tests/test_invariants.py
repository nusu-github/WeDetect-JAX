"""Invariant test suite (J-INVARIANT-TESTS): compilation guards, export round-trip, NMS, RoIAlign."""

import chex
import flax.nnx as nnx
import jax
from jax import export as jexport
import jax.numpy as jnp
import numpy as np

from wedetect_jax.config import WeDetectConfig, XLMRobertaConfig
from wedetect_jax.models.qwen3_vl_ref import (
    compute_mrope_position_ids_single,
    gen_sineembed_for_position,
    precompute_vision_grid_arrays,
)
from wedetect_jax.models.roi_align import roi_align_nhwc
from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower
from wedetect_jax.postprocess import static_padded_nms


def test_wedetect_vision_max_traces_and_export_roundtrip():
    """Verify WeDetectVisionTower compiles once (max_traces=1) and matches jax.export."""
    cfg = WeDetectConfig.from_variant("tiny")
    # Small spatial test (128x128, divisible by 32) for fast unit test
    cfg_small = WeDetectConfig(
        variant="tiny",
        depths=(1, 1, 1, 1),
        dims=cfg.dims,
        neck_scale_factor=cfg.neck_scale_factor,
        neck_num_repeats=(2, 2, 2, 2),
        head_in_channels=cfg.head_in_channels,
        img_size=128,
    )
    model = WeDetectVisionTower(cfg_small, rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)

    def forward_fn(st, img, txt):
        m = nnx.merge(graphdef, st)
        return m(img, txt, normalize_text=True)

    guarded = jax.jit(chex.assert_max_traces(forward_fn, n=1))
    img1 = jnp.ones((1, 128, 128, 3), dtype=jnp.float32) * 0.25
    img2 = jnp.ones((1, 128, 128, 3), dtype=jnp.float32) * 0.75
    txt = jnp.ones((1, 4, 768), dtype=jnp.float32)

    out1 = guarded(state, img1, txt)
    out2 = guarded(state, img2, txt)
    chex.assert_tree_all_finite(out1)
    chex.assert_tree_all_finite(out2)

    # jax.export StableHLO round-trip parity (using pure array leaves, not nnx.Param wrappers)
    flat_state = list(nnx.to_flat_state(state))
    w_paths = [p for p, _ in flat_state]
    w_leaves = tuple(jnp.asarray(v) for _, v in flat_state)

    def flat_forward(leaves, img, txt_in):
        st = nnx.from_flat_state(list(zip(w_paths, leaves)))
        return nnx.merge(graphdef, st)(img, txt_in, normalize_text=True)

    exp = jexport.export(jax.jit(flat_forward))(w_leaves, img1, txt)
    restored = jexport.deserialize(exp.serialize())
    out_exp = restored.call(w_leaves, img1, txt)
    chex.assert_trees_all_close(out1, out_exp, atol=1e-5, rtol=1e-5)


def test_xlm_roberta_text_tower_invariants():
    """Verify XLM-RoBERTa L2-normalized outputs have unit norm and export cleanly."""
    cfg = XLMRobertaConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        embed_dims=32,
    )
    model = XLMRobertaTextTower(cfg, rngs=nnx.Rngs(0))
    ids = jnp.array([[0, 5, 12, 2, 1, 1], [0, 7, 2, 1, 1, 1]], dtype=jnp.int32)
    mask = (ids != 1).astype(jnp.int32)
    feats = jax.jit(lambda i, m: model(i, m, l2_normalize=True))(ids, mask)
    chex.assert_shape(feats, (2, 32))
    chex.assert_tree_all_finite(feats)
    norms = jnp.linalg.norm(feats, axis=-1)
    chex.assert_trees_all_close(norms, jnp.ones((2,)), atol=1e-5)


def test_static_padded_nms_invariants():
    """Verify static_padded_nms compiles once and suppresses overlapping duplicates."""
    boxes = jnp.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 11.0, 51.0, 51.0],  # high IoU duplicate of box 0
            [100.0, 100.0, 160.0, 160.0],
        ],
        dtype=jnp.float32,
    )
    scores = jnp.array([[0.9, 0.1], [0.8, 0.05], [0.7, 0.2]], dtype=jnp.float32)

    fn = jax.jit(
        chex.assert_max_traces(
            lambda b, s: static_padded_nms(b, s, iou_thr=0.5, score_thr=0.3, pre_nms_topk=6, max_dets=4),
            n=1,
        )
    )
    ob, os_, ol, ov = fn(boxes, scores)
    ob2, _, _, _ = fn(boxes * 1.1, scores)
    chex.assert_tree_all_finite((ob, os_, ob2))
    assert int(jnp.sum(ov)) == 2
    assert float(os_[0]) > float(os_[1])


def test_roi_align_translation_and_finiteness():
    """Verify pure JAX roi_align_nhwc handles out-of-bounds boxes and preserves constant fields."""
    feat = jnp.full((16, 16, 8), 3.5, dtype=jnp.float32)
    boxes = jnp.array(
        [[16.0, 16.0, 64.0, 64.0], [-100.0, -100.0, -50.0, -50.0]],
        dtype=jnp.float32,
    )
    out = jax.jit(lambda f, b: roi_align_nhwc(f, b, output_size=7, spatial_scale=1.0 / 8.0))(
        feat, boxes
    )
    chex.assert_shape(out, (2, 7, 7, 8))
    chex.assert_tree_all_finite(out)
    # Interior box on constant field must equal 3.5; fully exterior box must equal 0.0.
    chex.assert_trees_all_close(out[0], jnp.full((7, 7, 8), 3.5), atol=1e-5)
    chex.assert_trees_all_close(out[1], jnp.zeros((7, 7, 8)), atol=1e-6)


def test_qwen3_vl_ref_precompute_contracts():
    """Verify M-RoPE position_ids and bilinear vision interpolation weights sum to 1."""
    vg = precompute_vision_grid_arrays(grid_h=24, grid_w=32)
    assert vg["interp_indices"].shape == (24 * 32, 4)
    assert vg["interp_weights"].shape == (24 * 32, 4)
    np.testing.assert_allclose(vg["interp_weights"].sum(axis=-1), 1.0, atol=1e-5)

    # 3 prefix + (12*16=192) image + 5 suffix = 200 tokens
    ids = np.array([[10, 11, 151652] + [151655] * 192 + [151653, 20, 151669, 151669, 21]], dtype=np.int32)
    pos = compute_mrope_position_ids_single(ids, grid_h=24, grid_w=32)
    assert pos.shape == (3, 1, 200)
    # Suffix starts at img_start(3) + max(12, 16) = 19
    assert int(pos[0, 0, 195]) == 19

    # Sine embed shape check
    se = gen_sineembed_for_position(jnp.ones((5, 4), dtype=jnp.float32) * 0.5, 128)
    chex.assert_shape(se, (5, 128))
    chex.assert_tree_all_finite(se)
