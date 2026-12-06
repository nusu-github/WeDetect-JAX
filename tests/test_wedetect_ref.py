"""Unit, gradient, remat, abstract-shape, and trace-count tests for WeDetect-Ref."""

from __future__ import annotations

import math

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from wedetect_jax.ref import (
    Qwen3VLTextConfig,
    Qwen3VLTextModel,
    Qwen3VLVisionConfig,
    Qwen3VLVisionModel,
    WeDetectRef,
    WeDetectRefConfig,
    WeDetectRefGrounding,
    WeDetectRefGroundingOutput,
    WeDetectRefOutput,
    box_xyxy_to_cxcywh,
    build_referring_messages,
    build_referring_prompt,
    compute_mrope_position_ids,
    gen_sineembed_for_position,
    get_rope_index,
    masked_add_tokens,
    masked_scatter_tokens,
    preprocess_ref_image,
    rescale_boxes_to_feature_space,
    rescale_boxes_to_original_image,
    roi_align,
    smart_resize,
    wedetect_ref_2b_config,
    wedetect_ref_4b_config,
    wedetect_ref_micro_config,
)


def _build_micro_inputs(
    config: WeDetectRefConfig,
    *,
    batch_size: int = 1,
    grid_h: int = 4,
    grid_w: int = 4,
    num_proposals: int = 3,
    seed: int = 0,
) -> dict[str, object]:
    """Create synthetic multimodal inputs matching a micro WeDetect-Ref config."""
    key_pix, key_tok = jax.random.split(jax.random.key(seed))
    vcfg = config.vision_config
    patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
    num_patches_per_img = grid_h * grid_w
    num_img_tokens = num_patches_per_img // vcfg.spatial_merge_unit

    pixel_values = jax.random.normal(
        key_pix, (batch_size * num_patches_per_img, patch_dim), dtype=jnp.float32
    )
    # Prompt layout: [prefix(2), vision_start, image_pad * N_img, vision_end, query(3), object * M]
    prefix = jnp.array([1, 2], dtype=jnp.int32)
    vis_start = jnp.array([config.vision_start_token_id], dtype=jnp.int32)
    img_toks = jnp.full((num_img_tokens,), config.image_token_id, dtype=jnp.int32)
    vis_end = jnp.array([config.vision_end_token_id], dtype=jnp.int32)
    query = jax.random.randint(key_tok, (3,), minval=10, maxval=100, dtype=jnp.int32)
    obj_toks = jnp.full((num_proposals,), config.object_token_id, dtype=jnp.int32)
    seq = jnp.concatenate((prefix, vis_start, img_toks, vis_end, query, obj_toks))
    input_ids = jnp.broadcast_to(seq[None, :], (batch_size, seq.shape[0]))
    attention_mask = jnp.ones_like(input_ids, dtype=jnp.int32)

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
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": (1, grid_h, grid_w),
        "bboxes": bboxes,
        "ori_shapes": ori_shapes,
    }


# ---------------------------------------------------------------------------
# RoIAlign analytical, boundary, multi-batch, and gradient tests
# ---------------------------------------------------------------------------


def test_roi_align_exact_on_affine_plane() -> None:
    """Bilinear RoIAlign must recover exact bin-center values on an affine plane f(y, x)."""
    h, w = 8, 10
    yy, xx = jnp.meshgrid(
        jnp.arange(h, dtype=jnp.float32), jnp.arange(w, dtype=jnp.float32), indexing="ij"
    )
    # Channel 0: 2*y + 3*x + 1, Channel 1: -y + 0.5*x + 4
    feat = jnp.stack((2.0 * yy + 3.0 * xx + 1.0, -yy + 0.5 * xx + 4.0), axis=-1)[None]
    boxes = jnp.array([[1.0, 1.0, 7.0, 5.0]], dtype=jnp.float32)

    for sampling_ratio in (-1, 2):
        out = roi_align(
            feat,
            boxes,
            output_size=(2, 3),
            spatial_scale=1.0,
            sampling_ratio=sampling_ratio,
            aligned=False,
        )
        assert out.shape == (1, 2, 3, 2)
        # Bin centers for [1, 5] split into 2 bins -> y = 2.0, 4.0;
        # [1, 7] split into 3 bins -> x = 2.0, 4.0, 6.0.
        expected_y = jnp.array([2.0, 4.0])[:, None]
        expected_x = jnp.array([2.0, 4.0, 6.0])[None, :]
        expected_c0 = 2.0 * expected_y + 3.0 * expected_x + 1.0
        expected_c1 = -expected_y + 0.5 * expected_x + 4.0
        expected = jnp.stack((expected_c0, expected_c1), axis=-1)[None]
        np.testing.assert_allclose(np.asarray(out), np.asarray(expected), atol=1e-5)


def test_roi_align_boundaries_and_multibatch() -> None:
    """Verify out-of-bounds zeroing, border clamping, tiny boxes, and 5-column multi-batch."""
    h, w, c = 6, 6, 4
    feat0 = jnp.ones((1, h, w, c), dtype=jnp.float32) * 3.0
    feat1 = jnp.ones((1, h, w, c), dtype=jnp.float32) * -2.0
    feats = jnp.concatenate((feat0, feat1), axis=0)

    # Box 0: fully outside [-1, H] -> must be exact zeros.
    # Box 1: in batch 0 inside interior -> exact 3.0.
    # Box 2: in batch 1 tiny < 1px box (aligned=False clamps size to 1.0) -> exact -2.0.
    # Box 3: in batch 0 inside (-1, 0) border clamp zone -> clamped to pixel 0 -> exact 3.0.
    boxes = jnp.array(
        [
            [0.0, 20.0, 20.0, 25.0, 25.0],
            [0.0, 1.0, 1.0, 4.0, 4.0],
            [1.0, 2.0, 2.0, 2.1, 2.1],
            [0.0, -0.8, -0.8, -0.2, -0.2],
        ],
        dtype=jnp.float32,
    )
    out = jax.jit(
        lambda f, b: roi_align(f, b, output_size=3, spatial_scale=1.0, sampling_ratio=-1)
    )(feats, boxes)
    assert out.shape == (4, 3, 3, c)
    np.testing.assert_allclose(np.asarray(out[0]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out[1]), 3.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out[2]), -2.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out[3]), 3.0, atol=1e-5)


def test_roi_align_differentiable_wrt_features_and_boxes() -> None:
    """Verify reverse-mode gradients exist and match finite differences for features and boxes."""
    feat = jax.random.normal(jax.random.key(11), (1, 8, 8, 3), dtype=jnp.float32)
    boxes = jnp.array([[1.3, 1.7, 5.4, 6.2]], dtype=jnp.float32)

    def loss_fn(f: jax.Array, b: jax.Array) -> jax.Array:
        pooled = roi_align(f, b, output_size=4, spatial_scale=1.0, sampling_ratio=-1)
        return jnp.sum(pooled * pooled)

    grad_f, grad_b = jax.grad(loss_fn, argnums=(0, 1))(feat, boxes)
    assert bool(jnp.all(jnp.isfinite(grad_f)))
    assert bool(jnp.all(jnp.isfinite(grad_b)))
    assert float(jnp.linalg.norm(grad_f)) > 0.0
    assert float(jnp.linalg.norm(grad_b)) > 0.0

    # Central finite difference check on box coordinates.
    eps = 1e-3
    fd_b = np.zeros_like(boxes)
    for i in range(4):
        delta = jnp.zeros_like(boxes).at[0, i].set(eps)
        diff = loss_fn(feat, boxes + delta) - loss_fn(feat, boxes - delta)
        fd_b[0, i] = float(diff / (2 * eps))
    np.testing.assert_allclose(np.asarray(grad_b), fd_b, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Sinusoidal positional embedding tests
# ---------------------------------------------------------------------------


def test_gen_sineembed_for_position_2d_and_4d() -> None:
    """Verify exact shapes, coordinate ordering (y, x[, w, h]), and values."""
    pos_2d = jnp.array([[0.25, 0.5], [0.0, 1.0]], dtype=jnp.float32)
    emb_2d = gen_sineembed_for_position(pos_2d, num_pos_feats=16)
    assert emb_2d.shape == (2, 16)
    assert bool(jnp.all(jnp.isfinite(emb_2d)))

    # At x=0, y=1 (row 1): first half is pos_y (sin(2pi)=0, cos(2pi)=1 at band 0);
    # second half is pos_x (sin(0)=0, cos(0)=1 at every band).
    np.testing.assert_allclose(float(emb_2d[1, 0]), math.sin(2 * math.pi), atol=1e-5)
    np.testing.assert_allclose(float(emb_2d[1, 1]), math.cos(2 * math.pi), atol=1e-5)
    np.testing.assert_allclose(np.asarray(emb_2d[1, 8::2]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(emb_2d[1, 9::2]), 1.0, atol=1e-6)

    # 4D box embeddings: (y, x, w, h) order.
    boxes_xyxy = jnp.array([[0.1, 0.2, 0.5, 0.8]], dtype=jnp.float32)
    cxcywh = box_xyxy_to_cxcywh(boxes_xyxy)
    np.testing.assert_allclose(np.asarray(cxcywh), [[0.3, 0.5, 0.4, 0.6]], atol=1e-6)

    emb_4d = gen_sineembed_for_position(cxcywh, num_pos_feats=32)
    assert emb_4d.shape == (1, 32)
    # First 8 entries correspond to cy=0.5 -> band 0 angle = 0.5 * 2pi = pi -> sin=0, cos=-1.
    np.testing.assert_allclose(float(emb_4d[0, 0]), math.sin(math.pi), atol=1e-5)
    np.testing.assert_allclose(float(emb_4d[0, 1]), math.cos(math.pi), atol=1e-5)


# ---------------------------------------------------------------------------
# Preprocessing & prompt tests
# ---------------------------------------------------------------------------


def test_smart_resize_and_preprocess_roundtrip() -> None:
    """Verify smart_resize divisibility/budget invariants, patchify layout, and box rescaling."""
    h, w = smart_resize(480, 640, factor=32)
    assert h % 32 == 0
    assert w % 32 == 0
    assert 900 * 32 * 32 <= h * w <= 1600 * 32 * 32

    h_big, w_big = smart_resize(4000, 3000, factor=32, min_pixels=64 * 64, max_pixels=256 * 256)
    assert h_big % 32 == 0
    assert w_big % 32 == 0
    assert h_big * w_big <= 256 * 256

    with pytest.raises(ValueError, match="aspect ratio"):
        smart_resize(10, 5000, factor=32)

    img = Image.fromarray(np.full((64, 96, 3), 255, dtype=np.uint8))
    prep = preprocess_ref_image(
        img,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=64 * 64,
        max_pixels=128 * 128,
    )
    assert prep.ori_size == (96, 64)
    assert prep.resized_size == (96, 64)
    np.testing.assert_array_equal(prep.image_grid_thw, [[1, 4, 6]])
    # 4 * 6 = 24 patches, each 3 * 2 * 16 * 16 = 1536; all-255 maps to (1.0 - 0.5) / 0.5 = 1.0.
    assert prep.pixel_values.shape == (24, 1536)
    np.testing.assert_allclose(prep.pixel_values, 1.0, atol=1e-5)

    boxes = np.array([[10.0, 20.0, 80.0, 50.0]], dtype=np.float32)
    feat_boxes = rescale_boxes_to_feature_space(boxes, prep.ori_size, prep.image_grid_thw)
    restored = rescale_boxes_to_original_image(feat_boxes, prep.ori_size, prep.image_grid_thw)
    np.testing.assert_allclose(restored, boxes, atol=1e-5)

    msgs = build_referring_messages("red mug", num_proposals=3)
    assert msgs[1]["content"][0]["text"] == "<object><object><object>"
    prompt = build_referring_prompt("red mug", num_proposals=2, num_image_tokens=4)
    assert 'Please detect the "red mug" in the image' in prompt
    assert "<|image_pad|>" * 4 in prompt
    assert "<object><object>" in prompt


# ---------------------------------------------------------------------------
# Vision, M-RoPE, and LLM component invariants
# ---------------------------------------------------------------------------


def test_mrope_position_ids_jit_matches_host_reference() -> None:
    """Pure-JAX compute_mrope_position_ids must match general host get_rope_index exactly."""
    image_token_id = 251
    ids = jnp.array(
        [
            [1, 2, 253, 251, 251, 251, 251, 251, 251, 254, 10, 11, 250, 0],
            [1, 253, 251, 251, 251, 251, 251, 251, 254, 12, 13, 14, 250, 250],
        ],
        dtype=jnp.int32,
    )
    mask = jnp.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=jnp.int32,
    )
    grid_thw = jnp.array([[1, 4, 6], [1, 4, 6]], dtype=jnp.int32)

    pos_jit, delta_jit = jax.jit(
        lambda x, g, m: compute_mrope_position_ids(
            x, g, image_token_id=image_token_id, spatial_merge_size=2, attention_mask=m
        )
    )(ids, grid_thw, mask)
    pos_ref, delta_ref = get_rope_index(
        ids, grid_thw, image_token_id=image_token_id, spatial_merge_size=2, attention_mask=mask
    )
    np.testing.assert_array_equal(np.asarray(pos_jit), np.asarray(pos_ref))
    np.testing.assert_array_equal(np.asarray(delta_jit), np.asarray(delta_ref))


def test_masked_scatter_and_add_tokens() -> None:
    """Verify static-shape masked scatter and add match boolean indexing semantics."""
    base = jnp.zeros((2, 5, 3), dtype=jnp.float32)
    mask = jnp.array([[False, True, True, False, False], [True, False, False, True, False]])
    values = jnp.arange(12, dtype=jnp.float32).reshape(4, 3) + 1.0

    scattered = jax.jit(masked_scatter_tokens)(base, mask, values)
    np.testing.assert_array_equal(np.asarray(scattered[0, 1]), [1, 2, 3])
    np.testing.assert_array_equal(np.asarray(scattered[0, 2]), [4, 5, 6])
    np.testing.assert_array_equal(np.asarray(scattered[1, 0]), [7, 8, 9])
    np.testing.assert_array_equal(np.asarray(scattered[1, 3]), [10, 11, 12])
    np.testing.assert_array_equal(np.asarray(scattered[0, 0]), [0, 0, 0])

    added = jax.jit(masked_add_tokens)(scattered, mask, values)
    np.testing.assert_array_equal(np.asarray(added[0, 1]), [2, 4, 6])
    np.testing.assert_array_equal(np.asarray(added[1, 3]), [20, 22, 24])


def test_vision_segment_isolation_and_llm_causality() -> None:
    """Verify multi-image ViT segment isolation and LLM causal invariance."""
    cfg = wedetect_ref_micro_config()
    vision = Qwen3VLVisionModel(cfg.vision_config, rngs=nnx.Rngs(1))
    patch_dim = 3 * 2 * 16 * 16
    img1 = jax.random.normal(jax.random.key(2), (16, patch_dim))
    img2_a = jax.random.normal(jax.random.key(3), (16, patch_dim))
    img2_b = jax.random.normal(jax.random.key(4), (16, patch_dim))
    grid = jnp.array([[1, 4, 4], [1, 4, 4]], dtype=jnp.int32)

    emb_a, ds_a = vision(jnp.concatenate((img1, img2_a), axis=0), grid)
    emb_b, ds_b = vision(jnp.concatenate((img1, img2_b), axis=0), grid)
    assert emb_a.shape == (8, cfg.vision_config.out_hidden_size)
    assert len(ds_a) == len(cfg.vision_config.deepstack_visual_indexes)
    # Image 1 occupies tokens [0:4]; modifying image 2 must not perturb image 1.
    np.testing.assert_allclose(np.asarray(emb_a[:4]), np.asarray(emb_b[:4]), atol=1e-5)
    for feat_a, feat_b in zip(ds_a, ds_b, strict=True):
        np.testing.assert_allclose(np.asarray(feat_a[:4]), np.asarray(feat_b[:4]), atol=1e-5)

    # Causal invariance in LLM: changing the last token must not perturb earlier positions.
    llm = Qwen3VLTextModel(cfg.text_config, rngs=nnx.Rngs(5))
    ids_a = jnp.array([[5, 6, 7, 8, 9]], dtype=jnp.int32)
    ids_b = jnp.array([[5, 6, 7, 8, 42]], dtype=jnp.int32)
    h_a = llm(ids_a)
    h_b = llm(ids_b)
    np.testing.assert_allclose(np.asarray(h_a[:, :4]), np.asarray(h_b[:, :4]), atol=1e-5)
    assert not np.allclose(np.asarray(h_a[:, 4]), np.asarray(h_b[:, 4]))


# ---------------------------------------------------------------------------
# Full WeDetectRef & WeDetectRefGrounding forward, backward, remat, trace tests
# ---------------------------------------------------------------------------


def test_wedetect_ref_and_grounding_forward_backward_micro() -> None:
    """Verify full forward + backward gradients on micro WeDetectRef and WeDetectRefGrounding."""
    cfg = wedetect_ref_micro_config()
    ref_model = WeDetectRef(cfg, rngs=nnx.Rngs(0))

    # Check upstream initialization contracts.
    expected_bias = -math.log((1.0 - 0.01) / 0.01)
    assert ref_model.out_proj.bias is not None
    np.testing.assert_allclose(np.asarray(ref_model.out_proj.bias[...]), expected_bias, atol=1e-5)
    np.testing.assert_array_equal(
        np.asarray(ref_model.model.image_pos_projector.fc2.kernel[...]), 0.0
    )
    np.testing.assert_array_equal(
        np.asarray(ref_model.model.object_pos_projector.fc2.kernel[...]), 0.0
    )

    inputs = _build_micro_inputs(cfg, batch_size=2, grid_h=4, grid_w=4, num_proposals=3)
    out = ref_model(**inputs)  # type: ignore[arg-type]
    assert isinstance(out, WeDetectRefOutput)
    seq_len = int(inputs["input_ids"].shape[1])  # type: ignore[union-attr]
    assert out.logits.shape == (2, seq_len, 1)
    assert out.probs.shape == (2, seq_len, 1)
    assert out.hidden_states.shape == (2, seq_len, cfg.text_config.hidden_size)
    assert bool(jnp.all(jnp.isfinite(out.logits)))
    assert bool(jnp.all((out.probs > 0.0) & (out.probs < 1.0)))

    # Backward gradient flow through vision, DeepStack, RoIAlign, LLM, and out_proj.
    def ref_loss(m: WeDetectRef) -> jax.Array:
        res = m(**inputs)  # type: ignore[arg-type]
        return jnp.mean(res.logits**2)

    loss_val, grads = nnx.value_and_grad(ref_loss)(ref_model)
    assert bool(jnp.isfinite(loss_val))
    grad_leaves = jax.tree.leaves(grads)
    assert len(grad_leaves) > 0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    # Confirm non-zero gradients reach both vision patch_embed and DeepStack upsamplers.
    assert float(jnp.linalg.norm(grads.model.visual.patch_embed.proj.kernel[...])) > 0.0
    assert float(jnp.linalg.norm(grads.model.first_scale_conv1.kernel[...])) > 0.0
    assert float(jnp.linalg.norm(grads.model.second_scale_conv.kernel[...])) > 0.0
    assert float(jnp.linalg.norm(grads.out_proj.kernel[...])) > 0.0

    # Stage 1/2 grounding model with lm_head.
    grounding = WeDetectRefGrounding(cfg, rngs=nnx.Rngs(7))
    g_out = grounding(**inputs)  # type: ignore[arg-type]
    assert isinstance(g_out, WeDetectRefGroundingOutput)
    assert g_out.logits.shape == (2, seq_len, cfg.text_config.vocab_size)
    assert g_out.hidden_states.shape == (2, seq_len, cfg.text_config.hidden_size)
    assert bool(jnp.all(jnp.isfinite(g_out.logits)))

    g_loss, g_grads = nnx.value_and_grad(lambda m: jnp.mean(m(**inputs).logits ** 2))(grounding)  # type: ignore[arg-type]
    assert bool(jnp.isfinite(g_loss))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(g_grads))


def test_wedetect_ref_remat_matches_non_remat() -> None:
    """Enabling remat=True must produce identical outputs and gradients."""
    cfg_plain = wedetect_ref_micro_config(remat=False)
    cfg_remat = wedetect_ref_micro_config(remat=True)
    m_plain = WeDetectRef(cfg_plain, rngs=nnx.Rngs(42))
    m_remat = WeDetectRef(cfg_remat, rngs=nnx.Rngs(42))
    nnx.update(m_remat, nnx.state(m_plain))

    inputs = _build_micro_inputs(cfg_plain, batch_size=1, grid_h=4, grid_w=4, num_proposals=2)

    def loss_fn(m: WeDetectRef) -> jax.Array:
        return jnp.mean(m(**inputs).logits ** 2)  # type: ignore[arg-type]

    loss_p, grad_p = nnx.value_and_grad(loss_fn)(m_plain)
    loss_r, grad_r = nnx.value_and_grad(loss_fn)(m_remat)

    np.testing.assert_allclose(float(loss_p), float(loss_r), atol=1e-5)
    for gp, gr in zip(jax.tree.leaves(grad_p), jax.tree.leaves(grad_r), strict=True):
        np.testing.assert_allclose(np.asarray(gp), np.asarray(gr), atol=1e-4)


def test_wedetect_ref_jit_single_trace() -> None:
    """Repeated calls with same shapes must trace WeDetectRef at most once."""
    cfg = wedetect_ref_micro_config()
    model = WeDetectRef(cfg, rngs=nnx.Rngs(3))

    def _forward(
        m: WeDetectRef,
        input_ids: jax.Array,
        pixel_values: jax.Array,
        bboxes: jax.Array,
        ori_shapes: jax.Array,
        image_grid_thw: tuple[int, int, int],
    ) -> jax.Array:
        return m(
            input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            bboxes=bboxes,
            ori_shapes=ori_shapes,
        ).probs

    checked_forward = chex.assert_max_traces(_forward, n=1)
    run_step = nnx.jit(checked_forward, static_argnames=("image_grid_thw",))

    for seed in (10, 11, 12):
        inp = _build_micro_inputs(cfg, batch_size=1, grid_h=4, grid_w=4, num_proposals=3, seed=seed)
        probs = jnp.asarray(
            run_step(
                model,
                inp["input_ids"],  # type: ignore[arg-type]
                inp["pixel_values"],  # type: ignore[arg-type]
                inp["bboxes"],  # type: ignore[arg-type]
                inp["ori_shapes"],  # type: ignore[arg-type]
                (1, 4, 4),
            )
        )
        assert probs.shape == (1, 14, 1)
        assert bool(jnp.all(jnp.isfinite(probs)))


# ---------------------------------------------------------------------------
# Zero-allocation eval_shape verification on full 2B and 4B configs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preset_fn", "expected_hidden", "expected_q_out", "min_params", "max_params"),
    [
        (wedetect_ref_2b_config, 2048, 2048, 2_200_000_000, 2_600_000_000),
        (wedetect_ref_4b_config, 2560, 4096, 4_500_000_000, 5_100_000_000),
    ],
)
def test_full_2b_and_4b_eval_shape_and_param_counts(
    preset_fn,
    expected_hidden: int,
    expected_q_out: int,
    min_params: int,
    max_params: int,
) -> None:
    """Verify full WeDetect-Ref-2B and 4B parameter shapes, counts, and outputs via eval_shape."""
    cfg = preset_fn(dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    def build_and_run(
        input_ids: jax.Array,
        pixel_values: jax.Array,
        bboxes: jax.Array,
        ori_shapes: jax.Array,
    ) -> tuple[WeDetectRef, WeDetectRefOutput]:
        model = WeDetectRef(cfg, rngs=nnx.Rngs(0))
        out = model(
            input_ids,
            pixel_values=pixel_values,
            image_grid_thw=(1, 4, 4),
            bboxes=bboxes,
            ori_shapes=ori_shapes,
        )
        return model, out

    # Abstract 4x4 patch grid -> 2x2 = 4 merged visual tokens, 2 proposals, seq_len=10.
    abstract_model, abstract_out = nnx.eval_shape(
        build_and_run,
        jax.ShapeDtypeStruct((1, 10), jnp.int32),
        jax.ShapeDtypeStruct((16, 3 * 2 * 16 * 16), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 2, 4), jnp.float32),
        jax.ShapeDtypeStruct((1, 2), jnp.float32),
    )
    assert abstract_out.logits.shape == (1, 10, 1)
    assert abstract_out.probs.shape == (1, 10, 1)
    assert abstract_out.hidden_states.shape == (1, 10, expected_hidden)
    assert abstract_out.logits.dtype == jnp.bfloat16

    # Check key architectural shapes (especially 4B head_dim=128 -> 32*128=4096 != 2560).
    q_kernel = abstract_model.model.language_model.layers[0].self_attn.q_proj.kernel.get_value()
    assert q_kernel.shape == (expected_hidden, expected_q_out)
    obj_proj_kernel = abstract_model.model.object_vision_projector.fc1.kernel.get_value()
    assert obj_proj_kernel.shape == (49 * expected_hidden, expected_hidden)

    params = nnx.state(abstract_model, nnx.Param)
    total_params = sum(int(math.prod(leaf.shape)) for leaf in jax.tree.leaves(params))
    assert min_params <= total_params <= max_params


def test_config_validation_errors() -> None:
    """Invalid Vision/Text/WeDetectRef configs must raise descriptive ValueErrors."""
    with pytest.raises(ValueError, match="perfect square"):
        Qwen3VLVisionConfig(num_position_embeddings=50)
    with pytest.raises(ValueError, match="mrope_section"):
        Qwen3VLTextConfig(head_dim=16, mrope_section=(4, 4, 4))
    with pytest.raises(ValueError, match="out_hidden_size"):
        WeDetectRefConfig(
            vision_config=Qwen3VLVisionConfig(out_hidden_size=64, num_position_embeddings=16),
            text_config=Qwen3VLTextConfig(hidden_size=128, head_dim=16, mrope_section=(4, 2, 2)),
        )
