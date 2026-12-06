"""Unit tests for WeDetect vision backbone, neck, head, detector, Uni, and Anything."""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.backbones import (
    ConvNeXt,
    ConvNeXtBlock,
    ConvNeXtConfig,
    DropPath,
    convnext_micro_config,
    convnext_tiny_config,
)
from wedetect_jax.models import (
    DEFAULT_BASE_UNI_META,
    HEAD_BN_EPSILON,
    HEAD_BN_MOMENTUM,
    NECK_BN_EPSILON,
    NECK_BN_MOMENTUM,
    BNContrastiveHead,
    ContrastiveHead,
    ConvBNAct,
    CSPRepBiFPANNeck,
    HeadConfig,
    MlvlPointGenerator,
    NeckConfig,
    RepBNContrastiveHead,
    TransposeBlock,
    WeDetect,
    WeDetectAnything,
    WeDetectConfig,
    WeDetectUni,
    WeDetectUniConfig,
    YOLOWorldHeadModule,
    bbox2distance,
    build_level_constants,
    build_wedetect,
    build_wedetect_uni,
    distance2bbox,
    fold_batch_norm,
    match_proposals_to_vocab,
    optimize_for_inference,
    wedetect_base_config,
    wedetect_base_uni_config,
    wedetect_large_config,
    wedetect_large_uni_config,
    wedetect_micro_config,
    wedetect_tiny_config,
)


def test_config_validation() -> None:
    """Invalid hyperparameter combinations raise descriptive ValueErrors."""
    with pytest.raises(ValueError, match="in_channels"):
        ConvNeXtConfig(in_channels=0)
    with pytest.raises(ValueError, match="drop_path_rate"):
        ConvNeXtConfig(drop_path_rate=1.0)
    with pytest.raises(ValueError, match="channels_list"):
        NeckConfig(channels_list=(64, 128))
    with pytest.raises(ValueError, match="num_repeats"):
        NeckConfig(num_repeats=(1, 2, 2, 2))
    with pytest.raises(ValueError, match="in_channels"):
        HeadConfig(in_channels=(64, 128), featmap_strides=(8, 16, 32))
    with pytest.raises(ValueError, match="multiples of 32"):
        WeDetectConfig(
            variant="bad",
            backbone=convnext_micro_config(),
            neck=NeckConfig(scale_factor=0.125, num_repeats=(2, 2, 2, 2)),
            head=HeadConfig(in_channels=(16, 32, 64), embed_dims=32, cls_out_channels=32),
            img_size=(50, 50),
        )
    with pytest.raises(ValueError, match="Unknown ConvNeXt preset"):
        ConvNeXtConfig.from_preset("nonexistent")
    with pytest.raises(ValueError, match="Unknown WeDetect preset"):
        build_wedetect("nonexistent")
    with pytest.raises(ValueError, match="Unknown WeDetect-Uni preset"):
        build_wedetect_uni("nonexistent")


@pytest.mark.parametrize(
    ("preset", "expected_dims", "expected_neck_out", "expected_img_size", "expected_anchors"),
    [
        ("tiny", (96, 192, 384, 768), (96, 192, 384), (640, 640), 8400),
        ("base", (128, 256, 512, 1024), (128, 256, 512), (640, 640), 8400),
        ("large", (192, 384, 768, 1536), (192, 384, 768), (1280, 1280), 33600),
    ],
)
def test_wedetect_all_presets_eval_shape(
    preset: str,
    expected_dims: tuple[int, int, int, int],
    expected_neck_out: tuple[int, int, int],
    expected_img_size: tuple[int, int],
    expected_anchors: int,
) -> None:
    """Zero-HBM shape verification for Tiny, Base, and Large WeDetect presets."""
    cfg_fn = {
        "tiny": wedetect_tiny_config,
        "base": wedetect_base_config,
        "large": wedetect_large_config,
    }[preset]
    cfg = cfg_fn(include_text=False)
    assert cfg.backbone.dims == expected_dims
    assert cfg.neck.out_channels == expected_neck_out
    assert cfg.head.reg_out_channels == 64
    assert cfg.head.cls_out_channels == 256
    assert cfg.head.embed_dims == 768
    assert cfg.img_size == expected_img_size

    def _trace() -> tuple[jax.Array, jax.Array, jax.Array]:
        model = WeDetect(cfg, rngs=nnx.Rngs(0))
        h, w = expected_img_size
        x = jnp.zeros((1, h, w, 3), dtype=jnp.float32)
        txt = jnp.zeros((10, 768), dtype=jnp.float32)
        out = model(x, txt, return_embeds=True)
        assert out.cls_embeds is not None
        return out.scores, out.bboxes, out.cls_embeds

    scores_av, bboxes_av, embeds_av = nnx.eval_shape(_trace)
    assert scores_av.shape == (1, expected_anchors, 10)
    assert bboxes_av.shape == (1, expected_anchors, 4)
    assert embeds_av.shape == (1, expected_anchors, 768)


@pytest.mark.parametrize(
    ("cfg_fn", "expected_img_size", "expected_anchors"),
    [
        (wedetect_base_uni_config, (640, 640), 8400),
        (wedetect_large_uni_config, (1280, 1280), 33600),
    ],
)
def test_wedetect_uni_presets_eval_shape(
    cfg_fn: object,
    expected_img_size: tuple[int, int],
    expected_anchors: int,
) -> None:
    """Zero-HBM shape verification for WeDetect-Base-Uni and WeDetect-Large-Uni."""
    assert callable(cfg_fn)
    cfg = cfg_fn()
    assert isinstance(cfg, WeDetectUniConfig)
    assert cfg.num_prompts == 256
    assert cfg.normalize_prompts is False
    assert cfg.img_size == expected_img_size

    def _trace() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        model = WeDetectUni(cfg, rngs=nnx.Rngs(0))
        h, w = expected_img_size
        x = jnp.zeros((1, h, w, 3), dtype=jnp.float32)
        out = model(x)
        return out.scores, out.bboxes, out.cls_embeds, out.logit_scale_exp, out.bias

    scores_av, bboxes_av, embeds_av, scales_av, biases_av = nnx.eval_shape(_trace)
    assert scores_av.shape == (1, expected_anchors, 256)
    assert bboxes_av.shape == (1, expected_anchors, 4)
    assert embeds_av.shape == (1, expected_anchors, 768)
    assert scales_av.shape == (3,)
    assert biases_av.shape == (3,)


def test_bn_hyperparameters_exact_upstream_parity() -> None:
    """Neck BN uses (0.9, 1e-5) while Head & BNContrastiveHead use (0.97, 1e-3)."""
    model = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(0))

    # Neck BatchNorm checks.
    bn0 = model.neck.reduce_layer0.bn
    assert bn0 is not None
    assert bn0.momentum == NECK_BN_MOMENTUM == 0.9
    assert bn0.epsilon == NECK_BN_EPSILON == 1e-5
    assert bn0.use_fast_variance is False
    bn1 = model.neck.rep_p3.cv1.bn
    assert bn1 is not None
    assert bn1.momentum == 0.9
    assert bn1.epsilon == 1e-5
    assert bn1.use_fast_variance is False

    # Head BatchNorm checks.
    for lvl in range(3):
        reg_bn = model.bbox_head.reg_preds[lvl].conv0.bn
        assert reg_bn is not None
        assert reg_bn.momentum == HEAD_BN_MOMENTUM == 0.97
        assert reg_bn.epsilon == HEAD_BN_EPSILON == 1e-3
        assert reg_bn.use_fast_variance is False
        cls_bn = model.bbox_head.cls_preds[lvl].conv1.bn
        assert cls_bn is not None
        assert cls_bn.momentum == 0.97
        assert cls_bn.epsilon == 1e-3
        assert cls_bn.use_fast_variance is False
        contrast = model.bbox_head.cls_contrasts[lvl]
        assert isinstance(contrast, BNContrastiveHead)
        assert contrast.norm is not None
        assert contrast.norm.momentum == 0.97
        assert contrast.norm.epsilon == 1e-3
        assert contrast.norm.use_fast_variance is False


def test_transpose_block_matches_pytorch_conv_transpose2d_math() -> None:
    """TransposeBlock(k=2, s=2, padding='VALID', transpose_kernel=True) matches PyTorch."""
    x = jax.random.normal(jax.random.key(0), (2, 4, 5, 6))
    # PyTorch ConvTranspose2d weight layout: (in_c, out_c, kH, kW).
    pt_weight = jax.random.normal(jax.random.key(1), (6, 8, 2, 2))
    pt_bias = jax.random.normal(jax.random.key(2), (8,))

    block = TransposeBlock(6, 8, kernel_size=2, stride=2, rngs=nnx.Rngs(0))
    block.upsample_transpose.kernel[...] = jnp.transpose(pt_weight, (2, 3, 1, 0))
    assert block.upsample_transpose.bias is not None
    block.upsample_transpose.bias[...] = pt_bias

    with jax.default_matmul_precision("highest"):
        y = block(x)
        expected = jnp.einsum("bhwi,iokl->bhkwlo", x, pt_weight).reshape(2, 8, 10, 8) + pt_bias
    assert y.shape == (2, 8, 10, 8)
    np.testing.assert_allclose(np.asarray(y), np.asarray(expected), atol=1e-5, rtol=1e-5)


def test_drop_path_deterministic_vs_stochastic() -> None:
    """DropPath is identity when deterministic=True and stochastic when False."""
    x = jnp.ones((16, 4, 4, 8), dtype=jnp.float32)
    dp = DropPath(rate=0.5, rngs=nnx.Rngs(dropout=42))
    y_det = dp(x, deterministic=True)
    np.testing.assert_array_equal(np.asarray(y_det), np.asarray(x))

    y_stoch = dp(x, deterministic=False)
    # Kept samples are scaled by 1 / (1 - 0.5) = 2.0, dropped samples are 0.0.
    vals = np.unique(np.asarray(y_stoch))
    assert set(vals.tolist()).issubset({0.0, 2.0})
    assert len(vals) == 2

    # ConvNeXtBlock with drop_path_rate > 0 works cleanly in both modes.
    blk = ConvNeXtBlock(8, drop_path_rate=0.25, rngs=nnx.Rngs(params=0, dropout=1))
    assert blk(x, deterministic=True).shape == x.shape
    assert blk(x, deterministic=False).shape == x.shape


def test_prior_generator_and_box_coders_roundtrip() -> None:
    """MlvlPointGenerator, distance2bbox, and bbox2distance satisfy exact round-trip."""
    gen = MlvlPointGenerator(strides=(8, 16, 32), offset=0.5)
    priors, strides = gen.flatten_priors_and_strides([(8, 8), (4, 4), (2, 2)])
    assert priors.shape == (84, 2)
    assert strides.shape == (84,)
    # First point of stride-8 level is (4.0, 4.0); second is (12.0, 4.0) (row-major).
    np.testing.assert_allclose(np.asarray(priors[0]), [4.0, 4.0])
    np.testing.assert_allclose(np.asarray(priors[1]), [12.0, 4.0])
    np.testing.assert_allclose(np.asarray(priors[64]), [8.0, 8.0])
    assert float(strides[0]) == 8.0
    assert float(strides[64]) == 16.0
    assert float(strides[80]) == 32.0

    # Round-trip encode/decode inside [0, 15).
    distances = jnp.array([[1.5, 2.0, 3.25, 4.5], [0.5, 1.0, 2.0, 1.5]], dtype=jnp.float32)
    pts = jnp.array([[20.0, 20.0], [10.0, 12.0]], dtype=jnp.float32)
    boxes = distance2bbox(pts, distances)
    recovered = bbox2distance(pts, boxes, max_dis=15.0, eps=0.01)
    np.testing.assert_allclose(np.asarray(recovered), np.asarray(distances), atol=1e-6)

    # Clipping via max_shape.
    clipped = distance2bbox(
        jnp.array([[2.0, 2.0]]),
        jnp.array([[10.0, 10.0, 100.0, 100.0]]),
        max_shape=(32, 48),
    )
    np.testing.assert_allclose(np.asarray(clipped), [[0.0, 0.0, 48.0, 32.0]])


def test_convnext_and_neck_tiny_forward() -> None:
    """Real ConvNeXt-Tiny + CSPRepBiFPANNeck forward on 64x64 image produces exact shapes."""
    backbone = ConvNeXt(convnext_tiny_config(), rngs=nnx.Rngs(0))
    neck = CSPRepBiFPANNeck(
        NeckConfig(scale_factor=0.75, num_repeats=(6, 6, 6, 6)),
        rngs=nnx.Rngs(1),
    )
    x = jax.random.uniform(jax.random.key(0), (1, 64, 64, 3), dtype=jnp.float32)
    c1, c2, c3, c4 = backbone(x, train=False)
    assert c1.shape == (1, 16, 16, 96)
    assert c2.shape == (1, 8, 8, 192)
    assert c3.shape == (1, 4, 4, 384)
    assert c4.shape == (1, 2, 2, 768)

    p3, p4, p5 = neck((c1, c2, c3, c4), train=False)
    assert p3.shape == (1, 8, 8, 96)
    assert p4.shape == (1, 4, 4, 192)
    assert p5.shape == (1, 2, 2, 384)
    for feat in (p3, p4, p5):
        assert bool(jnp.all(jnp.isfinite(feat)))


def test_wedetect_micro_forward_backward_and_text_encoder() -> None:
    """End-to-end forward + backward on WeDetect-Micro produces finite outputs and grads."""
    model = build_wedetect("micro", include_text=True, rngs=nnx.Rngs(params=0, dropout=1))
    images = jax.random.uniform(jax.random.key(0), (2, 64, 64, 3), dtype=jnp.float32)
    input_ids = jnp.array([[0, 5, 12, 2, 1], [0, 7, 2, 1, 1], [0, 9, 10, 11, 2]], dtype=jnp.int32)
    attn_mask = (input_ids != 1).astype(jnp.int32)

    txt_embeds = model.encode_text(input_ids, attn_mask, train=False)
    assert txt_embeds.shape == (3, 32)
    out = model(images, txt_embeds, return_embeds=True, train=False)
    assert out.scores.shape == (2, 84, 3)
    assert out.bboxes.shape == (2, 84, 4)
    assert out.cls_embeds is not None
    assert out.cls_embeds.shape == (2, 84, 32)
    assert bool(jnp.all(jnp.isfinite(out.scores)))
    assert bool(jnp.all(jnp.isfinite(out.bboxes)))
    assert bool(jnp.all((out.scores >= 0.0) & (out.scores <= 1.0)))

    # Batched text embeddings (B, K, C) also work in forward_train.
    batched_txt = jnp.broadcast_to(txt_embeds[None, :, :], (2, 3, 32))

    def _loss_fn(m: WeDetect) -> jax.Array:
        train_out = m.forward_train(images, batched_txt, train=True)
        cls_sum = jnp.stack([jnp.mean(c**2) for c in train_out.cls_scores]).sum()
        box_sum = jnp.stack([jnp.mean(b**2) for b in train_out.bbox_preds]).sum()
        dist_sum = jnp.stack([jnp.mean(d**2) for d in train_out.bbox_dist_preds]).sum()
        return cls_sum + box_sum + dist_sum

    loss, grads = nnx.value_and_grad(_loss_fn)(model)
    assert bool(jnp.isfinite(loss))
    grad_leaves = jax.tree.leaves(grads)
    assert len(grad_leaves) > 0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    # Vision parameters receive non-zero gradients.
    vision_grad_norm = sum(
        float(jnp.sum(jnp.abs(g))) for g in jax.tree.leaves(grads["image_model"])
    )
    assert vision_grad_norm > 0.0


def test_convnext_remat_forward_and_grad_parity() -> None:
    """ConvNeXt remat=True matches remat=False on forward outputs and parameter gradients."""
    cfg_no_remat = convnext_micro_config(remat=False)
    cfg_remat = convnext_micro_config(remat=True)
    m_plain = ConvNeXt(cfg_no_remat, rngs=nnx.Rngs(7))
    m_remat = ConvNeXt(cfg_remat, rngs=nnx.Rngs(7))

    x = jax.random.normal(jax.random.key(3), (2, 64, 64, 3))

    def _loss(m: ConvNeXt) -> jax.Array:
        feats = m(x, train=True)
        return jnp.stack([jnp.mean(f**2) for f in feats]).sum()

    loss_plain, grads_plain = nnx.value_and_grad(_loss)(m_plain)
    loss_remat, grads_remat = nnx.value_and_grad(_loss)(m_remat)

    np.testing.assert_allclose(np.asarray(loss_remat), np.asarray(loss_plain), atol=1e-6, rtol=1e-5)
    for g_p, g_r in zip(jax.tree.leaves(grads_plain), jax.tree.leaves(grads_remat), strict=True):
        np.testing.assert_allclose(np.asarray(g_r), np.asarray(g_p), atol=1e-5, rtol=1e-5)


def test_wedetect_reparameterize_numerical_equivalence() -> None:
    """Reparameterized WeDetect (RepBNContrastiveHead, text_model=None) matches open-vocab."""
    model = build_wedetect("micro", include_text=True, rngs=nnx.Rngs(0))
    images = jax.random.uniform(jax.random.key(11), (2, 64, 64, 3), dtype=jnp.float32)

    # Populate non-trivial BN running stats so BN copy is thoroughly exercised.
    raw_txt = jax.random.normal(jax.random.key(12), (5, 32), dtype=jnp.float32)
    _ = model.forward_train(images, raw_txt, train=True)

    ref_out = model(images, raw_txt, return_embeds=True, train=False)
    rep_model = model.reparameterize(raw_txt, normalize_text=True)

    assert rep_model.text_model is None
    assert model.text_model is not None  # Original model untouched.
    for contrast in rep_model.bbox_head.cls_contrasts:
        assert isinstance(contrast, RepBNContrastiveHead)
    with pytest.raises(RuntimeError, match="no text_model"):
        rep_model.encode_text(jnp.zeros((1, 4), dtype=jnp.int32))

    rep_out = rep_model(images, return_embeds=True, train=False)
    np.testing.assert_allclose(
        np.asarray(rep_out.scores), np.asarray(ref_out.scores), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(rep_out.bboxes), np.asarray(ref_out.bboxes), atol=1e-6, rtol=1e-6
    )
    assert rep_out.cls_embeds is not None
    assert ref_out.cls_embeds is not None
    np.testing.assert_allclose(
        np.asarray(rep_out.cls_embeds), np.asarray(ref_out.cls_embeds), atol=1e-6, rtol=1e-6
    )


def test_contrastive_head_non_bn_variant() -> None:
    """ContrastiveHead (L2-norm variant) computes finite logits and gradients."""
    cfg = HeadConfig(
        in_channels=(16, 32, 64),
        embed_dims=32,
        cls_out_channels=32,
        use_bn_head=False,
    )
    head = YOLOWorldHeadModule(cfg, rngs=nnx.Rngs(0))
    assert all(isinstance(c, ContrastiveHead) for c in head.cls_contrasts)
    feats = (
        jax.random.normal(jax.random.key(0), (1, 8, 8, 16)),
        jax.random.normal(jax.random.key(1), (1, 4, 4, 32)),
        jax.random.normal(jax.random.key(2), (1, 2, 2, 64)),
    )
    txt = jax.random.normal(jax.random.key(3), (4, 32))
    scores, bboxes, embeds = head.forward_infer(feats, txt)
    assert scores.shape == (1, 84, 4)
    assert bboxes.shape == (1, 84, 4)
    assert embeds.shape == (1, 84, 32)
    assert bool(jnp.all(jnp.isfinite(scores)))


def test_wedetect_uni_and_anything_retrieval() -> None:
    """WeDetectUni outputs proposals + scale/bias and matches vocab via WeDetectAnything."""
    uni = build_wedetect_uni("micro-uni", num_prompts=8, rngs=nnx.Rngs(5))
    images = jax.random.uniform(jax.random.key(20), (2, 64, 64, 3), dtype=jnp.float32)

    # Exercise training forward pass first (populates BN running stats).
    train_out = uni.forward_train(images, train=True)
    assert len(train_out.cls_scores) == 3
    assert train_out.priors.shape == (84, 2)

    out = uni(images, train=False)
    assert out.scores.shape == (2, 84, 8)
    assert out.bboxes.shape == (2, 84, 4)
    assert out.cls_embeds.shape == (2, 84, 32)
    assert out.logit_scale_exp.shape == (3,)
    assert out.bias.shape == (3,)
    assert bool(jnp.all(out.logit_scale_exp > 0.0))

    # Verify WeDetectAnything exact formula against manual NumPy computation.
    vocab_embeds = jax.random.normal(jax.random.key(21), (12, 32))
    vocab_embeds = vocab_embeds / jnp.linalg.norm(vocab_embeds, axis=-1, keepdims=True)
    anything = WeDetectAnything(
        uni,
        vocab_embeds,
        vocab_names=[f"cls_{i}" for i in range(12)],
    )
    res = anything.score_all_anchors(images, match_thr=0.4, return_all_probs=True)
    assert res.scores.shape == (2, 84)
    assert res.labels.shape == (2, 84)
    assert res.bboxes.shape == (2, 84, 4)
    assert res.keep_mask.shape == (2, 84)
    assert res.all_probs is not None
    assert res.all_probs.shape == (2, 84, 12)

    # Cross-check anchors across all three FPN levels directly.
    for anchor_idx, lvl in [(0, 0), (64, 1), (80, 2)]:
        expected_logits = (
            np.asarray(out.cls_embeds[0, anchor_idx]) @ np.asarray(vocab_embeds).T
        ) * float(out.logit_scale_exp[lvl]) + float(out.bias[lvl])
        expected_probs = 1.0 / (1.0 + np.exp(-expected_logits))
        np.testing.assert_allclose(
            np.asarray(res.all_probs[0, anchor_idx]), expected_probs, atol=1e-5, rtol=1e-5
        )
        assert int(res.labels[0, anchor_idx]) == int(np.argmax(expected_probs))

    # Verify DEFAULT_BASE_UNI_META helper produces 8400 anchor constants.
    scales_8400, biases_8400 = build_level_constants(
        DEFAULT_BASE_UNI_META["grid_size"],
        DEFAULT_BASE_UNI_META["logit_scale_exp"],
        DEFAULT_BASE_UNI_META["bias"],
    )
    assert scales_8400.shape == (8400,)
    assert biases_8400.shape == (8400,)


def test_wedetect_jit_parity_and_single_trace() -> None:
    """WeDetect and match_proposals_to_vocab match under jax.jit and compile only once."""
    model = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(9))
    txt = jax.random.normal(jax.random.key(30), (4, 32), dtype=jnp.float32)
    x1 = jax.random.uniform(jax.random.key(31), (1, 64, 64, 3), dtype=jnp.float32)
    x2 = jax.random.uniform(jax.random.key(32), (1, 64, 64, 3), dtype=jnp.float32)

    eager_out = model(x1, txt, return_embeds=True, train=False)

    graphdef, state = nnx.split(model)

    @jax.jit
    @chex.assert_max_traces(n=1)
    def _jit_infer(st: nnx.State, imgs: jax.Array, emb: jax.Array) -> tuple[jax.Array, jax.Array]:
        m = nnx.merge(graphdef, st)
        o = m(imgs, emb, return_embeds=False, train=False)
        return o.scores, o.bboxes

    jit_scores_1, jit_bboxes_1 = _jit_infer(state, x1, txt)
    jit_scores_2, jit_bboxes_2 = _jit_infer(state, x2, txt)

    np.testing.assert_allclose(
        np.asarray(jit_scores_1), np.asarray(eager_out.scores), atol=1e-5, rtol=1e-5
    )
    # Pixel-space bboxes reach ~64.0 where GPU TF32 / cuDNN fused-vs-eager rounding is ~3e-5.
    np.testing.assert_allclose(
        np.asarray(jit_bboxes_1), np.asarray(eager_out.bboxes), atol=1e-4, rtol=1e-4
    )
    assert bool(jnp.all(jnp.isfinite(jit_scores_2)))
    assert bool(jnp.all(jnp.isfinite(jit_bboxes_2)))

    # Verify match_proposals_to_vocab compiles once under jax.jit.
    @jax.jit
    @chex.assert_max_traces(n=1)
    def _jit_match(
        emb: jax.Array, vocab: jax.Array, sc: jax.Array, bi: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        r = match_proposals_to_vocab(emb, vocab, sc, bi, match_thr=0.4)
        return r.scores, r.labels

    p_emb = jax.random.normal(jax.random.key(33), (10, 32))
    p_sc = jnp.ones((10,), dtype=jnp.float32)
    p_bi = jnp.zeros((10,), dtype=jnp.float32)
    s1, l1 = _jit_match(p_emb, txt, p_sc, p_bi)
    s2, l2 = _jit_match(p_emb * 0.5, txt, p_sc, p_bi)
    assert s1.shape == (10,)
    assert l1.shape == (10,)
    assert s2.shape == (10,)
    assert l2.shape == (10,)


def test_fold_batch_norm_exact_parity() -> None:
    """fold_batch_norm removes ConvBNAct/RepBNContrastiveHead BNs with exact eval parity."""
    det = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(17))
    txt = jax.random.normal(jax.random.key(18), (5, 32), dtype=jnp.float32)
    rep = det.reparameterize(txt)

    # Populate non-trivial running BN stats so folding exercises scale, shift, mean, and var.
    rng = jax.random.key(19)
    for idx, (_, mod) in enumerate(nnx.iter_modules(rep)):
        if isinstance(mod, ConvBNAct) and mod.bn is not None:
            k1, k2, k3, k4 = jax.random.split(jax.random.fold_in(rng, idx), 4)
            c = mod.bn.mean[...].shape[0]
            mod.bn.mean[...] = jax.random.normal(k1, (c,), dtype=jnp.float32) * 0.25
            mod.bn.var[...] = jax.random.uniform(
                k2, (c,), minval=0.3, maxval=2.5, dtype=jnp.float32
            )
            if mod.bn.scale is not None:
                mod.bn.scale[...] = jax.random.uniform(
                    k3, (c,), minval=0.5, maxval=1.5, dtype=jnp.float32
                )
            if mod.bn.bias is not None:
                mod.bn.bias[...] = jax.random.normal(k4, (c,), dtype=jnp.float32) * 0.1
        elif isinstance(mod, RepBNContrastiveHead) and mod.norm is not None:
            k1, k2, k3, k4 = jax.random.split(jax.random.fold_in(rng, idx + 1000), 4)
            c = mod.norm.mean[...].shape[0]
            mod.norm.mean[...] = jax.random.normal(k1, (c,), dtype=jnp.float32) * 0.25
            mod.norm.var[...] = jax.random.uniform(
                k2, (c,), minval=0.3, maxval=2.5, dtype=jnp.float32
            )
            if mod.norm.scale is not None:
                mod.norm.scale[...] = jax.random.uniform(
                    k3, (c,), minval=0.5, maxval=1.5, dtype=jnp.float32
                )
            if mod.norm.bias is not None:
                mod.norm.bias[...] = jax.random.normal(k4, (c,), dtype=jnp.float32) * 0.1

    folded = fold_batch_norm(rep, fold_rep_head=True)
    # Original model must remain untouched with active BatchNorm modules.
    assert any(isinstance(m, ConvBNAct) and m.bn is not None for _, m in nnx.iter_modules(rep))
    assert all(m.bn is None for _, m in nnx.iter_modules(folded) if isinstance(m, ConvBNAct))
    assert all(
        m.norm is None for _, m in nnx.iter_modules(folded) if isinstance(m, RepBNContrastiveHead)
    )

    x = jax.random.uniform(jax.random.key(20), (1, 64, 64, 3), dtype=jnp.float32)
    with jax.default_matmul_precision("highest"):
        ref_out = rep(x, train=False)
        fold_out = folded(x, train=False)
    np.testing.assert_allclose(
        np.asarray(fold_out.scores), np.asarray(ref_out.scores), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(fold_out.bboxes), np.asarray(ref_out.bboxes), atol=1e-4, rtol=1e-4
    )

    with pytest.raises(RuntimeError, match="BatchNorm has been folded"):
        folded(x, train=True)

    # WeDetectUni keeps BNContrastiveHead.norm intact so region embeddings match exactly.
    uni = build_wedetect_uni("micro-uni", num_prompts=4, rngs=nnx.Rngs(21))
    folded_uni = fold_batch_norm(uni, fold_rep_head=False)
    assert all(m.bn is None for _, m in nnx.iter_modules(folded_uni) if isinstance(m, ConvBNAct))
    with jax.default_matmul_precision("highest"):
        u_ref = uni(x, train=False)
        u_fold = folded_uni(x, train=False)
    np.testing.assert_allclose(
        np.asarray(u_fold.scores), np.asarray(u_ref.scores), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(u_fold.cls_embeds), np.asarray(u_ref.cls_embeds), atol=1e-4, rtol=1e-4
    )


def test_optimize_for_inference_exact_parity_and_idempotence() -> None:
    """Portable optimize_for_inference folds BN, LayerScale, LN affines, and rep heads."""
    cfg = wedetect_micro_config(include_text=False)
    ov_model = WeDetect(cfg, rngs=nnx.Rngs(30))
    rng = jax.random.key(31)
    for idx, (_, mod) in enumerate(nnx.iter_modules(ov_model)):
        k1, k2, k3, k4 = jax.random.split(jax.random.fold_in(rng, idx), 4)
        if isinstance(mod, nnx.BatchNorm):
            c = mod.mean[...].shape[0]
            mod.mean[...] = jax.random.normal(k1, (c,), dtype=jnp.float32) * 0.2
            mod.var[...] = jax.random.uniform(k2, (c,), minval=0.4, maxval=2.0, dtype=jnp.float32)
            if mod.scale is not None:
                mod.scale[...] = jax.random.uniform(k3, (c,), minval=0.6, maxval=1.4)
            if mod.bias is not None:
                mod.bias[...] = jax.random.normal(k4, (c,), dtype=jnp.float32) * 0.1
        elif isinstance(mod, nnx.LayerNorm):
            if mod.scale is not None:
                c = mod.scale[...].shape[0]
                mod.scale[...] = jax.random.uniform(k3, (c,), minval=0.6, maxval=1.4)
            if mod.bias is not None:
                c = mod.bias[...].shape[0]
                mod.bias[...] = jax.random.normal(k4, (c,), dtype=jnp.float32) * 0.1

    txt = jax.random.normal(jax.random.key(32), (4, cfg.embed_dims), dtype=jnp.float32)
    rep_model = ov_model.reparameterize(txt)
    rep_opt = optimize_for_inference(rep_model)
    rep_opt2 = optimize_for_inference(rep_opt)  # Idempotence check
    ov_opt = optimize_for_inference(ov_model)

    # Verify structural reductions on reparameterized model:
    assert all(m.bn is None for _, m in nnx.iter_modules(rep_opt) if isinstance(m, ConvBNAct))
    assert all(
        m.norm is None and m.conv is None
        for _, m in nnx.iter_modules(rep_opt)
        if isinstance(m, RepBNContrastiveHead)
    )
    assert all(
        m.gamma is None for _, m in nnx.iter_modules(rep_opt) if isinstance(m, ConvNeXtBlock)
    )
    assert all(
        not m.norm.use_scale and not m.norm.use_bias
        for _, m in nnx.iter_modules(rep_opt)
        if isinstance(m, ConvNeXtBlock)
    )
    # Parameter count strictly decreases after fusing double 1x1 heads + affines.
    orig_params = sum(a.size for a in jax.tree.leaves(nnx.state(rep_model)) if hasattr(a, "size"))
    opt_params = sum(a.size for a in jax.tree.leaves(nnx.state(rep_opt)) if hasattr(a, "size"))
    assert opt_params < orig_params

    x = jax.random.uniform(jax.random.key(33), (1, 64, 64, 3), dtype=jnp.float32)
    with jax.default_matmul_precision("highest"):
        r_ref = rep_model(x, train=False)
        r_opt = rep_opt(x, train=False)
        r_opt2 = rep_opt2(x, train=False)
        o_ref = ov_model(x, txt, return_embeds=True, train=False)
        o_opt = ov_opt(x, txt, return_embeds=True, train=False)

    np.testing.assert_allclose(np.asarray(r_opt.scores), np.asarray(r_ref.scores), atol=1e-4)
    np.testing.assert_allclose(np.asarray(r_opt.bboxes), np.asarray(r_ref.bboxes), atol=1e-4)
    np.testing.assert_allclose(np.asarray(r_opt2.scores), np.asarray(r_opt.scores), atol=1e-6)
    np.testing.assert_allclose(np.asarray(o_opt.scores), np.asarray(o_ref.scores), atol=1e-4)
    np.testing.assert_allclose(np.asarray(o_opt.bboxes), np.asarray(o_ref.bboxes), atol=1e-4)
    assert o_ref.cls_embeds is not None
    assert o_opt.cls_embeds is not None
    np.testing.assert_allclose(
        np.asarray(o_opt.cls_embeds), np.asarray(o_ref.cls_embeds), atol=1e-4
    )

    with pytest.raises(RuntimeError, match="fused RepBNContrastiveHead"):
        rep_opt(x, return_embeds=True, train=False)
