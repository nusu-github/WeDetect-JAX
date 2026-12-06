"""End-to-end parity tests for WeDetect, reparameterization, WeDetectUni, and WeDetectAnything."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.models import (
    WeDetect,
    WeDetectAnything,
    WeDetectUni,
    build_level_constants,
    match_proposals_to_vocab,
    wedetect_micro_config,
    wedetect_micro_uni_config,
    wedetect_tiny_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tests.parity._torch_refs import (  # noqa: E402
    TorchConvNeXtCustom,
    TorchNeckCustom,
    TorchYOLOWorldHeadCustom,
    cleanup_memory,
    copy_wedetect_uni,
    copy_wedetect_vision,
    copy_xlm_roberta_language_backbone,
    load_upstream_anything_models,
    load_upstream_coco_pytorch,
    max_abs_diff,
    nhwc_to_nchw,
    randomize_module_params,
)

pytestmark = pytest.mark.parity


def _run_pt_vision_head_infer(
    pt_backbone: torch.nn.Module,
    pt_neck: torch.nn.Module,
    pt_head: TorchYOLOWorldHeadCustom,
    x_nchw: torch.Tensor,
    text_embeds: torch.Tensor,
    *,
    normalize_text: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run PyTorch vision tower + DFL decoding matching ``VisionProposalDeployModel``."""
    up = load_upstream_coco_pytorch()
    with torch.no_grad():
        feats = pt_neck(pt_backbone(x_nchw))
        cls_list, box_list, emb_list, sizes = [], [], [], []
        b = x_nchw.shape[0]
        for i in range(len(feats)):
            feat = feats[i]
            _, _, h, w = feat.shape
            sizes.append((h, w))
            cls_l, box_l, _, emb_l = pt_head.forward_single(
                feat, i, text_embeds, normalize_text=normalize_text
            )
            cls_list.append(cls_l.permute(0, 2, 3, 1).reshape(b, h * w, -1))
            box_list.append(box_l.permute(0, 2, 3, 1).reshape(b, h * w, 4))
            emb_list.append(emb_l.permute(0, 2, 3, 1).reshape(b, h * w, -1))

        scores = torch.cat(cls_list, dim=1).sigmoid()
        embeds = torch.cat(emb_list, dim=1)
        dist = torch.cat(box_list, dim=1)

        prior_gen = up.MlvlPointGenerator(strides=[8, 16, 32], offset=0.5)
        mlvl = prior_gen.grid_priors(sizes, dtype=torch.float32, device="cpu", with_stride=True)
        priors = torch.cat(mlvl, dim=0)
        points = priors[:, :2]
        strides = priors[:, 2:3]
        bboxes = torch.cat([points - dist[..., :2] * strides, points + dist[..., 2:] * strides], -1)
    return scores.numpy(), bboxes.numpy(), embeds.numpy()


def test_full_wedetect_dual_tower_and_reparameterize_parity() -> None:
    """Verify full WeDetect (vision + XLM-R) and WeDetect.reparameterize() vs PyTorch."""
    torch.manual_seed(0)
    cfg = wedetect_micro_config(include_text=True)
    assert cfg.text is not None

    # Build PyTorch vision + language towers
    pt_bb = TorchConvNeXtCustom(depths=cfg.backbone.depths, dims=cfg.backbone.dims)
    pt_neck = TorchNeckCustom(scale_factor=cfg.neck.scale_factor, num_repeats=cfg.neck.num_repeats)
    pt_head = TorchYOLOWorldHeadCustom(
        in_channels=list(cfg.head.in_channels),
        embed_dims=cfg.head.embed_dims,
        reg_max=cfg.head.reg_max,
        reg_out_channels=cfg.head.reg_out_channels,
        cls_out_channels=cfg.head.cls_out_channels,
        use_bn_head=True,
    )
    hf_cfg = transformers.XLMRobertaConfig(
        vocab_size=cfg.text.vocab_size,
        hidden_size=cfg.text.hidden_size,
        num_hidden_layers=cfg.text.num_hidden_layers,
        num_attention_heads=cfg.text.num_attention_heads,
        intermediate_size=cfg.text.intermediate_size,
        max_position_embeddings=cfg.text.max_position_embeddings,
        type_vocab_size=cfg.text.type_vocab_size,
        pad_token_id=cfg.text.pad_token_id,
        layer_norm_eps=cfg.text.layer_norm_eps,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        attn_implementation="eager",
    )
    pt_txt = transformers.XLMRobertaModel(hf_cfg, add_pooling_layer=True)
    pt_txt_head = torch.nn.Linear(cfg.text.hidden_size, cfg.head.embed_dims, bias=True)

    for m, s in [(pt_bb, 1), (pt_neck, 2), (pt_head, 3), (pt_txt, 4)]:
        randomize_module_params(m, seed=s)
        m.eval()

    jx_model = WeDetect(cfg, rngs=nnx.Rngs(0))
    copy_wedetect_vision(pt_bb, pt_neck, pt_head, jx_model)
    assert jx_model.text_model is not None
    copy_xlm_roberta_language_backbone(pt_txt, pt_txt_head, jx_model.text_model)

    rng = np.random.default_rng(10)
    x_nhwc = rng.uniform(0.0, 1.0, size=(2, 64, 64, 3)).astype(np.float32)
    input_ids_np = np.array(
        [[0, 5, 12, 2, 1], [0, 33, 2, 1, 1], [0, 7, 8, 9, 2], [0, 42, 43, 2, 1]],
        dtype=np.int32,
    )
    attn_mask_np = (input_ids_np != 1).astype(np.int32)

    # PyTorch text + vision forward
    with torch.no_grad():
        cls_h = pt_txt(
            input_ids=torch.from_numpy(input_ids_np).long(),
            attention_mask=torch.from_numpy(attn_mask_np).long(),
        ).last_hidden_state[:, 0]
        pt_txt_emb = torch.nn.functional.normalize(pt_txt_head(cls_h), dim=-1, p=2)
    pt_scores, pt_bboxes, pt_embeds = _run_pt_vision_head_infer(
        pt_bb, pt_neck, pt_head, torch.from_numpy(nhwc_to_nchw(x_nhwc)), pt_txt_emb
    )

    # JAX dual-tower forward
    jx_txt_emb = jx_model.encode_text(jnp.asarray(input_ids_np), jnp.asarray(attn_mask_np))
    jx_out = jx_model(jnp.asarray(x_nhwc), jx_txt_emb, return_embeds=True, train=False)
    assert jx_out.cls_embeds is not None

    # JAX reparameterized closed-set forward (zero text tower)
    jx_rep = jx_model.reparameterize(jx_txt_emb, normalize_text=True)
    assert jx_rep.text_model is None
    jx_rep_out = jx_rep(jnp.asarray(x_nhwc), return_embeds=True, train=False)

    txt_diff = max_abs_diff(jx_txt_emb, pt_txt_emb.numpy())
    score_diff = max_abs_diff(jx_out.scores, pt_scores)
    box_diff = max_abs_diff(jx_out.bboxes, pt_bboxes)
    emb_diff = max_abs_diff(jx_out.cls_embeds, pt_embeds)
    rep_score_diff = max_abs_diff(jx_rep_out.scores, pt_scores)
    rep_box_diff = max_abs_diff(jx_rep_out.bboxes, pt_bboxes)

    print(
        f"[parity] Full WeDetect: txt={txt_diff:.3e}, scores={score_diff:.3e}, "
        f"bboxes={box_diff:.3e}, embeds={emb_diff:.3e}, "
        f"reparam_scores={rep_score_diff:.3e}, reparam_bboxes={rep_box_diff:.3e}"
    )
    assert txt_diff < 1e-5
    assert score_diff < 1e-4
    assert box_diff < 1e-4
    assert emb_diff < 1e-4
    assert rep_score_diff < 1e-4
    assert rep_box_diff < 1e-4
    cleanup_memory()


def test_wedetect_tiny_vision_tower_parity_vs_coco_pytorch() -> None:
    """Verify full WeDetect-Tiny vision tower directly against upstream SimpleYOLOWorldDetector."""
    torch.manual_seed(1)
    up_coco = load_upstream_coco_pytorch()
    pt_det = up_coco.SimpleYOLOWorldDetector("tiny")
    randomize_module_params(pt_det, seed=11)
    pt_det.eval()

    jx_cfg = wedetect_tiny_config(include_text=False)
    jx_det = WeDetect(jx_cfg, rngs=nnx.Rngs(1))
    copy_wedetect_vision(pt_det.backbone, pt_det.neck, pt_det.bbox_head, jx_det)

    rng = np.random.default_rng(12)
    x_nhwc = rng.uniform(0.0, 1.0, size=(1, 128, 128, 3)).astype(np.float32)
    txt_raw = rng.standard_normal((6, 768)).astype(np.float32)
    txt_unit = txt_raw / np.linalg.norm(txt_raw, axis=-1, keepdims=True)

    # Upstream SimpleYOLOWorldDetector.head_module_forward_single assumes L2-normed embeddings
    with torch.no_grad():
        x_pt = torch.from_numpy(nhwc_to_nchw(x_nhwc))
        feats = pt_det.neck(pt_det.backbone(x_pt))
        cls_list, box_list, emb_list, sizes = [], [], [], []
        t_pt = torch.from_numpy(txt_unit)
        for i in range(len(feats)):
            emb_l, box_l, cls_l = pt_det.head_module_forward_single(
                feats[i],
                pt_det.bbox_head.cls_preds[i],
                pt_det.bbox_head.reg_preds[i],
                pt_det.bbox_head.cls_contrasts[i],
                t_pt,
            )
            _, _, h, w = feats[i].shape
            sizes.append((h, w))
            cls_list.append(cls_l.permute(0, 2, 3, 1).reshape(1, h * w, -1))
            box_list.append(box_l.permute(0, 2, 3, 1).reshape(1, h * w, 4))
            emb_list.append(emb_l.permute(0, 2, 3, 1).reshape(1, h * w, -1))

        pt_scores = torch.cat(cls_list, dim=1).sigmoid().numpy()
        pt_embeds = torch.cat(emb_list, dim=1).numpy()
        dist = torch.cat(box_list, dim=1)
        mlvl = pt_det.prior_generator.grid_priors(sizes, dtype=torch.float32, device="cpu")
        priors = torch.cat(mlvl, dim=0)
        strides = torch.cat(
            [
                priors.new_full((h * w,), s)
                for (h, w), s in zip(sizes, pt_det.bbox_head.featmap_strides, strict=True)
            ]
        )
        pt_bboxes = up_coco.distance2bbox(priors[None], dist * strides[None, :, None]).numpy()

    @nnx.jit
    def run_det(m: WeDetect, x: jnp.ndarray, t: jnp.ndarray):
        return m(x, t, return_embeds=True, train=False)

    jx_out = run_det(jx_det, jnp.asarray(x_nhwc), jnp.asarray(txt_unit))
    assert jx_out.cls_embeds is not None

    score_diff = max_abs_diff(jx_out.scores, pt_scores)
    box_diff = max_abs_diff(jx_out.bboxes, pt_bboxes)
    emb_diff = max_abs_diff(jx_out.cls_embeds, pt_embeds)
    print(
        f"[parity] WeDetect-Tiny vs SimpleYOLOWorldDetector: "
        f"scores={score_diff:.3e}, bboxes={box_diff:.3e}, embeds={emb_diff:.3e}"
    )
    assert score_diff < 1e-4
    assert box_diff < 1e-4
    assert emb_diff < 1e-4
    cleanup_memory()


def test_wedetect_uni_and_anything_parity() -> None:
    """Verify WeDetectUni (scores, bboxes, embeds, scale/bias) & WeDetectAnything vocab matching."""
    torch.manual_seed(2)
    up_any = load_upstream_anything_models()
    cfg = wedetect_micro_uni_config(num_prompts=8, normalize_prompts=False)

    pt_bb = TorchConvNeXtCustom(depths=cfg.backbone.depths, dims=cfg.backbone.dims)
    pt_neck = TorchNeckCustom(scale_factor=cfg.neck.scale_factor, num_repeats=cfg.neck.num_repeats)
    pt_head = TorchYOLOWorldHeadCustom(
        in_channels=list(cfg.head.in_channels),
        embed_dims=cfg.head.embed_dims,
        reg_max=cfg.head.reg_max,
        reg_out_channels=cfg.head.reg_out_channels,
        cls_out_channels=cfg.head.cls_out_channels,
        use_bn_head=True,
    )
    for m, s in [(pt_bb, 21), (pt_neck, 22), (pt_head, 23)]:
        randomize_module_params(m, seed=s)
        m.eval()

    # Non-unit prompt bank verifies normalize_prompts=False matches VisionProposalDeployModel.
    rng = np.random.default_rng(24)
    pt_prompts = torch.from_numpy(rng.standard_normal((8, cfg.embed_dims)).astype(np.float32))

    # Wrap into a lightweight container matching SimpleYOLOWorldProposalDetector attributes
    class _MiniProposalDetector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = pt_bb
            self.neck = pt_neck
            self.bbox_head = pt_head
            self.embeddings = torch.nn.Parameter(pt_prompts)
            self.prior_generator = up_any.MlvlPointGenerator(strides=[8, 16, 32], offset=0.5)

    mini_pt = _MiniProposalDetector()
    deploy_pt = up_any.VisionProposalDeployModel(mini_pt, img_size=64).eval()
    pt_scales, pt_biases = up_any.get_head_scale_bias(mini_pt)

    jx_uni = WeDetectUni(cfg, rngs=nnx.Rngs(2))
    copy_wedetect_uni(pt_bb, pt_neck, pt_head, pt_prompts, jx_uni)

    x_nhwc = rng.uniform(0.0, 1.0, size=(2, 64, 64, 3)).astype(np.float32)
    with torch.no_grad():
        pt_scores, pt_bboxes, pt_embeds = deploy_pt(torch.from_numpy(nhwc_to_nchw(x_nhwc)))

    jx_out = jx_uni(jnp.asarray(x_nhwc), train=False)

    score_diff = max_abs_diff(jx_out.scores, pt_scores.numpy())
    box_diff = max_abs_diff(jx_out.bboxes, pt_bboxes.numpy())
    emb_diff = max_abs_diff(jx_out.cls_embeds, pt_embeds.numpy())
    scale_diff = max_abs_diff(jx_out.logit_scale_exp, np.asarray(pt_scales, dtype=np.float32))
    bias_diff = max_abs_diff(jx_out.bias, np.asarray(pt_biases, dtype=np.float32))

    # Vocabulary matching parity vs upstream infer_anything.py math
    vocab_raw = rng.standard_normal((15, cfg.embed_dims)).astype(np.float32)
    vocab_unit = vocab_raw / np.linalg.norm(vocab_raw, axis=-1, keepdims=True)
    grid_sizes = jx_uni.get_level_grid_sizes((64, 64))
    scales_n, biases_n = build_level_constants(grid_sizes, jx_out.logit_scale_exp, jx_out.bias)

    # Upstream infer_anything.py formula: sigmoid((emb @ txt^T) * scale + bias)
    pt_emb_np = pt_embeds.numpy()
    pt_scales_n = np.concatenate(
        [np.full(g, s, dtype=np.float32) for g, s in zip(grid_sizes, pt_scales, strict=True)]
    )
    pt_biases_n = np.concatenate(
        [np.full(g, b, dtype=np.float32) for g, b in zip(grid_sizes, pt_biases, strict=True)]
    )
    pt_logits = (
        np.einsum("bmd,vd->bmv", pt_emb_np, vocab_unit) * pt_scales_n[None, :, None]
        + (pt_biases_n[None, :, None])
    )
    pt_probs = 1.0 / (1.0 + np.exp(-pt_logits))
    pt_top_scores = np.max(pt_probs, axis=-1)
    pt_top_labels = np.argmax(pt_probs, axis=-1)

    anything = WeDetectAnything(jx_uni, vocab_unit, normalize_text=False)
    jx_any = anything.score_all_anchors(jnp.asarray(x_nhwc), match_thr=0.4, return_all_probs=True)
    assert jx_any.all_probs is not None

    # Also verify standalone match_proposals_to_vocab directly on sliced proposals
    jx_direct = match_proposals_to_vocab(
        jx_out.cls_embeds[:, :10],
        jnp.asarray(vocab_unit),
        jnp.broadcast_to(scales_n[None, :10], (2, 10)),
        jnp.broadcast_to(biases_n[None, :10], (2, 10)),
        proposal_bboxes=jx_out.bboxes[:, :10],
        match_thr=0.4,
        return_all_probs=True,
    )
    any_prob_diff = max_abs_diff(jx_any.all_probs, pt_probs)
    any_score_diff = max_abs_diff(jx_any.scores, pt_top_scores)
    direct_diff = max_abs_diff(jx_direct.scores, pt_top_scores[:, :10])
    np.testing.assert_array_equal(np.asarray(jx_any.labels), pt_top_labels)

    print(
        f"[parity] WeDetectUni + WeDetectAnything: scores={score_diff:.3e}, "
        f"bboxes={box_diff:.3e}, embeds={emb_diff:.3e}, scales={scale_diff:.3e}, "
        f"biases={bias_diff:.3e}, anything_probs={any_prob_diff:.3e}, "
        f"anything_scores={any_score_diff:.3e}, direct_match={direct_diff:.3e}"
    )
    assert score_diff < 1e-4
    assert box_diff < 1e-4
    assert emb_diff < 1e-4
    assert scale_diff < 1e-6
    assert bias_diff < 1e-6
    assert any_prob_diff < 1e-4
    assert any_score_diff < 1e-4
    assert direct_diff < 1e-4
    cleanup_memory()
