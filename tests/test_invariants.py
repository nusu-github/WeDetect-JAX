"""Invariant test suite (J-INVARIANT-TESTS): compilation guards, export round-trip, NMS, RoIAlign, Ref, loaders."""

from pathlib import Path

import chex
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from jax import export as jexport
from PIL import Image
from safetensors.flax import save_file as save_flax_file

from wedetect_jax.config import (
    Qwen3VLRefConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    WeDetectConfig,
    XLMRobertaConfig,
)
from wedetect_jax.models.convnext import (
    ConvNeXtBackbone,
    set_convnext_approx_gelu,
    set_convnext_mlp_tiling,
)
from wedetect_jax.models.qwen3_vl_preprocess import (
    compute_mrope_position_ids,
    patchify_video_np,
    precompute_vision_grid_arrays,
    prepare_ref_inputs,
)
from wedetect_jax.models.qwen3_vl_ref import (
    Qwen3VLDecoderLayer,
    WeDetectRefModel,
    compute_mrope_position_ids_single,
    gen_sineembed_for_position,
    q_chunked_bidirectional_attention,
    q_chunked_causal_gqa_attention,
)
from wedetect_jax.models.roi_align import roi_align_nhwc
from wedetect_jax.models.wedetect import WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower, tokenize_xlmr_prompts
from wedetect_jax.postprocess import (
    host_batched_nms,
    letterbox_pil,
    rescale_bboxes,
    static_padded_nms,
)
from wedetect_jax.runtime.gpu_infer import apply_qwix_fp8_ptq
from wedetect_jax.runtime.quantize_int8 import (
    CONVNEXT_PWCONV_QUANT_REGEX,
    DEFAULT_REF_QUANT_REGEX,
    FULL_REF_QUANT_REGEX,
    FP8Linear,
    Int4Linear,
    MXFP8Linear,
    NVFP4Linear,
    QuantizedEmbed,
    QuantizedLinear,
    quantize_embed,
    quantize_linears_int4,
    quantize_linears_int8,
    quantize_linears_mxfp8,
)
from wedetect_jax.weights.convert_ref import load_ref_safetensors
from wedetect_jax.weights.convert_wedetect import (
    _flatten_nnx_state,
    _load_flat_into_nnx,
    fold_vision_weights_dict,
    load_vision_safetensors,
    save_nnx_safetensors,
)


def _make_tiny_ref_cfg() -> Qwen3VLRefConfig:
    return Qwen3VLRefConfig(
        variant="tiny",
        vision=Qwen3VLVisionConfig(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            out_hidden_size=64,
            num_position_embeddings=2304,
            deepstack_visual_indexes=(0, 1),
        ),
        text=Qwen3VLTextConfig(
            vocab_size=152000,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mrope_section=(2, 3, 3),
        ),
        roi_output_size=4,
    )


def test_wedetect_vision_max_traces_and_export_roundtrip() -> None:
    """Verify WeDetectVisionTower compiles once (max_traces=1) and matches jax.export."""
    cfg = WeDetectConfig.from_variant("tiny")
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

    flat_state = list(nnx.to_flat_state(state))
    w_paths = [p for p, _ in flat_state]
    w_leaves = tuple(jnp.asarray(v) for _, v in flat_state)

    def flat_forward(leaves, img, txt_in):
        st = nnx.from_flat_state(list(zip(w_paths, leaves, strict=True)))
        return nnx.merge(graphdef, st)(img, txt_in, normalize_text=True)

    exp = jexport.export(jax.jit(flat_forward))(w_leaves, img1, txt)
    restored = jexport.deserialize(exp.serialize())
    out_exp = restored.call(w_leaves, img1, txt)
    chex.assert_trees_all_close(out1, out_exp, atol=1e-5, rtol=1e-5)


def test_xlm_roberta_text_tower_and_512_truncation_guard() -> None:
    """Verify XLM-RoBERTa L2-normalized outputs have unit norm and >512 prompts safely truncate."""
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
    chex.assert_trees_all_close(jnp.linalg.norm(feats, axis=-1), jnp.ones((2,)), atol=1e-5)

    # Verify >512-token prompt guard in tokenize_xlmr_prompts AND XLMRobertaEmbeddings
    long_prompt = " ".join(["chair"] * 700)
    tok_ids, _tok_mask = tokenize_xlmr_prompts([long_prompt], "base")
    assert tok_ids.shape[1] == 512
    assert int(tok_ids[0, 0]) == 0 and int(tok_ids[0, -1]) == 2
    overlong_ids = jnp.ones((1, 560), dtype=jnp.int32) * 5
    overlong_mask = jnp.ones((1, 560), dtype=jnp.int32)
    feats_long = jax.jit(lambda i, m: model(i, m, l2_normalize=True))(overlong_ids, overlong_mask)
    chex.assert_tree_all_finite(feats_long)


def test_static_padded_nms_and_host_batched_nms_edge_cases() -> None:
    """Verify static_padded_nms (while + unroll) and host_batched_nms negative/large-vocab precision."""
    boxes = jnp.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 11.0, 51.0, 51.0],
            [100.0, 100.0, 160.0, 160.0],
        ],
        dtype=jnp.float32,
    )
    scores = jnp.array([[0.9, 0.1], [0.8, 0.05], [0.7, 0.2]], dtype=jnp.float32)

    fn_while = jax.jit(
        chex.assert_max_traces(
            lambda b, s: static_padded_nms(
                b, s, iou_thr=0.5, score_thr=0.3, pre_nms_topk=6, max_dets=4, unroll_loop=False
            ),
            n=1,
        )
    )
    fn_unroll = jax.jit(
        lambda b, s: static_padded_nms(
            b, s, iou_thr=0.5, score_thr=0.3, pre_nms_topk=6, max_dets=4, unroll_loop=True
        )
    )
    ob, os_, ol, ov = fn_while(boxes, scores)
    ob2, _, _, _ = fn_while(boxes * 1.1, scores)
    ub, us, ul, uv = fn_unroll(boxes, scores)
    chex.assert_tree_all_finite((ob, os_, ob2))
    chex.assert_trees_all_close((ob, os_, ol, ov), (ub, us, ul, uv))
    assert int(jnp.sum(ov)) == 2

    # Negative-coordinate cross-class regression test (old offset trick falsely suppressed class 0 vs 1!)
    neg_boxes = np.array([[-40.0, -40.0, 20.0, 20.0], [21.0, 21.0, 81.0, 81.0]], dtype=np.float32)
    neg_scores = np.array([[0.0, 0.95], [0.90, 0.0]], dtype=np.float32)
    res_neg = host_batched_nms(neg_boxes, neg_scores, score_thr=0.1, iou_thr=0.5)
    assert len(res_neg["scores"]) == 2

    # Large-vocabulary (K=5000, 1280px) sub-pixel IoU precision test
    big_boxes = np.array(
        [[1000.0, 1000.0, 1010.0, 1010.0], [1000.25, 1000.25, 1010.25, 1010.25]],
        dtype=np.float32,
    )
    big_scores = np.zeros((2, 5000), dtype=np.float32)
    big_scores[0, 4999] = 0.9
    big_scores[1, 4999] = 0.8
    # IoU of two 10x10 boxes shifted by 0.25px is (9.75^2)/(200 - 9.75^2) = 0.9056 > 0.90
    res_big = host_batched_nms(big_boxes, big_scores, score_thr=0.1, iou_thr=0.902)
    assert len(res_big["scores"]) == 1


def test_letterbox_odd_padding_and_rgba_roundtrip() -> None:
    """Verify RGBA conversion and exact integer odd-padding round-trip in letterbox_pil <-> rescale_bboxes."""
    rgba = Image.new("RGBA", (100, 63), (80, 120, 160, 128))
    nhwc, _ratio, _offset, ori_shape = letterbox_pil(rgba, (64, 64))
    assert nhwc.shape == (1, 64, 64, 3)
    assert ori_shape == (63, 100)
    # ratio = 64 / 100 = 0.64 -> new_h = round(63 * 0.64) = 40 -> dh = 24; test odd dh with (100, 61)
    rgba_odd = Image.new("RGBA", (100, 61), (80, 120, 160, 255))
    _, ratio2, offset2, ori2 = letterbox_pil(rgba_odd, (64, 64))
    # new_h = round(61 * 0.64) = 39 -> dh = 25 (odd!) -> top paste coordinate MUST be integer 12.0, not 12.5!
    assert offset2 == (0.0, 12.0)
    orig_boxes = np.array([[10.0, 5.0, 80.0, 50.0]], dtype=np.float32)
    letterboxed = orig_boxes * ratio2 + np.array(
        [offset2[0], offset2[1], offset2[0], offset2[1]], np.float32
    )
    recovered = rescale_bboxes(letterboxed, ratio2, offset2, ori2)
    np.testing.assert_allclose(recovered, orig_boxes, atol=1e-5)


def test_roi_align_translation_and_analytical_linear_ramp() -> None:
    """Verify roi_align_nhwc handles exterior boxes and matches analytical linear field integral."""
    feat = jnp.full((16, 16, 8), 3.5, dtype=jnp.float32)
    boxes = jnp.array(
        [[16.0, 16.0, 64.0, 64.0], [-100.0, -100.0, -50.0, -50.0]],
        dtype=jnp.float32,
    )
    out = jax.jit(lambda f, b: roi_align_nhwc(f, b, output_size=7, spatial_scale=1.0 / 8.0))(
        feat, boxes
    )
    chex.assert_shape(out, (2, 7, 7, 8))
    chex.assert_trees_all_close(out[0], jnp.full((7, 7, 8), 3.5), atol=1e-5)
    chex.assert_trees_all_close(out[1], jnp.zeros((7, 7, 8)), atol=1e-6)

    # Analytical linear ramp f(y, x) = 0.7 * x + 1.3 * y + 2.5 on a 32x32 feature map (spatial_scale=0.25)
    yy, xx = jnp.meshgrid(
        jnp.arange(32, dtype=jnp.float32), jnp.arange(32, dtype=jnp.float32), indexing="ij"
    )
    ramp = (0.7 * xx + 1.3 * yy + 2.5)[:, :, None]
    # Interior box in input coords [16, 20, 80, 100] -> feature coords [4, 5, 20, 25]
    box_in = jnp.array([[16.0, 20.0, 80.0, 100.0]], dtype=jnp.float32)
    out_size = 4
    bin_w = (20.0 - 4.0) / out_size
    bin_h = (25.0 - 5.0) / out_size

    for aligned in (False, True):
        off = 0.5 if aligned else 0.0
        cx = 4.0 - off + (jnp.arange(out_size, dtype=jnp.float32) + 0.5) * bin_w
        cy = 5.0 - off + (jnp.arange(out_size, dtype=jnp.float32) + 0.5) * bin_h
        gy, gx = jnp.meshgrid(cy, cx, indexing="ij")
        expected = (0.7 * gx + 1.3 * gy + 2.5)[None, :, :, None]

        for sr in (1, 2, 4, -1):
            got = roi_align_nhwc(
                ramp,
                box_in,
                output_size=out_size,
                spatial_scale=0.25,
                sampling_ratio=sr,
                aligned=aligned,
            )
            chex.assert_trees_all_close(got, expected, atol=1e-4, rtol=1e-4)


def test_qwen3_vl_ref_precompute_contracts() -> None:
    """Verify M-RoPE position_ids and bilinear vision interpolation weights sum to 1."""
    vg = precompute_vision_grid_arrays(grid_h=24, grid_w=32)
    assert vg["interp_indices"].shape == (24 * 32, 4)
    assert vg["interp_weights"].shape == (24 * 32, 4)
    np.testing.assert_allclose(vg["interp_weights"].sum(axis=-1), 1.0, atol=1e-5)

    ids = np.array(
        [[10, 11, 151652] + [151655] * 192 + [151653, 20, 151669, 151669, 21]], dtype=np.int32
    )
    pos = compute_mrope_position_ids_single(ids, grid_h=24, grid_w=32)
    pos_full, deltas = compute_mrope_position_ids(ids, image_grid_thw=[(1, 24, 32)])
    np.testing.assert_array_equal(pos, pos_full)
    assert int(pos[0, 0, 195]) == 19
    assert int(deltas[0]) == 19 - 195

    se = gen_sineembed_for_position(jnp.ones((5, 4), dtype=jnp.float32) * 0.5, 128)
    chex.assert_shape(se, (5, 128))
    chex.assert_tree_all_finite(se)


def test_wedetect_ref_static_buckets_kv_cache_and_video() -> None:
    """Verify static-bucket max_traces=1 (including R=0), cached scoring, KV decoding, and video input."""
    cfg = _make_tiny_ref_cfg()
    model = WeDetectRefModel(
        cfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        attn_impl="turing_chunked",
        fused_proj=True,
        prune_last_layer=True,
        use_scan=True,
        rngs=nnx.Rngs(0),
    )
    graphdef, state = nnx.split(model)
    img = Image.new("RGB", (64, 64), (120, 140, 160))

    p0 = prepare_ref_inputs(
        img,
        np.zeros((0, 4), np.float32),
        "red chair",
        resized_hw=(64, 64),
        pad_proposals_to=16,
        pad_seq_to=96,
    )
    p5 = prepare_ref_inputs(
        img,
        np.array(
            [[2, 2, 20, 20], [5, 5, 30, 30], [10, 10, 50, 50], [0, 0, 15, 15], [8, 12, 40, 44]],
            np.float32,
        ),
        "small lamp on bedside table",
        resized_hw=(64, 64),
        pad_proposals_to=16,
        pad_seq_to=96,
    )
    ghm, gwm = int(p0["grid_hm"]), int(p0["grid_wm"])

    def _run_bucketed(st, ids, pv, ii, iw, vp, tp, bx, owh, img_i, obj_i, am, pm):
        m = nnx.merge(graphdef, st)
        return m(
            ids,
            pv,
            ii,
            iw,
            vp,
            tp,
            bx,
            owh,
            img_i,
            obj_i,
            grid_hm=ghm,
            grid_wm=gwm,
            attention_mask=am,
            proposal_valid_mask=pm,
        )

    guarded = jax.jit(chex.assert_max_traces(_run_bucketed, n=1))
    s0 = guarded(
        state,
        jnp.asarray(p0["input_ids"]),
        jnp.asarray(p0["pixel_values"]),
        jnp.asarray(p0["interp_indices"]),
        jnp.asarray(p0["interp_weights"]),
        jnp.asarray(p0["vision_pos_ids"]),
        jnp.asarray(p0["text_pos_ids"]),
        jnp.asarray(p0["bboxes"]),
        jnp.asarray(p0["ori_wh"]),
        jnp.asarray(p0["image_token_indices"]),
        jnp.asarray(p0["object_token_indices"]),
        jnp.asarray(p0["attention_mask"]),
        jnp.asarray(p0["proposal_valid_mask"]),
    )
    assert float(jnp.max(jnp.abs(s0))) == 0.0  # R == 0 -> all masked to 0.0!

    s5 = guarded(
        state,
        jnp.asarray(p5["input_ids"]),
        jnp.asarray(p5["pixel_values"]),
        jnp.asarray(p5["interp_indices"]),
        jnp.asarray(p5["interp_weights"]),
        jnp.asarray(p5["vision_pos_ids"]),
        jnp.asarray(p5["text_pos_ids"]),
        jnp.asarray(p5["bboxes"]),
        jnp.asarray(p5["ori_wh"]),
        jnp.asarray(p5["image_token_indices"]),
        jnp.asarray(p5["object_token_indices"]),
        jnp.asarray(p5["attention_mask"]),
        jnp.asarray(p5["proposal_valid_mask"]),
    )
    chex.assert_tree_all_finite(s5)
    assert float(jnp.max(s5[5:])) == 0.0 and float(jnp.min(s5[:5])) > 0.0

    # Unpadded exact invariance check: padded valid slice[:5] MUST match unpadded forward!
    p5_unpad = prepare_ref_inputs(
        img,
        p5["bboxes"][:5],
        "small lamp on bedside table",
        resized_hw=(64, 64),
        pad_proposals_to=None,
        pad_seq_to=None,
    )
    vcache = model.encode_image_and_rois(
        jnp.asarray(p5_unpad["pixel_values"]),
        jnp.asarray(p5_unpad["interp_indices"]),
        jnp.asarray(p5_unpad["interp_weights"]),
        jnp.asarray(p5_unpad["vision_pos_ids"]),
        jnp.asarray(p5_unpad["bboxes"]),
        jnp.asarray(p5_unpad["ori_wh"]),
        grid_hm=ghm,
        grid_wm=gwm,
    )
    s5_cached = model.score_proposals_from_cached(
        vcache,
        jnp.asarray(p5_unpad["input_ids"]),
        jnp.asarray(p5_unpad["text_pos_ids"]),
        jnp.asarray(p5_unpad["image_token_indices"]),
        jnp.asarray(p5_unpad["object_token_indices"]),
    )
    chex.assert_trees_all_close(s5[:5], s5_cached, atol=1e-4, rtol=1e-4)

    # Generative prefill + single-token KV decode parity vs full forward_train_lm
    p_gen = prepare_ref_inputs(
        img,
        np.array([[4.0, 4.0, 32.0, 32.0]], np.float32),
        "Describe <object>.",
        mode="generative",
        resized_hw=(64, 64),
        pad_proposals_to=None,
        pad_seq_to=None,
    )
    logits0, kv = model.prefill_for_generation(
        input_ids=jnp.asarray(p_gen["input_ids"]),
        text_pos_ids=jnp.asarray(p_gen["text_pos_ids"]),
        rope_delta=jnp.asarray(p_gen["rope_delta"]),
        valid_seq_len=jnp.asarray(p_gen["valid_seq_len"]),
        max_cache_len=64,
        attention_mask=jnp.asarray(p_gen["attention_mask"]),
        pixel_values=jnp.asarray(p_gen["pixel_values"]),
        interp_indices=jnp.asarray(p_gen["interp_indices"]),
        interp_weights=jnp.asarray(p_gen["interp_weights"]),
        vision_pos_ids=jnp.asarray(p_gen["vision_pos_ids"]),
        bboxes=jnp.asarray(p_gen["bboxes"]),
        ori_wh=jnp.asarray(p_gen["ori_wh"]),
        image_token_indices=jnp.asarray(p_gen["image_token_indices"]),
        object_token_indices=jnp.asarray(p_gen["object_token_indices"]),
        grid_hm=ghm,
        grid_wm=gwm,
    )
    tok1 = jnp.argmax(logits0, axis=-1, keepdims=True).astype(jnp.int32)
    logits1, _ = model.decode_one_token(tok1, kv)

    full_ids = jnp.concatenate([jnp.asarray(p_gen["input_ids"]), tok1], axis=1)
    full_pos, _ = compute_mrope_position_ids(
        np.asarray(full_ids), image_grid_thw=[(1, ghm * 2, gwm * 2)]
    )
    full_logits = model.forward_train_lm(
        input_ids=full_ids,
        text_pos_ids=jnp.asarray(full_pos),
        pixel_values=jnp.asarray(p_gen["pixel_values"]),
        interp_indices=jnp.asarray(p_gen["interp_indices"]),
        interp_weights=jnp.asarray(p_gen["interp_weights"]),
        vision_pos_ids=jnp.asarray(p_gen["vision_pos_ids"]),
        bboxes=jnp.asarray(p_gen["bboxes"]),
        ori_wh=jnp.asarray(p_gen["ori_wh"]),
        image_token_indices=jnp.asarray(p_gen["image_token_indices"]),
        object_token_indices=jnp.asarray(p_gen["object_token_indices"]),
        grid_hm=ghm,
        grid_wm=gwm,
    )
    chex.assert_trees_all_close(logits1[0], full_logits[0, -1], atol=1e-4, rtol=1e-4)

    # Video input patchify + generative forward
    frames = [Image.new("RGB", (64, 64), (50 * i, 80, 120)) for i in range(3)]
    vpv, vthw, vts, _ = patchify_video_np(frames, fps=2.0, resized_hw=(64, 64))
    assert vpv.shape == (2, 16, 1536) and vthw == (2, 4, 4) and len(vts) == 2
    p_vid = prepare_ref_inputs(
        video_frames=frames,
        query="What happens in the video?",
        mode="generative",
        resized_hw=(64, 64),
        pad_proposals_to=None,
        pad_seq_to=None,
    )
    vid_logits = model.forward_train_lm(
        input_ids=jnp.asarray(p_vid["input_ids"]),
        text_pos_ids=jnp.asarray(p_vid["text_pos_ids"]),
        video_pixel_values=jnp.asarray(p_vid["video_pixel_values"]),
        video_interp_indices=jnp.asarray(p_vid["video_interp_indices"]),
        video_interp_weights=jnp.asarray(p_vid["video_interp_weights"]),
        video_pos_ids=jnp.asarray(p_vid["video_pos_ids"]),
        video_token_indices=jnp.asarray(p_vid["video_token_indices"]),
    )
    chex.assert_tree_all_finite(vid_logits)


def test_conv_bn_layerscale_folding_and_autodetect_loaders(tmp_path: Path) -> None:
    """Verify FP64 folding + auto-detecting loader round-trips across unfused, fused, W8A8, and FP8."""
    base_cfg = WeDetectConfig.from_variant("tiny")
    cfg = WeDetectConfig(
        variant="tiny",
        depths=(1, 1, 1, 1),
        dims=base_cfg.dims,
        neck_scale_factor=base_cfg.neck_scale_factor,
        neck_num_repeats=(2, 2, 2, 2),
        head_in_channels=base_cfg.head_in_channels,
        embed_dims=768,
        img_size=128,
    )
    unfused = WeDetectVisionTower(cfg, fused=False, rngs=nnx.Rngs(7))
    flat = _flatten_nnx_state(unfused)
    rng = np.random.default_rng(42)
    for k, v in list(flat.items()):
        if k.endswith((".bn.mean", ".norm.mean")):
            flat[k] = rng.normal(0.0, 0.5, size=v.shape).astype(np.float32)
        elif k.endswith((".bn.var", ".norm.var")):
            flat[k] = rng.uniform(0.2, 2.0, size=v.shape).astype(np.float32)
        elif k.endswith((".bn.scale", ".norm.scale", ".gamma")):
            flat[k] = rng.uniform(0.5, 1.5, size=v.shape).astype(np.float32)
        elif k.endswith((".bn.bias", ".norm.bias")):
            flat[k] = rng.normal(0.0, 0.2, size=v.shape).astype(np.float32)
    _load_flat_into_nnx(unfused, flat, dtype=jnp.float32)

    folded_flat = fold_vision_weights_dict(flat)
    assert not any(k.endswith((".bn.var", ".gamma", ".norm.var")) for k in folded_flat)

    # Save full-variant tiny model in both schemas to test load_vision_safetensors auto-detection
    full_tiny = WeDetectVisionTower(
        WeDetectConfig.from_variant("tiny"), fused=False, rngs=nnx.Rngs(1)
    )
    unfused_sf = tmp_path / "tiny_unfused.safetensors"
    fused_sf = tmp_path / "tiny_fused.safetensors"
    raw_flat = {k: jnp.asarray(v) for k, v in _flatten_nnx_state(full_tiny).items()}
    save_flax_file(raw_flat, str(unfused_sf))
    save_flax_file(
        {
            k: jnp.asarray(v)
            for k, v in fold_vision_weights_dict(_flatten_nnx_state(full_tiny)).items()
        },
        str(fused_sf),
    )

    from dataclasses import replace

    m1 = load_vision_safetensors("tiny", unfused_sf, fused=True)
    m2 = load_vision_safetensors("tiny", fused_sf, fused=True)
    m3 = load_vision_safetensors("tiny", fused_sf, fused=False)
    for mod in (m1, m2, m3):
        mod.cfg = replace(mod.cfg, img_size=128)
    im = jnp.ones((1, 128, 128, 3), jnp.float32) * 0.3
    tx = jax.random.normal(jax.random.key(2), (1, 2, 768), jnp.float32)
    fwd = nnx.jit(lambda mod, x, t: mod(x, t))
    o1 = fwd(m1, im, tx)
    o2 = fwd(m2, im, tx)
    o3 = fwd(m3, im, tx)
    chex.assert_trees_all_close(o1, o2, atol=1e-4, rtol=1e-4)
    chex.assert_trees_all_close(o1, o3, atol=1e-4, rtol=1e-4)

    # Ref auto-detecting loader across unfused BF16, fused FP16, fused W8A8, and Qwix FP8
    rcfg = _make_tiny_ref_cfg()
    ref_u = WeDetectRefModel(
        rcfg,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        attn_impl="xla",
        fused_proj=False,
        rngs=nnx.Rngs(5),
    )
    ref_f = WeDetectRefModel(
        rcfg,
        dtype=jnp.float16,
        param_dtype=jnp.float16,
        attn_impl="xla",
        fused_proj=True,
        rngs=nnx.Rngs(5),
    )

    def _save_nnx(mod: nnx.Module, p: Path) -> Path:
        save_flax_file(
            {
                ".".join(str(x) for x in k): jnp.asarray(v)
                for k, v in nnx.to_flat_state(nnx.state(mod))
            },
            str(p),
        )
        return p

    sf_bf16 = _save_nnx(ref_u, tmp_path / "ref_bf16.safetensors")
    loaded_f16 = load_ref_safetensors(
        rcfg, sf_bf16, dtype=jnp.float16, attn_impl="xla", fused_proj=True
    )
    sf_f16 = _save_nnx(loaded_f16, tmp_path / "ref_fused_fp16.safetensors")

    prep = prepare_ref_inputs(
        Image.new("RGB", (64, 64), (90, 110, 130)),
        np.array([[4.0, 4.0, 40.0, 40.0], [10.0, 10.0, 55.0, 55.0]], np.float32),
        "box",
        resized_hw=(64, 64),
        pad_proposals_to=None,
        pad_seq_to=None,
    )
    ghm, gwm = int(prep["grid_hm"]), int(prep["grid_wm"])
    sample_args = (
        jnp.asarray(prep["input_ids"]),
        jnp.asarray(prep["pixel_values"], jnp.bfloat16),
        jnp.asarray(prep["interp_indices"]),
        jnp.asarray(prep["interp_weights"]),
        jnp.asarray(prep["vision_pos_ids"]),
        jnp.asarray(prep["text_pos_ids"]),
        jnp.asarray(prep["bboxes"]),
        jnp.asarray(prep["ori_wh"]),
        jnp.asarray(prep["image_token_indices"]),
        jnp.asarray(prep["object_token_indices"]),
    )
    loaded_bf16 = load_ref_safetensors(
        rcfg, sf_bf16, dtype=jnp.bfloat16, attn_impl="xla", fused_proj=True
    )
    ref_fp8 = apply_qwix_fp8_ptq(
        loaded_bf16,
        sample_args,
        sample_kwargs={"grid_hm": ghm, "grid_wm": gwm},
        module_path_regex=DEFAULT_REF_QUANT_REGEX,
    )
    sf_fp8 = _save_nnx(ref_fp8, tmp_path / "ref_fused_fp8.safetensors")

    quantize_linears_int8(loaded_f16, DEFAULT_REF_QUANT_REGEX, mode="w8a8", out_dtype=jnp.float16)
    sf_w8 = _save_nnx(loaded_f16, tmp_path / "ref_w8a8.safetensors")
    del ref_f

    for sf_p, dt in [
        (sf_bf16, jnp.float32),
        (sf_f16, jnp.float16),
        (sf_w8, jnp.float16),
        (sf_fp8, jnp.bfloat16),
    ]:
        m_reloaded = load_ref_safetensors(rcfg, sf_p, dtype=dt, attn_impl="xla")
        scores = m_reloaded(
            sample_args[0],
            sample_args[1].astype(dt),
            *sample_args[2:],
            grid_hm=ghm,
            grid_wm=gwm,
        )
        chex.assert_shape(scores, (2,))
        chex.assert_tree_all_finite(scores)


def test_xlm_roberta_fp16_no_nan() -> None:
    """Verify XLM-RoBERTa text tower in FP16 (Turing SM 7.5) produces zero NaNs on padded inputs."""
    cfg = XLMRobertaConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        embed_dims=32,
    )
    m_f32 = XLMRobertaTextTower(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))
    m_f16 = XLMRobertaTextTower(cfg, dtype=jnp.float16, param_dtype=jnp.float16, rngs=nnx.Rngs(0))
    _load_flat_into_nnx(m_f16, _flatten_nnx_state(m_f32), dtype=jnp.float16)

    ids = jnp.array([[0, 5, 12, 2, 1, 1], [0, 7, 2, 1, 1, 1]], dtype=jnp.int32)
    mask = (ids != 1).astype(jnp.int32)
    y32 = jax.jit(lambda i, m: m_f32(i, m, l2_normalize=True))(ids, mask)
    y16 = jax.jit(lambda i, m: m_f16(i, m, l2_normalize=True))(ids, mask)
    chex.assert_tree_all_finite(y16)
    chex.assert_trees_all_close(y32, y16.astype(jnp.float32), atol=5e-3)


def test_turing_q_chunked_attention_and_decoder_fusion_pruning() -> None:
    """Verify Turing Q-chunked attention (with key_valid_mask), fused QKV/GateUp, and last-layer pruning."""
    q = jax.random.normal(jax.random.key(0), (1, 96, 4, 32), dtype=jnp.float32) * 0.3
    kk = jax.random.normal(jax.random.key(1), (1, 96, 4, 32), dtype=jnp.float32) * 0.3
    v = jax.random.normal(jax.random.key(2), (1, 96, 4, 32), dtype=jnp.float32) * 0.3
    valid_k = jnp.arange(96) < 80
    y_ref = jax.nn.dot_product_attention(
        q[:, :80], kk[:, :80], v[:, :80], is_causal=False, implementation="xla"
    )
    y_chunk = q_chunked_bidirectional_attention(q, kk, v, q_chunk=32, key_valid_mask=valid_k)
    chex.assert_trees_all_close(y_ref, y_chunk[:, :80], atol=1e-5, rtol=1e-5)

    tcfg = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    unfused = Qwen3VLDecoderLayer(
        tcfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        attn_impl="xla",
        fused_proj=False,
        rngs=nnx.Rngs(3),
    )
    fused = Qwen3VLDecoderLayer(
        tcfg,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        attn_impl="xla",
        fused_proj=True,
        rngs=nnx.Rngs(0),
    )
    fused.input_layernorm.weight[...] = unfused.input_layernorm.weight[...]
    fused.post_attention_layernorm.weight[...] = unfused.post_attention_layernorm.weight[...]
    fused.q_norm.weight[...] = unfused.q_norm.weight[...]
    fused.k_norm.weight[...] = unfused.k_norm.weight[...]
    fused.o_proj.kernel[...] = unfused.o_proj.kernel[...]
    fused.down_proj.kernel[...] = unfused.down_proj.kernel[...]
    fused.qkv_proj.kernel[...] = jnp.concatenate(
        [unfused.q_proj.kernel[...], unfused.k_proj.kernel[...], unfused.v_proj.kernel[...]],
        axis=-1,
    )
    fused.gate_up_proj.kernel[...] = jnp.concatenate(
        [unfused.gate_proj.kernel[...], unfused.up_proj.kernel[...]], axis=-1
    )

    x = jax.random.normal(jax.random.key(4), (1, 20, 64), dtype=jnp.float32)
    angles = jax.random.uniform(jax.random.key(5), (1, 20, 1, 16), dtype=jnp.float32)
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    idx = jnp.array([15, 17, 19], dtype=jnp.int32)

    y_full = unfused(x, cos, sin)
    y_fused = fused(x, cos, sin)
    y_sub = fused.forward_subset(x, cos, sin, idx)
    chex.assert_trees_all_close(y_full, y_fused, atol=1e-5, rtol=1e-5)
    chex.assert_trees_all_close(y_full[:, idx, :], y_sub, atol=1e-5, rtol=1e-5)


def test_quantized_linear_int8_fp16_invariants() -> None:
    """Verify pure NNX QuantizedLinear W8A8/W8A16 avoids FP16 zeroing bug and stays accurate."""
    lin = nnx.Linear(
        128, 256, use_bias=True, dtype=jnp.float16, param_dtype=jnp.float16, rngs=nnx.Rngs(0)
    )
    x = jax.random.normal(jax.random.key(9), (2, 16, 128), dtype=jnp.float16) * 0.5
    y_ref = lin(x).astype(jnp.float32)

    for mode in ("w8a8", "w8a16"):
        ql = QuantizedLinear.from_linear(lin, mode=mode, out_dtype=jnp.float16)
        assert ql.w_q[...].dtype == jnp.int8
        assert int(jnp.max(jnp.abs(ql.w_q[...]))) > 0
        y_q = ql(x)
        assert y_q.dtype == jnp.float16
        chex.assert_tree_all_finite(y_q)
        rel_err = float(jnp.linalg.norm(y_q.astype(jnp.float32) - y_ref) / jnp.linalg.norm(y_ref))
        assert rel_err < 0.05, f"{mode} relative error too high: {rel_err}"


def test_int4_mxfp8_nvfp4_fp8_and_quantized_embed_invariants() -> None:
    """Verify Int4Linear, MXFP8Linear, NVFP4Linear, FP8Linear, and QuantizedEmbed accuracy & storage."""
    lin = nnx.Linear(
        128, 256, use_bias=True, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(1)
    )
    x = jax.random.normal(jax.random.key(11), (2, 16, 128), dtype=jnp.bfloat16) * 0.5
    y_ref = lin(x).astype(jnp.float32)

    fp8 = FP8Linear.from_linear(lin, out_dtype=jnp.bfloat16)
    y_fp8 = fp8(x).astype(jnp.float32)
    assert float(jnp.linalg.norm(y_fp8 - y_ref) / jnp.linalg.norm(y_ref)) < 0.06

    i4 = Int4Linear.from_linear(lin, group_size=64, out_dtype=jnp.bfloat16)
    assert i4.w_q4_u8[...].dtype == jnp.uint8 and i4.w_q4_u8[...].shape == (128, 128)
    y_i4 = i4(x).astype(jnp.float32)
    assert float(jnp.linalg.norm(y_i4 - y_ref) / jnp.linalg.norm(y_ref)) < 0.14

    mx8 = MXFP8Linear.from_linear(lin, out_dtype=jnp.bfloat16)
    assert mx8.w_mxfp8[...].dtype == jnp.float8_e4m3fn
    assert mx8.w_e8m0_u8[...].dtype == jnp.uint8
    y_mx8 = mx8(x).astype(jnp.float32)
    assert float(jnp.linalg.norm(y_mx8 - y_ref) / jnp.linalg.norm(y_ref)) < 0.06

    nv4 = NVFP4Linear.from_linear(lin, out_dtype=jnp.bfloat16)
    assert nv4.w_fp4_u8[...].dtype == jnp.uint8 and nv4.w_fp4_u8[...].shape == (256, 64)
    y_nv4 = nv4(x).astype(jnp.float32)
    assert float(jnp.linalg.norm(y_nv4 - y_ref) / jnp.linalg.norm(y_ref)) < 0.18

    emb = nnx.Embed(64, 32, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(2))
    ids = jnp.array([[0, 5, 17, 63]], dtype=jnp.int32)
    e_ref = emb(ids).astype(jnp.float32)
    q_hidden = jax.random.normal(jax.random.key(12), (1, 4, 32), dtype=jnp.bfloat16)
    logits_ref = jnp.einsum(
        "...d,vd->...v", q_hidden.astype(jnp.float32), emb.embedding[...].astype(jnp.float32)
    )
    for bits, tol in ((8, 0.03), (4, 0.16)):
        qe = QuantizedEmbed.from_embed(emb, bits=bits, out_dtype=jnp.bfloat16)
        e_q = qe(ids).astype(jnp.float32)
        assert float(jnp.linalg.norm(e_q - e_ref) / jnp.linalg.norm(e_ref)) < tol
        logits_q = qe.attend(q_hidden)
        assert float(jnp.linalg.norm(logits_q - logits_ref) / jnp.linalg.norm(logits_ref)) < tol


def test_q_chunked_causal_gqa_attention_invariants() -> None:
    """Verify 1D Q-chunked causal GQA attention matches XLA dense attention with zero NaNs on padding."""
    k0, k1, k2 = jax.random.split(jax.random.key(31), 3)
    s, valid_len = 80, 55
    q = jax.random.normal(k0, (1, s, 8, 32), dtype=jnp.float32) * 0.5
    k = jax.random.normal(k1, (1, s, 2, 32), dtype=jnp.float32) * 0.5
    v = jax.random.normal(k2, (1, s, 2, 32), dtype=jnp.float32) * 0.5
    am = (jnp.arange(s, dtype=jnp.int32) < valid_len)[None, :].astype(jnp.int32)
    sl = jnp.sum(am, axis=-1)

    ref = jax.nn.dot_product_attention(
        q,
        k,
        v,
        is_causal=True,
        query_seq_lengths=sl,
        key_value_seq_lengths=sl,
        implementation="xla",
    )
    got = q_chunked_causal_gqa_attention(q, k, v, attention_mask=am, chunk_size=32)
    chex.assert_tree_all_finite(got)
    chex.assert_trees_all_close(got[:, :valid_len], ref[:, :valid_len], atol=1e-4, rtol=1e-4)


def test_convnext_approx_gelu_and_remat_invariants() -> None:
    """Verify set_convnext_approx_gelu toggle and nnx.remat exact gradient parity."""
    cfg = WeDetectConfig(
        variant="tiny-test",
        depths=(1, 1, 1, 1),
        dims=(16, 32, 64, 128),
        neck_scale_factor=1.0,
        neck_num_repeats=(1, 1, 1, 1),
        head_in_channels=(32, 64, 128),
        img_size=64,
    )
    bb_plain = ConvNeXtBackbone(cfg, fused_gamma=True, use_remat=False, rngs=nnx.Rngs(0))
    bb_remat = ConvNeXtBackbone(cfg, fused_gamma=True, use_remat=True, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(41), (1, 64, 64, 3), dtype=jnp.float32)

    l_plain, g_plain = nnx.value_and_grad(lambda m: jnp.mean(m(x)[-1] ** 2))(bb_plain)
    l_remat, g_remat = nnx.value_and_grad(lambda m: jnp.mean(m(x)[-1] ** 2))(bb_remat)
    chex.assert_trees_all_close(l_plain, l_remat, atol=1e-5, rtol=1e-5)
    chex.assert_trees_all_close(nnx.state(g_plain), nnx.state(g_remat), atol=1e-4, rtol=1e-4)

    n_toggled = set_convnext_approx_gelu(bb_plain, True)
    assert n_toggled == 4
    y_approx = bb_plain(x)[-1]
    chex.assert_tree_all_finite(y_approx)


def test_ref_int4_and_quantized_embed_safetensors_roundtrip(tmp_path: Path) -> None:
    """Verify Int4Linear + QuantizedEmbed checkpoints save and reload transparently."""
    cfg = _make_tiny_ref_cfg()
    model = WeDetectRefModel(
        cfg, dtype=jnp.float32, param_dtype=jnp.float32, fused_proj=True, rngs=nnx.Rngs(0)
    )
    n_q = quantize_linears_int4(model, FULL_REF_QUANT_REGEX, group_size=16, out_dtype=jnp.float32)
    assert n_q > 0
    quantize_embed(model, "embed_tokens", bits=4, out_dtype=jnp.float32)

    sf_path = tmp_path / "tiny_ref_w4.safetensors"
    flat = {
        ".".join(str(p) for p in path): jnp.asarray(leaf)
        for path, leaf in nnx.to_flat_state(nnx.state(model))
    }
    save_flax_file(flat, str(sf_path))

    reloaded = load_ref_safetensors(cfg, sf_path, dtype=jnp.float32, attn_impl="turing_chunked")
    assert isinstance(reloaded.embed_tokens, QuantizedEmbed)
    assert isinstance(reloaded.layers[0].qkv_proj, Int4Linear)
    ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    chex.assert_trees_all_close(model.embed_tokens(ids), reloaded.embed_tokens(ids), atol=1e-6)


def test_fused_m1_quantized_gemv_and_attend_invariants() -> None:
    """Verify M=1 fused GEMV (zero-temp decode) and QuantizedEmbed.attend parity across dtypes."""
    lin = nnx.Linear(
        128, 256, use_bias=True, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(7)
    )
    x_m1 = jax.random.normal(jax.random.key(71), (1, 1, 128), dtype=jnp.bfloat16) * 0.5
    y_ref = lin(x_m1).astype(jnp.float32)

    for qmod, tol in (
        (FP8Linear.from_linear(lin, out_dtype=jnp.float16), 0.06),
        (Int4Linear.from_linear(lin, group_size=64, out_dtype=jnp.bfloat16), 0.14),
        (MXFP8Linear.from_linear(lin, out_dtype=jnp.bfloat16), 0.06),
        (NVFP4Linear.from_linear(lin, out_dtype=jnp.bfloat16), 0.18),
    ):
        y_m1 = qmod(x_m1.astype(qmod.out_dtype)).astype(jnp.float32)
        chex.assert_tree_all_finite(y_m1)
        rel_err = float(jnp.linalg.norm(y_m1 - y_ref) / jnp.linalg.norm(y_ref))
        assert rel_err < tol, f"{type(qmod).__name__} M=1 rel_err={rel_err} >= {tol}"

    # Verify FP8Linear out_dtype=float16 does NOT overflow even on large-magnitude M>1 inputs.
    lin_f16 = nnx.Linear(
        128, 256, use_bias=True, dtype=jnp.float16, param_dtype=jnp.float16, rngs=nnx.Rngs(8)
    )
    fp8_f16 = FP8Linear.from_linear(lin_f16, out_dtype=jnp.float16)
    x_m4 = jax.random.normal(jax.random.key(72), (2, 4, 128), dtype=jnp.float16) * 2.0
    y_f16 = fp8_f16(x_m4)
    assert y_f16.dtype == jnp.float16
    chex.assert_tree_all_finite(y_f16)

    # Verify QuantizedEmbed.attend() M=1 fused matvec vs M=3 batch parity.
    emb = nnx.Embed(64, 32, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(9))
    q_m3 = jax.random.normal(jax.random.key(73), (1, 3, 32), dtype=jnp.bfloat16)
    for bits in (8, 4):
        qe = QuantizedEmbed.from_embed(emb, bits=bits, out_dtype=jnp.bfloat16)
        logits_m3 = qe.attend(q_m3)
        logits_m1 = qe.attend(q_m3[:, :1, :])
        chex.assert_trees_all_close(logits_m1, logits_m3[:, :1, :], atol=1e-4, rtol=1e-4)


def test_ref_kv_cache_quantized_and_donated_decode_invariants() -> None:
    """Verify FP8/INT8 KV cache compression + donated in-place decode_one_token parity."""
    cfg = _make_tiny_ref_cfg()
    model = WeDetectRefModel(
        cfg, dtype=jnp.float32, param_dtype=jnp.float32, fused_proj=True, rngs=nnx.Rngs(3)
    )
    gdef, st = nnx.split(model)
    ids = jnp.array([[1, 5, 9, 12, 0, 0]], dtype=jnp.int32)
    mask = jnp.array([[1, 1, 1, 1, 0, 0]], dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32)[None, None, :], (3, 1, 6))
    tok1 = jnp.array([[7]], dtype=jnp.int32)
    tok2 = jnp.array([[11]], dtype=jnp.int32)

    @jax.jit(donate_argnums=(2,))
    def _step(s, t, c):
        return nnx.merge(gdef, s).decode_one_token(t, c)

    logits_base, kv_base = model.prefill_for_generation(
        ids,
        pos,
        jnp.asarray(4, jnp.int32),
        jnp.asarray(0, jnp.int32),
        attention_mask=mask,
        max_cache_len=16,
    )
    logits_base_1, kv_base = _step(st, tok1, kv_base)
    logits_base_2, _ = _step(st, tok2, kv_base)
    base_bytes = sum(x.nbytes for x in jax.tree.leaves(kv_base))

    for mode, expected_dtype in (("fp8", jnp.float8_e4m3fn), ("int8", jnp.int8)):
        logits_q0, kv_q = model.prefill_for_generation(
            ids,
            pos,
            jnp.asarray(4, jnp.int32),
            jnp.asarray(0, jnp.int32),
            attention_mask=mask,
            max_cache_len=16,
            kv_quant=mode,
        )
        assert kv_q.k.dtype == expected_dtype
        assert kv_q.k_scale is not None and kv_q.v_scale is not None
        q_bytes = sum(x.nbytes for x in jax.tree.leaves(kv_q))
        assert q_bytes < base_bytes * 0.6
        chex.assert_trees_all_close(logits_q0, logits_base, atol=1e-5)

        logits_q1, kv_q = _step(st, tok1, kv_q)
        logits_q2, _ = _step(st, tok2, kv_q)
        chex.assert_tree_all_finite(logits_q2)
        rel_err = float(jnp.linalg.norm(logits_q1 - logits_base_1) / jnp.linalg.norm(logits_base_1))
        assert rel_err < 0.05, f"kv_quant={mode} step1 rel_err={rel_err}"
        rel_err2 = float(
            jnp.linalg.norm(logits_q2 - logits_base_2) / jnp.linalg.norm(logits_base_2)
        )
        assert rel_err2 < 0.05, f"kv_quant={mode} step2 rel_err={rel_err2}"


def test_convnext_mlp_tiling_and_quantized_vision_roundtrip(tmp_path: Path) -> None:
    """Verify ConvNeXtBlock H-strip MLP tiling parity and MXFP8 Vision Safetensors round-trip."""
    base_cfg = WeDetectConfig.from_variant("tiny")
    cfg = WeDetectConfig(
        variant="tiny-test",
        depths=(1, 1, 1, 1),
        dims=base_cfg.dims,
        neck_scale_factor=base_cfg.neck_scale_factor,
        neck_num_repeats=(1, 1, 1, 1),
        head_in_channels=base_cfg.head_in_channels,
        img_size=64,
    )
    vis = WeDetectVisionTower(
        cfg, dtype=jnp.float32, param_dtype=jnp.float32, fused=True, rngs=nnx.Rngs(0)
    )
    n_q = quantize_linears_mxfp8(
        vis, include_regex=CONVNEXT_PWCONV_QUANT_REGEX, out_dtype=jnp.float32
    )
    assert n_q == 8
    sf = save_nnx_safetensors(vis, tmp_path / "tiny_vis_mxfp8.safetensors")

    # Reload via auto-detect _prepare_quantized_vision_modules + ml_dtypes reader
    from wedetect_jax.weights.convert_wedetect import (
        _prepare_quantized_vision_modules,
        _read_safetensors_dict,
    )

    vis2 = WeDetectVisionTower(
        cfg, dtype=jnp.float32, param_dtype=jnp.float32, fused=True, rngs=nnx.Rngs(1)
    )
    flat = _read_safetensors_dict(sf)
    _prepare_quantized_vision_modules(vis2, flat, out_dtype=jnp.float32)
    _load_flat_into_nnx(vis2, flat, dtype=jnp.float32)

    img = jax.random.uniform(jax.random.key(81), (1, 64, 64, 3), dtype=jnp.float32)
    tf = jax.random.normal(jax.random.key(82), (1, 4, 768), dtype=jnp.float32) * 0.1
    b1, s1 = vis(img, tf)
    b2, s2 = vis2(img, tf)
    chex.assert_trees_all_close((b1, s1), (b2, s2), atol=1e-5, rtol=1e-5)

    assert set_convnext_mlp_tiling(vis2, strips=4) == 4
    vis2.backbone.stages[0][0].mlp_tile_min_bytes = 0  # force H-strip scan path on 16x16 stage 0
    b3, s3 = vis2(img, tf)
    chex.assert_trees_all_close((b2, s2), (b3, s3), atol=1e-5, rtol=1e-5)


def test_nvfp4_zero_block_no_nan_row_invariance_and_w_scale_preservation(tmp_path: Path) -> None:
    """Verify NVFP4 zero-padded blocks never emit NaN, decouple rows, and Vision INT8 keeps FP32 w_scale."""
    from jax import export as jexport

    lin = nnx.Linear(64, 64, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(19))
    # Force an exact 16-element zero weight block as well as zero-padded activation rows.
    lin.kernel[...] = lin.kernel[...].at[:16, :4].set(0)
    nv4 = NVFP4Linear.from_linear(lin, out_dtype=jnp.bfloat16)
    assert float(jnp.min(nv4.w_block_scale[...].astype(jnp.float32))) > 0.0

    x_active = jax.random.normal(jax.random.key(91), (1, 2, 64), dtype=jnp.bfloat16)
    x_padded = jnp.concatenate([x_active, jnp.zeros((1, 2, 64), dtype=jnp.bfloat16)], axis=1)
    y_padded = nv4(x_padded)
    y_active = nv4(x_active)
    chex.assert_tree_all_finite(y_padded)
    chex.assert_trees_all_close(y_padded[:, :2, :], y_active, atol=0.0, rtol=0.0)

    # Cross-platform CPU export must succeed regardless of host backend.
    exp_cpu = jexport.export(jax.jit(lambda z: nv4(z).astype(jnp.float32)), platforms=("cpu",))(
        jax.ShapeDtypeStruct((1, 4, 64), jnp.float32)
    )
    assert len(exp_cpu.mlir_module_serialized) > 0

    # Verify Vision QuantizedLinear round-trip preserves FP32 w_scale even when loaded with dtype=float16.
    base_cfg = WeDetectConfig.from_variant("tiny")
    cfg = WeDetectConfig(
        variant="tiny-test",
        depths=(1, 1, 1, 1),
        dims=base_cfg.dims,
        neck_scale_factor=base_cfg.neck_scale_factor,
        neck_num_repeats=(1, 1, 1, 1),
        head_in_channels=base_cfg.head_in_channels,
        img_size=64,
    )
    vis = WeDetectVisionTower(
        cfg, dtype=jnp.float16, param_dtype=jnp.float16, fused=True, rngs=nnx.Rngs(3)
    )
    quantize_linears_int8(
        vis, include_regex=CONVNEXT_PWCONV_QUANT_REGEX, mode="w8a8", out_dtype=jnp.float16
    )
    sf_int8 = save_nnx_safetensors(vis, tmp_path / "tiny_vis_int8.safetensors")
    reloaded_vis = load_vision_safetensors(cfg, sf_int8, dtype=jnp.float16, fused=True)
    pw1 = reloaded_vis.backbone.stages[0][0].pwconv1
    assert isinstance(pw1, QuantizedLinear)
    assert pw1.w_scale[...].dtype == jnp.float32


def test_ref_remat_and_explicit_sharding_train_step() -> None:
    """Verify WeDetectRefModel use_remat=True + donate_state=True matches 1-device vs 8-device Shardy mesh."""
    from wedetect_jax.training.optim import build_ref_optimizer
    from wedetect_jax.training.trainer_ref import make_ref_train_step
    from wedetect_jax.training.trainer_wedetect import (
        make_data_mesh,
        replicate_nnx_on_mesh,
        shard_batch_on_mesh,
    )

    assert jax.device_count() == 8
    mesh = make_data_mesh()
    n_dev = len(mesh.devices)
    assert n_dev == 8
    from dataclasses import replace

    base_ref_cfg = _make_tiny_ref_cfg()
    cfg = replace(
        base_ref_cfg,
        vision=replace(base_ref_cfg.vision, num_position_embeddings=64),
        text=replace(base_ref_cfg.text, vocab_size=256),
    )
    rng = np.random.default_rng(21)
    batch_np = {
        "input_ids": np.ones((n_dev, 16), dtype=np.int32),
        "attention_mask": np.ones((n_dev, 16), dtype=bool),
        "pixel_values": rng.normal(loc=0.1, scale=0.05, size=(n_dev, 16, 1536)).astype(np.float32),
        "interp_indices": np.zeros((n_dev, 16, 4), dtype=np.int32),
        "interp_weights": np.full((n_dev, 16, 4), 0.25, dtype=np.float32),
        "vision_pos_ids": np.zeros((n_dev, 16, 2), dtype=np.int32),
        "text_pos_ids": np.zeros((n_dev, 3, 16), dtype=np.int32),
        "bboxes": np.tile(
            np.array([[[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 80.0, 80.0]]], dtype=np.float32),
            (n_dev, 1, 1),
        ),
        "proposal_valid_mask": np.ones((n_dev, 2), dtype=bool),
        "ori_wh": np.tile(np.array([[100.0, 100.0]], dtype=np.float32), (n_dev, 1)),
        "image_token_indices": np.tile(np.array([[1, 2, 3, 4]], dtype=np.int32), (n_dev, 1)),
        "object_token_indices": np.tile(np.array([[8, 10]], dtype=np.int32), (n_dev, 1)),
        "target_scores": rng.uniform(0.0, 1.0, size=(n_dev, 2)).astype(np.float32),
    }

    for use_scan in (False, True):
        # Reference 1-device unsharded execution on the identical 8-sample global batch
        model_1 = WeDetectRefModel(
            cfg,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            attn_impl="xla",
            prune_last_layer=True,
            use_scan=use_scan,
            use_remat=True,
            rngs=nnx.Rngs(5),
        )
        opt_1, _ = build_ref_optimizer(
            model_1, stage=3, total_steps=4, grad_accum_steps=1, freeze_vision=False
        )
        batch_1 = {k: jax.device_put(v, jax.devices()[0]) for k, v in batch_np.items()}
        step_1 = make_ref_train_step(stage=3, grid_hm=2, grid_wm=2, donate_state=True)
        m1_single = step_1(model_1, opt_1, batch_1)
        m2_single = step_1(model_1, opt_1, batch_1)

        # Distributed 8-device AxisType.Explicit Shardy execution
        with jax.set_mesh(mesh):
            model_8 = WeDetectRefModel(
                cfg,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                attn_impl="xla",
                prune_last_layer=True,
                use_scan=use_scan,
                use_remat=True,
                rngs=nnx.Rngs(5),
            )
            opt_8, _ = build_ref_optimizer(
                model_8, stage=3, total_steps=4, grad_accum_steps=1, freeze_vision=False
            )
            replicate_nnx_on_mesh(model_8, mesh)
            replicate_nnx_on_mesh(opt_8, mesh)
            dev_batch = shard_batch_on_mesh(batch_np, mesh)
            step_8 = make_ref_train_step(stage=3, grid_hm=2, grid_wm=2, donate_state=True)
            m1 = step_8(model_8, opt_8, dev_batch)
            m2 = step_8(model_8, opt_8, dev_batch)
            chex.assert_tree_all_finite((m1.loss_total, m2.loss_total))
            chex.assert_trees_all_close(m1.loss_total, m1_single.loss_total, atol=1e-5, rtol=1e-5)
            chex.assert_trees_all_close(m2.loss_total, m2_single.loss_total, atol=1e-5, rtol=1e-5)
            chex.assert_trees_all_close(
                model_8.out_proj.kernel[...], model_1.out_proj.kernel[...], atol=1e-5, rtol=1e-5
            )


def test_match_proposals_on_device_dynamic_thresholds_no_retrace() -> None:
    """Verify match_proposals_on_device traces once per keep_top_k across varying float thresholds."""
    from wedetect_jax.postprocess import match_proposals_on_device

    n, p, c, v = 32, 4, 16, 6
    rng = np.random.default_rng(0)
    scores = jnp.asarray(rng.uniform(0.0, 1.0, (n, p)), dtype=jnp.float32)
    bboxes = jnp.asarray(
        np.tile([10.0, 10.0, 50.0, 50.0], (n, 1)) + rng.uniform(0.0, 5.0, (n, 4)),
        dtype=jnp.float32,
    )
    embeds = jnp.asarray(rng.normal(size=(n, c)), dtype=jnp.float32)
    text_bank = jnp.asarray(rng.normal(size=(v, c)), dtype=jnp.float32)
    scales = jnp.ones((n,), dtype=jnp.float32)
    biases = jnp.zeros((n,), dtype=jnp.float32)

    out1 = match_proposals_on_device(
        scores,
        bboxes,
        embeds,
        text_bank,
        scales,
        biases,
        obj_thr=0.15,
        iou_thr=0.65,
        keep_top_k=8,
        match_thr=0.10,
    )
    cache_after_first = match_proposals_on_device._cache_size()  # type: ignore[attr-defined]
    out2 = match_proposals_on_device(
        scores,
        bboxes,
        embeds,
        text_bank,
        scales,
        biases,
        obj_thr=0.35,
        iou_thr=0.45,
        keep_top_k=8,
        match_thr=0.55,
    )
    assert match_proposals_on_device._cache_size() == cache_after_first  # type: ignore[attr-defined]
    assert out1.bboxes.shape == (8, 4)
    assert out2.labels.shape == (8,)
    assert int(jnp.sum(out2.valid_mask)) <= int(jnp.sum(out1.valid_mask))


def test_generate_text_top_level_jit_cache_reuse() -> None:
    """Verify hoisted _jit_prefill_top and _jit_decode_step_top reuse XLA caches across generate_text calls."""
    from wedetect_jax.models.qwen3_vl_ref import (
        _jit_decode_step_top,
        _jit_prefill_top,
        generate_text,
    )

    cfg = _make_tiny_ref_cfg()
    model = WeDetectRefModel(
        cfg, dtype=jnp.float32, param_dtype=jnp.float32, attn_impl="xla", rngs=nnx.Rngs(9)
    )
    img = Image.new("RGB", (64, 64), (80, 120, 160))
    boxes = np.array([[8.0, 8.0, 48.0, 48.0]], dtype=np.float32)
    prep = prepare_ref_inputs(
        image=img,
        proposals_xyxy=boxes,
        query="Describe <object>.",
        mode="generative",
        resized_hw=(64, 64),
        pad_proposals_to=2,
        pad_seq_to=64,
    )

    _, ids1 = generate_text(
        model, prep, max_new_tokens=3, temperature=0.7, top_k=8, top_p=0.9, seed=1
    )
    prefill_cache_1 = _jit_prefill_top._cache_size()  # type: ignore[attr-defined]
    decode_cache_1 = _jit_decode_step_top._cache_size()  # type: ignore[attr-defined]

    # Varying float temperature and top_p on same shapes/flags must hit 100% existing JIT cache
    _, ids2 = generate_text(
        model, prep, max_new_tokens=3, temperature=0.3, top_k=8, top_p=0.75, seed=2
    )
    assert _jit_prefill_top._cache_size() == prefill_cache_1  # type: ignore[attr-defined]
    assert _jit_decode_step_top._cache_size() == decode_cache_1  # type: ignore[attr-defined]
    assert len(ids1) <= 3 and len(ids2) <= 3


def test_roi_align_and_iou_losses_check_grads_x64() -> None:
    """Verify forward and reverse-mode autodiff against finite differences in float64."""
    from typing import Literal

    from jax.test_util import check_grads

    from wedetect_jax.training.losses_iou import bbox_overlaps

    rng = np.random.default_rng(77)
    with jax.enable_x64(True):
        feat = jnp.asarray(rng.normal(size=(6, 6, 3)), dtype=jnp.float64)
        # Interior coordinates away from integer pixel boundaries so bilinear floor is smooth
        rois = jnp.array([[1.35, 1.65, 7.25, 8.15], [2.20, 0.85, 9.10, 6.75]], dtype=jnp.float64)
        check_grads(
            lambda f, r: roi_align_nhwc(
                jnp.asarray(f),
                jnp.asarray(r),
                spatial_scale=0.5,
                output_size=2,
                sampling_ratio=2,
                aligned=True,
            ),
            (feat, rois),
            order=1,
            modes=("fwd", "rev"),
            atol=1e-4,
            rtol=1e-4,
        )

        pred_b = jnp.array([[2.1, 3.2, 14.7, 18.4], [5.3, 4.1, 21.6, 19.8]], dtype=jnp.float64)
        tgt_b = jnp.array([[3.4, 2.8, 15.9, 17.1], [4.0, 5.5, 19.2, 22.3]], dtype=jnp.float64)

        def _make_iou_fn(m: Literal["iou", "giou", "siou", "ciou"]):
            return lambda p, t: bbox_overlaps(
                jnp.asarray(p), jnp.asarray(t), iou_mode=m, bbox_format="xyxy", eps=1e-7
            )

        iou_modes: tuple[Literal["iou", "giou", "siou"], ...] = ("iou", "giou", "siou")
        for mode in iou_modes:
            check_grads(
                _make_iou_fn(mode),
                (pred_b, tgt_b),
                order=1,
                modes=("fwd", "rev"),
                atol=1e-4,
                rtol=1e-4,
            )

        # CIoU intentionally applies stop_gradient(alpha); verify fwd == rev JVP/VJP parity on
        # arbitrary boxes and exact finite-difference parity on equal-aspect-ratio boxes (v == 0).
        ciou_sum = lambda p, t: jnp.sum(_make_iou_fn("ciou")(p, t))
        rev_gp, rev_gt = jax.grad(ciou_sum, argnums=(0, 1))(pred_b, tgt_b)
        fwd_gp, fwd_gt = jax.jacfwd(ciou_sum, argnums=(0, 1))(pred_b, tgt_b)
        chex.assert_trees_all_close((rev_gp, rev_gt), (fwd_gp, fwd_gt), atol=1e-7, rtol=1e-7)

        same_ar_pred = jnp.array([[2.0, 3.0, 12.0, 18.0]], dtype=jnp.float64)  # w=10, h=15
        same_ar_tgt = jnp.array([[4.0, 5.0, 24.0, 35.0]], dtype=jnp.float64)  # w=20, h=30
        check_grads(
            _make_iou_fn("ciou"),
            (same_ar_pred, same_ar_tgt),
            order=1,
            modes=("fwd", "rev"),
            atol=1e-4,
            rtol=1e-4,
        )


def test_ref_compute_lm_logits_fp32_and_build_embeds_without_bboxes() -> None:
    """Verify tied float16 compute_lm_logits returns float32 and _build_multimodal_embeds encodes images when bboxes=None."""
    cfg = _make_tiny_ref_cfg()
    model = WeDetectRefModel(
        cfg,
        dtype=jnp.float16,
        param_dtype=jnp.float16,
        attn_impl="xla",
        prune_last_layer=False,
        rngs=nnx.Rngs(11),
    )
    hidden = jnp.ones((1, 4, cfg.text.hidden_size), dtype=jnp.float16)
    logits = model.compute_lm_logits(hidden)
    assert logits.dtype == jnp.float32
    chex.assert_tree_all_finite(logits)

    embeds, deepstack = model._build_multimodal_embeds(
        input_ids=jnp.ones((1, 16), dtype=jnp.int32),
        pixel_values=jnp.ones((16, 1536), dtype=jnp.float32) * 0.1,
        interp_indices=jnp.zeros((16, 4), dtype=jnp.int32),
        interp_weights=jnp.full((16, 4), 0.25, dtype=jnp.float32),
        vision_pos_ids=jnp.zeros((16, 2), dtype=jnp.int32),
        bboxes=None,
        ori_wh=None,
        grid_hm=2,
        grid_wm=2,
        image_token_indices=jnp.array([1, 2, 3, 4], dtype=jnp.int32),
        object_token_indices=None,
    )
    assert embeds.shape == (1, 16, cfg.text.hidden_size)
    assert len(deepstack) == 1
    chex.assert_tree_all_finite(embeds)


def test_qwix_odml_conversion_provider_accepts_pure_dict() -> None:
    """Verify OdmlQatProvider state converted with nnx.to_pure_dict satisfies OdmlConversionProvider."""
    import qwix

    lin = nnx.Linear(8, 4, rngs=nnx.Rngs(0))
    rules = [qwix.QuantizationRule(module_path=".*", weight_qtype="int8", act_qtype="int8")]
    x = jnp.ones((1, 8))
    qat_mod = qwix.quantize_model(lin, qwix.OdmlQatProvider(rules), x)
    _ = qat_mod(x)
    _, qat_state = nnx.split(qat_mod)
    q_params = nnx.to_pure_dict(qat_state.filter(nnx.Param))
    q_stats = nnx.to_pure_dict(qat_state.filter(qwix.QuantStat))
    conv = qwix.OdmlConversionProvider(rules, q_params, q_stats)
    converted = qwix.quantize_model(qat_mod, conv, x)
    out = converted(x)
    assert out.shape == (1, 4)
    chex.assert_tree_all_finite(out)
