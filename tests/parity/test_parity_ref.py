"""Parity tests for WeDetect-Ref: RoIAlign, sine embeds, preprocess, Qwen3-VL, and WeDetectRef."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from wedetect_jax.ref import (
    Qwen3VLTextModel,
    Qwen3VLVisionModel,
    WeDetectRef,
    compute_mrope_position_ids,
    gen_sineembed_for_position,
    get_rope_index,
    preprocess_ref_image,
    roi_align,
    smart_resize,
    wedetect_ref_micro_config,
)

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

from tests.parity._torch_refs import (  # noqa: E402
    TorchWeDetectRef,
    cleanup_memory,
    copy_qwen3vl_text,
    copy_qwen3vl_vision,
    copy_wedetect_ref,
    max_abs_diff,
    nchw_to_nhwc,
    nhwc_to_nchw,
    randomize_module_params,
    torch_gen_sineembed_for_position,
)

pytestmark = pytest.mark.parity


def _make_hf_qwen3vl_micro_config(jx_cfg: object) -> object:
    """Construct matching HuggingFace Qwen3VLConfig for wedetect_ref_micro_config()."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLVisionConfig,
    )

    vc = jx_cfg.vision_config  # type: ignore[attr-defined]
    tc = jx_cfg.text_config  # type: ignore[attr-defined]
    hf_vc = Qwen3VLVisionConfig(
        depth=vc.depth,
        hidden_size=vc.hidden_size,
        intermediate_size=vc.intermediate_size,
        num_heads=vc.num_heads,
        in_channels=vc.in_channels,
        patch_size=vc.patch_size,
        spatial_merge_size=vc.spatial_merge_size,
        temporal_patch_size=vc.temporal_patch_size,
        out_hidden_size=vc.out_hidden_size,
        num_position_embeddings=vc.num_position_embeddings,
        deepstack_visual_indexes=list(vc.deepstack_visual_indexes),
        hidden_act=vc.hidden_act,
    )
    hf_tc = Qwen3VLTextConfig(
        vocab_size=tc.vocab_size,
        hidden_size=tc.hidden_size,
        intermediate_size=tc.intermediate_size,
        num_hidden_layers=tc.num_hidden_layers,
        num_attention_heads=tc.num_attention_heads,
        num_key_value_heads=tc.num_key_value_heads,
        head_dim=tc.head_dim,
        hidden_act=tc.hidden_act,
        max_position_embeddings=tc.max_position_embeddings,
        rms_norm_eps=tc.rms_norm_eps,
        attention_bias=tc.attention_bias,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": tc.rope_theta,
            "mrope_section": list(tc.mrope_section),
            "mrope_interleaved": tc.mrope_interleaved,
        },
        attn_implementation="eager",
    )
    return Qwen3VLConfig(
        vision_config=hf_vc,
        text_config=hf_tc,
        image_token_id=jx_cfg.image_token_id,  # type: ignore[attr-defined]
        video_token_id=jx_cfg.video_token_id,  # type: ignore[attr-defined]
        vision_start_token_id=jx_cfg.vision_start_token_id,  # type: ignore[attr-defined]
        vision_end_token_id=jx_cfg.vision_end_token_id,  # type: ignore[attr-defined]
    )


@pytest.mark.parametrize(
    ("aligned", "sampling_ratio"),
    [(False, -1), (True, 2), (False, 2), (True, -1)],
)
def test_roi_align_forward_and_backward_parity(aligned: bool, sampling_ratio: int) -> None:
    """Verify roi_align forward & backward gradients vs torchvision.ops.roi_align."""
    rng = np.random.default_rng(100 + int(aligned) * 10 + sampling_ratio)
    feat_nhwc = rng.standard_normal((2, 16, 20, 12), dtype=np.float32)
    # Mix of normal, tiny, and slightly out-of-bounds boxes across batch indices 0 and 1
    boxes_np = np.array(
        [
            [0.0, 12.5, 18.2, 95.3, 102.7],
            [0.0, 0.0, 0.0, 160.0, 128.0],
            [0.0, 40.0, 40.0, 41.2, 42.5],
            [1.0, -4.0, 5.0, 88.0, 110.0],
            [1.0, 20.3, 15.7, 150.1, 125.9],
        ],
        dtype=np.float32,
    )
    w_loss = rng.standard_normal((boxes_np.shape[0], 7, 7, 12), dtype=np.float32)

    feat_pt = torch.from_numpy(nhwc_to_nchw(feat_nhwc)).requires_grad_(True)
    boxes_pt = torch.from_numpy(boxes_np)
    out_pt = torchvision.ops.roi_align(
        feat_pt,
        boxes_pt,
        output_size=7,
        spatial_scale=1.0 / 8.0,
        sampling_ratio=sampling_ratio,
        aligned=aligned,
    )
    loss_pt = (out_pt * torch.from_numpy(nhwc_to_nchw(w_loss))).mean()
    loss_pt.backward()

    def jx_loss_fn(f: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = roi_align(
            f,
            jnp.asarray(boxes_np),
            output_size=7,
            spatial_scale=1.0 / 8.0,
            sampling_ratio=sampling_ratio,
            aligned=aligned,
        )
        return jnp.mean(out * jnp.asarray(w_loss)), out

    (_, out_jx), dfeat_jx = jax.value_and_grad(jx_loss_fn, has_aux=True)(jnp.asarray(feat_nhwc))

    fwd_diff = max_abs_diff(out_jx, nchw_to_nhwc(out_pt.detach().numpy()))
    grad_diff = max_abs_diff(dfeat_jx, nchw_to_nhwc(feat_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    print(
        f"[parity] roi_align(aligned={aligned}, sr={sampling_ratio}): "
        f"fwd={fwd_diff:.3e}, grad={grad_diff:.3e}"
    )
    assert fwd_diff < 1e-5
    assert grad_diff < 1e-5
    cleanup_memory()


def test_gen_sineembed_and_smart_resize_preprocess_parity() -> None:
    """Verify gen_sineembed_for_position (2D & 4D), smart_resize, and preprocess_ref_image."""
    rng = np.random.default_rng(200)
    pos_2d = rng.uniform(0.0, 1.5, size=(16, 2)).astype(np.float32)
    pos_4d = rng.uniform(0.0, 1.0, size=(12, 4)).astype(np.float32)

    pt_2d = torch_gen_sineembed_for_position(torch.from_numpy(pos_2d), 64).numpy()
    jx_2d = np.asarray(gen_sineembed_for_position(jnp.asarray(pos_2d), 64))
    diff_2d = max_abs_diff(jx_2d, pt_2d)

    pt_4d = torch_gen_sineembed_for_position(torch.from_numpy(pos_4d), 64).numpy()
    jx_4d = np.asarray(gen_sineembed_for_position(jnp.asarray(pos_4d), 64))
    diff_4d = max_abs_diff(jx_4d, pt_4d)

    # Mirror upstream vision_process.py::smart_resize directly
    def upstream_smart_resize(
        height: int,
        width: int,
        factor: int = 32,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> tuple[int, int]:
        max_px = max_pixels if max_pixels is not None else 1600 * (factor**2)
        min_px = min_pixels if min_pixels is not None else 900 * (factor**2)
        h_bar = max(factor, round(height / factor) * factor)
        w_bar = max(factor, round(width / factor) * factor)
        if h_bar * w_bar > max_px:
            beta = math.sqrt((height * width) / max_px)
            h_bar = math.floor(height / beta / factor) * factor
            w_bar = math.floor(width / beta / factor) * factor
        elif h_bar * w_bar < min_px:
            beta = math.sqrt(min_px / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    for h, w in [(480, 640), (1920, 1080), (224, 224), (1024, 768), (300, 900)]:
        assert smart_resize(h, w, factor=32) == upstream_smart_resize(h, w, factor=32)

    # Verify preprocess_ref_image patchify layout matches HF Qwen2VLImageProcessorFast / Pil
    img_arr = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    pil_img = Image.fromarray(img_arr)
    prep = preprocess_ref_image(pil_img, do_resize=False)
    assert prep.image_grid_thw.tolist() == [[1, 4, 6]]
    assert prep.pixel_values.shape == (24, 3 * 2 * 16 * 16)

    # Verify exact normalization & spatial-merge patch ordering against manual PyTorch reference
    x_norm = (img_arr.astype(np.float32) / 255.0 - 0.5) / 0.5
    x_chw = torch.from_numpy(x_norm).permute(2, 0, 1)  # (3, 64, 96)
    # (3, 2, 2, 16, 3, 2, 16) -> (2, 3, 2, 2, 3, 2_t, 16, 16)
    patches = x_chw.reshape(3, 2, 2, 16, 3, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
    patches = patches.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(24, -1).numpy()
    prep_diff = max_abs_diff(prep.pixel_values, patches)

    print(
        f"[parity] Ref helpers: sine2d={diff_2d:.3e}, sine4d={diff_4d:.3e}, "
        f"preprocess_patchify={prep_diff:.3e}"
    )
    assert diff_2d < 1e-5
    assert diff_4d < 1e-5
    assert prep_diff < 1e-6


def test_qwen3vl_vision_and_mrope_and_llm_parity() -> None:
    """Verify Qwen3VLVisionModel, 3D M-RoPE, and Qwen3VLTextModel vs HF Qwen3VLModel."""
    from transformers import Qwen3VLModel

    torch.manual_seed(3)
    jx_cfg = wedetect_ref_micro_config()
    hf_cfg = _make_hf_qwen3vl_micro_config(jx_cfg)
    pt_qwen = Qwen3VLModel(hf_cfg)
    randomize_module_params(pt_qwen, seed=30)
    pt_qwen.eval()

    jx_vis = Qwen3VLVisionModel(jx_cfg.vision_config, rngs=nnx.Rngs(3))
    jx_lm = Qwen3VLTextModel(jx_cfg.text_config, rngs=nnx.Rngs(3))
    copy_qwen3vl_vision(pt_qwen.visual, jx_vis)
    copy_qwen3vl_text(pt_qwen.language_model, jx_lm)

    rng = np.random.default_rng(300)
    # 1 image with grid (T=1, H_grid=4, W_grid=6) -> 24 patches -> 6 merged LLM visual tokens
    grid_np = np.array([[1, 4, 6]], dtype=np.int32)
    patch_dim = 3 * 2 * 16 * 16
    pix_np = rng.standard_normal((24, patch_dim), dtype=np.float32)

    with torch.no_grad():
        pt_vis_out = pt_qwen.get_image_features(
            torch.from_numpy(pix_np), torch.from_numpy(grid_np).long(), return_dict=True
        )
        pt_img_emb = torch.cat(pt_vis_out.pooler_output, dim=0).numpy()
        pt_ds = [
            (torch.cat(d, dim=0) if isinstance(d, (tuple, list)) else d).numpy()
            for d in pt_vis_out.deepstack_features
        ]

    jx_img_emb, jx_ds = jx_vis(jnp.asarray(pix_np), jnp.asarray(grid_np))
    vis_diff = max_abs_diff(jx_img_emb, pt_img_emb)
    ds_diff = max(max_abs_diff(j, p) for j, p in zip(jx_ds, pt_ds, strict=True))

    # 3D M-RoPE position IDs parity
    img_id = jx_cfg.image_token_id
    input_ids_np = np.array(
        [
            [
                10,
                jx_cfg.vision_start_token_id,
                img_id,
                img_id,
                img_id,
                img_id,
                img_id,
                img_id,
                jx_cfg.vision_end_token_id,
                20,
                21,
                22,
            ]
        ],
        dtype=np.int32,
    )
    attn_mask_np = np.ones_like(input_ids_np, dtype=np.int32)
    mm_types_pt = (torch.from_numpy(input_ids_np) == img_id).to(torch.int32)
    pt_pos_ids, pt_deltas = pt_qwen.get_rope_index(
        torch.from_numpy(input_ids_np).long(),
        mm_token_type_ids=mm_types_pt,
        image_grid_thw=torch.from_numpy(grid_np).long(),
        attention_mask=torch.from_numpy(attn_mask_np).long(),
    )
    jx_pos_ids, jx_deltas = compute_mrope_position_ids(
        jnp.asarray(input_ids_np),
        jnp.asarray(grid_np),
        image_token_id=img_id,
        spatial_merge_size=2,
        attention_mask=jnp.asarray(attn_mask_np),
    )
    jx_pos_host, jx_deltas_host = get_rope_index(
        input_ids_np,
        grid_np,
        image_token_id=img_id,
        spatial_merge_size=2,
        attention_mask=attn_mask_np,
    )
    np.testing.assert_array_equal(np.asarray(jx_pos_ids), pt_pos_ids.numpy())
    np.testing.assert_array_equal(np.asarray(jx_deltas), pt_deltas.numpy())
    np.testing.assert_array_equal(np.asarray(jx_pos_host), pt_pos_ids.numpy())
    np.testing.assert_array_equal(np.asarray(jx_deltas_host), pt_deltas.numpy())

    # Qwen3VLTextModel with DeepStack injection parity
    inputs_embeds_np = rng.standard_normal(
        (1, 12, jx_cfg.text_config.hidden_size), dtype=np.float32
    )
    vis_mask_np = input_ids_np == img_id
    with torch.no_grad():
        pt_lm_out = pt_qwen.language_model(
            input_ids=None,
            position_ids=pt_pos_ids,
            attention_mask=torch.from_numpy(attn_mask_np).long(),
            inputs_embeds=torch.from_numpy(inputs_embeds_np),
            visual_pos_masks=torch.from_numpy(vis_mask_np),
            deepstack_visual_embeds=[torch.from_numpy(d) for d in pt_ds],
            use_cache=False,
        ).last_hidden_state.numpy()

    jx_lm_out = jx_lm(
        inputs_embeds=jnp.asarray(inputs_embeds_np),
        attention_mask=jnp.asarray(attn_mask_np),
        position_ids=jx_pos_ids,
        visual_pos_masks=jnp.asarray(vis_mask_np),
        deepstack_visual_embeds=jx_ds,
    )
    lm_diff = max_abs_diff(jx_lm_out, pt_lm_out)

    print(
        f"[parity] Qwen3-VL components: ViT={vis_diff:.3e}, DeepStack={ds_diff:.3e}, "
        f"M-RoPE=exact, LLM+DeepStack={lm_diff:.3e}"
    )
    assert vis_diff < 1e-4
    assert ds_diff < 1e-4
    assert lm_diff < 1e-4
    cleanup_memory()


def test_full_wedetect_ref_forward_and_backward_parity() -> None:
    """Verify full WeDetectRef (ViT + DeepStack + RoIAlign + LLM + out_proj) fwd & grads."""
    torch.manual_seed(4)
    jx_cfg = wedetect_ref_micro_config()
    hf_cfg = _make_hf_qwen3vl_micro_config(jx_cfg)

    pt_ref = TorchWeDetectRef(hf_cfg, object_token_id=jx_cfg.object_token_id)
    randomize_module_params(pt_ref, seed=40)
    pt_ref.eval()

    jx_ref = WeDetectRef(jx_cfg, rngs=nnx.Rngs(4))
    copy_wedetect_ref(pt_ref, jx_ref)

    rng = np.random.default_rng(400)
    # 1 image, grid (1, 4, 6) -> 24 patches -> 6 image tokens, 3 object proposals
    grid_thw = (1, 4, 6)
    pix_np = rng.standard_normal((24, 3 * 2 * 16 * 16), dtype=np.float32)
    ori_shapes_np = np.array([[192.0, 128.0]], dtype=np.float32)  # (W, H)
    bboxes_np = np.array(
        [[[10.0, 12.0, 90.0, 75.0], [50.0, 30.0, 180.0, 120.0], [2.0, 2.0, 45.0, 48.0]]],
        dtype=np.float32,
    )

    img_id = jx_cfg.image_token_id
    obj_id = jx_cfg.object_token_id
    input_ids_np = np.array(
        [
            [
                10,
                jx_cfg.vision_start_token_id,
                img_id,
                img_id,
                img_id,
                img_id,
                img_id,
                img_id,
                jx_cfg.vision_end_token_id,
                20,
                21,
                22,
                obj_id,
                obj_id,
                obj_id,
                25,
            ]
        ],
        dtype=np.int32,
    )
    attn_mask_np = np.ones_like(input_ids_np, dtype=np.int32)
    target_logits = rng.standard_normal((1, input_ids_np.shape[1], 1), dtype=np.float32)

    # PyTorch forward + backward
    pix_pt = torch.from_numpy(pix_np).requires_grad_(True)
    pt_logits, pt_probs, pt_hidden = pt_ref(
        input_ids=torch.from_numpy(input_ids_np).long(),
        pixel_values=pix_pt,
        image_grid_thw=torch.tensor([list(grid_thw)], dtype=torch.long),
        bboxes=bboxes_np.tolist(),
        ori_shapes=[(192, 128)],
        attention_mask=torch.from_numpy(attn_mask_np).long(),
    )
    loss_pt = ((pt_logits - torch.from_numpy(target_logits)) ** 2).mean()
    loss_pt.backward()

    # JAX forward + backward (JIT-compiled for fast CPU execution)
    @nnx.jit
    def jx_step(
        m: WeDetectRef, pix: jax.Array
    ) -> tuple[
        tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
        tuple[nnx.State, jax.Array],
    ]:
        def jx_loss_fn(
            mod: WeDetectRef, p: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            out = mod(
                jnp.asarray(input_ids_np),
                pixel_values=p,
                image_grid_thw=grid_thw,
                bboxes=jnp.asarray(bboxes_np),
                ori_shapes=jnp.asarray(ori_shapes_np),
                attention_mask=jnp.asarray(attn_mask_np),
            )
            loss = jnp.mean((out.logits - jnp.asarray(target_logits)) ** 2)
            return loss, (out.logits, out.probs, out.hidden_states)

        return nnx.value_and_grad(jx_loss_fn, argnums=(0, 1), has_aux=True)(m, pix)

    (loss_jx, (jx_logits, jx_probs, jx_hidden)), (grads_jx, dpix_jx) = jx_step(
        jx_ref, jnp.asarray(pix_np)
    )

    logits_diff = max_abs_diff(jx_logits, pt_logits.detach().numpy())
    probs_diff = max_abs_diff(jx_probs, pt_probs.detach().numpy())
    hidden_diff = max_abs_diff(jx_hidden, pt_hidden.detach().numpy())
    dpix_diff = max_abs_diff(dpix_jx, pix_pt.grad.detach().numpy())  # type: ignore[union-attr]
    out_proj_grad_diff = max_abs_diff(
        grads_jx["out_proj"]["kernel"][...], pt_ref.out_proj.weight.grad.detach().numpy().T
    )
    merge_grad_diff = max_abs_diff(
        grads_jx["model"]["merge"]["kernel"][...], pt_ref.merge.weight.grad.detach().numpy().T
    )
    s2_grad_diff = max_abs_diff(
        grads_jx["model"]["second_scale_conv"]["kernel"][...],
        np.transpose(pt_ref.second_scale_conv.weight.grad.detach().numpy(), (2, 3, 1, 0)),
    )

    print(
        f"[parity] Full WeDetectRef: logits={logits_diff:.3e}, probs={probs_diff:.3e}, "
        f"hidden={hidden_diff:.3e}, dpix={dpix_diff:.3e}, "
        f"out_proj_grad={out_proj_grad_diff:.3e}, merge_grad={merge_grad_diff:.3e}, "
        f"s2_convT_grad={s2_grad_diff:.3e}"
    )
    assert logits_diff < 1e-4
    assert probs_diff < 1e-4
    assert hidden_diff < 1e-4
    assert dpix_diff < 1e-4
    assert out_proj_grad_diff < 1e-4
    assert merge_grad_diff < 1e-4
    assert s2_grad_diff < 1e-4
    assert abs(float(loss_jx) - float(loss_pt.item())) < 1e-4
    cleanup_memory()
