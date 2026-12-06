"""Real pretrained checkpoint numerical parity tests vs upstream PyTorch.

Downloads official checkpoints from HuggingFace Hub (``fushh7/WeDetect``) via
``download_pretrained``, runs upstream PyTorch and zero-``torch`` JAX NNX
sequentially to keep peak host RAM low, and asserts tight float32 numerical
parity plus identical top-K NMS detections/proposals.
"""

from __future__ import annotations

import gc
import os
import sys
import types
import urllib.error
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from wedetect_jax.backbones import XLMRobertaTokenizer
from wedetect_jax.models import (
    WeDetect,
    WeDetectUni,
    wedetect_base_uni_config,
    wedetect_tiny_config,
)
from wedetect_jax.weights import (
    download_pretrained,
    load_wedetect_pytorch_weights,
    load_wedetect_uni_pytorch_weights,
)

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")

from tests.parity._torch_refs import (  # noqa: E402
    cleanup_memory,
    load_upstream_anything_models,
    load_upstream_coco_pytorch,
    max_abs_diff,
    nhwc_to_nchw,
)
from tests.parity.conftest import get_upstream_root  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.parity


@contextmanager
def _mmengine_torch_load_context() -> Iterator[None]:
    """Allow upstream PyTorch ``deploy/test_coco_pytorch.py`` to load MMEngine ``.pth`` files.

    Official ``wedetect_{tiny,base,large}.pth`` checkpoints embed MMEngine training
    ``HistoryBuffer`` metadata alongside ``state_dict`` and upstream calls
    ``torch.load(path, map_location='cpu')`` without ``weights_only=False``.
    This context installs a minimal inert ``mmengine.logging.history_buffer.HistoryBuffer``
    stub (only if ``mmengine`` is absent) and passes ``weights_only=False`` for PyTorch >= 2.6.
    """
    added_mods: list[str] = []
    if "mmengine" not in sys.modules:

        class _HistoryBufferStub:
            def min(self, *args: Any, **kwargs: Any) -> Any:
                return None

            def max(self, *args: Any, **kwargs: Any) -> Any:
                return None

            def mean(self, *args: Any, **kwargs: Any) -> Any:
                return None

            def current(self, *args: Any, **kwargs: Any) -> Any:
                return None

        mmengine_mod = types.ModuleType("mmengine")
        logging_mod = types.ModuleType("mmengine.logging")
        hb_mod = types.ModuleType("mmengine.logging.history_buffer")
        hb_mod.HistoryBuffer = _HistoryBufferStub  # type: ignore[attr-defined]
        logging_mod.history_buffer = hb_mod  # type: ignore[attr-defined]
        mmengine_mod.logging = logging_mod  # type: ignore[attr-defined]
        for name, mod in [
            ("mmengine", mmengine_mod),
            ("mmengine.logging", logging_mod),
            ("mmengine.logging.history_buffer", hb_mod),
        ]:
            sys.modules[name] = mod
            added_mods.append(name)

    orig_torch_load = torch.load

    def _compat_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return orig_torch_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_torch_load
        for name in added_mods:
            sys.modules.pop(name, None)


def _download_or_skip(model_name: str, cache_dir: Path) -> Path:
    if os.environ.get("WEDETECT_SKIP_DOWNLOAD", "0") == "1":
        pytest.skip("Skipped pretrained download because WEDETECT_SKIP_DOWNLOAD=1")
    try:
        return download_pretrained(model_name, cache_dir=cache_dir, timeout=120.0)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        pytest.skip(f"Could not download pretrained checkpoint '{model_name}': {exc}")


def _load_letterboxed_demo_image(img_size: tuple[int, int] = (640, 640)) -> np.ndarray:
    """Load upstream demo.jpeg (or deterministic fallback) letterboxed to NHWC float32 [0, 1]."""
    up_any = load_upstream_anything_models()
    demo_path = get_upstream_root() / "assets" / "demo.jpeg"
    if demo_path.is_file():
        pil_img = Image.open(demo_path).convert("RGB")
    else:
        rng = np.random.default_rng(12345)
        pil_img = Image.fromarray(rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8))
    lb_img, _, _ = up_any.letterbox(pil_img, new_shape=img_size)
    return (np.asarray(lb_img, dtype=np.float32) / 255.0)[None, ...]  # (1, H, W, 3)


def _proposal_nms_indices(
    scores: np.ndarray,
    bboxes: np.ndarray,
    *,
    score_thr: float = 0.1,
    iou_thr: float = 0.7,
    keep_top_k: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Class-agnostic proposal NMS matching upstream ``wedetect_anything/infer_anything.py``."""
    scores_t = torch.from_numpy(np.array(scores, dtype=np.float32, copy=True))
    bboxes_t = torch.from_numpy(np.array(bboxes, dtype=np.float32, copy=True))
    obj, _ = scores_t.max(dim=1)
    valid = obj > score_thr
    if not torch.any(valid):
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    idxs = torch.nonzero(valid).squeeze(1)
    keep = torchvision.ops.batched_nms(bboxes_t[idxs], obj[idxs], torch.zeros_like(idxs), iou_thr)[
        :keep_top_k
    ]
    keep_idxs = idxs[keep]
    return keep_idxs.numpy(), obj[keep_idxs].numpy()


def test_pretrained_wedetect_base_uni_parity(weights_dir: Path, tmp_path: Path) -> None:
    """Verify real official ``wedetect_base_uni.pth`` (434 MB) parity vs upstream PyTorch."""
    ckpt_path = _download_or_skip("wedetect_base_uni", weights_dir)
    up_any = load_upstream_anything_models()
    x_nhwc = _load_letterboxed_demo_image((640, 640))
    x_nchw = nhwc_to_nchw(x_nhwc)

    # Phase 1: Run upstream PyTorch model, save outputs to disk, then free PyTorch RAM.
    pt_det = up_any.SimpleYOLOWorldProposalDetector("base")
    up_any.load_proposal_checkpoint(pt_det, str(ckpt_path))
    pt_det.eval()
    pt_scales, pt_biases = up_any.get_head_scale_bias(pt_det)
    deploy_pt = up_any.VisionProposalDeployModel(pt_det, img_size=640).eval()
    with torch.no_grad():
        pt_scores, pt_bboxes, pt_embeds = deploy_pt(torch.from_numpy(x_nchw))

    npz_path = tmp_path / "pt_wedetect_base_uni.npz"
    np.savez(
        npz_path,
        scores=pt_scores.numpy(),
        bboxes=pt_bboxes.numpy(),
        embeds=pt_embeds.numpy(),
        scales=np.asarray(pt_scales, dtype=np.float32),
        biases=np.asarray(pt_biases, dtype=np.float32),
    )
    del deploy_pt, pt_det, pt_scores, pt_bboxes, pt_embeds
    gc.collect()

    # Phase 2: Load the exact same .pth file using zero-torch JAX loader and run WeDetectUni.
    jx_model = WeDetectUni(wedetect_base_uni_config(), rngs=nnx.Rngs(0))
    report = load_wedetect_uni_pytorch_weights(jx_model, ckpt_path, strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()

    @nnx.jit
    def run_uni(m: WeDetectUni, x: jax.Array):
        return m(x, train=False)

    jx_out = run_uni(jx_model, jnp.asarray(x_nhwc))
    jx_scores = np.array(jx_out.scores, dtype=np.float32, copy=True)
    jx_bboxes = np.array(jx_out.bboxes, dtype=np.float32, copy=True)
    jx_embeds = np.array(jx_out.cls_embeds, dtype=np.float32, copy=True)
    jx_scales = np.array(jx_out.logit_scale_exp, dtype=np.float32, copy=True)
    jx_biases = np.array(jx_out.bias, dtype=np.float32, copy=True)

    ref = np.load(npz_path)
    score_diff = max_abs_diff(jx_scores, ref["scores"])
    box_diff = max_abs_diff(jx_bboxes, ref["bboxes"])
    box_mean_diff = float(np.mean(np.abs(jx_bboxes - ref["bboxes"])))
    emb_diff = max_abs_diff(jx_embeds, ref["embeds"])
    emb_mean_diff = float(np.mean(np.abs(jx_embeds - ref["embeds"])))
    scale_diff = max_abs_diff(jx_scales, ref["scales"])
    bias_diff = max_abs_diff(jx_biases, ref["biases"])

    pt_keep, pt_obj = _proposal_nms_indices(ref["scores"][0], ref["bboxes"][0])
    jx_keep, jx_obj = _proposal_nms_indices(jx_scores[0], jx_bboxes[0])
    assert pt_keep.size > 0, "Expected non-empty proposals on demo image"
    np.testing.assert_array_equal(jx_keep, pt_keep)
    nms_obj_diff = max_abs_diff(jx_obj, pt_obj)
    nms_box_diff = max_abs_diff(jx_bboxes[0][jx_keep], ref["bboxes"][0][pt_keep])

    print(
        f"[parity] PRETRAINED wedetect_base_uni.pth (loaded={report.loaded_count}): "
        f"scores={score_diff:.3e}, embeds={emb_diff:.3e} (mean={emb_mean_diff:.3e}), "
        f"bboxes={box_diff:.3e} px (mean={box_mean_diff:.3e} px, kept_nms={nms_box_diff:.3e} px), "
        f"scales={scale_diff:.3e}, biases={bias_diff:.3e}, "
        f"topK_NMS_exact_match={len(jx_keep)} proposals (obj_diff={nms_obj_diff:.3e})"
    )
    assert score_diff < 1e-4
    assert emb_diff < 1e-3
    assert emb_mean_diff < 5e-5
    assert box_diff < 5e-2
    assert box_mean_diff < 5e-4
    assert scale_diff < 1e-6
    assert bias_diff < 1e-6

    del jx_model, jx_out, ref
    cleanup_memory()


def test_pretrained_wedetect_tiny_end_to_end_parity(weights_dir: Path, tmp_path: Path) -> None:
    """Verify real official ``wedetect_tiny.pth`` (1.28 GB) end-to-end (text + vision + reparam)."""
    tok_dir = get_upstream_root() / "xlm-roberta-base"
    if not tok_dir.is_dir():
        pytest.skip(f"Upstream xlm-roberta-base dir not found at {tok_dir}")
    pytest.importorskip("transformers")

    ckpt_path = _download_or_skip("wedetect_tiny", weights_dir)
    up_coco = load_upstream_coco_pytorch()
    x_nhwc = _load_letterboxed_demo_image((640, 640))
    x_nchw = nhwc_to_nchw(x_nhwc)
    prompts = ["人", "汽车", "狗", "椅子", "person", "car", "dog", "chair"]

    # Phase 1a: Upstream PyTorch XLM-RoBERTa text tower -> free before vision tower.
    with _mmengine_torch_load_context():
        pt_lang = up_coco.XLMRobertaLanguageBackbone(str(tok_dir), str(ckpt_path))
    pt_lang.eval()
    with torch.no_grad():
        pt_txt_raw = pt_lang(prompts)
        pt_txt_unit = torch.nn.functional.normalize(pt_txt_raw, dim=-1, p=2)
    pt_txt_np = pt_txt_unit.numpy()
    del pt_lang, pt_txt_raw, pt_txt_unit
    gc.collect()

    # Phase 1b: Upstream PyTorch SimpleYOLOWorldDetector("tiny") -> save to disk -> free.
    pt_det = up_coco.SimpleYOLOWorldDetector("tiny", score_thr=0.05, nms_iou=0.7)
    with _mmengine_torch_load_context():
        up_coco.load_vision_checkpoint(pt_det, str(ckpt_path))
    pt_det.eval()
    with torch.no_grad():
        feats = pt_det.neck(pt_det.backbone(torch.from_numpy(x_nchw)))
        t_pt = torch.from_numpy(pt_txt_np)
        cls_list, box_list, emb_list, sizes = [], [], [], []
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

        pt_scores = torch.cat(cls_list, dim=1).sigmoid()
        pt_embeds = torch.cat(emb_list, dim=1)
        dist = torch.cat(box_list, dim=1)
        mlvl = pt_det.prior_generator.grid_priors(sizes, dtype=torch.float32, device="cpu")
        priors = torch.cat(mlvl, dim=0)
        strides = torch.cat(
            [
                priors.new_full((h * w,), s)
                for (h, w), s in zip(sizes, pt_det.bbox_head.featmap_strides, strict=True)
            ]
        )
        pt_bboxes = up_coco.distance2bbox(priors[None], dist * strides[None, :, None])

        # Also run upstream filter_scores_and_topk + batched_nms
        f_scores, f_labels, f_keep, _ = up_coco.filter_scores_and_topk(pt_scores[0], 0.05, 30000)
        f_boxes = pt_bboxes[0][f_keep]
        nms_idx = torchvision.ops.batched_nms(f_boxes, f_scores, f_labels, 0.7)[:100]

    npz_path = tmp_path / "pt_wedetect_tiny.npz"
    np.savez(
        npz_path,
        txt_embeds=pt_txt_np,
        scores=pt_scores.numpy(),
        bboxes=pt_bboxes.numpy(),
        embeds=pt_embeds.numpy(),
        det_scores=f_scores[nms_idx].numpy(),
        det_labels=f_labels[nms_idx].numpy(),
        det_bboxes=f_boxes[nms_idx].numpy(),
    )
    del pt_det, feats, pt_scores, pt_bboxes, pt_embeds, cls_list, box_list, emb_list
    gc.collect()

    # Phase 2: Load exact same wedetect_tiny.pth via zero-torch JAX loader and run end-to-end.
    jx_model = WeDetect(wedetect_tiny_config(include_text=True), rngs=nnx.Rngs(0))
    report = load_wedetect_pytorch_weights(jx_model, ckpt_path, strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()

    jx_tok = XLMRobertaTokenizer.from_pretrained(tok_dir)
    tok_batch = jx_tok(prompts, padding=True)

    @nnx.jit
    def run_text(m: WeDetect, ids: jax.Array, mask: jax.Array) -> jax.Array:
        return m.encode_text(ids, mask)

    @nnx.jit
    def run_vision(m: WeDetect, x: jax.Array, txt: jax.Array):
        return m(x, txt, return_embeds=True, train=False)

    @nnx.jit
    def run_rep(m: WeDetect, x: jax.Array):
        return m(x, train=False)

    jx_txt = run_text(
        jx_model, jnp.asarray(tok_batch.input_ids), jnp.asarray(tok_batch.attention_mask)
    )
    jx_out = run_vision(jx_model, jnp.asarray(x_nhwc), jx_txt)
    assert jx_out.cls_embeds is not None

    # Verify reparameterized closed-set inference matches too
    jx_rep = jx_model.reparameterize(jx_txt, normalize_text=True)
    jx_rep_out = run_rep(jx_rep, jnp.asarray(x_nhwc))

    ref = np.load(npz_path)
    jx_scores_np = np.array(jx_out.scores, dtype=np.float32, copy=True)
    jx_bboxes_np = np.array(jx_out.bboxes, dtype=np.float32, copy=True)
    jx_embeds_np = np.array(jx_out.cls_embeds, dtype=np.float32, copy=True)

    txt_diff = max_abs_diff(jx_txt, ref["txt_embeds"])
    score_diff = max_abs_diff(jx_scores_np, ref["scores"])
    box_diff = max_abs_diff(jx_bboxes_np, ref["bboxes"])
    box_mean_diff = float(np.mean(np.abs(jx_bboxes_np - ref["bboxes"])))
    emb_diff = max_abs_diff(jx_embeds_np, ref["embeds"])
    emb_mean_diff = float(np.mean(np.abs(jx_embeds_np - ref["embeds"])))
    rep_score_diff = max_abs_diff(jx_rep_out.scores, ref["scores"])

    # Compare post-NMS detections
    jx_scores_t = torch.from_numpy(jx_scores_np[0])
    jx_boxes_t = torch.from_numpy(jx_bboxes_np[0])
    jf_scores, jf_labels, jf_keep, _ = up_coco.filter_scores_and_topk(jx_scores_t, 0.05, 30000)
    jf_boxes = jx_boxes_t[jf_keep]
    j_nms_idx = torchvision.ops.batched_nms(jf_boxes, jf_scores, jf_labels, 0.7)[:100]

    assert len(ref["det_labels"]) > 0, "Expected non-empty detections on demo image"
    np.testing.assert_array_equal(jf_labels[j_nms_idx].numpy(), ref["det_labels"])
    det_score_diff = max_abs_diff(jf_scores[j_nms_idx].numpy(), ref["det_scores"])
    det_box_diff = max_abs_diff(jf_boxes[j_nms_idx].numpy(), ref["det_bboxes"])

    print(
        f"[parity] PRETRAINED wedetect_tiny.pth (loaded={report.loaded_count}): "
        f"txt={txt_diff:.3e}, scores={score_diff:.3e}, "
        f"embeds={emb_diff:.3e} (mean={emb_mean_diff:.3e}), "
        f"bboxes={box_diff:.3e} px (mean={box_mean_diff:.3e} px), "
        f"reparam_scores={rep_score_diff:.3e}, "
        f"NMS_dets={len(ref['det_labels'])} exact label match "
        f"(det_scores={det_score_diff:.3e}, det_bboxes={det_box_diff:.3e} px)"
    )
    assert txt_diff < 1e-4
    assert score_diff < 1e-4
    assert emb_diff < 1e-3
    assert emb_mean_diff < 5e-5
    assert box_diff < 5e-2
    assert box_mean_diff < 5e-4
    assert rep_score_diff < 1e-4

    del jx_model, jx_rep, jx_out, jx_rep_out, ref
    cleanup_memory()
