"""Image pre-processing, static-shape JAX NMS, bug-free host NMS, and WeDetect-Anything matching."""

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from beartype import beartype
from jaxtyping import Array, Float, Shaped, jaxtyped
from PIL import Image

from wedetect_jax.types import DetectionOutput


def _to_rgb_pil(img: Image.Image) -> Image.Image:
    """Convert a PIL image to RGB, compositing RGBA onto white background cleanly."""
    if img.mode == "RGB":
        return img
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return bg
    return img.convert("RGB")


def letterbox_pil(
    img: Image.Image,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
    scale_up: bool = True,
) -> tuple[np.ndarray, float, tuple[float, float], tuple[int, int]]:
    """Resize a PIL image preserving aspect ratio with constant padding.

    Fixes the odd-padding ``-0.5 / ratio`` coordinate shift bug by returning the exact
    integer paste offsets ``(float(left), float(top))`` matching ``WeDetectLetterResize``.

    Returns:
        ``(image_nhwc_f32, ratio, (left_pad, top_pad), (ori_h, ori_w))``
        where ``image_nhwc_f32`` has shape ``(1, H, W, 3)`` in ``[0, 1]``.
    """
    img_rgb = _to_rgb_pil(img)
    ori_w, ori_h = img_rgb.size
    target_w, target_h = new_shape[1], new_shape[0]

    r = min(target_w / ori_w, target_h / ori_h)
    if not scale_up:
        r = min(r, 1.0)

    new_unpad = (max(1, round(ori_w * r)), max(1, round(ori_h * r)))
    img_resized = img_rgb.resize(new_unpad, Image.Resampling.BILINEAR)

    dw, dh = target_w - new_unpad[0], target_h - new_unpad[1]
    left, top = dw // 2, dh // 2

    canvas = Image.new("RGB", (target_w, target_h), color)
    canvas.paste(img_resized, (left, top))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0)[None, ...]
    return arr, r, (float(left), float(top)), (ori_h, ori_w)


def rescale_bboxes(
    bboxes: np.ndarray,
    ratio: float,
    offset: tuple[float, float],
    ori_shape: tuple[int, int],
) -> np.ndarray:
    """Undo letterbox padding and scaling, clipping xyxy boxes to ``(ori_h, ori_w)``."""
    out = np.asarray(bboxes, dtype=np.float32).copy()
    if out.size == 0:
        return out.reshape(0, 4)
    off_x, off_y = offset
    out[..., 0::2] -= off_x
    out[..., 1::2] -= off_y
    out /= ratio
    ori_h, ori_w = ori_shape
    out[..., 0::2] = np.clip(out[..., 0::2], 0.0, float(ori_w))
    out[..., 1::2] = np.clip(out[..., 1::2], 0.0, float(ori_h))
    return out


def _box_iou_matrix(boxes: jax.Array) -> jax.Array:
    """Pairwise IoU matrix for ``boxes`` of shape ``(M, 4)`` in xyxy."""
    x1 = jnp.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = jnp.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = jnp.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = jnp.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = jnp.maximum(0.0, x2 - x1) * jnp.maximum(0.0, y2 - y1)
    areas = jnp.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * jnp.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = areas[:, None] + areas[None, :] - inter
    return jnp.where(union > 0.0, inter / jnp.maximum(union, 1e-7), 0.0)


def static_padded_nms(
    bboxes: jax.Array,
    scores: jax.Array,
    iou_thr: float = 0.7,
    score_thr: float = 0.05,
    pre_nms_topk: int = 1000,
    max_dets: int = 300,
    class_aware: bool = True,
    *,
    unroll_loop: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Static-shape, JIT- and ``jax.export``-compatible greedy NMS.

    Suitable for single-graph XSE / Direct PJRT / LiteRT deployment where dynamic
    boolean indexing is disallowed. Uses ``-jnp.inf`` sentinel so arbitrary negative
    or zero ``score_thr`` values work cleanly, and pre-filters at most 4 top classes
    per anchor when ``K > 4`` so large vocabularies do not overflow ``flat_scores``
    before top-k candidate selection. When ``unroll_loop=True``, emits a 100%
    ``stablehlo.scatter``-free and ``while``-free graph that lowers directly to
    native LiteRT / TFLite builtin ops (``TOP_KV2``, ``ARG_MAX``, ``GATHER``, ``PACK``).
    """
    bboxes_f = bboxes.astype(jnp.float32)
    scores_f = scores.astype(jnp.float32)

    if scores_f.ndim == 2:
        n, k = scores_f.shape
        if k > 4:
            per_anchor_k = min(4, k)
            sub_scores, sub_labels = jax.lax.top_k(scores_f, per_anchor_k)
            flat_scores = sub_scores.reshape(-1)
            flat_labels = sub_labels.reshape(-1)
            top_k = min(pre_nms_topk, n * per_anchor_k)
            cand_scores, sel_idx = jax.lax.top_k(flat_scores, top_k)
            box_idx = sel_idx // per_anchor_k
            cand_labels = flat_labels[sel_idx].astype(jnp.int32)
            cand_boxes = bboxes_f[box_idx]
        else:
            flat_scores = scores_f.reshape(-1)
            top_k = min(pre_nms_topk, n * k)
            cand_scores, flat_idx = jax.lax.top_k(flat_scores, top_k)
            box_idx = flat_idx // k
            cand_labels = (flat_idx % k).astype(jnp.int32)
            cand_boxes = bboxes_f[box_idx]
    else:
        n = scores_f.shape[0]
        top_k = min(pre_nms_topk, n)
        cand_scores, box_idx = jax.lax.top_k(scores_f, top_k)
        cand_labels = jnp.zeros((top_k,), dtype=jnp.int32)
        cand_boxes = bboxes_f[box_idx]

    active = cand_scores > score_thr
    ious = _box_iou_matrix(cand_boxes)
    if class_aware and scores_f.ndim == 2:
        same_class = cand_labels[:, None] == cand_labels[None, :]
        suppress_mat = (ious > iou_thr) & same_class
    else:
        suppress_mat = ious > iou_thr

    if unroll_loop:
        arange_k = jnp.arange(top_k, dtype=jnp.int32)
        active_mask = active
        bs: list[jax.Array] = []
        ss: list[jax.Array] = []
        ls: list[jax.Array] = []
        vs: list[jax.Array] = []
        for _ in range(max_dets):
            eff_scores = jnp.where(active_mask, cand_scores, -jnp.inf)
            best = jnp.argmax(eff_scores).astype(jnp.int32)
            best_score = eff_scores[best]
            is_valid = best_score > score_thr
            bs.append(jnp.where(is_valid, cand_boxes[best], jnp.zeros((4,), jnp.float32)))
            ss.append(jnp.where(is_valid, best_score, jnp.float32(0.0)))
            ls.append(jnp.where(is_valid, cand_labels[best], jnp.int32(0)))
            vs.append(is_valid)
            active_mask = active_mask & (~suppress_mat[best]) & (arange_k != best)
        return (
            jnp.stack(bs, axis=0),
            jnp.stack(ss, axis=0),
            jnp.stack(ls, axis=0),
            jnp.stack(vs, axis=0),
        )

    out_boxes = jnp.zeros((max_dets, 4), dtype=jnp.float32)
    out_scores = jnp.zeros((max_dets,), dtype=jnp.float32)
    out_labels = jnp.zeros((max_dets,), dtype=jnp.int32)
    out_valid = jnp.zeros((max_dets,), dtype=jnp.bool_)

    def body_fn(step, state):
        active_mask, ob, os_, ol, ov = state
        eff_scores = jnp.where(active_mask, cand_scores, -jnp.inf)
        best = jnp.argmax(eff_scores)
        best_score = eff_scores[best]
        is_valid = best_score > score_thr

        ob = jax.lax.cond(is_valid, lambda x: x.at[step].set(cand_boxes[best]), lambda x: x, ob)
        os_ = jax.lax.cond(is_valid, lambda x: x.at[step].set(best_score), lambda x: x, os_)
        ol = jax.lax.cond(is_valid, lambda x: x.at[step].set(cand_labels[best]), lambda x: x, ol)
        ov = ov.at[step].set(is_valid)

        new_active = active_mask & (~suppress_mat[best])
        new_active = new_active.at[best].set(False)
        return (new_active, ob, os_, ol, ov)

    _, out_boxes, out_scores, out_labels, out_valid = jax.lax.fori_loop(
        0, max_dets, body_fn, (active, out_boxes, out_scores, out_labels, out_valid)
    )
    return out_boxes, out_scores, out_labels, out_valid


def host_batched_nms(
    bboxes: np.ndarray,
    scores: np.ndarray,
    score_thr: float = 0.05,
    iou_thr: float = 0.7,
    pre_nms_topk: int = 30000,
    max_dets: int = 300,
) -> dict[str, np.ndarray]:
    """NumPy host-side class-aware NMS without coordinate-offset precision/negative bugs.

    Unlike ``labels * (max_coord + 1)`` offset tricks—which falsely suppress adjacent
    classes when unclamped boxes have negative coordinates and lose ``0.5 px`` IEEE-754
    float32 mantissa precision at large ``K * max_coord``—this computes exact unshifted
    float32 IoU and restricts suppression strictly to matching class labels.
    """
    bboxes = np.asarray(bboxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim == 1:
        scores = scores[:, None]

    valid_mask = scores > score_thr
    if not np.any(valid_mask):
        return {
            "bboxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int32),
            "anchor_indices": np.zeros((0,), dtype=np.int32),
        }

    box_idxs, labels = np.nonzero(valid_mask)
    cand_scores = scores[box_idxs, labels]
    # Stable descending sort matching PyTorch sort(descending=True) tie-breaking
    order = np.argsort(-cand_scores, kind="stable")[:pre_nms_topk]
    cand_scores = cand_scores[order]
    box_idxs = box_idxs[order]
    labels = labels[order].astype(np.int32)
    cand_boxes = bboxes[box_idxs]

    x1, y1, x2, y2 = cand_boxes[:, 0], cand_boxes[:, 1], cand_boxes[:, 2], cand_boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    rem = np.arange(len(cand_scores), dtype=np.int32)
    keep: list[int] = []
    while rem.size > 0 and len(keep) < max_dets:
        i = int(rem[0])
        keep.append(i)
        if rem.size == 1:
            break
        rest = rem[1:]
        same_cls = labels[rest] == labels[i]
        if not np.any(same_cls):
            rem = rest
            continue
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-7)
        rem = rest[(~same_cls) | (iou <= iou_thr)]

    keep_arr = np.asarray(keep, dtype=np.int32)
    return {
        "bboxes": cand_boxes[keep_arr],
        "scores": cand_scores[keep_arr],
        "labels": labels[keep_arr],
        "anchor_indices": box_idxs[keep_arr].astype(np.int32),
    }


def extract_uni_proposals(
    scores: np.ndarray,
    bboxes: np.ndarray,
    embeds: np.ndarray | None = None,
    score_thr: float = 0.0,
    iou_thr: float = 0.7,
    pre_nms_topk: int = 30000,
    num_proposals: int = 100,
    class_agnostic: bool = False,
    *,
    max_dets: int | None = None,
) -> dict[str, np.ndarray]:
    """Extract universal proposals matching ``generate_proposal.py`` / ``infer_wedetect_ref.py``.

    Defaults to ``score_thr=0.0`` and per-prompt ``batched_nms`` (``class_agnostic=False``)
    keeping ``num_proposals=100`` (for WeDetect-Ref) or ``300`` (for AR@300 / Retrieval).
    """
    eff_max = num_proposals if max_dets is None else max_dets
    scores_np = np.asarray(scores, dtype=np.float32)
    bboxes_np = np.asarray(bboxes, dtype=np.float32)
    if (
        scores_np.ndim == 2
        and scores_np.shape[1] == 4
        and (bboxes_np.ndim == 1 or (bboxes_np.ndim == 2 and bboxes_np.shape[1] != 4))
    ):
        scores_np, bboxes_np = bboxes_np, scores_np
    if class_agnostic and scores_np.ndim == 2:
        scores_in = scores_np.max(axis=1, keepdims=True)
    else:
        scores_in = scores_np
    nms_res = host_batched_nms(
        bboxes_np,
        scores_in,
        score_thr=score_thr,
        iou_thr=iou_thr,
        pre_nms_topk=pre_nms_topk,
        max_dets=eff_max,
    )
    if embeds is not None:
        anchor_idx = nms_res["anchor_indices"]
        nms_res["embeddings"] = np.asarray(embeds, dtype=np.float32)[anchor_idx]
    return nms_res


def proposal_nms_and_vocab_match(
    scores: np.ndarray,
    bboxes: np.ndarray,
    embeds: np.ndarray,
    text_bank: np.ndarray,
    grid_sizes: Sequence[int],
    level_scales: Sequence[float],
    level_biases: Sequence[float],
    obj_thr: float = 0.1,
    iou_thr: float = 0.7,
    keep_top_k: int = 100,
    match_thr: float = 0.4,
    normalize_text_bank: bool = True,
    *,
    prop_score_thr: float | None = None,
    max_proposals: int | None = None,
) -> dict[str, np.ndarray]:
    """WeDetect-Anything post-processing: objectness NMS -> L2-normalized vocabulary match."""
    eff_obj_thr = obj_thr if prop_score_thr is None else prop_score_thr
    eff_top_k = keep_top_k if max_proposals is None else max_proposals
    obj = np.asarray(scores, dtype=np.float32).max(axis=1, keepdims=True)
    nms_res = host_batched_nms(
        bboxes, obj, score_thr=eff_obj_thr, iou_thr=iou_thr, max_dets=eff_top_k
    )
    anchor_idx = nms_res["anchor_indices"]
    if anchor_idx.size == 0:
        return {
            "bboxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int32),
            "objectness": np.zeros((0,), dtype=np.float32),
        }

    box_scales = np.concatenate(
        [np.full(g, s, dtype=np.float32) for g, s in zip(grid_sizes, level_scales, strict=True)]
    )
    box_biases = np.concatenate(
        [np.full(g, b, dtype=np.float32) for g, b in zip(grid_sizes, level_biases, strict=True)]
    )

    tb = np.asarray(text_bank, dtype=np.float32)
    if normalize_text_bank:
        tb_norm = np.linalg.norm(tb, axis=-1, keepdims=True)
        tb = tb / np.maximum(tb_norm, 1e-12)

    kept_embeds = np.asarray(embeds, dtype=np.float32)[anchor_idx]
    logits = (kept_embeds @ tb.T) * box_scales[anchor_idx, None] + box_biases[anchor_idx, None]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    best_cls = np.argmax(probs, axis=-1).astype(np.int32)
    best_conf = probs[np.arange(len(anchor_idx)), best_cls]

    keep = best_conf >= match_thr
    kept_boxes = nms_res["bboxes"][keep]
    kept_scores = best_conf[keep].astype(np.float32)
    kept_labels = best_cls[keep]
    kept_obj = nms_res["scores"][keep].astype(np.float32)

    # Sort final detections by semantic match confidence descending
    order = np.argsort(-kept_scores, kind="stable")
    return {
        "bboxes": kept_boxes[order],
        "scores": kept_scores[order],
        "labels": kept_labels[order],
        "objectness": kept_obj[order],
    }


@functools.partial(jax.jit, static_argnames=("keep_top_k",))
@jaxtyped(typechecker=beartype)
def match_proposals_on_device(
    scores: Float[Array, "n p"],
    bboxes: Float[Array, "n 4"],
    embeds: Float[Array, "n c"],
    text_bank: Float[Array, "v c"],
    anchor_scales: Float[Array, " n"],
    anchor_biases: Float[Array, " n"],
    obj_thr: float | Shaped[Array, ""] = 0.1,
    iou_thr: float | Shaped[Array, ""] = 0.7,
    keep_top_k: int = 100,
    match_thr: float | Shaped[Array, ""] = 0.4,
) -> DetectionOutput:
    """Pure on-device JAX WeDetect-Anything NMS + vocabulary retrieval (zero D2H sync)."""
    obj_thr_f = jnp.asarray(obj_thr, dtype=jnp.float32)
    iou_thr_f = jnp.asarray(iou_thr, dtype=jnp.float32)
    match_thr_f = jnp.asarray(match_thr, dtype=jnp.float32)

    obj = jnp.max(scores.astype(jnp.float32), axis=-1)
    top_k = min(1000, scores.shape[0])
    cand_scores, box_idx = jax.lax.top_k(obj, top_k)
    cand_boxes = bboxes.astype(jnp.float32)[box_idx]
    cand_embeds = embeds.astype(jnp.float32)[box_idx]
    cand_scales = anchor_scales.astype(jnp.float32)[box_idx]
    cand_biases = anchor_biases.astype(jnp.float32)[box_idx]

    active = cand_scores > obj_thr_f
    ious = _box_iou_matrix(cand_boxes)
    suppress_mat = ious > iou_thr_f

    sel_idx = jnp.zeros((keep_top_k,), dtype=jnp.int32)
    sel_valid = jnp.zeros((keep_top_k,), dtype=jnp.bool_)

    def _body(step, state):
        act, sidx, sval = state
        eff = jnp.where(act, cand_scores, -jnp.inf)
        best = jnp.argmax(eff)
        ok = eff[best] > obj_thr_f
        sidx = sidx.at[step].set(best)
        sval = sval.at[step].set(ok)
        next_act = (act & (~suppress_mat[best])).at[best].set(False)
        return (next_act, sidx, sval)

    _, sel_idx, sel_valid = jax.lax.fori_loop(0, keep_top_k, _body, (active, sel_idx, sel_valid))

    tb = text_bank.astype(jnp.float32)
    tb = tb / jnp.maximum(jnp.linalg.norm(tb, axis=-1, keepdims=True), 1e-12)

    kept_e = cand_embeds[sel_idx]
    kept_b = cand_boxes[sel_idx]
    logits = (kept_e @ tb.T) * cand_scales[sel_idx, None] + cand_biases[sel_idx, None]
    probs = jax.nn.sigmoid(logits)
    best_labels = jnp.argmax(probs, axis=-1).astype(jnp.int32)
    best_scores = jnp.max(probs, axis=-1)
    final_valid = sel_valid & (best_scores >= match_thr_f)
    out_scores = jnp.where(final_valid, best_scores, 0.0)
    out_boxes = jnp.where(final_valid[:, None], kept_b, 0.0)
    out_labels = jnp.where(final_valid, best_labels, 0)
    return DetectionOutput(
        bboxes=out_boxes,
        scores=out_scores,
        labels=out_labels,
        valid_mask=final_valid,
    )
