"""Pure-NumPy Federated LVIS v1 & Fixed-AP (Dave et al. 2021) open-vocabulary evaluator.

Implements the exact federated evaluation protocol of ``lvis.LVISEval`` (``neg_category_ids``,
``not_exhaustive_category_ids``, and ``r``/``c``/``f`` frequency splits) plus Fixed-AP
(top-10,000 detections per category across the dataset, ``max_dets=-1`` per image) used by
WeDetect (CVPR 2026, Table 1 & Table 6), requiring zero ``lvis`` package dependency.
"""

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.data.vocab import load_class_texts
from wedetect_jax.eval.coco_eval import xyxy_to_xywh_list
from wedetect_jax.eval.recall_eval import bbox_overlaps_np
from wedetect_jax.models.wedetect import WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower, tokenize_xlmr_prompts
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil, rescale_bboxes

AREA_RANGES: tuple[tuple[str, float, float], ...] = (
    ("all", 0.0, 1e10),
    ("s", 0.0, float(32**2)),
    ("m", float(32**2), float(96**2)),
    ("l", float(96**2), 1e10),
)


def resolve_coco_lvis_image_path(img_root: Path, info: dict[str, Any]) -> Path:
    """Resolve an LVIS/COCO image path whether ``img_root`` is ``coco/`` or ``coco/val2017/``."""
    fname = info.get("file_name")
    if not fname and "coco_url" in info:
        parts = str(info["coco_url"]).split("/")
        fname = f"{parts[-2]}/{parts[-1]}"
    assert fname is not None
    p = img_root / str(fname)
    if p.is_file():
        return p
    p_base = img_root / Path(str(fname)).name
    if p_base.is_file():
        return p_base
    return p


def encode_lvis_text_prompts(
    text_model: XLMRobertaTextTower,
    lang: Literal["zh", "en"] = "zh",
    chunk_size: int = 128,
) -> jax.Array:
    """Encode all 1,203 canonical LVIS v1 prompts into ``(1, 1203, 768)`` L2-normalized features."""
    key = "lvis_zh" if lang == "zh" else "lvis_en"
    class_texts = load_class_texts(key)
    prompts = [syns[0] for syns in class_texts]

    encode_jit = jax.jit(lambda i, m: text_model(i, m, l2_normalize=True))
    dev_chunks: list[jax.Array] = []
    for start in range(0, len(prompts), chunk_size):
        sub = prompts[start : start + chunk_size]
        pad_n = chunk_size - len(sub)
        sub_padded = sub + [sub[0]] * pad_n if pad_n > 0 else sub
        ids, mask = tokenize_xlmr_prompts(sub_padded)
        feats = encode_jit(
            jnp.asarray(ids, dtype=jnp.int32),
            jnp.asarray(mask, dtype=jnp.int32),
        )
        dev_chunks.append(feats[: len(sub)])
    full = jnp.concatenate(dev_chunks, axis=0).astype(jnp.float32)
    return full[None, :, :]


def _match_single_img_cat(
    gt_boxes: np.ndarray,
    gt_areas: np.ndarray,
    gt_iscrowd: np.ndarray,
    dt_boxes: np.ndarray,
    dt_scores: np.ndarray,
    dt_areas: np.ndarray,
    iou_thrs: np.ndarray,
    area_lo: float,
    area_hi: float,
    is_not_exhaustive: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Match sorted detections to GT for one ``(image, category, areaRng)`` following LVISEval."""
    num_t = iou_thrs.shape[0]
    g_n = gt_boxes.shape[0]
    d_n = dt_boxes.shape[0]

    gt_ign_raw = (gt_iscrowd != 0) | (gt_areas < area_lo) | (gt_areas > area_hi)
    n_pos = int(np.sum(~gt_ign_raw))

    if d_n == 0:
        return (
            np.zeros((num_t, 0), dtype=np.int64),
            np.zeros((num_t, 0), dtype=bool),
            np.zeros((0,), dtype=np.float64),
            n_pos,
        )

    dt_order = np.argsort(-dt_scores, kind="mergesort")
    dt_b = dt_boxes[dt_order]
    dt_s = dt_scores[dt_order]
    dt_a = dt_areas[dt_order]

    if g_n == 0:
        dt_ign = (dt_a < area_lo) | (dt_a > area_hi)
        if is_not_exhaustive:
            dt_ign = np.ones((d_n,), dtype=bool)
        return (
            np.zeros((num_t, d_n), dtype=np.int64),
            np.broadcast_to(dt_ign[None, :], (num_t, d_n)).copy(),
            dt_s,
            0,
        )

    gt_order = np.argsort(gt_ign_raw.astype(np.int32), kind="mergesort")
    gt_b = gt_boxes[gt_order]
    gt_ign = gt_ign_raw[gt_order]
    gt_crowd = gt_iscrowd[gt_order] != 0

    ious = bbox_overlaps_np(dt_b, gt_b, mode="iou")  # (D, G)
    # Note: pycocotools / lvis uses IoF (intersection / dt_area) for crowd GTs
    if np.any(gt_crowd):
        iofs = bbox_overlaps_np(dt_b, gt_b[:, :], mode="iof")
        # bbox_overlaps_np(b1, b2, mode="iof") divides by area(b1) = dt_area!
        ious[:, gt_crowd] = iofs[:, gt_crowd]

    dtm = np.zeros((num_t, d_n), dtype=np.int64)
    dt_ign_mat = np.zeros((num_t, d_n), dtype=bool)
    gtm = np.zeros((num_t, g_n), dtype=np.int64)

    dt_out_of_area = (dt_a < area_lo) | (dt_a > area_hi)

    for t_idx in range(num_t):
        thr = float(iou_thrs[t_idx])
        for d_idx in range(d_n):
            best_iou = thr
            best_g = -1
            for g_idx in range(g_n):
                if gtm[t_idx, g_idx] != 0 and not gt_crowd[g_idx]:
                    continue
                if best_g != -1 and not gt_ign[best_g] and gt_ign[g_idx]:
                    break
                val = float(ious[d_idx, g_idx])
                if val >= best_iou:
                    best_iou = val
                    best_g = g_idx
            if best_g == -1:
                dt_ign_mat[t_idx, d_idx] = bool(dt_out_of_area[d_idx] or is_not_exhaustive)
            else:
                dtm[t_idx, d_idx] = best_g + 1
                gtm[t_idx, best_g] = d_idx + 1
                dt_ign_mat[t_idx, d_idx] = bool(gt_ign[best_g])

    return dtm, dt_ign_mat, dt_s, n_pos


def evaluate_lvis_predictions(
    lvis_gt: dict[str, Any] | str | Path,
    detections_json: Sequence[dict[str, Any]],
    *,
    fixed_ap: bool = True,
    max_dets_per_cat: int = 10000,
    max_dets_per_img: int = 300,
    evaluated_img_ids: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute federated LVIS v1 ``AP``, ``AP50``, ``AP75``, ``APs/m/l``, and ``AP_r/c/f``.

    When ``fixed_ap=True`` (Dave et al. 2021, standard for WeDetect Table 1 & Table 6), keeps the
    top ``max_dets_per_cat`` (10,000) predictions per category across the dataset without a
    per-image cap. When ``fixed_ap=False``, caps each image to ``max_dets_per_img`` (300) total
    predictions across all categories before federated category evaluation.
    """
    if isinstance(lvis_gt, (str, Path)):
        with open(lvis_gt, encoding="utf-8") as fp:
            gt_data = json.load(fp)
    else:
        gt_data = lvis_gt

    images = gt_data.get("images", [])
    if evaluated_img_ids is not None:
        eval_set = set(evaluated_img_ids)
        images = [im for im in images if int(im["id"]) in eval_set]
    else:
        eval_set = {int(im["id"]) for im in images}

    cats = sorted(gt_data.get("categories", []), key=lambda c: int(c["id"]))
    cat_freq: dict[int, str] = {int(c["id"]): str(c.get("frequency", "f")) for c in cats}

    # Build federated image eligibility sets per category
    neg_imgs_by_cat: dict[int, set[int]] = defaultdict(set)
    not_exh_by_cat: dict[int, set[int]] = defaultdict(set)
    for im in images:
        iid = int(im["id"])
        for cid in im.get("neg_category_ids", im.get("neg_cat_ids", ())):
            neg_imgs_by_cat[int(cid)].add(iid)
        for cid in im.get("not_exhaustive_category_ids", im.get("not_exhaustive_cat_ids", ())):
            not_exh_by_cat[int(cid)].add(iid)

    gts_by_cat_img: dict[int, dict[int, list[tuple[list[float], float, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    pos_imgs_by_cat: dict[int, set[int]] = defaultdict(set)
    for ann in gt_data.get("annotations", []):
        iid = int(ann["image_id"])
        if iid not in eval_set:
            continue
        cid = int(ann["category_id"])
        x, y, w, h = (float(v) for v in ann["bbox"])
        area = float(ann.get("area", w * h))
        iscrowd = int(ann.get("iscrowd", 0))
        gts_by_cat_img[cid][iid].append(([x, y, x + w, y + h], area, iscrowd))
        pos_imgs_by_cat[cid].add(iid)

    # Filter detections according to Fixed-AP vs Standard LVIS protocol
    dets_filtered: Sequence[dict[str, Any]]
    if fixed_ap:
        by_cat_raw: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for d in detections_json:
            if int(d["image_id"]) in eval_set:
                by_cat_raw[int(d["category_id"])].append(d)
        kept_list: list[dict[str, Any]] = []
        for _cid, d_list in by_cat_raw.items():
            if max_dets_per_cat > 0 and len(d_list) > max_dets_per_cat:
                d_list.sort(key=lambda x: -float(x["score"]))
                kept_list.extend(d_list[:max_dets_per_cat])
            else:
                kept_list.extend(d_list)
        dets_filtered = kept_list
    else:
        by_img_raw: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for d in detections_json:
            iid = int(d["image_id"])
            if iid in eval_set:
                by_img_raw[iid].append(d)
        kept_list = []
        for _iid, d_list in by_img_raw.items():
            if max_dets_per_img > 0 and len(d_list) > max_dets_per_img:
                d_list.sort(key=lambda x: -float(x["score"]))
                kept_list.extend(d_list[:max_dets_per_img])
            else:
                kept_list.extend(d_list)
        dets_filtered = kept_list

    dts_by_cat_img: dict[int, dict[int, list[tuple[list[float], float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for d in dets_filtered:
        iid = int(d["image_id"])
        cid = int(d["category_id"])
        x, y, w, h = (float(v) for v in d["bbox"])
        area = float(d.get("area", max(0.0, w) * max(0.0, h)))
        dts_by_cat_img[cid][iid].append(([x, y, x + w, y + h], float(d["score"]), area))

    iou_thrs = np.linspace(0.5, 0.95, 10, dtype=np.float64)
    rec_thrs = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    num_t = iou_thrs.shape[0]
    num_r = rec_thrs.shape[0]
    num_a = len(AREA_RANGES)
    num_k = len(cats)

    precision = np.full((num_t, num_r, num_k, num_a), -1.0, dtype=np.float64)

    for k_idx, cat in enumerate(cats):
        cid = int(cat["id"])
        eval_imgs = pos_imgs_by_cat[cid] | neg_imgs_by_cat[cid]
        if not eval_imgs:
            continue

        not_exh_set = not_exh_by_cat[cid]
        gt_cat_map = gts_by_cat_img[cid]
        dt_cat_map = dts_by_cat_img[cid]

        # Only images that have either GTs or DTs contribute to TP/FP/n_pos!
        active_imgs = [iid for iid in eval_imgs if (iid in gt_cat_map or iid in dt_cat_map)]
        if not active_imgs:
            continue

        for a_idx, (_a_name, a_lo, a_hi) in enumerate(AREA_RANGES):
            dtm_parts: list[np.ndarray] = []
            ign_parts: list[np.ndarray] = []
            scr_parts: list[np.ndarray] = []
            npig = 0

            for iid in active_imgs:
                g_rows = gt_cat_map.get(iid, [])
                d_rows = dt_cat_map.get(iid, [])
                if g_rows:
                    gt_b = np.array([r[0] for r in g_rows], dtype=np.float32)
                    gt_a = np.array([r[1] for r in g_rows], dtype=np.float64)
                    gt_c = np.array([r[2] for r in g_rows], dtype=np.int32)
                else:
                    gt_b = np.zeros((0, 4), dtype=np.float32)
                    gt_a = np.zeros((0,), dtype=np.float64)
                    gt_c = np.zeros((0,), dtype=np.int32)

                if d_rows:
                    dt_b = np.array([r[0] for r in d_rows], dtype=np.float32)
                    dt_s = np.array([r[1] for r in d_rows], dtype=np.float64)
                    dt_a = np.array([r[2] for r in d_rows], dtype=np.float64)
                else:
                    dt_b = np.zeros((0, 4), dtype=np.float32)
                    dt_s = np.zeros((0,), dtype=np.float64)
                    dt_a = np.zeros((0,), dtype=np.float64)

                dtm, dt_ign, sc_sorted, n_pos = _match_single_img_cat(
                    gt_b,
                    gt_a,
                    gt_c,
                    dt_b,
                    dt_s,
                    dt_a,
                    iou_thrs,
                    a_lo,
                    a_hi,
                    iid in not_exh_set,
                )
                npig += n_pos
                if sc_sorted.size > 0:
                    dtm_parts.append(dtm)
                    ign_parts.append(dt_ign)
                    scr_parts.append(sc_sorted)

            if npig == 0:
                continue
            if not scr_parts:
                precision[:, :, k_idx, a_idx] = 0.0
                continue

            all_scores = np.concatenate(scr_parts, axis=0)
            order = np.argsort(-all_scores, kind="mergesort")
            dtm_all = np.concatenate(dtm_parts, axis=1)[:, order]
            ign_all = np.concatenate(ign_parts, axis=1)[:, order]

            tps = np.logical_and(dtm_all != 0, np.logical_not(ign_all))
            fps = np.logical_and(dtm_all == 0, np.logical_not(ign_all))

            tp_sum = np.cumsum(tps, axis=1, dtype=np.float64)
            fp_sum = np.cumsum(fps, axis=1, dtype=np.float64)

            for t_idx in range(num_t):
                tp = tp_sum[t_idx]
                fp = fp_sum[t_idx]
                nd = tp.shape[0]
                if nd == 0:
                    precision[t_idx, :, k_idx, a_idx] = 0.0
                    continue
                rc = tp / float(npig)
                pr = tp / (fp + tp + np.spacing(1.0))
                # Monotone envelope from right to left
                pr_env = np.maximum.accumulate(pr[::-1])[::-1]
                inds = np.searchsorted(rc, rec_thrs, side="left")
                q = np.zeros((num_r,), dtype=np.float64)
                valid_mask = inds < nd
                q[valid_mask] = pr_env[inds[valid_mask]]
                precision[t_idx, :, k_idx, a_idx] = q

    def _summarize(
        iou_idx: int | None = None,
        area_idx: int = 0,
        freq: str | None = None,
    ) -> float:
        s = (
            precision[:, :, :, area_idx]
            if iou_idx is None
            else precision[iou_idx : iou_idx + 1, :, :, area_idx]
        )
        if freq is not None:
            k_mask = np.array([cat_freq[int(c["id"])] == freq for c in cats], dtype=bool)
            if not np.any(k_mask):
                return 0.0
            s = s[:, :, k_mask]
        valid = s[s > -1.0]
        return float(np.mean(valid)) if valid.size > 0 else 0.0

    return {
        "AP": _summarize(None, 0, None),
        "AP50": _summarize(0, 0, None),
        "AP75": _summarize(5, 0, None),
        "APs": _summarize(None, 1, None),
        "APm": _summarize(None, 2, None),
        "APl": _summarize(None, 3, None),
        "APr": _summarize(None, 0, "r"),
        "APc": _summarize(None, 0, "c"),
        "APf": _summarize(None, 0, "f"),
    }


def run_lvis_val_eval(
    vision_model: WeDetectVisionTower,
    txt_feats: jax.Array,
    ann_file: str | Path,
    img_dir: str | Path,
    *,
    dtype: Any = jnp.float16,
    score_thr: float = 0.0001,
    iou_thr: float = 0.7,
    max_dets: int = 300,
    batch_size: int = 32,
    num_workers: int = 16,
    num_images: int = 0,
    fixed_ap: bool = True,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Batched GPU + multi-threaded CPU evaluator for WeDetect on LVIS v1 ``minival`` / ``val``."""
    with open(ann_file, encoding="utf-8") as fp:
        gt_data = json.load(fp)
    images = sorted(gt_data.get("images", []), key=lambda im: int(im["id"]))
    if num_images > 0:
        images = images[:num_images]

    cats = sorted(gt_data.get("categories", []), key=lambda c: int(c["id"]))
    cat_ids = [int(c["id"]) for c in cats]

    img_size = vision_model.cfg.img_size
    eff_bs = 1 if len(images) <= 4 else min(batch_size, len(images))
    txt_2d = (
        txt_feats[0].astype(dtype)
        if txt_feats.ndim == 3 and txt_feats.shape[0] == 1
        else txt_feats.astype(dtype)
    )
    forward_jit = jax.jit(lambda im, tf: vision_model(im, tf, normalize_text=False))

    img_root = Path(img_dir)

    def _load_one(
        im_info: dict[str, Any],
    ) -> tuple[int, np.ndarray, float, tuple[float, float], tuple[int, int]]:
        p = resolve_coco_lvis_image_path(img_root, im_info)
        with Image.open(p) as raw_im:
            rgb_pil = raw_im.convert("RGB")
        nhwc, ratio, offset, ori = letterbox_pil(rgb_pil, (img_size, img_size))
        return int(im_info["id"]), nhwc[0], ratio, offset, ori

    def _nms_one(
        args_tup: tuple[int, np.ndarray, np.ndarray, float, tuple[float, float], tuple[int, int]],
    ) -> list[dict[str, Any]]:
        iid, raw_boxes, raw_scores, ratio, offset, ori = args_tup
        boxes_np = rescale_bboxes(raw_boxes, ratio, offset, ori)
        nms = host_batched_nms(
            boxes_np,
            raw_scores,
            iou_thr=iou_thr,
            score_thr=score_thr,
            pre_nms_topk=30000,
            max_dets=max_dets,
        )
        out_i: list[dict[str, Any]] = []
        for box, sc, lb in zip(nms["bboxes"], nms["scores"], nms["labels"], strict=True):
            lb_int = int(lb)
            cid = cat_ids[lb_int] if lb_int < len(cat_ids) else (lb_int + 1)
            out_i.append(
                {
                    "image_id": iid,
                    "category_id": cid,
                    "bbox": xyxy_to_xywh_list(box),
                    "score": float(sc),
                }
            )
        return out_i

    def _flush_lvis_batch(
        pool_ref: ThreadPoolExecutor,
        loaded_items: list[Any],
        n_valid: int,
        b_dev: jax.Array,
        s_dev: jax.Array,
    ) -> None:
        boxes_host, scores_host = jax.device_get((b_dev[:n_valid], s_dev[:n_valid]))
        nms_inputs = [
            (
                loaded_items[i][0],
                np.asarray(boxes_host[i]),
                np.asarray(scores_host[i]),
                loaded_items[i][2],
                loaded_items[i][3],
                loaded_items[i][4],
            )
            for i in range(n_valid)
        ]
        for det_list in pool_ref.map(_nms_one, nms_inputs):
            detections.extend(det_list)

    detections: list[dict[str, Any]] = []
    t_infer_start = time.perf_counter()
    compiled = False
    t_steady_start = t_infer_start

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        pending: tuple[list[Any], int, jax.Array, jax.Array] | None = None
        for start in range(0, len(images), eff_bs):
            chunk = images[start : start + eff_bs]
            loaded = list(pool.map(_load_one, chunk))
            valid_n = len(loaded)
            if valid_n < eff_bs:
                loaded.extend([loaded[-1]] * (eff_bs - valid_n))
            batch_np = np.stack([it[1] for it in loaded], axis=0)

            boxes_dev, scores_dev = forward_jit(jnp.asarray(batch_np, dtype=dtype), txt_2d)
            if pending is not None:
                _flush_lvis_batch(pool, *pending)
                if not compiled:
                    compiled = True
                    t_steady_start = time.perf_counter()
            pending = (loaded, valid_n, boxes_dev, scores_dev)

        if pending is not None:
            _flush_lvis_batch(pool, *pending)
            if not compiled:
                compiled = True
                t_steady_start = time.perf_counter()

    t_end = time.perf_counter()
    steady_imgs = max(1, len(images) - eff_bs) if len(images) > eff_bs else len(images)
    steady_dt = (
        max(t_end - t_steady_start, 1e-6)
        if len(images) > eff_bs
        else max(t_end - t_infer_start, 1e-6)
    )

    eval_ids = [int(im["id"]) for im in images]
    metrics = evaluate_lvis_predictions(
        gt_data,
        detections,
        fixed_ap=fixed_ap,
        evaluated_img_ids=eval_ids,
    )
    metrics["fps"] = round(steady_imgs / steady_dt, 2)
    metrics["total_seconds"] = round(t_end - t_infer_start, 2)
    return metrics, detections
