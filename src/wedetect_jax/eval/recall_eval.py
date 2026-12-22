"""Class-agnostic proposal ``AR@100`` / ``AR@300`` recall evaluator (COCO, LVIS, PACO).

Exact NumPy port of ``eval_recall/recall.py`` (greedy bipartite ``_recalls`` matching across
IoU thresholds ``0.50:0.05:0.95``) with batched GPU + multi-threaded CPU prefetch/NMS and a
pure-JSON loader requiring zero ``lvis`` package.
"""

import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.models.wedetect import WeDetectProposalTower
from wedetect_jax.postprocess import extract_uni_proposals, letterbox_pil, rescale_bboxes


def bbox_overlaps_np(
    bboxes1: np.ndarray,
    bboxes2: np.ndarray,
    mode: str = "iou",
    eps: float = 1e-6,
) -> np.ndarray:
    """Pairwise ``(N, K)`` IoU / IoF matrix matching ``eval_recall/recall.py``."""
    b1 = np.asarray(bboxes1, dtype=np.float32).reshape(-1, 4)
    b2 = np.asarray(bboxes2, dtype=np.float32).reshape(-1, 4)
    rows, cols = b1.shape[0], b2.shape[0]
    if rows * cols == 0:
        return np.zeros((rows, cols), dtype=np.float32)

    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    overlap = wh[:, :, 0] * wh[:, :, 1]
    area1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    area2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    if mode == "iou":
        union = area1[:, None] + area2[None, :] - overlap
    elif mode == "iof":
        union = area1[:, None]
    else:
        raise ValueError(f"Unsupported overlap mode: {mode!r}")
    return (overlap / np.maximum(union, eps)).astype(np.float32)


def _recalls_greedy(
    all_ious: Sequence[np.ndarray],
    proposal_nums: np.ndarray,
    thrs: np.ndarray,
) -> np.ndarray:
    """Greedy bipartite matching recall matrix ``(len(proposal_nums), len(thrs))``."""
    total_gt_num = sum(int(ious.shape[0]) for ious in all_ious)
    if total_gt_num == 0:
        return np.zeros((proposal_nums.size, thrs.size), dtype=np.float32)

    matched_ious = np.zeros((proposal_nums.size, total_gt_num), dtype=np.float32)
    for k, prop_num in enumerate(proposal_nums.tolist()):
        cursor = 0
        for img_ious in all_ious:
            n_gt = int(img_ious.shape[0])
            if n_gt == 0:
                continue
            ious = img_ious[:, : int(prop_num)].copy()
            if ious.shape[1] == 0:
                cursor += n_gt
                continue
            gt_ious = np.zeros((n_gt,), dtype=np.float32)
            n_steps = min(n_gt, int(ious.shape[1]))
            for j in range(n_steps):
                gt_max_cols = ious.argmax(axis=1)
                row_max = ious[np.arange(n_gt), gt_max_cols]
                best_gt = int(row_max.argmax())
                if row_max[best_gt] < 0.0:
                    break
                gt_ious[j] = row_max[best_gt]
                best_col = int(gt_max_cols[best_gt])
                ious[best_gt, :] = -1.0
                ious[:, best_col] = -1.0
            matched_ious[k, cursor : cursor + n_gt] = gt_ious
            cursor += n_gt

    sorted_ious = np.fliplr(np.sort(matched_ious, axis=1))
    recalls = np.zeros((proposal_nums.size, thrs.size), dtype=np.float32)
    for i, thr in enumerate(thrs.tolist()):
        recalls[:, i] = (sorted_ious >= float(thr)).sum(axis=1) / float(total_gt_num)
    return recalls


def eval_recalls(
    gts: Sequence[np.ndarray],
    proposals: Sequence[np.ndarray],
    proposal_nums: Sequence[int] = (100, 300),
    iou_thrs: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute proposal recall table & summary metrics (``AR@100``, ``AR@300``, ``R@100@0.5``)."""
    if len(gts) != len(proposals):
        raise ValueError(f"Length mismatch: len(gts)={len(gts)} vs len(proposals)={len(proposals)}")
    p_nums = np.asarray(proposal_nums, dtype=np.int32)
    thrs = (
        np.linspace(0.5, 0.95, 10, dtype=np.float32)
        if iou_thrs is None
        else np.asarray(iou_thrs, dtype=np.float32)
    )
    max_p = int(p_nums.max())

    all_ious: list[np.ndarray] = []
    for gt, prop in zip(gts, proposals, strict=True):
        gt_arr = np.asarray(gt, dtype=np.float32).reshape(-1, 4)
        prop_arr = np.asarray(prop, dtype=np.float32)
        if prop_arr.ndim == 2 and prop_arr.shape[1] >= 5:
            order = np.argsort(prop_arr[:, 4])[::-1]
            prop_arr = prop_arr[order]
        prop_boxes = prop_arr.reshape(-1, prop_arr.shape[-1] if prop_arr.ndim == 2 else 4)[
            :max_p, :4
        ]
        if gt_arr.shape[0] == 0:
            all_ious.append(np.zeros((0, prop_boxes.shape[0]), dtype=np.float32))
        else:
            all_ious.append(bbox_overlaps_np(gt_arr, prop_boxes))

    recalls = _recalls_greedy(all_ious, p_nums, thrs)
    summary: dict[str, Any] = {
        "recalls_matrix": recalls,
        "proposal_nums": p_nums.tolist(),
        "iou_thrs": [round(float(t), 2) for t in thrs.tolist()],
    }
    for idx, p_n in enumerate(p_nums.tolist()):
        summary[f"AR@{p_n}"] = float(np.mean(recalls[idx]))
        summary[f"R@{p_n}@0.5"] = float(recalls[idx, 0])
    return summary


def load_dataset_gt_boxes(
    ann_file: str | Path,
    img_dir: str | Path,
    *,
    num_images: int = 0,
) -> list[dict[str, Any]]:
    """Load class-agnostic GT ``xyxy`` boxes for COCO, LVIS, or PACO JSON files."""
    with open(ann_file, encoding="utf-8") as fp:
        data = json.load(fp)
    anns_by_img: dict[int, list[list[float]]] = {}
    for ann in data.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = (float(v) for v in ann["bbox"])
        if w > 0.0 and h > 0.0:
            anns_by_img.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])

    img_root = Path(img_dir)
    records: list[dict[str, Any]] = []
    images = sorted(data.get("images", []), key=lambda im: int(im["id"]))
    if num_images > 0:
        images = images[:num_images]

    for im in images:
        im_id = int(im["id"])
        fname = im.get("file_name")
        if not fname and "coco_url" in im:
            parts = str(im["coco_url"]).split("/")
            cand_split = img_root / parts[-2] / parts[-1]
            fname = f"{parts[-2]}/{parts[-1]}" if cand_split.is_file() else parts[-1]
        img_path = img_root / str(fname)
        if not img_path.is_file():
            alt = img_root / Path(str(fname)).name
            if alt.is_file():
                img_path = alt
        gt_list = anns_by_img.get(im_id, [])
        gt_arr = (
            np.asarray(gt_list, dtype=np.float32) if gt_list else np.zeros((0, 4), dtype=np.float32)
        )
        records.append(
            {
                "image_id": im_id,
                "image_path": img_path,
                "gt_bboxes": gt_arr,
            }
        )
    return records


def run_proposal_recall_eval(
    proposal_model: WeDetectProposalTower,
    ann_file: str | Path,
    img_dir: str | Path,
    *,
    dtype: Any = jnp.float16,
    proposal_nums: Sequence[int] = (100, 300),
    iou_thr_nms: float = 0.7,
    batch_size: int = 32,
    num_workers: int = 16,
    num_images: int = 0,
) -> dict[str, Any]:
    """Run ``WeDetect-Uni`` proposal generation and evaluate ``AR@100`` / ``AR@300``."""
    records = load_dataset_gt_boxes(ann_file, img_dir, num_images=num_images)
    img_size = proposal_model.cfg.img_size
    max_dets = max(proposal_nums)
    eff_bs = 1 if len(records) <= 4 else min(batch_size, len(records))
    forward_jit = jax.jit(lambda im: proposal_model(im))

    all_gts: list[np.ndarray] = [rec["gt_bboxes"] for rec in records]
    all_props: list[np.ndarray] = []

    def _load_one(
        rec: dict[str, Any],
    ) -> tuple[np.ndarray, float, tuple[float, float], tuple[int, int]]:
        with Image.open(rec["image_path"]) as im:
            rgb = im.convert("RGB")
        img_nhwc, ratio, offset, ori_shape = letterbox_pil(rgb, (img_size, img_size))
        return img_nhwc[0], ratio, offset, ori_shape

    def _post_one(
        args_tup: tuple[np.ndarray, np.ndarray, float, tuple[float, float], tuple[int, int]],
    ) -> np.ndarray:
        sc_i, bx_i, ratio, offset, ori_shape = args_tup
        props = extract_uni_proposals(
            scores=sc_i,
            bboxes=bx_i,
            iou_thr=iou_thr_nms,
            score_thr=0.0,
            pre_nms_topk=30000,
            max_dets=max_dets,
        )
        rescaled = rescale_bboxes(props["bboxes"], ratio, offset, ori_shape)
        return np.concatenate([rescaled, props["scores"][:, None]], axis=-1)

    def _flush_recall_batch(
        pool_ref: ThreadPoolExecutor,
        loaded_items: list[Any],
        n_valid: int,
        s_dev: jax.Array,
        b_dev: jax.Array,
    ) -> None:
        scores_host, boxes_host = jax.device_get((s_dev[:n_valid], b_dev[:n_valid]))
        post_args = [
            (
                np.asarray(scores_host[i]),
                np.asarray(boxes_host[i]),
                loaded_items[i][1],
                loaded_items[i][2],
                loaded_items[i][3],
            )
            for i in range(n_valid)
        ]
        all_props.extend(pool_ref.map(_post_one, post_args))

    t_start = time.perf_counter()
    compiled = False
    t_steady = t_start

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        pending: tuple[list[Any], int, jax.Array, jax.Array] | None = None
        for start in range(0, len(records), eff_bs):
            chunk = records[start : start + eff_bs]
            loaded = list(pool.map(_load_one, chunk))
            valid_n = len(loaded)
            if valid_n < eff_bs:
                loaded.extend([loaded[-1]] * (eff_bs - valid_n))
            batch_np = np.stack([it[0] for it in loaded], axis=0)

            scores_dev, boxes_dev, _ = forward_jit(jnp.asarray(batch_np, dtype=dtype))
            if pending is not None:
                _flush_recall_batch(pool, *pending)
                if not compiled:
                    compiled = True
                    t_steady = time.perf_counter()
            pending = (loaded, valid_n, scores_dev, boxes_dev)

        if pending is not None:
            _flush_recall_batch(pool, *pending)
            if not compiled:
                compiled = True
                t_steady = time.perf_counter()

    t_end = time.perf_counter()
    steady_imgs = max(1, len(records) - eff_bs) if len(records) > eff_bs else len(records)
    steady_dt = max(t_end - t_steady, 1e-6) if len(records) > eff_bs else max(t_end - t_start, 1e-6)

    res = eval_recalls(all_gts, all_props, proposal_nums=proposal_nums)
    res["fps"] = round(steady_imgs / steady_dt, 2)
    res["total_seconds"] = round(t_end - t_start, 2)
    return res
