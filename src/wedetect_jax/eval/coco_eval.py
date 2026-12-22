"""COCO val2017 mAP evaluator supporting JAX GPU (batched), LiteRT, Direct PJRT, and horizontal-flip TTA."""

import contextlib
import io
import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from pycocotools.coco import COCO  # type: ignore[import-untyped]
else:
    COCO = Any

from wedetect_jax.data.vocab import COCO_ID_MAP, load_class_texts
from wedetect_jax.models.wedetect import WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower, tokenize_xlmr_prompts
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil, rescale_bboxes

COCO_STAT_NAMES: tuple[str, ...] = (
    "mAP",
    "mAP_50",
    "mAP_75",
    "mAP_s",
    "mAP_m",
    "mAP_l",
    "AR@1",
    "AR@10",
    "AR@100",
    "AR_s",
    "AR_m",
    "AR_l",
)


def xyxy_to_xywh_list(box_xyxy: Sequence[int | float] | np.ndarray) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def evaluate_coco_predictions(
    coco_gt: COCO | str | Path,
    detections_json: list[dict[str, Any]],
    *,
    quiet: bool = False,
    evaluated_img_ids: Sequence[int] | None = None,
) -> dict[str, float]:
    """Run ``pycocotools.cocoeval.COCOeval`` on COCO-format bbox dicts."""
    from pycocotools.coco import COCO  # type: ignore[import-untyped]
    from pycocotools.cocoeval import COCOeval  # type: ignore[import-untyped]

    if isinstance(coco_gt, (str, Path)):
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            gt = COCO(str(coco_gt))
    else:
        gt = coco_gt

    if not detections_json:
        return {k: 0.0 for k in COCO_STAT_NAMES}

    buf = io.StringIO()
    cm = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
    with cm:
        coco_dt = gt.loadRes(detections_json)
        evaluator = COCOeval(gt, coco_dt, "bbox")
        img_ids = (
            list(evaluated_img_ids)
            if evaluated_img_ids is not None
            else sorted({int(d["image_id"]) for d in detections_json})
        )
        evaluator.params.imgIds = img_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {name: float(evaluator.stats[i]) for i, name in enumerate(COCO_STAT_NAMES)}


def encode_custom_text_prompts(
    text_model: XLMRobertaTextTower,
    prompts: Sequence[str],
) -> jax.Array:
    """Encode arbitrary open-vocabulary class prompts into ``(1, K, 768)`` L2-normalized features."""
    ids, mask = tokenize_xlmr_prompts(list(prompts))
    feats = jax.jit(lambda i, m: text_model(i, m, l2_normalize=True))(
        jnp.asarray(ids, dtype=jnp.int32),
        jnp.asarray(mask, dtype=jnp.int32),
    )
    return feats[None, :, :]


def encode_coco_text_prompts(
    text_model: XLMRobertaTextTower,
    lang: Literal["zh", "en"] = "zh",
) -> jax.Array:
    """Encode the 80 canonical COCO prompts into ``(1, 80, 768)`` L2-normalized features."""
    key = "coco_zh" if lang == "zh" else "coco_en"
    class_texts = load_class_texts(key)
    prompts = [syns[0] for syns in class_texts]
    return encode_custom_text_prompts(text_model, prompts)


def run_coco_val_eval(
    vision_model: WeDetectVisionTower,
    txt_feats: jax.Array,
    ann_file: str | Path,
    img_dir: str | Path,
    *,
    dtype: Any = jnp.float16,
    score_thr: float = 0.001,
    iou_thr: float = 0.7,
    max_dets: int = 300,
    tta: bool = False,
    batch_size: int = 32,
    num_workers: int = 16,
    num_images: int = 0,
    category_id_map: Mapping[int, int] | Sequence[int] | None = COCO_ID_MAP,
    quiet: bool = False,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate ``WeDetectVisionTower`` on COCO-format datasets with batched GPU + multi-core CPU."""
    from pycocotools.coco import COCO  # type: ignore[import-untyped]
    from pycocotools.cocoeval import COCOeval  # type: ignore[import-untyped]

    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        coco_gt = COCO(str(ann_file))
    img_ids = sorted(coco_gt.getImgIds())
    if num_images > 0:
        img_ids = img_ids[:num_images]

    img_size = vision_model.cfg.img_size
    eff_bs = 1 if len(img_ids) <= 4 else min(batch_size, len(img_ids))
    txt_2d = (
        txt_feats[0].astype(dtype)
        if txt_feats.ndim == 3 and txt_feats.shape[0] == 1
        else txt_feats.astype(dtype)
    )
    forward_jit = jax.jit(lambda im, tf: vision_model(im, tf, normalize_text=False))

    detections: list[dict[str, Any]] = []
    img_root = Path(img_dir)

    def _load_one(
        img_id: int,
    ) -> tuple[
        int,
        int,
        np.ndarray,
        float,
        tuple[float, float],
        tuple[int, int],
        np.ndarray | None,
        float,
        tuple[float, float],
        tuple[int, int],
    ]:
        info = coco_gt.loadImgs([img_id])[0]
        img_path = img_root / info["file_name"]
        if not img_path.is_file():
            img_path = img_root / Path(info["file_name"]).name
        with Image.open(img_path) as raw_im:
            rgb_pil = raw_im.convert("RGB")
        orig_w, _orig_h = rgb_pil.size
        img_nhwc, ratio, offset, ori_shape = letterbox_pil(rgb_pil, (img_size, img_size))
        if not tta:
            return (
                img_id,
                orig_w,
                img_nhwc[0],
                ratio,
                offset,
                ori_shape,
                None,
                1.0,
                (0.0, 0.0),
                ori_shape,
            )
        flipped_pil = rgb_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        f_nhwc, f_ratio, f_offset, f_ori = letterbox_pil(flipped_pil, (img_size, img_size))
        return (
            img_id,
            orig_w,
            img_nhwc[0],
            ratio,
            offset,
            ori_shape,
            f_nhwc[0],
            f_ratio,
            f_offset,
            f_ori,
        )

    def _nms_one(
        item: tuple[
            int,
            int,
            np.ndarray,
            np.ndarray,
            float,
            tuple[float, float],
            tuple[int, int],
            np.ndarray | None,
            np.ndarray | None,
            float,
            tuple[float, float],
            tuple[int, int],
        ],
    ) -> list[dict[str, Any]]:
        (
            img_id,
            orig_w,
            raw_b,
            raw_s,
            ratio,
            offset,
            ori_shape,
            f_raw_b,
            f_raw_s,
            f_ratio,
            f_offset,
            f_ori,
        ) = item
        boxes_np = rescale_bboxes(raw_b, ratio, offset, ori_shape)
        scores_np = raw_s
        if f_raw_b is not None and f_raw_s is not None:
            fb_np = rescale_bboxes(f_raw_b, f_ratio, f_offset, f_ori)
            fb_unflipped = fb_np.copy()
            fb_unflipped[:, 0] = float(orig_w) - fb_np[:, 2]
            fb_unflipped[:, 2] = float(orig_w) - fb_np[:, 0]
            boxes_np = np.concatenate([boxes_np, fb_unflipped], axis=0)
            scores_np = np.concatenate([scores_np, f_raw_s], axis=0)

        nms = host_batched_nms(
            boxes_np,
            scores_np,
            iou_thr=iou_thr,
            score_thr=score_thr,
            pre_nms_topk=30000,
            max_dets=max_dets,
        )
        out_i: list[dict[str, Any]] = []
        for box, sc, lb in zip(nms["bboxes"], nms["scores"], nms["labels"], strict=True):
            lb_int = int(lb)
            cat_id = (
                category_id_map[lb_int]
                if (category_id_map is not None and lb_int < len(category_id_map))
                else (lb_int + 1)
            )
            out_i.append(
                {
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": xyxy_to_xywh_list(box),
                    "score": float(sc),
                }
            )
        return out_i

    def _flush_coco_batch(
        pool_ref: ThreadPoolExecutor,
        loaded_items: list[Any],
        n_valid: int,
        b_dev: jax.Array,
        s_dev: jax.Array,
        fb_dev: jax.Array | None,
        fs_dev: jax.Array | None,
    ) -> None:
        boxes_host, scores_host = jax.device_get((b_dev[:n_valid], s_dev[:n_valid]))
        f_boxes_host: np.ndarray | None = None
        f_scores_host: np.ndarray | None = None
        if fb_dev is not None and fs_dev is not None:
            f_boxes_host, f_scores_host = jax.device_get((fb_dev[:n_valid], fs_dev[:n_valid]))
        nms_args = [
            (
                loaded_items[i][0],
                loaded_items[i][1],
                np.asarray(boxes_host[i]),
                np.asarray(scores_host[i]),
                loaded_items[i][3],
                loaded_items[i][4],
                loaded_items[i][5],
                (np.asarray(f_boxes_host[i]) if f_boxes_host is not None else None),
                (np.asarray(f_scores_host[i]) if f_scores_host is not None else None),
                loaded_items[i][7],
                loaded_items[i][8],
                loaded_items[i][9],
            )
            for i in range(n_valid)
        ]
        for det_list in pool_ref.map(_nms_one, nms_args):
            detections.extend(det_list)

    t_start = time.perf_counter()
    compiled = False
    t_steady = t_start

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        pending: (
            tuple[list[Any], int, jax.Array, jax.Array, jax.Array | None, jax.Array | None] | None
        ) = None
        for start in range(0, len(img_ids), eff_bs):
            chunk_ids = img_ids[start : start + eff_bs]
            loaded = list(pool.map(_load_one, chunk_ids))
            valid_n = len(loaded)
            if valid_n < eff_bs:
                loaded.extend([loaded[-1]] * (eff_bs - valid_n))

            batch_np = np.stack([it[2] for it in loaded], axis=0)
            boxes_dev, scores_dev = forward_jit(jnp.asarray(batch_np, dtype=dtype), txt_2d)

            fb_dev: jax.Array | None = None
            fs_dev: jax.Array | None = None
            if tta:
                f_batch_np = np.stack([it[6] for it in loaded if it[6] is not None], axis=0)
                fb_dev, fs_dev = forward_jit(jnp.asarray(f_batch_np, dtype=dtype), txt_2d)

            if pending is not None:
                _flush_coco_batch(pool, *pending)
                if not compiled:
                    compiled = True
                    t_steady = time.perf_counter()

            pending = (loaded, valid_n, boxes_dev, scores_dev, fb_dev, fs_dev)

        if pending is not None:
            _flush_coco_batch(pool, *pending)
            if not compiled:
                compiled = True
                t_steady = time.perf_counter()

    t_end = time.perf_counter()
    steady_imgs = max(1, len(img_ids) - eff_bs) if len(img_ids) > eff_bs else len(img_ids)
    steady_dt = max(t_end - t_steady, 1e-6) if len(img_ids) > eff_bs else max(t_end - t_start, 1e-6)

    if detections:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            coco_dt = coco_gt.loadRes(detections)
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.imgIds = list(img_ids)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        if not quiet:
            print(buf.getvalue(), end="")
        metrics = {name: float(ev.stats[i]) for i, name in enumerate(COCO_STAT_NAMES)}
    else:
        metrics = {name: 0.0 for name in COCO_STAT_NAMES}
    metrics["fps"] = round(steady_imgs / steady_dt, 2)
    metrics["total_seconds"] = round(t_end - t_start, 2)
    return metrics, detections


def save_coco_detections_json(detections: list[dict[str, Any]], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(detections), encoding="utf-8")
    return p
