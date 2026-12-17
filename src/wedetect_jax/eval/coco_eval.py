"""COCO val2017 mAP evaluator supporting JAX GPU, LiteRT, Direct PJRT, and horizontal-flip TTA."""

import contextlib
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from pycocotools.coco import COCO  # type: ignore[import-untyped]
from pycocotools.cocoeval import COCOeval  # type: ignore[import-untyped]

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


def xyxy_to_xywh_list(box_xyxy: Sequence[float] | np.ndarray) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def evaluate_coco_predictions(
    coco_gt: COCO | str | Path,
    detections_json: list[dict[str, Any]],
    *,
    quiet: bool = False,
) -> dict[str, float]:
    """Run ``pycocotools.cocoeval.COCOeval`` on COCO-format bbox dicts."""
    if isinstance(coco_gt, (str, Path)):
        with contextlib.redirect_stdout(io.StringIO() if quiet else None):  # type: ignore[arg-type]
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
        evaluated_img_ids = sorted({int(d["image_id"]) for d in detections_json})
        evaluator.params.imgIds = evaluated_img_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {name: float(evaluator.stats[i]) for i, name in enumerate(COCO_STAT_NAMES)}


def encode_coco_text_prompts(
    text_model: XLMRobertaTextTower,
    lang: Literal["zh", "en"] = "zh",
) -> jax.Array:
    """Encode the 80 canonical COCO prompts into ``(1, 80, 768)`` L2-normalized features."""
    key = "coco_zh" if lang == "zh" else "coco_en"
    class_texts = load_class_texts(key)
    prompts = [syns[0] for syns in class_texts]
    ids, mask = tokenize_xlmr_prompts(prompts)
    feats = jax.jit(lambda i, m: text_model(i, m, l2_normalize=True))(
        jnp.asarray(ids, dtype=jnp.int32),
        jnp.asarray(mask, dtype=jnp.int32),
    )
    return feats[None, :, :]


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
    num_images: int = 0,
    category_id_map: Mapping[int, int] | Sequence[int] | None = COCO_ID_MAP,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate ``WeDetectVisionTower`` on COCO ``val2017`` with optional horizontal-flip ``--tta``."""
    coco_gt = COCO(str(ann_file))
    img_ids = sorted(coco_gt.getImgIds())
    if num_images > 0:
        img_ids = img_ids[:num_images]

    img_size = vision_model.cfg.img_size
    txt_cast = txt_feats.astype(dtype)
    forward_jit = jax.jit(lambda im, tf: vision_model(im, tf, normalize_text=False))

    detections: list[dict[str, Any]] = []
    img_root = Path(img_dir)

    for img_id in img_ids:
        info = coco_gt.loadImgs([img_id])[0]
        img_path = img_root / info["file_name"]
        with Image.open(img_path) as raw_im:
            rgb_pil = raw_im.convert("RGB")
        orig_w, _orig_h = rgb_pil.size

        img_nhwc, ratio, offset, ori_shape = letterbox_pil(rgb_pil, (img_size, img_size))
        boxes_dev, scores_dev = forward_jit(jnp.asarray(img_nhwc, dtype=dtype), txt_cast)
        boxes_np = rescale_bboxes(np.asarray(boxes_dev[0]), ratio, offset, ori_shape)
        scores_np = np.asarray(scores_dev[0])

        if tta:
            flipped_pil = rgb_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            f_nhwc, f_ratio, f_offset, f_ori = letterbox_pil(flipped_pil, (img_size, img_size))
            fb_dev, fs_dev = forward_jit(jnp.asarray(f_nhwc, dtype=dtype), txt_cast)
            fb_np = rescale_bboxes(np.asarray(fb_dev[0]), f_ratio, f_offset, f_ori)
            # Unflip x coordinates in original image space
            fb_unflipped = fb_np.copy()
            fb_unflipped[:, 0] = float(orig_w) - fb_np[:, 2]
            fb_unflipped[:, 2] = float(orig_w) - fb_np[:, 0]
            boxes_np = np.concatenate([boxes_np, fb_unflipped], axis=0)
            scores_np = np.concatenate([scores_np, np.asarray(fs_dev[0])], axis=0)

        nms = host_batched_nms(
            boxes_np,
            scores_np,
            iou_thr=iou_thr,
            score_thr=score_thr,
            pre_nms_topk=30000,
            max_dets=max_dets,
        )
        for box, sc, lb in zip(nms["bboxes"], nms["scores"], nms["labels"], strict=True):
            lb_int = int(lb)
            cat_id = (
                category_id_map[lb_int]
                if (category_id_map is not None and lb_int < len(category_id_map))
                else (lb_int + 1)
            )
            detections.append(
                {
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": xyxy_to_xywh_list(box),
                    "score": float(sc),
                }
            )

    # Ensure every evaluated image is registered in COCOeval.params.imgIds even if 0 dets
    if detections:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            coco_dt = coco_gt.loadRes(detections)
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.imgIds = list(img_ids)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        print(buf.getvalue(), end="")
        metrics = {name: float(ev.stats[i]) for i, name in enumerate(COCO_STAT_NAMES)}
    else:
        metrics = {name: 0.0 for name in COCO_STAT_NAMES}
    return metrics, detections


def save_coco_detections_json(detections: list[dict[str, Any]], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(detections), encoding="utf-8")
    return p
