"""Object Retrieval embedding extractor and Precision/Recall/F1 evaluator (COCO & LVIS 1,203).

Pure JAX + NumPy port of ``eval_retrieval/extract_embedding.py`` and
``eval_retrieval/retrieval_metric.py`` (stores pickle-free ``.npz`` archives with ``image_ids``,
``embeddings``, ``logit_scales``, ``biases``, and L2-normalized ``text_embedding``).
"""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.data.vocab import (
    COCO_CLASSES_EN,
    COCO_CLASSES_ZH,
    load_lvis_retrieval_canonical,
)
from wedetect_jax.models.wedetect import WeDetectProposalTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower, tokenize_xlmr_prompts
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil


def evaluate_retrieval_per_class(
    predictions: Mapping[str, Sequence[int]],
    gt_by_category: Mapping[str, set[int]],
) -> dict[str, Any]:
    """Compute per-class Precision, Recall, F1 and Macro averages matching ``retrieval_metric.py``."""
    per_class: dict[str, dict[str, float | int]] = {}
    for cat_name in sorted(gt_by_category.keys()):
        gt_set = gt_by_category[cat_name]
        if not gt_set:
            continue
        pred_set = set(predictions.get(cat_name, ()))
        tp = len(pred_set & gt_set)
        fp = len(pred_set - gt_set)
        fn = len(gt_set - pred_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        )
        per_class[cat_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": len(gt_set),
            "n_pred": len(pred_set),
        }

    if per_class:
        macro_p = float(np.mean([float(v["precision"]) for v in per_class.values()]))
        macro_r = float(np.mean([float(v["recall"]) for v in per_class.values()]))
        macro_f1 = float(np.mean([float(v["f1"]) for v in per_class.values()]))
    else:
        macro_p = macro_r = macro_f1 = 0.0

    return {
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "num_evaluated_classes": len(per_class),
        "per_class": per_class,
    }


def get_retrieval_vocab(
    dataset: Literal["coco", "lvis"],
) -> tuple[list[str], list[str]]:
    """Return ``(canonical_en_cat_names, zh_text_prompts)`` for COCO (80) or LVIS (1,203)."""
    if dataset == "coco":
        return list(COCO_CLASSES_EN), list(COCO_CLASSES_ZH)
    if dataset == "lvis":
        en_names, zh_prompts = load_lvis_retrieval_canonical()
        return list(en_names), list(zh_prompts)
    raise ValueError(f"Unsupported retrieval dataset: {dataset!r}")


def encode_retrieval_texts(
    text_model: XLMRobertaTextTower,
    prompts: Sequence[str],
    chunk_size: int = 80,
) -> np.ndarray:
    """Batch-encode text prompts into ``(K, 768)`` float32 L2-normalized embeddings."""
    encode_jit = jax.jit(lambda i, m: text_model(i, m, l2_normalize=True))
    chunks: list[np.ndarray] = []
    for start in range(0, len(prompts), chunk_size):
        batch_prompts = prompts[start : start + chunk_size]
        ids, mask = tokenize_xlmr_prompts(batch_prompts)
        feats = encode_jit(
            jnp.asarray(ids, dtype=jnp.int32),
            jnp.asarray(mask, dtype=jnp.int32),
        )
        chunks.append(np.asarray(feats, dtype=np.float32))
    return np.concatenate(chunks, axis=0)


def extract_proposal_embeddings_single(
    scores_nk: np.ndarray,
    boxes_n4: np.ndarray,
    embeds_nd: np.ndarray,
    level_logit_scales: np.ndarray,
    level_biases: np.ndarray,
    grid_sizes: tuple[int, int, int],
    *,
    max_proposals: int = 300,
    iou_thr: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select top-300 class-agnostic proposals and gather their visual embeddings + scale/bias."""
    obj_scores = np.max(scores_nk, axis=1, keepdims=True)
    nms = host_batched_nms(
        boxes_n4,
        obj_scores,
        iou_thr=iou_thr,
        score_thr=0.0,
        pre_nms_topk=30000,
        max_dets=max_proposals,
    )
    anchor_idx = nms["anchor_indices"]
    n0, n1, n2 = grid_sizes
    lvl_scale_all = np.concatenate(
        [
            np.full((n0,), float(level_logit_scales[0]), dtype=np.float32),
            np.full((n1,), float(level_logit_scales[1]), dtype=np.float32),
            np.full((n2,), float(level_logit_scales[2]), dtype=np.float32),
        ]
    )
    lvl_bias_all = np.concatenate(
        [
            np.full((n0,), float(level_biases[0]), dtype=np.float32),
            np.full((n1,), float(level_biases[1]), dtype=np.float32),
            np.full((n2,), float(level_biases[2]), dtype=np.float32),
        ]
    )
    return (
        embeds_nd[anchor_idx].astype(np.float32),
        lvl_scale_all[anchor_idx],
        lvl_bias_all[anchor_idx],
    )


def extract_retrieval_embeddings(
    proposal_model: WeDetectProposalTower,
    text_model: XLMRobertaTextTower,
    ann_file: str | Path,
    img_dir: str | Path,
    out_npz_path: str | Path,
    *,
    dataset: Literal["coco", "lvis"] = "coco",
    dtype: Any = jnp.float16,
    max_proposals: int = 300,
    num_images: int = 0,
) -> Path:
    """Extract proposal embeddings & text embeddings across COCO/LVIS into a ``.npz`` archive."""
    _, zh_prompts = get_retrieval_vocab(dataset)
    text_emb = encode_retrieval_texts(text_model, zh_prompts)

    with open(ann_file, encoding="utf-8") as fp:
        ann_data = json.load(fp)
    images = sorted(ann_data.get("images", []), key=lambda im: int(im["id"]))
    if num_images > 0:
        images = images[:num_images]

    img_size = proposal_model.cfg.img_size
    grid = (25600, 6400, 1600) if img_size == 1280 else (6400, 1600, 400)
    # Extract raw logit_scale (before exp) to match upstream `scale.exp()` in retrieval_metric.py
    logit_scales = np.array(
        [float(jax.device_get(c.logit_scale[...])) for c in proposal_model.bbox_head.cls_contrasts],
        dtype=np.float32,
    )
    biases = np.array(
        [float(jax.device_get(c.bias[...])) for c in proposal_model.bbox_head.cls_contrasts],
        dtype=np.float32,
    )
    forward_jit = jax.jit(lambda im: proposal_model(im))
    img_root = Path(img_dir)

    n_imgs = len(images)
    emb_dim = proposal_model.cfg.embed_dims
    all_ids = np.zeros((n_imgs,), dtype=np.int64)
    all_embs = np.zeros((n_imgs, max_proposals, emb_dim), dtype=np.float32)
    all_scales = np.zeros((n_imgs, max_proposals), dtype=np.float32)
    all_biases = np.zeros((n_imgs, max_proposals), dtype=np.float32)
    all_counts = np.zeros((n_imgs,), dtype=np.int32)

    for idx, im_info in enumerate(images):
        all_ids[idx] = int(im_info["id"])
        fname = im_info.get("file_name")
        if not fname and "coco_url" in im_info:
            parts = str(im_info["coco_url"]).split("/")
            cand = img_root / parts[-2] / parts[-1]
            fname = f"{parts[-2]}/{parts[-1]}" if cand.is_file() else parts[-1]
        with Image.open(img_root / str(fname)) as pil_im:
            rgb = pil_im.convert("RGB")
        img_nhwc, _, _, _ = letterbox_pil(rgb, (img_size, img_size))
        scores_dev, boxes_dev, embeds_dev = forward_jit(jnp.asarray(img_nhwc, dtype=dtype))
        embs_i, sc_i, bi_i = extract_proposal_embeddings_single(
            np.asarray(scores_dev[0]),
            np.asarray(boxes_dev[0]),
            np.asarray(embeds_dev[0]),
            logit_scales,
            biases,
            grid,
            max_proposals=max_proposals,
        )
        m = embs_i.shape[0]
        all_counts[idx] = m
        if m > 0:
            all_embs[idx, :m] = embs_i
            all_scales[idx, :m] = sc_i
            all_biases[idx, :m] = bi_i

    out = Path(out_npz_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        image_ids=all_ids,
        embeddings=all_embs,
        logit_scales=all_scales,
        biases=all_biases,
        counts=all_counts,
        text_embedding=text_emb,
    )
    return out


def load_gt_image_sets_by_category(
    ann_file: str | Path,
    evaluated_image_ids: set[int] | None = None,
) -> dict[str, set[int]]:
    """Build ``{canonical_cat_name: set_of_gt_image_ids}`` from COCO or LVIS JSON."""
    with open(ann_file, encoding="utf-8") as fp:
        data = json.load(fp)
    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
    gt_by_cat: dict[str, set[int]] = defaultdict(set)
    for ann in data.get("annotations", []):
        im_id = int(ann["image_id"])
        if evaluated_image_ids is not None and im_id not in evaluated_image_ids:
            continue
        cname = cat_id_to_name.get(int(ann["category_id"]))
        if cname is not None:
            gt_by_cat[cname].add(im_id)
    return dict(gt_by_cat)


def evaluate_retrieval_archive(
    archive_npz_path: str | Path,
    ann_file: str | Path,
    *,
    dataset: Literal["coco", "lvis"] = "coco",
    threshold: float = 0.3,
) -> dict[str, Any]:
    """Score extracted ``.npz`` proposal archive against text embeddings and compute P/R/F1."""
    en_classnames, _ = get_retrieval_vocab(dataset)
    arc = np.load(archive_npz_path)
    image_ids = arc["image_ids"]
    embeddings = arc["embeddings"]
    logit_scales = arc["logit_scales"]
    biases = arc["biases"]
    counts = arc["counts"]
    text_emb = arc["text_embedding"]  # (K, D)

    predictions: dict[str, list[int]] = {name: [] for name in en_classnames}
    eval_img_set = {int(x) for x in image_ids.tolist()}

    for i in range(image_ids.shape[0]):
        m = int(counts[i])
        if m <= 0:
            continue
        emb_i = embeddings[i, :m]  # (M, D)
        sc_i = np.exp(logit_scales[i, :m])[:, None]  # (M, 1)
        bi_i = biases[i, :m][:, None]  # (M, 1)
        raw_sim = emb_i @ text_emb.T  # (M, K)
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_sim * sc_i + bi_i, -60.0, 60.0)))
        max_probs = np.max(probs, axis=0)  # (K,)
        matched_cls = np.nonzero(max_probs > threshold)[0].tolist()
        im_id = int(image_ids[i])
        for cid in matched_cls:
            if cid < len(en_classnames):
                predictions[en_classnames[cid]].append(im_id)

    gt_by_cat = load_gt_image_sets_by_category(ann_file, evaluated_image_ids=eval_img_set)
    return evaluate_retrieval_per_class(predictions, gt_by_cat)
