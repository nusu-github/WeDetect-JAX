"""Object Retrieval embedding extractor and Precision/Recall/F1 evaluator (COCO & LVIS 1,203).

Pure JAX + NumPy port of ``eval_retrieval/extract_embedding.py`` and
``eval_retrieval/retrieval_metric.py`` (stores pickle-free ``.npz`` archives with ``image_ids``,
``embeddings``, ``logit_scales``, ``biases``, and L2-normalized ``text_embedding``).
"""

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
    dev_chunks: list[jax.Array] = []
    for start in range(0, len(prompts), chunk_size):
        batch_prompts = list(prompts[start : start + chunk_size])
        pad_n = chunk_size - len(batch_prompts)
        padded = batch_prompts + [batch_prompts[0]] * pad_n if pad_n > 0 else batch_prompts
        ids, mask = tokenize_xlmr_prompts(padded)
        feats = encode_jit(
            jnp.asarray(ids, dtype=jnp.int32),
            jnp.asarray(mask, dtype=jnp.int32),
        )
        dev_chunks.append(feats[: len(batch_prompts)])
    return np.asarray(jax.device_get(jnp.concatenate(dev_chunks, axis=0)), dtype=np.float32)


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
    batch_size: int = 32,
    num_workers: int = 16,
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
    s0, s1, s2 = proposal_model.cfg.strides
    grid = ((img_size // s0) ** 2, (img_size // s1) ** 2, (img_size // s2) ** 2)
    logit_scales = np.array(
        [
            float(np.asarray(jax.device_get(c.logit_scale[...])).reshape(()))
            for c in proposal_model.bbox_head.cls_contrasts
        ],
        dtype=np.float32,
    )
    biases = np.array(
        [
            float(np.asarray(jax.device_get(c.bias[...])).reshape(()))
            for c in proposal_model.bbox_head.cls_contrasts
        ],
        dtype=np.float32,
    )
    eff_bs = 1 if len(images) <= 4 else min(batch_size, len(images))
    forward_jit = jax.jit(lambda im: proposal_model(im))
    img_root = Path(img_dir)

    n_imgs = len(images)
    emb_dim = proposal_model.cfg.embed_dims
    all_ids = np.zeros((n_imgs,), dtype=np.int64)
    all_embs = np.zeros((n_imgs, max_proposals, emb_dim), dtype=np.float32)
    all_scales = np.zeros((n_imgs, max_proposals), dtype=np.float32)
    all_biases = np.zeros((n_imgs, max_proposals), dtype=np.float32)
    all_counts = np.zeros((n_imgs,), dtype=np.int32)

    def _load_one(im_info: dict[str, Any]) -> tuple[int, np.ndarray]:
        fname = im_info.get("file_name")
        if not fname and "coco_url" in im_info:
            parts = str(im_info["coco_url"]).split("/")
            cand = img_root / parts[-2] / parts[-1]
            fname = f"{parts[-2]}/{parts[-1]}" if cand.is_file() else parts[-1]
        p = img_root / str(fname)
        if not p.is_file():
            alt = img_root / Path(str(fname)).name
            if alt.is_file():
                p = alt
        with Image.open(p) as pil_im:
            rgb = pil_im.convert("RGB")
        img_nhwc, _, _, _ = letterbox_pil(rgb, (img_size, img_size))
        return int(im_info["id"]), img_nhwc[0]

    def _gather_one(
        args_tup: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sc_i, bx_i, emb_i = args_tup
        return extract_proposal_embeddings_single(
            sc_i,
            bx_i,
            emb_i,
            logit_scales,
            biases,
            grid,
            max_proposals=max_proposals,
        )

    def _flush_retrieval_batch(
        pool_ref: ThreadPoolExecutor,
        batch_start: int,
        loaded_items: list[tuple[int, np.ndarray]],
        n_valid: int,
        s_dev: jax.Array,
        b_dev: jax.Array,
        e_dev: jax.Array,
    ) -> None:
        sc_host, bx_host, em_host = jax.device_get(
            (s_dev[:n_valid], b_dev[:n_valid], e_dev[:n_valid])
        )
        gathered = list(
            pool_ref.map(
                _gather_one,
                [
                    (np.asarray(sc_host[i]), np.asarray(bx_host[i]), np.asarray(em_host[i]))
                    for i in range(n_valid)
                ],
            )
        )
        for i, (embs_i, sc_i, bi_i) in enumerate(gathered):
            idx = batch_start + i
            all_ids[idx] = loaded_items[i][0]
            m = embs_i.shape[0]
            all_counts[idx] = m
            if m > 0:
                all_embs[idx, :m] = embs_i
                all_scales[idx, :m] = sc_i
                all_biases[idx, :m] = bi_i

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        pending: (
            tuple[int, list[tuple[int, np.ndarray]], int, jax.Array, jax.Array, jax.Array] | None
        ) = None
        for start in range(0, n_imgs, eff_bs):
            chunk = images[start : start + eff_bs]
            loaded = list(pool.map(_load_one, chunk))
            valid_n = len(loaded)
            if valid_n < eff_bs:
                loaded.extend([loaded[-1]] * (eff_bs - valid_n))
            batch_np = np.stack([it[1] for it in loaded], axis=0)

            scores_dev, boxes_dev, embeds_dev = forward_jit(jnp.asarray(batch_np, dtype=dtype))
            if pending is not None:
                _flush_retrieval_batch(pool, *pending)
            pending = (start, loaded, valid_n, scores_dev, boxes_dev, embeds_dev)

        if pending is not None:
            _flush_retrieval_batch(pool, *pending)

    dt = time.perf_counter() - t0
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
        extract_seconds=np.float32(dt),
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

    # Vectorized chunked matmul across images for instantaneous retrieval scoring on 1,203 classes
    n_imgs = image_ids.shape[0]
    for start in range(0, n_imgs, 256):
        end = min(n_imgs, start + 256)
        emb_b = embeddings[start:end]  # (B, M, D)
        sc_b = np.exp(logit_scales[start:end])[:, :, None]  # (B, M, 1)
        bi_b = biases[start:end][:, :, None]  # (B, M, 1)
        cnt_b = counts[start:end]  # (B,)
        valid_m = np.arange(emb_b.shape[1])[None, :] < cnt_b[:, None]  # (B, M)

        raw_sim = np.einsum("bmd,kd->bmk", emb_b, text_emb)  # (B, M, K)
        logits = np.clip(raw_sim * sc_b + bi_b, -60.0, 60.0)
        probs = np.where(valid_m[:, :, None], 1.0 / (1.0 + np.exp(-logits)), 0.0)
        max_probs = np.max(probs, axis=1)  # (B, K)

        rows, cols = np.nonzero(max_probs > threshold)
        for r_off, cid in zip(rows.tolist(), cols.tolist(), strict=True):
            if cid < len(en_classnames):
                predictions[en_classnames[cid]].append(int(image_ids[start + r_off]))

    gt_by_cat = load_gt_image_sets_by_category(ann_file, evaluated_image_ids=eval_img_set)
    return evaluate_retrieval_per_class(predictions, gt_by_cat)
