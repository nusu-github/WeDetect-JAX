"""Complete WeDetect-Ref grounding evaluation across all 7 upstream benchmarks.

Port of ``wedetect_ref/eval_grounding/`` (``eval.py``, ``grefcoco_metric.py``,
``dod_metric.py``, and ``recall_precision_densityf1.py``) with ViT + multi-scale RoI
visual caching so multi-query benchmarks (RefCOCO, COCO, ODinW, D3, HumanRef) execute
``encode_image_and_rois`` only ONCE per image!

Supported benchmarks:
  1. ``coco``: 80-class grounding via ``WeDetect-Ref`` -> ``COCOeval`` mAP
  2. ``refcoco``: RefCOCO / RefCOCO+ / RefCOCOg -> ``Precision@1``, ``Precision@5``, ``Precision@10``
  3. ``grefcoco``: Generalized Referring Expression -> ``F1_score`` (``Pr@(F1=1, IoU>=0.5)``), ``N_acc``, ``T_acc``
  4. ``d3``: Description Detection Dataset -> ``DODCocoMetric`` (``mAP``, ``mAP_short/mid/long/very_long``)
  5. ``humanref``: HumanRef -> ``DensityF1@50``, ``DensityF1_mean``, ``rejection_score``, NFD filename lookup
  6. ``odinw13`` & 7. ``odinw35``: Object Detection in the Wild multi-dataset macro ``mAP``
"""

import contextlib
import io
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from pycocotools.coco import COCO  # type: ignore[import-untyped]
else:
    COCO = Any

from wedetect_jax.data.vocab import COCO_CLASSES_EN, COCO_ID_MAP
from wedetect_jax.eval.coco_eval import evaluate_coco_predictions, xyxy_to_xywh_list
from wedetect_jax.eval.recall_eval import bbox_overlaps_np, eval_recalls
from wedetect_jax.models.qwen3_vl_preprocess import (
    PAD_TOKEN_ID,
    SEQ_BUCKETS,
    _select_bucket,
    prepare_ref_inputs,
)
from wedetect_jax.models.qwen3_vl_ref import WeDetectRefModel
from wedetect_jax.postprocess import host_batched_nms
from wedetect_jax.types import RefVisualCache
from wedetect_jax.vis import plot_bounding_boxes

ODINW13_NAMES: tuple[str, ...] = (
    "AerialMaritimeDrone_large",
    "Aquarium",
    "CottontailRabbits",
    "EgoHands_generic",
    "NorthAmericaMushrooms",
    "Packages",
    "PascalVOC",
    "pistols",
    "pothole",
    "Raccoon",
    "ShellfishOpenImages",
    "thermalDogsAndPeople",
    "VehiclesOpenImages",
)


# --------------------------------------------------------------------------- #
#  Benchmark Metric Calculators (RefCOCO, gRefCOCO, D3, HumanRef)             #
# --------------------------------------------------------------------------- #
def compute_refcoco_metrics(
    predictions: Sequence[dict[str, Any]],
    iou_thr: float = 0.5,
) -> dict[str, float]:
    """Compute ``P@1``, ``P@5``, ``P@10`` matching ``eval_refcoco`` in ``eval.py``."""
    if not predictions:
        return {"P@1": 0.0, "P@5": 0.0, "P@10": 0.0, "count": 0.0}

    hit1 = hit5 = hit10 = 0
    for item in predictions:
        gt = np.asarray(item["gt_bbox"], dtype=np.float32).reshape(1, 4)
        boxes = np.asarray(item["pred_bboxes"], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(item.get("pred_scores", np.ones((boxes.shape[0],))), dtype=np.float32)
        if boxes.shape[0] > 0:
            order = np.argsort(-scores)
            boxes = boxes[order]
            ious = bbox_overlaps_np(gt, boxes[:10])[0]
            if ious[:1].size > 0 and float(np.max(ious[:1])) >= iou_thr:
                hit1 += 1
            if ious[:5].size > 0 and float(np.max(ious[:5])) >= iou_thr:
                hit5 += 1
            if ious[:10].size > 0 and float(np.max(ious[:10])) >= iou_thr:
                hit10 += 1

    n = float(len(predictions))
    return {
        "P@1": hit1 / n,
        "P@5": hit5 / n,
        "P@10": hit10 / n,
        "count": n,
    }


def compute_grefcoco_metrics(
    predictions: Sequence[dict[str, Any]],
    *,
    iou_thr: float = 0.5,
    thresh_f1: float = 1.0,
) -> dict[str, float]:
    """Exact port of ``gRefCOCOMetric.compute_metrics`` (``F1_score``, ``T_acc``, ``N_acc``).

    Each item in ``predictions`` has:
      - ``pred_bboxes``: ``(P, 4)`` xyxy predicted boxes (after score filtering)
      - ``gt_bboxes``: ``(G, 4)`` xyxy target boxes (empty or ``no_target=True`` for empty-target samples)
      - ``no_target``: optional bool (``True`` when ``category_id == -1`` or ``G == 0``)
    """
    correct_image = 0
    num_image = 0
    nt = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}

    for res in predictions:
        pred_boxes = np.asarray(res["pred_bboxes"], dtype=np.float32).reshape(-1, 4)
        gt_boxes = np.asarray(res.get("gt_bboxes", []), dtype=np.float32).reshape(-1, 4)
        no_target = bool(res.get("no_target", gt_boxes.shape[0] == 0))

        num_pred = pred_boxes.shape[0]
        num_gt = gt_boxes.shape[0]

        if no_target:
            if num_pred >= 1:
                nt["FN"] += 1
                f1 = 0.0
            else:
                nt["TP"] += 1
                f1 = 1.0
        else:
            if num_pred >= 1:
                nt["TN"] += 1
            else:
                nt["FP"] += 1
            tp = 0
            if num_pred > 0 and num_gt > 0:
                iou = bbox_overlaps_np(pred_boxes, gt_boxes).copy()
                for _ in range(min(num_pred, num_gt)):
                    flat_idx = int(np.argmax(iou))
                    top_val = float(iou.reshape(-1)[flat_idx])
                    if top_val < iou_thr:
                        break
                    px = flat_idx // num_gt
                    gy = flat_idx % num_gt
                    tp += 1
                    iou[px, :] = 0.0
                    iou[:, gy] = 0.0
            fp = num_pred - tp
            fn = num_gt - tp
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / float(denom)) if denom > 0 else 0.0

        if f1 >= thresh_f1:
            correct_image += 1
        num_image += 1

    t_denom = nt["TN"] + nt["FP"]
    n_denom = nt["TP"] + nt["FN"]
    return {
        "F1_score": correct_image / float(max(num_image, 1)),
        "T_acc": (nt["TN"] / float(t_denom)) if t_denom > 0 else 0.0,
        "N_acc": (nt["TP"] / float(n_denom)) if n_denom > 0 else 0.0,
    }


def compute_d3_metrics(
    coco_gt: COCO | str | Path,
    detections_json: list[dict[str, Any]],
    *,
    quiet: bool = True,
    evaluated_img_ids: Sequence[int] | None = None,
) -> dict[str, float]:
    """Exact port of ``DODCocoMetric.compute_metrics`` including word-length mAP breakdown."""
    from pycocotools.coco import COCO  # type: ignore[import-untyped]
    from pycocotools.cocoeval import COCOeval  # type: ignore[import-untyped]

    gt = COCO(str(coco_gt)) if isinstance(coco_gt, (str, Path)) else coco_gt
    if not detections_json:
        return {
            "mAP": 0.0,
            "mAP_50": 0.0,
            "mAP_75": 0.0,
            "mAP_short": 0.0,
            "mAP_mid": 0.0,
            "mAP_long": 0.0,
            "mAP_very_long": 0.0,
        }

    buf = io.StringIO()
    cm = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
    with cm:
        dt = gt.loadRes(detections_json)
        ev = COCOeval(gt, dt, "bbox")
        if evaluated_img_ids is not None:
            ev.params.imgIds = list(evaluated_img_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    aps = ev.eval["precision"][:, :, :, 0, -1]  # (T, R, K)
    cat_ids = gt.getCatIds()
    cat_names = [c["name"] for c in gt.loadCats(cat_ids)]

    aps_lens: dict[int, list[float]] = defaultdict(list)
    counter_lens: dict[int, int] = defaultdict(int)
    for i, cname in enumerate(cat_names):
        ap_slice = aps[:, :, i]
        valid = ap_slice[ap_slice > -1]
        if valid.size == 0:
            continue
        ap_val = float(np.mean(valid))
        if not np.isnan(ap_val):
            wlen = len(cname.split(" "))
            aps_lens[wlen].append(ap_val)
            counter_lens[wlen] += 1

    max_len = max(counter_lens.keys(), default=10)

    def _bucket_mean(lo: int, hi_excl: int) -> float:
        cnt = sum(counter_lens[wl] for wl in range(max(1, lo), hi_excl))
        if cnt == 0:
            return 0.0
        tot = sum(sum(aps_lens[wl]) for wl in range(lo, hi_excl))
        return float(tot / cnt)

    return {
        "mAP": float(round(float(ev.stats[0]), 4)),
        "mAP_50": float(round(float(ev.stats[1]), 4)),
        "mAP_75": float(round(float(ev.stats[2]), 4)),
        "mAP_s": float(round(float(ev.stats[3]), 4)),
        "mAP_m": float(round(float(ev.stats[4]), 4)),
        "mAP_l": float(round(float(ev.stats[5]), 4)),
        "mAP_short": float(round(_bucket_mean(0, 4), 4)),
        "mAP_mid": float(round(_bucket_mean(4, 7), 4)),
        "mAP_long": float(round(_bucket_mean(7, 10), 4)),
        "mAP_very_long": float(round(_bucket_mean(10, max_len + 1), 4)),
    }


def calculate_density_f1(
    precision: float,
    recall: float,
    gt_count: int,
    pred_count: int,
    total_persons: int,
) -> float:
    """Exact port of ``calculate_density_f1`` in ``recall_precision_densityf1.py``."""
    if precision + recall <= 0.0:
        return 0.0
    std_f1 = 2.0 * (precision * recall) / (precision + recall)
    gt_ratio = gt_count / float(total_persons) if total_persons > 0 else 0.0
    pred_ratio = pred_count / float(total_persons) if total_persons > 0 else 0.0
    penalty = min(1.0, gt_ratio / pred_ratio) if pred_ratio > 0.0 else 0.0
    return float(std_f1 * penalty)


def _humanref_match_single(
    gt_boxes: Sequence[Sequence[int | float]],
    pred_boxes: Sequence[Sequence[int | float]],
    iou_threshold: float,
) -> tuple[float, float]:
    if len(gt_boxes) == 0:
        return (1.0, 1.0) if len(pred_boxes) == 0 else (1.0, 0.0)
    if len(pred_boxes) == 0:
        return 0.0, 0.0
    gt_arr = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    pr_arr = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    ious = bbox_overlaps_np(gt_arr, pr_arr)

    matches = 0
    used_preds: set[int] = set()
    for g_idx in range(gt_arr.shape[0]):
        best_iou = 0.0
        best_p = -1
        for p_idx in range(pr_arr.shape[0]):
            if p_idx in used_preds:
                continue
            val = float(ious[g_idx, p_idx])
            if val > best_iou and val >= iou_threshold:
                best_iou = val
                best_p = p_idx
        if best_p != -1:
            matches += 1
            used_preds.add(best_p)
    return matches / float(len(gt_arr)), matches / float(len(pr_arr))


def compute_humanref_metrics(
    gt_data: Sequence[Mapping[str, Any]],
    pred_lookup: Mapping[Any, Sequence[Sequence[int | float]]],
) -> dict[str, Any]:
    """Exact port of HumanRef ``evaluate_dataset`` (DensityF1@50, DensityF1_mean, rejection)."""
    domain_metrics: dict[str, list[tuple[float, ...]]] = defaultdict(list)
    rejection_total = 0
    rejection_correct = 0
    all_tuples: list[tuple[float, ...]] = []

    for gt_item in gt_data:
        item_id = gt_item["id"]
        preds = list(pred_lookup.get(item_id, ()))
        domain = str(gt_item.get("domain", "default"))
        if domain == "rejection":
            rejection_total += 1
            if len(preds) == 0:
                rejection_correct += 1
            continue

        gt_boxes = list(gt_item.get("answer_boxes", ()))
        total_persons = len(gt_item.get("candidate_boxes", gt_boxes))
        recalls: list[float] = []
        precisions: list[float] = []
        df1s: list[float] = []
        for thr in np.arange(0.5, 1.0, 0.05):
            r, p = _humanref_match_single(gt_boxes, preds, float(thr))
            recalls.append(r)
            precisions.append(p)
            df1s.append(calculate_density_f1(p, r, len(gt_boxes), len(preds), total_persons))

        tup = (
            recalls[0],
            precisions[0],
            float(np.mean(recalls)),
            float(np.mean(precisions)),
            df1s[0],
            float(np.mean(df1s)),
        )
        domain_metrics[domain].append(tup)
        all_tuples.append(tup)

    def _agg(rows: Sequence[tuple[float, ...]]) -> dict[str, float]:
        if not rows:
            return {
                "recall_50": 0.0,
                "precision_50": 0.0,
                "recall_mean": 0.0,
                "precision_mean": 0.0,
                "density_f1_50": 0.0,
                "density_f1_mean": 0.0,
            }
        arr = np.asarray(rows, dtype=np.float64)
        return {
            "recall_50": float(np.mean(arr[:, 0])),
            "precision_50": float(np.mean(arr[:, 1])),
            "recall_mean": float(np.mean(arr[:, 2])),
            "precision_mean": float(np.mean(arr[:, 3])),
            "density_f1_50": float(np.mean(arr[:, 4])),
            "density_f1_mean": float(np.mean(arr[:, 5])),
        }

    rej_acc = (rejection_correct / float(rejection_total)) if rejection_total > 0 else 0.0
    return {
        "overall": _agg(all_tuples),
        "per_domain": {dom: _agg(rows) for dom, rows in domain_metrics.items()},
        "rejection_correct": rejection_correct,
        "rejection_total": rejection_total,
        "rejection_acc": rej_acc,
        "rejection_score": rej_acc,
    }


@lru_cache(maxsize=16)
def _build_unicode_dir_index(dir_str: str) -> dict[str, Path]:
    """Index a directory by NFC name AND CP437->UTF-8 NFC name (handles Linux zipfile extraction)."""
    base = Path(dir_str)
    idx: dict[str, Path] = {}
    if not base.is_dir():
        return idx
    for p in base.iterdir():
        idx[p.name] = p
        idx[unicodedata.normalize("NFC", p.name)] = p
        try:
            redecoded = p.name.encode("cp437").decode("utf-8")
            idx[unicodedata.normalize("NFC", redecoded)] = p
        except Exception:
            pass
    return idx


def resolve_nfd_image_path(img_dir: str | Path, file_name: str) -> Path:
    """Resolve macOS/Unicode NFD/NFC and zipfile CP437->UTF-8 filenames (used by HumanRef)."""
    root = Path(img_dir)
    roots = [root, root / "images"] if (root / "images").is_dir() else [root]
    nfc_key = unicodedata.normalize("NFC", file_name)
    for base in roots:
        direct = base / file_name
        if direct.is_file():
            return direct
        idx = _build_unicode_dir_index(str(base.resolve()))
        if file_name in idx:
            return idx[file_name]
        if nfc_key in idx:
            return idx[nfc_key]
    return root / file_name


def parse_refcoco_record(item: Mapping[str, Any]) -> tuple[str, list[str], np.ndarray]:
    """Parse an entry from ``fushh7/eval_refcoco`` or generic RefCOCO JSON.

    Returns ``(image_rel_path, expressions_list, gt_bboxes_xyxy)``.
    """
    im_rel = str(item["image"])
    if (
        "conversations" in item
        and isinstance(item["conversations"], list)
        and len(item["conversations"]) >= 2
    ):
        exprs = [str(item["conversations"][1]["value"])]
    elif "expressions" in item:
        raw_e = item["expressions"]
        exprs = [str(e) for e in raw_e] if isinstance(raw_e, list) else [str(raw_e)]
    else:
        exprs = [str(item.get("sentence", item.get("query", "")))]

    if "bounding_boxes" in item:
        gt_b = np.asarray(item["bounding_boxes"], dtype=np.float32).reshape(-1, 4)
    else:
        raw_gt = item.get("bbox", item.get("gt_bbox", []))
        gt_b = np.asarray(raw_gt, dtype=np.float32).reshape(-1, 4)
    return im_rel, exprs, gt_b


def lookup_and_clip_proposals(
    proposals_map: Mapping[Any, Any],
    lookup_keys: Sequence[Any],
    ori_wh: tuple[int, int] | None = None,
    *,
    max_proposals: int = 100,
    is_humanref: bool = False,
) -> np.ndarray:
    """Extract ``(P, 4)`` xyxy boxes from ``proposals_map`` (handles ``[boxes, scores]`` 2-tuples)."""
    raw: Any = None
    for k in lookup_keys:
        if k in proposals_map:
            raw = proposals_map[k]
            break
    if raw is None:
        return np.zeros((0, 4), dtype=np.float32)

    # Upstream eval.py: `if len(self.proposals[ann['image']]) == 2 and self.dataset != 'humanref':`
    if (
        not is_humanref
        and isinstance(raw, (list, tuple))
        and len(raw) == 2
        and isinstance(raw[0], (list, tuple))
        and (len(raw[0]) == 0 or isinstance(raw[0][0], (list, tuple)))
        and (len(raw[1]) == 0 or isinstance(raw[1][0], (int, float)))
    ):
        boxes_src = raw[0]
    else:
        boxes_src = raw

    arr = np.asarray(boxes_src, dtype=np.float32).reshape(-1, 4)
    if max_proposals > 0 and arr.shape[0] > max_proposals:
        arr = arr[:max_proposals]
    if ori_wh is not None and arr.shape[0] > 0:
        w, h = float(ori_wh[0]), float(ori_wh[1])
        arr = arr.copy()
        arr[:, 0::2] = np.clip(arr[:, 0::2], 0.0, w)
        arr[:, 1::2] = np.clip(arr[:, 1::2], 0.0, h)
    return arr


QUERY_BATCH_BUCKETS: tuple[int, ...] = (1, 4, 8, 16, 32)
IMG_TOKEN_BUCKETS: tuple[int, ...] = (512, 1536, 4096)


def _select_query_batch_bucket(n: int) -> int:
    for b in QUERY_BATCH_BUCKETS:
        if b >= n:
            return b
    return QUERY_BATCH_BUCKETS[-1]


def _ensure_dummy_img_sink_slot(prep: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Ensure ``prep`` has at least 1 masked dummy token slot strictly between ``valid_seq_len - 1``
    and dummy ``object_token_indices``, returning ``(prep, sink_slot_idx)``."""
    valid_len = int(prep["valid_seq_len"])
    s_pad = int(prep["input_ids"].shape[1])
    r_pad = int(prep["object_token_indices"].shape[0])
    n_valid_p = int(prep["num_valid_proposals"])
    num_dummy_obj = r_pad - n_valid_p
    min_needed = valid_len + num_dummy_obj + 1

    if s_pad >= min_needed:
        return prep, valid_len

    new_s = _select_bucket(min_needed, SEQ_BUCKETS, align=128)
    extra = new_s - s_pad
    out = dict(prep)
    out["input_ids"] = np.pad(prep["input_ids"], ((0, 0), (0, extra)), constant_values=PAD_TOKEN_ID)
    out["attention_mask"] = np.pad(
        prep["attention_mask"], ((0, 0), (0, extra)), constant_values=False
    )
    out["text_pos_ids"] = np.pad(
        prep["text_pos_ids"], ((0, 0), (0, 0), (0, extra)), constant_values=0
    )
    if num_dummy_obj > 0:
        obj_idx = prep["object_token_indices"].copy()
        obj_idx[n_valid_p:] = np.arange(new_s - num_dummy_obj, new_s, dtype=np.int32)
        out["object_token_indices"] = obj_idx
    return out, valid_len


# --------------------------------------------------------------------------- #
#  ViT + Multi-Scale RoI Cached Multi-Query Scorer                            #
# --------------------------------------------------------------------------- #
class CachedRefGrounder:
    """JIT-compiled ``WeDetectRefModel`` runner caching ``encode_image_and_rois`` per image."""

    def __init__(
        self,
        model: WeDetectRefModel,
        *,
        pad_proposals_to: int | Literal["auto"] = "auto",
        pad_seq_to: int | Literal["auto"] = "auto",
    ):
        self.model = model
        self.pad_proposals_to = pad_proposals_to
        self.pad_seq_to = pad_seq_to
        self._graphdef, self._state = nnx.split(model)
        self._encode_fns: dict[tuple[int, int], Any] = {}

        @jax.jit
        def _score_batch_fn(
            st: Any,
            vcache: RefVisualCache,
            input_ids: jax.Array,
            text_pos_ids: jax.Array,
            image_token_indices: jax.Array,
            object_token_indices: jax.Array,
            attention_mask: jax.Array,
        ) -> jax.Array:
            m = nnx.merge(self._graphdef, st)
            return m.score_proposals_batch_from_cached(
                vcache,
                input_ids=input_ids,
                text_pos_ids=text_pos_ids,
                image_token_indices=image_token_indices,
                object_token_indices=object_token_indices,
                attention_mask=attention_mask,
                return_logits=False,
            )

        self._score_batch_fn = _score_batch_fn

    def _get_encode_fn(self, grid_hm: int, grid_wm: int) -> Any:
        key = (grid_hm, grid_wm)
        if key not in self._encode_fns:

            @jax.jit
            def _enc(
                st: Any,
                pv: jax.Array,
                ii: jax.Array,
                iw: jax.Array,
                vp: jax.Array,
                bxs: jax.Array,
                owh: jax.Array,
                pvalid: jax.Array,
            ) -> RefVisualCache:
                m = nnx.merge(self._graphdef, st)
                return m.encode_image_and_rois(
                    pv,
                    ii,
                    iw,
                    vp,
                    bxs,
                    owh,
                    grid_hm=grid_hm,
                    grid_wm=grid_wm,
                    proposal_valid_mask=pvalid,
                )

            self._encode_fns[key] = _enc
        return self._encode_fns[key]

    def score_queries_on_image(
        self,
        image: Image.Image | str | Path,
        proposals_xyxy: np.ndarray,
        queries: Sequence[str],
        *,
        captions: Sequence[str | None] | None = None,
    ) -> list[np.ndarray]:
        """Encode ``image`` + ``proposals_xyxy`` ONCE and batch-score all ``queries`` on GPU."""
        if not queries:
            return []
        props = np.asarray(proposals_xyxy, dtype=np.float32).reshape(-1, 4)
        n_valid = props.shape[0]

        first = prepare_ref_inputs(
            image=image,
            proposals_xyxy=props,
            query=queries[0],
            caption=(captions[0] if captions else None),
            mode="referring",
            pad_proposals_to=self.pad_proposals_to,
            pad_seq_to=self.pad_seq_to,
        )
        grid_hm = int(first["grid_hm"])
        grid_wm = int(first["grid_wm"])
        r_pad = int(first["bboxes"].shape[0])
        enc_fn = self._get_encode_fn(grid_hm, grid_wm)
        vcache = enc_fn(
            self._state,
            jnp.asarray(first["pixel_values"]),
            jnp.asarray(first["interp_indices"]),
            jnp.asarray(first["interp_weights"]),
            jnp.asarray(first["vision_pos_ids"]),
            jnp.asarray(first["bboxes"]),
            jnp.asarray(first["ori_wh"]),
            jnp.asarray(first["proposal_valid_mask"]),
        )

        # Pad vcache.img_tokens & deepstack_embeds to a static IMG_TOKEN_BUCKETS size so
        # _score_batch_fn compiles at most ~6 LLM executables across the entire dataset
        # instead of recompiling for every distinct (grid_hm * grid_wm) image aspect ratio!
        n_img_real = int(vcache.img_tokens.shape[0])
        n_img_bucket = _select_bucket(max(1, n_img_real), IMG_TOKEN_BUCKETS, align=512)
        pad_img = n_img_bucket - n_img_real
        if pad_img > 0:
            vcache = RefVisualCache(
                img_tokens=jnp.pad(vcache.img_tokens, ((0, pad_img), (0, 0))),
                deepstack_embeds=tuple(
                    jnp.pad(ds, ((0, pad_img), (0, 0))) for ds in vcache.deepstack_embeds
                ),
                obj_tokens=vcache.obj_tokens,
                proposal_valid_mask=vcache.proposal_valid_mask,
            )

        pv_np = first["pixel_values"]
        thw_tuple = tuple(int(x) for x in first["image_grid_thw"].tolist())
        ori_tuple = (int(first["ori_wh"][0]), int(first["ori_wh"][1]))

        raw_preps: list[dict[str, Any]] = [first]
        for idx in range(1, len(queries)):
            raw_preps.append(
                prepare_ref_inputs(
                    pixel_values=pv_np,
                    grid_thw=thw_tuple,  # type: ignore[arg-type]
                    ori_wh=ori_tuple,
                    proposals_xyxy=props,
                    query=queries[idx],
                    caption=(captions[idx] if captions else None),
                    mode="referring",
                    pad_proposals_to=r_pad,
                    pad_seq_to=self.pad_seq_to,
                )
            )

        preps: list[dict[str, Any]] = []
        for rp in raw_preps:
            if pad_img > 0:
                rp_safe, sink_slot = _ensure_dummy_img_sink_slot(rp)
                rp_safe = dict(rp_safe)
                rp_safe["image_token_indices"] = np.pad(
                    rp["image_token_indices"], (0, pad_img), constant_values=sink_slot
                )
                preps.append(rp_safe)
            else:
                preps.append(rp)

        # Group queries by their static S_pad bucket so each group stacks with zero re-tokenization!
        results: list[np.ndarray | None] = [None] * len(queries)
        by_spad: dict[int, list[int]] = defaultdict(list)
        for q_idx, pr in enumerate(preps):
            by_spad[int(pr["input_ids"].shape[1])].append(q_idx)

        max_b = QUERY_BATCH_BUCKETS[-1]
        for _s_pad, q_indices in by_spad.items():
            for c_start in range(0, len(q_indices), max_b):
                chunk_q = q_indices[c_start : c_start + max_b]
                b_valid = len(chunk_q)
                b_bucket = _select_query_batch_bucket(b_valid)
                padded_q = chunk_q + [chunk_q[-1]] * (b_bucket - b_valid)

                ids_b = np.concatenate([preps[i]["input_ids"] for i in padded_q], axis=0)  # (B, S)
                pos_b = np.concatenate(
                    [preps[i]["text_pos_ids"] for i in padded_q], axis=1
                )  # (3, B, S)
                img_idx_b = np.stack(
                    [preps[i]["image_token_indices"] for i in padded_q], axis=0
                )  # (B, N_img)
                obj_idx_b = np.stack(
                    [preps[i]["object_token_indices"] for i in padded_q], axis=0
                )  # (B, R)
                mask_b = np.concatenate(
                    [preps[i]["attention_mask"] for i in padded_q], axis=0
                )  # (B, S)

                sc_batch = self._score_batch_fn(
                    self._state,
                    vcache,
                    jnp.asarray(ids_b),
                    jnp.asarray(pos_b),
                    jnp.asarray(img_idx_b),
                    jnp.asarray(obj_idx_b),
                    jnp.asarray(mask_b),
                )
                sc_np = np.asarray(jax.device_get(sc_batch), dtype=np.float32)
                for row_i, orig_q_idx in enumerate(chunk_q):
                    results[orig_q_idx] = sc_np[row_i, :n_valid]

        return [r if r is not None else np.zeros((n_valid,), dtype=np.float32) for r in results]


def postprocess_multiquery_grounding(
    proposals_xyxy: np.ndarray,
    per_query_scores: Sequence[np.ndarray],
    *,
    single_box: bool = False,
    apply_nms: bool = False,
    nms_iou_thr: float = 0.7,
    score_thre: float = -1.0,
    num_select: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Post-process multi-query proposal scores identically to ``eval.py:1587-1624``."""
    props = np.asarray(proposals_xyxy, dtype=np.float32).reshape(-1, 4)
    if props.shape[0] == 0 or not per_query_scores:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    score_mat = np.stack(
        [np.asarray(s, dtype=np.float32) for s in per_query_scores], axis=1
    )  # (R, Q)
    if single_box:
        best_labels = np.argmax(score_mat, axis=1).astype(np.int32)
        best_scores = score_mat[np.arange(props.shape[0]), best_labels]
        boxes, scores, labels = props, best_scores, best_labels
        if apply_nms:
            one_hot_scores = np.full_like(score_mat, -np.inf)
            one_hot_scores[np.arange(props.shape[0]), labels] = scores
            nms = host_batched_nms(
                boxes,
                one_hot_scores,
                iou_thr=nms_iou_thr,
                score_thr=-1.0,
                pre_nms_topk=max(1000, boxes.shape[0]),
                max_dets=max(num_select, boxes.shape[0]),
            )
            boxes, scores, labels = nms["bboxes"], nms["scores"], nms["labels"]
        if score_thre > 0.0:
            keep = scores > score_thre
            return boxes[keep], scores[keep], labels[keep]
        return boxes, scores, labels

    # Multi-label expansion across Q queries
    r, q = score_mat.shape
    flat_scores = score_mat.reshape(-1)
    rep_boxes = np.repeat(props, q, axis=0)
    rep_labels = np.tile(np.arange(q, dtype=np.int32), r)

    if flat_scores.shape[0] > 1000:
        top1k = np.argsort(-flat_scores)[:1000]
        flat_scores = flat_scores[top1k]
        rep_boxes = rep_boxes[top1k]
        rep_labels = rep_labels[top1k]

    if apply_nms and rep_boxes.shape[0] > 0:
        # Per-class exact NMS via host_batched_nms on unique rows
        keep_indices: list[int] = []
        for cls_id in np.unique(rep_labels).tolist():
            cls_mask = np.nonzero(rep_labels == cls_id)[0]
            nms_c = host_batched_nms(
                rep_boxes[cls_mask],
                flat_scores[cls_mask][:, None],
                iou_thr=nms_iou_thr,
                score_thr=-1.0,
                pre_nms_topk=len(cls_mask),
                max_dets=len(cls_mask),
            )
            keep_indices.extend(cls_mask[nms_c["anchor_indices"]].tolist())
        keep_arr = np.array(
            sorted(keep_indices, key=lambda idx: -float(flat_scores[idx])), dtype=np.int32
        )
        rep_boxes = rep_boxes[keep_arr]
        flat_scores = flat_scores[keep_arr]
        rep_labels = rep_labels[keep_arr]

    if score_thre > 0.0:
        mask = flat_scores > score_thre
        return rep_boxes[mask], flat_scores[mask], rep_labels[mask]

    k = min(num_select, int(flat_scores.shape[0]))
    order = np.argsort(-flat_scores)[:k]
    return rep_boxes[order], flat_scores[order], rep_labels[order]


def evaluate_coco_style_grounding(
    grounder: CachedRefGrounder,
    ann_file: str | Path,
    img_dir: str | Path,
    proposals_by_img: Mapping[Any, Sequence[Sequence[int | float]]],
    *,
    class_names: Sequence[str] | None = None,
    category_id_map: Mapping[int, int] | Sequence[int] | None = None,
    single_box: bool = False,
    apply_nms: bool = False,
    score_thre: float = -1.0,
    num_select: int = 300,
    num_images: int = 0,
    is_d3: bool = False,
    visualize_dir: str | Path | None = None,
) -> dict[str, float]:
    """Run ``WeDetect-Ref`` grounding on COCO, ODinW, or D3 COCO-format JSON datasets."""
    from pycocotools.coco import COCO  # type: ignore[import-untyped]

    coco_gt = COCO(str(ann_file))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cats_sorted = sorted(cats, key=lambda c: c["id"])
    queries = list(class_names) if class_names is not None else [c["name"] for c in cats_sorted]
    if isinstance(category_id_map, Mapping):
        cat_ids = [category_id_map[i] for i in range(len(category_id_map))]
    elif category_id_map is not None:
        cat_ids = list(category_id_map)
    else:
        cat_ids = [c["id"] for c in cats_sorted]

    img_ids = sorted(coco_gt.getImgIds())
    if num_images > 0:
        img_ids = img_ids[:num_images]
    img_root = Path(img_dir)
    vis_root = Path(visualize_dir) if visualize_dir is not None else None
    if vis_root is not None:
        vis_root.mkdir(parents=True, exist_ok=True)

    detections: list[dict[str, Any]] = []
    for vis_i, img_id in enumerate(img_ids):
        im_info = coco_gt.loadImgs([img_id])[0]
        fname = im_info["file_name"]
        img_path = img_root / fname
        with Image.open(img_path) as _pil_im:
            ori_wh = _pil_im.size
        props = lookup_and_clip_proposals(
            proposals_by_img,
            [img_id, str(img_id), fname, f"data/coco2014/{fname}"],
            ori_wh=ori_wh,
            max_proposals=100,
        )

        if is_d3:
            # In D3 each image only evaluates the sentence category_ids associated with that image
            ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
            anns = coco_gt.loadAnns(ann_ids)
            img_cat_ids = sorted({a["category_id"] for a in anns})
            if not img_cat_ids:
                img_cat_ids = cat_ids
            cat_name_lookup = {c["id"]: c["name"] for c in cats_sorted}
            cur_queries = [cat_name_lookup[cid] for cid in img_cat_ids]
            cur_cat_ids = img_cat_ids
        else:
            cur_queries = queries
            cur_cat_ids = cat_ids

        per_q_scores = grounder.score_queries_on_image(img_path, props, cur_queries)
        p_boxes, p_scores, p_labels = postprocess_multiquery_grounding(
            props,
            per_q_scores,
            single_box=single_box,
            apply_nms=apply_nms,
            score_thre=score_thre,
            num_select=num_select,
        )

        for box, sc, lb in zip(p_boxes, p_scores, p_labels, strict=True):
            detections.append(
                {
                    "image_id": img_id,
                    "category_id": cur_cat_ids[int(lb)],
                    "bbox": xyxy_to_xywh_list(box),
                    "score": float(sc),
                }
            )

        if vis_root is not None and vis_i < 10 and p_boxes.shape[0] > 0:
            top_n = min(20, p_boxes.shape[0])
            lbls = [cur_queries[int(lbl)] for lbl in p_labels[:top_n]]
            vis_im = plot_bounding_boxes(
                img_path, p_boxes[:top_n], labels=lbls, scores=p_scores[:top_n]
            )
            vis_im.save(vis_root / f"{vis_i}_pred.png")

    if is_d3:
        return compute_d3_metrics(coco_gt, detections, quiet=False, evaluated_img_ids=img_ids)
    return evaluate_coco_predictions(coco_gt, detections, quiet=False, evaluated_img_ids=img_ids)


__all__ = [
    "COCO_CLASSES_EN",
    "COCO_ID_MAP",
    "ODINW13_NAMES",
    "CachedRefGrounder",
    "calculate_density_f1",
    "compute_d3_metrics",
    "compute_grefcoco_metrics",
    "compute_humanref_metrics",
    "compute_refcoco_metrics",
    "eval_recalls",
    "evaluate_coco_style_grounding",
    "lookup_and_clip_proposals",
    "parse_refcoco_record",
    "postprocess_multiquery_grounding",
    "resolve_nfd_image_path",
]
