"""Grain RandomAccessDataSource implementations for COCO detection, referring, and synthetic data.

All filesystem and object-store paths use ``etils.epath.Path`` so local directories and cloud URIs
(e.g., ``gs://bucket/...``) work uniformly. Every source is deterministic, thread-safe, and
picklable for Grain multiprocessing and checkpointing.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import grain
import numpy as np
from etils import epath
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _normalize_path(raw: epath.PathLike) -> epath.Path:
    """Convert ``raw`` to ``etils.epath.Path``, resolving local filesystem paths only."""
    path = epath.Path(raw)
    if "://" in str(path):
        return path
    return path.resolve()


class CocoDetectionDataSource(grain.sources.RandomAccessDataSource[dict[str, Any]]):
    """Random-access Grain source reading COCO JSON detection annotations and RGB images.

    Supports both standard single-label COCO annotations and WeDetect-style multi-granularity
    candidate labels per object (read from optional ``"candidate_labels"`` or
    ``"candidate_category_ids"`` fields on each annotation).

    Each record returned by ``__getitem__`` contains:
    - ``"image"``: ``uint8`` RGB array of shape ``(H, W, 3)``
    - ``"gt_bboxes"``: ``float32`` ``xyxy`` boxes of shape ``(M, 4)``
    - ``"gt_labels"``: ``int32`` contiguous class IDs in ``[0, num_classes)`` of shape ``(M,)``
    - ``"candidate_labels"``: ``list[list[int]]`` of length ``M`` (multi-granularity label IDs)
    - ``"image_id"``: integer COCO image ID

    Args:
        image_dir: Directory (local path or cloud URI) containing image files.
        ann_file: Path to COCO-format JSON annotation file.
        filter_empty_gt: When ``True``, skip images that have zero valid annotations.
        class_texts: Optional per-class synonym lists (length ``num_classes``) stored for text
            prompt encoding.
    """

    def __init__(
        self,
        image_dir: epath.PathLike,
        ann_file: epath.PathLike,
        *,
        filter_empty_gt: bool = False,
        class_texts: Sequence[Sequence[str]] | None = None,
    ) -> None:
        self._image_dir = _normalize_path(image_dir)
        self._ann_file = _normalize_path(ann_file)
        if not self._image_dir.exists():
            msg = f"Image directory does not exist: {self._image_dir}"
            raise FileNotFoundError(msg)
        if not self._ann_file.exists():
            msg = f"Annotation file does not exist: {self._ann_file}"
            raise FileNotFoundError(msg)

        coco_data: Mapping[str, Any] = json.loads(self._ann_file.read_text(encoding="utf-8"))
        categories = sorted(coco_data.get("categories", ()), key=lambda c: int(c["id"]))
        if not categories:
            msg = f"COCO annotation file contains no categories: {self._ann_file}"
            raise ValueError(msg)

        self._cat_id_to_idx: dict[int, int] = {
            int(cat["id"]): idx for idx, cat in enumerate(categories)
        }
        self._class_names: tuple[str, ...] = tuple(str(cat["name"]) for cat in categories)
        self._class_texts: tuple[tuple[str, ...], ...] = (
            tuple(tuple(texts) for texts in class_texts)
            if class_texts is not None
            else tuple((name,) for name in self._class_names)
        )

        anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in coco_data.get("annotations", ()):
            if ann.get("iscrowd", 0):
                continue
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if w <= 0.0 or h <= 0.0:
                continue
            cat_id = int(ann["category_id"])
            if cat_id not in self._cat_id_to_idx:
                continue
            img_id = int(ann["image_id"])
            anns_by_image.setdefault(img_id, []).append(ann)

        records: list[dict[str, Any]] = []
        images = sorted(coco_data.get("images", ()), key=lambda im: int(im["id"]))
        for img_info in images:
            img_id = int(img_info["id"])
            img_anns = anns_by_image.get(img_id, [])
            if filter_empty_gt and not img_anns:
                continue

            boxes: list[tuple[float, float, float, float]] = []
            labels: list[int] = []
            candidates: list[list[int]] = []
            for ann in img_anns:
                x, y, w, h = (float(v) for v in ann["bbox"])
                primary_idx = self._cat_id_to_idx[int(ann["category_id"])]
                boxes.append((x, y, x + w, y + h))
                labels.append(primary_idx)

                cand_ids: list[int] = []
                if "candidate_category_ids" in ann:
                    for cid in ann["candidate_category_ids"]:
                        cid_int = int(cid)
                        if cid_int in self._cat_id_to_idx:
                            cand_ids.append(self._cat_id_to_idx[cid_int])
                elif "candidate_labels" in ann:
                    for lbl in ann["candidate_labels"]:
                        lbl_int = int(lbl)
                        if 0 <= lbl_int < len(self._class_names):
                            cand_ids.append(lbl_int)
                if primary_idx not in cand_ids:
                    cand_ids.insert(0, primary_idx)
                candidates.append(cand_ids)

            records.append(
                {
                    "image_id": img_id,
                    "file_name": str(img_info["file_name"]),
                    "boxes": tuple(boxes),
                    "labels": tuple(labels),
                    "candidate_labels": tuple(tuple(c) for c in candidates),
                }
            )

        if not records:
            msg = f"No image records loaded from COCO annotation file: {self._ann_file}"
            raise ValueError(msg)
        self._records: tuple[dict[str, Any], ...] = tuple(records)

    @property
    def class_names(self) -> tuple[str, ...]:
        """Contiguously ordered COCO category names."""
        return self._class_names

    @property
    def class_texts(self) -> tuple[tuple[str, ...], ...]:
        """Per-class prompt texts (supports multi-synonym vocabularies)."""
        return self._class_texts

    @property
    def num_classes(self) -> int:
        """Total number of dataset categories."""
        return len(self._class_names)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self._records):
            msg = f"Index {index} out of bounds for dataset of size {len(self._records)}."
            raise IndexError(msg)
        rec = self._records[index]
        image_path = self._image_dir / rec["file_name"]
        with image_path.open("rb") as handle, Image.open(handle) as img_file:
            image = np.asarray(img_file.convert("RGB"), dtype=np.uint8)

        boxes_arr = (
            np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
            if rec["boxes"]
            else np.zeros((0, 4), dtype=np.float32)
        )
        labels_arr = (
            np.asarray(rec["labels"], dtype=np.int32).reshape(-1)
            if rec["labels"]
            else np.zeros((0,), dtype=np.int32)
        )
        candidate_labels = [list(c) for c in rec["candidate_labels"]]
        return {
            "image": image,
            "gt_bboxes": boxes_arr,
            "gt_labels": labels_arr,
            "candidate_labels": candidate_labels,
            "image_id": int(rec["image_id"]),
        }

    def __repr__(self) -> str:
        return (
            f"CocoDetectionDataSource(image_dir={self._image_dir!s}, "
            f"ann_file={self._ann_file!s}, size={len(self._records)}, "
            f"num_classes={self.num_classes})"
        )


class ReferringDataSource(grain.sources.RandomAccessDataSource[dict[str, Any]]):
    """Random-access Grain source reading JSON or JSONL records for WeDetect-Ref.

    Supports both inline proposals (``"proposals"`` key per record) and upstream
    ``sft_referring.py`` external proposals JSON files mapping image path -> list of ``xyxy``
    boxes. Each sample yields:

    - ``"image"``: ``uint8`` RGB array of shape ``(H, W, 3)``
    - ``"query"``: referring expression string
    - ``"proposals"``: ``float32`` ``xyxy`` boxes of shape ``(P, 4)``
    - ``"gt_boxes"``: ``float32`` ``xyxy`` boxes of shape ``(G, 4)``
    - ``"sample_id"``: integer record index

    Args:
        ann_file: Path to a JSON list file or newline-delimited JSONL file.
        image_dir: Optional base directory prepended to relative ``"image"`` paths.
        proposals_file: Optional JSON file mapping image keys to proposal ``xyxy`` lists.
    """

    def __init__(
        self,
        ann_file: epath.PathLike,
        *,
        image_dir: epath.PathLike | None = None,
        proposals_file: epath.PathLike | None = None,
    ) -> None:
        self._ann_file = _normalize_path(ann_file)
        self._image_dir = _normalize_path(image_dir) if image_dir is not None else None
        if not self._ann_file.exists():
            msg = f"Referring annotation file does not exist: {self._ann_file}"
            raise FileNotFoundError(msg)

        raw_text = self._ann_file.read_text(encoding="utf-8").strip()
        if not raw_text:
            msg = f"Referring annotation file is empty: {self._ann_file}"
            raise ValueError(msg)

        if raw_text.startswith("["):
            raw_items: list[dict[str, Any]] = json.loads(raw_text)
        else:
            raw_items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

        external_proposals: dict[str, list[list[float]]] = {}
        if proposals_file is not None:
            prop_path = _normalize_path(proposals_file)
            if not prop_path.exists():
                msg = f"Proposals file does not exist: {prop_path}"
                raise FileNotFoundError(msg)
            external_proposals = json.loads(prop_path.read_text(encoding="utf-8"))

        records: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_items):
            img_ref = str(item["image"])
            query = str(item.get("query", item.get("class_name", "")))
            raw_gt = item.get("gt_boxes", item.get("bounding_boxes", ()))
            raw_props = item.get("proposals", external_proposals.get(img_ref, ()))
            records.append(
                {
                    "sample_id": int(item.get("id", idx)),
                    "image": img_ref,
                    "query": query,
                    "proposals": tuple(tuple(float(v) for v in b) for b in raw_props),
                    "gt_boxes": tuple(tuple(float(v) for v in b) for b in raw_gt),
                }
            )

        if not records:
            msg = f"No referring samples found in {self._ann_file}."
            raise ValueError(msg)
        self._records: tuple[dict[str, Any], ...] = tuple(records)

    def _resolve_image_path(self, img_ref: str) -> epath.Path:
        if "://" in img_ref:
            return epath.Path(img_ref)
        candidate = epath.Path(img_ref)
        if candidate.is_absolute() or self._image_dir is None:
            return candidate
        return self._image_dir / img_ref

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self._records):
            msg = f"Index {index} out of bounds for dataset of size {len(self._records)}."
            raise IndexError(msg)
        rec = self._records[index]
        image_path = self._resolve_image_path(rec["image"])
        with image_path.open("rb") as handle, Image.open(handle) as img_file:
            image = np.asarray(img_file.convert("RGB"), dtype=np.uint8)

        proposals = (
            np.asarray(rec["proposals"], dtype=np.float32).reshape(-1, 4)
            if rec["proposals"]
            else np.zeros((0, 4), dtype=np.float32)
        )
        gt_boxes = (
            np.asarray(rec["gt_boxes"], dtype=np.float32).reshape(-1, 4)
            if rec["gt_boxes"]
            else np.zeros((0, 4), dtype=np.float32)
        )
        return {
            "image": image,
            "query": rec["query"],
            "proposals": proposals,
            "gt_boxes": gt_boxes,
            "sample_id": int(rec["sample_id"]),
        }

    def __repr__(self) -> str:
        return f"ReferringDataSource(ann_file={self._ann_file!s}, size={len(self._records)})"


class SyntheticDetectionDataSource(grain.sources.RandomAccessDataSource[dict[str, Any]]):
    """Deterministic in-memory detection data source for fast unit and training smoke tests.

    Draws distinct colored rectangles at each ground-truth box location using a per-index
    ``np.random.default_rng`` so spatial transforms can be verified geometrically.

    Args:
        num_samples: Total number of synthetic images.
        image_size: ``(height, width)`` of generated images.
        num_classes: Number of discrete class labels.
        min_boxes: Minimum number of GT boxes per image.
        max_boxes: Maximum number of GT boxes per image.
        seed: Base deterministic seed.
        multi_granularity: When ``True``, attaches 1-3 candidate class labels per object.
    """

    def __init__(
        self,
        num_samples: int = 32,
        *,
        image_size: tuple[int, int] = (64, 80),
        num_classes: int = 5,
        min_boxes: int = 1,
        max_boxes: int = 4,
        seed: int = 0,
        multi_granularity: bool = True,
    ) -> None:
        if num_samples <= 0:
            msg = f"num_samples must be positive, got {num_samples}."
            raise ValueError(msg)
        if image_size[0] <= 0 or image_size[1] <= 0:
            msg = f"image_size must be positive (H, W), got {image_size}."
            raise ValueError(msg)
        if num_classes <= 0:
            msg = f"num_classes must be positive, got {num_classes}."
            raise ValueError(msg)
        if min_boxes < 0 or max_boxes < min_boxes:
            msg = f"Invalid box count bounds: min_boxes={min_boxes}, max_boxes={max_boxes}."
            raise ValueError(msg)

        self._num_samples = num_samples
        self._image_size = image_size
        self._num_classes = num_classes
        self._min_boxes = min_boxes
        self._max_boxes = max_boxes
        self._seed = seed
        self._multi_granularity = multi_granularity

    @property
    def num_classes(self) -> int:
        """Number of synthetic object categories."""
        return self._num_classes

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self._num_samples:
            msg = f"Index {index} out of bounds for dataset of size {self._num_samples}."
            raise IndexError(msg)
        rng = np.random.default_rng(self._seed * 1_000_003 + index)
        height, width = self._image_size
        image = rng.integers(10, 60, size=(height, width, 3), dtype=np.uint8)

        num_boxes = int(rng.integers(self._min_boxes, self._max_boxes + 1))
        boxes = np.zeros((num_boxes, 4), dtype=np.float32)
        labels = np.zeros((num_boxes,), dtype=np.int32)
        candidate_labels: list[list[int]] = []

        min_dim = max(4, min(height, width) // 8)
        max_w = max(min_dim + 1, width // 2)
        max_h = max(min_dim + 1, height // 2)

        for b_idx in range(num_boxes):
            bw = int(rng.integers(min_dim, max_w + 1))
            bh = int(rng.integers(min_dim, max_h + 1))
            x1 = int(rng.integers(0, max(1, width - bw)))
            y1 = int(rng.integers(0, max(1, height - bh)))
            x2 = min(width, x1 + bw)
            y2 = min(height, y1 + bh)
            cls_id = int(rng.integers(0, self._num_classes))

            color = rng.integers(120, 250, size=(3,), dtype=np.uint8)
            image[y1:y2, x1:x2] = color
            boxes[b_idx] = (float(x1), float(y1), float(x2), float(y2))
            labels[b_idx] = cls_id

            if self._multi_granularity and self._num_classes > 1:
                alt = (cls_id + 1) % self._num_classes
                candidate_labels.append([cls_id, alt])
            else:
                candidate_labels.append([cls_id])

        return {
            "image": image,
            "gt_bboxes": boxes,
            "gt_labels": labels,
            "candidate_labels": candidate_labels,
            "image_id": index,
        }

    def __repr__(self) -> str:
        return (
            f"SyntheticDetectionDataSource(num_samples={self._num_samples}, "
            f"image_size={self._image_size}, num_classes={self._num_classes}, seed={self._seed})"
        )


class SyntheticReferringDataSource(grain.sources.RandomAccessDataSource[dict[str, Any]]):
    """Deterministic in-memory referring expression dataset for WeDetect-Ref tests.

    Generates images with ground-truth boxes and a mix of overlapping positive proposals and
    background proposals using a per-index ``np.random.default_rng``.

    Args:
        num_samples: Total number of synthetic referring records.
        image_size: ``(height, width)`` of generated images.
        num_proposals: Number of proposals per sample.
        num_gt: Number of ground-truth boxes per sample.
        seed: Base deterministic seed.
    """

    def __init__(
        self,
        num_samples: int = 24,
        *,
        image_size: tuple[int, int] = (64, 64),
        num_proposals: int = 8,
        num_gt: int = 2,
        seed: int = 0,
    ) -> None:
        if num_samples <= 0:
            msg = f"num_samples must be positive, got {num_samples}."
            raise ValueError(msg)
        if image_size[0] <= 0 or image_size[1] <= 0:
            msg = f"image_size must be positive (H, W), got {image_size}."
            raise ValueError(msg)
        if num_proposals <= 0 or num_gt <= 0:
            msg = f"num_proposals ({num_proposals}) and num_gt ({num_gt}) must be positive."
            raise ValueError(msg)

        self._num_samples = num_samples
        self._image_size = image_size
        self._num_proposals = num_proposals
        self._num_gt = num_gt
        self._seed = seed

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self._num_samples:
            msg = f"Index {index} out of bounds for dataset of size {self._num_samples}."
            raise IndexError(msg)
        rng = np.random.default_rng(self._seed * 1_000_033 + index)
        height, width = self._image_size
        image = rng.integers(15, 80, size=(height, width, 3), dtype=np.uint8)

        gt_boxes = np.zeros((self._num_gt, 4), dtype=np.float32)
        min_dim = max(6, min(height, width) // 6)
        max_w = max(min_dim + 2, width // 2)
        max_h = max(min_dim + 2, height // 2)

        for g_idx in range(self._num_gt):
            bw = int(rng.integers(min_dim, max_w + 1))
            bh = int(rng.integers(min_dim, max_h + 1))
            x1 = int(rng.integers(0, max(1, width - bw)))
            y1 = int(rng.integers(0, max(1, height - bh)))
            x2 = min(width, x1 + bw)
            y2 = min(height, y1 + bh)
            image[y1:y2, x1:x2] = rng.integers(150, 250, size=(3,), dtype=np.uint8)
            gt_boxes[g_idx] = (float(x1), float(y1), float(x2), float(y2))

        proposals = np.zeros((self._num_proposals, 4), dtype=np.float32)
        # First proposal is a slightly jittered positive copy of gt_boxes[0].
        jitter = rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
        pos_box = gt_boxes[0] + jitter
        pos_box[0] = float(np.clip(pos_box[0], 0.0, width - 2.0))
        pos_box[1] = float(np.clip(pos_box[1], 0.0, height - 2.0))
        pos_box[2] = float(np.clip(pos_box[2], pos_box[0] + 2.0, width))
        pos_box[3] = float(np.clip(pos_box[3], pos_box[1] + 2.0, height))
        proposals[0] = pos_box

        for p_idx in range(1, self._num_proposals):
            bw = int(rng.integers(min_dim, max_w + 1))
            bh = int(rng.integers(min_dim, max_h + 1))
            x1 = int(rng.integers(0, max(1, width - bw)))
            y1 = int(rng.integers(0, max(1, height - bh)))
            proposals[p_idx] = (float(x1), float(y1), float(x1 + bw), float(y1 + bh))

        return {
            "image": image,
            "query": f"synthetic target object {index}",
            "proposals": proposals,
            "gt_boxes": gt_boxes,
            "sample_id": index,
        }

    def __repr__(self) -> str:
        return (
            f"SyntheticReferringDataSource(num_samples={self._num_samples}, "
            f"image_size={self._image_size}, num_proposals={self._num_proposals}, "
            f"num_gt={self._num_gt}, seed={self._seed})"
        )
