"""High-level JIT-compiled inference predictors for WeDetect, WeDetect-Uni, Anything, and Ref."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from wedetect_jax.backbones._tokenizer import XLMRobertaTokenizer
from wedetect_jax.backbones._xlm_roberta import l2_normalize
from wedetect_jax.inference._nms import postprocess_detections, proposal_nms
from wedetect_jax.inference._preprocess import letterbox_image, load_image_rgb, rescale_bboxes
from wedetect_jax.models._anything import build_level_constants, match_proposals_to_vocab
from wedetect_jax.models._config import (
    WeDetectConfig,
    WeDetectUniConfig,
    wedetect_base_config,
    wedetect_base_uni_config,
    wedetect_large_config,
    wedetect_large_uni_config,
    wedetect_tiny_config,
)
from wedetect_jax.models._detector import WeDetect
from wedetect_jax.models._head import RepBNContrastiveHead
from wedetect_jax.models._uni import WeDetectUni
from wedetect_jax.ref._config import wedetect_ref_2b_config, wedetect_ref_4b_config
from wedetect_jax.ref._model import WeDetectRef
from wedetect_jax.ref._preprocess import build_referring_prompt, preprocess_ref_image
from wedetect_jax.types import Precision

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from PIL import Image


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Single-image open-vocabulary or prompt-free object detection result.

    Attributes:
        boxes: ``(M, 4)`` ``float32`` ``xyxy`` bounding boxes in original image coordinates.
        scores: ``(M,)`` ``float32`` confidence scores in ``[0, 1]``.
        labels: ``(M,)`` ``int32`` predicted class indices.
        class_names: Optional vocabulary names corresponding to integer ``labels``.
    """

    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    class_names: tuple[str, ...] | None = None

    @property
    def label_names(self) -> tuple[str, ...]:
        """Resolve each predicted class index to its human-readable class name."""
        if self.class_names is None:
            return tuple(f"cls_{int(lbl)}" for lbl in self.labels)
        return tuple(
            self.class_names[int(lbl)] if 0 <= int(lbl) < len(self.class_names) else str(int(lbl))
            for lbl in self.labels
        )


@dataclass(frozen=True, slots=True)
class ProposalResult:
    """Class-agnostic proposals and retrieval features extracted by :class:`WeDetectUniPredictor`.

    Attributes:
        boxes: ``(M, 4)`` ``float32`` ``xyxy`` proposal boxes in original image coordinates.
        scores: ``(M,)`` ``float32`` objectness scores.
        embeddings: ``(M, D)`` ``float32`` BN-normalized region embeddings aligned with XLM-R.
        scales: ``(M,)`` ``float32`` per-proposal ``exp(logit_scale)`` from originating FPN level.
        biases: ``(M,)`` ``float32`` per-proposal contrastive bias from originating FPN level.
        anchor_indices: ``(M,)`` ``int64`` indices into the flattened multi-level anchor grid.
    """

    boxes: np.ndarray
    scores: np.ndarray
    embeddings: np.ndarray
    scales: np.ndarray
    biases: np.ndarray
    anchor_indices: np.ndarray


@dataclass(frozen=True, slots=True)
class ReferringResult:
    """Single-image Referring Expression Comprehension (REC) result from :class:`WeDetectRef`.

    Attributes:
        boxes: ``(M, 4)`` ``float32`` ``xyxy`` proposal boxes sorted by descending referring score.
        scores: ``(M,)`` ``float32`` referring sigmoid probabilities.
        query: Referring expression text query.
        proposal_scores: Optional ``(M,)`` ``float32`` upstream objectness scores from WeDetect-Uni.
    """

    boxes: np.ndarray
    scores: np.ndarray
    query: str = ""
    proposal_scores: np.ndarray | None = None


@nnx.jit
def _jit_encode_text(
    model: WeDetect,
    input_ids: jax.Array,
    attention_mask: jax.Array,
) -> jax.Array:
    return model.encode_text(input_ids, attention_mask, train=False)


@nnx.jit
def _jit_forward_wedetect_ov(
    model: WeDetect,
    images: jax.Array,
    text_embeddings: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    out = model.forward_vision(images, text_embeddings, train=False)
    return out.scores, out.bboxes


@nnx.jit
def _jit_forward_wedetect_reparam(
    model: WeDetect,
    images: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    out = model.forward_vision(images, None, train=False)
    return out.scores, out.bboxes


@nnx.jit
def _jit_forward_uni(
    model: WeDetectUni,
    images: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    out = model(images, train=False)
    return out.scores, out.bboxes, out.cls_embeds, out.logit_scale_exp, out.bias


@nnx.jit(static_argnames=("image_grid_thw",))
def _jit_forward_ref(
    model: WeDetectRef,
    input_ids: jax.Array,
    pixel_values: jax.Array,
    image_grid_thw: tuple[int, int, int],
    bboxes: jax.Array,
    ori_shapes: jax.Array,
) -> jax.Array:
    out = model(
        input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        bboxes=bboxes,
        ori_shapes=ori_shapes,
    )
    return out.probs


def _wedetect_config_for_name(model_name: str, *, precision: Precision) -> WeDetectConfig:
    dtype = precision.to_dtype()
    factories: dict[str, Callable[..., WeDetectConfig]] = {
        "wedetect_tiny": wedetect_tiny_config,
        "wedetect_base": wedetect_base_config,
        "wedetect_large": wedetect_large_config,
    }
    if model_name not in factories:
        known = ", ".join(sorted(factories))
        msg = f"Unknown WeDetect model {model_name!r}; expected one of: {known}."
        raise ValueError(msg)
    return factories[model_name](dtype=dtype, param_dtype=jnp.dtype(jnp.float32))


def _wedetect_uni_config_for_name(model_name: str, *, precision: Precision) -> WeDetectUniConfig:
    dtype = precision.to_dtype()
    factories: dict[str, Callable[..., WeDetectUniConfig]] = {
        "wedetect_base_uni": wedetect_base_uni_config,
        "wedetect_large_uni": wedetect_large_uni_config,
    }
    if model_name not in factories:
        known = ", ".join(sorted(factories))
        msg = f"Unknown WeDetect-Uni model {model_name!r}; expected one of: {known}."
        raise ValueError(msg)
    return factories[model_name](dtype=dtype, param_dtype=jnp.dtype(jnp.float32))


def _is_reparameterized(model: WeDetect) -> bool:
    return bool(
        model.bbox_head.cls_contrasts
        and isinstance(model.bbox_head.cls_contrasts[0], RepBNContrastiveHead)
    )


def _enable_cache_if_requested(enable_cache: bool) -> None:
    if enable_cache:
        from wedetect_jax.quantize._profile import enable_compilation_cache

        enable_compilation_cache()


class WeDetectPredictor:
    """High-level JIT-compiled predictor for :class:`WeDetect` open- and closed-vocabulary models.

    Supports both dynamic open-vocabulary detection (encoding arbitrary class prompts via
    XLM-RoBERTa) and zero-text-overhead closed-set inference after calling :meth:`reparameterize`.

    Args:
        model: Initialized :class:`WeDetect` Flax NNX module.
        tokenizer: Optional :class:`XLMRobertaTokenizer` required when passing text prompts.
        input_size: Optional ``(height, width)`` override; defaults to ``model.config.img_size``.
        class_names: Optional default vocabulary names (populated automatically by
            :meth:`reparameterize`).
        score_thr: Default detection confidence threshold.
        iou_thr: Default class-aware NMS IoU threshold.
        pre_nms_topk: Default pre-NMS candidate cap.
        post_nms_topk: Default post-NMS detection cap.
        enable_cache: Activate persistent XLA compilation cache on construction.
    """

    def __init__(
        self,
        model: WeDetect,
        *,
        tokenizer: XLMRobertaTokenizer | None = None,
        input_size: tuple[int, int] | None = None,
        class_names: Sequence[str] | None = None,
        score_thr: float = 0.05,
        iou_thr: float = 0.7,
        pre_nms_topk: int = 30000,
        post_nms_topk: int = 300,
        enable_cache: bool = False,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._input_size = model.config.img_size if input_size is None else input_size
        self._class_names = tuple(class_names) if class_names is not None else None
        self.score_thr = score_thr
        self.iou_thr = iou_thr
        self.pre_nms_topk = pre_nms_topk
        self.post_nms_topk = post_nms_topk
        _enable_cache_if_requested(enable_cache)

    @property
    def model(self) -> WeDetect:
        """Underlying :class:`WeDetect` module."""
        return self._model

    @property
    def tokenizer(self) -> XLMRobertaTokenizer | None:
        """Attached :class:`XLMRobertaTokenizer`, if any."""
        return self._tokenizer

    @property
    def input_size(self) -> tuple[int, int]:
        """Static letterbox ``(height, width)`` input resolution."""
        return self._input_size

    @property
    def class_names(self) -> tuple[str, ...] | None:
        """Optional fixed class names attached to this predictor."""
        return self._class_names

    @property
    def is_reparameterized(self) -> bool:
        """Whether the underlying model uses fused :class:`RepBNContrastiveHead` layers."""
        return _is_reparameterized(self._model)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "wedetect_base",
        *,
        weights_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        precision: Precision = Precision.FLOAT32,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        score_thr: float = 0.05,
        iou_thr: float = 0.7,
        enable_cache: bool = True,
    ) -> WeDetectPredictor:
        """Load a pretrained :class:`WeDetectPredictor` from HuggingFace Hub or local weights."""
        from wedetect_jax.weights import (
            download_pretrained,
            load_nnx_safetensors,
            load_wedetect_pytorch_weights,
        )

        config = _wedetect_config_for_name(model_name, precision=precision)
        model = WeDetect(config, rngs=nnx.Rngs(0))
        resolved_weights = (
            Path(weights_path)
            if weights_path is not None
            else Path(
                download_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    force_download=force_download,
                )
            )
        )
        if resolved_weights.suffix.lower() == ".safetensors":
            load_nnx_safetensors(model, resolved_weights, strict=True)
        else:
            load_wedetect_pytorch_weights(model, resolved_weights, strict=True)

        tokenizer = (
            XLMRobertaTokenizer.from_pretrained(tokenizer_path)
            if tokenizer_path is not None
            else None
        )
        return cls(
            model,
            tokenizer=tokenizer,
            score_thr=score_thr,
            iou_thr=iou_thr,
            enable_cache=enable_cache,
        )

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pad_to_multiple_of: int | None = None,
    ) -> jax.Array:
        """Tokenize and encode class strings into ``(K, embed_dims)`` L2-normalized embeddings."""
        if self._tokenizer is None:
            msg = (
                "Cannot encode text strings without a tokenizer. Pass tokenizer= when "
                "constructing WeDetectPredictor or pass precomputed text_embeddings= to predict()."
            )
            raise RuntimeError(msg)
        batch = self._tokenizer.encode_batch(texts, pad_to_multiple_of=pad_to_multiple_of)
        input_ids = jnp.asarray(batch.input_ids, dtype=jnp.int32)
        attention_mask = jnp.asarray(batch.attention_mask, dtype=jnp.int32)
        return _jit_encode_text(self._model, input_ids, attention_mask)

    def reparameterize(
        self,
        texts_or_embeddings: Sequence[str] | jax.Array | np.ndarray,
        *,
        class_names: Sequence[str] | None = None,
        normalize_text: bool = True,
    ) -> WeDetectPredictor:
        """Fuse a fixed vocabulary into 1x1 conv heads for fast closed-set inference.

        Args:
            texts_or_embeddings: Either a sequence of class prompt strings (encoded via
                :meth:`encode_texts`) or precomputed embeddings of shape ``(K, embed_dims)``.
            class_names: Optional human-readable names stored on the returned predictor.
            normalize_text: Whether to L2-normalize embeddings before fusing.

        Returns:
            New closed-set :class:`WeDetectPredictor` requiring no text inputs at inference.
        """
        if (
            isinstance(texts_or_embeddings, (list, tuple))
            and texts_or_embeddings
            and isinstance(texts_or_embeddings[0], str)
        ):
            text_seq = list(texts_or_embeddings)
            embeddings = self.encode_texts(text_seq)
            resolved_names: Sequence[str] | None = text_seq if class_names is None else class_names
        else:
            embeddings = jnp.asarray(texts_or_embeddings, dtype=jnp.float32)
            resolved_names = class_names

        rep_model = self._model.reparameterize(embeddings, normalize_text=normalize_text)
        return WeDetectPredictor(
            rep_model,
            tokenizer=None,
            input_size=self._input_size,
            class_names=resolved_names,
            score_thr=self.score_thr,
            iou_thr=self.iou_thr,
            pre_nms_topk=self.pre_nms_topk,
            post_nms_topk=self.post_nms_topk,
            enable_cache=False,
        )

    def predict(
        self,
        image: Image.Image | np.ndarray | str | Path,
        texts: Sequence[str] | None = None,
        *,
        text_embeddings: jax.Array | np.ndarray | None = None,
        class_names: Sequence[str] | None = None,
        score_thr: float | None = None,
        iou_thr: float | None = None,
        pre_nms_topk: int | None = None,
        post_nms_topk: int | None = None,
    ) -> DetectionResult:
        """Run end-to-end letterbox -> JIT vision forward -> NMS -> box rescaling."""
        lb = letterbox_image(image, target_size=self._input_size)
        img_jax = jnp.asarray(lb.image, dtype=self._model.config.dtype)

        resolved_names: tuple[str, ...] | None = (
            tuple(class_names) if class_names is not None else self._class_names
        )

        if self.is_reparameterized:
            raw_scores, raw_bboxes = _jit_forward_wedetect_reparam(self._model, img_jax)
        else:
            if text_embeddings is not None:
                txt_jax = jnp.asarray(text_embeddings, dtype=self._model.config.dtype)
            elif texts is not None:
                txt_jax = self.encode_texts(texts).astype(self._model.config.dtype)
                if resolved_names is None:
                    resolved_names = tuple(texts)
            else:
                msg = (
                    "Open-vocabulary WeDetectPredictor.predict() requires either texts= "
                    "or text_embeddings= (or call reparameterize() first)."
                )
                raise ValueError(msg)
            raw_scores, raw_bboxes = _jit_forward_wedetect_ov(self._model, img_jax, txt_jax)

        scores_np = np.asarray(raw_scores, dtype=np.float32)
        bboxes_np = np.asarray(raw_bboxes, dtype=np.float32)

        boxes, scores, labels = postprocess_detections(
            scores_np,
            bboxes_np,
            score_thr=self.score_thr if score_thr is None else score_thr,
            iou_thr=self.iou_thr if iou_thr is None else iou_thr,
            pre_nms_topk=self.pre_nms_topk if pre_nms_topk is None else pre_nms_topk,
            post_nms_topk=self.post_nms_topk if post_nms_topk is None else post_nms_topk,
        )
        rescaled = rescale_bboxes(boxes, lb.ratio, lb.offset_x, lb.offset_y, lb.ori_size, clip=True)
        return DetectionResult(
            boxes=rescaled,
            scores=scores,
            labels=labels,
            class_names=resolved_names,
        )


class WeDetectUniPredictor:
    """High-level JIT-compiled proposal generator and historical retrieval predictor.

    Args:
        model: Initialized :class:`WeDetectUni` Flax NNX module.
        input_size: Optional ``(height, width)`` override; defaults to ``model.config.img_size``.
        score_thr: Default objectness threshold for proposal NMS (``0.1`` upstream).
        iou_thr: Default class-agnostic NMS IoU threshold (``0.7`` upstream).
        keep_top_k: Default maximum proposals kept per image (``100`` upstream).
        enable_cache: Activate persistent XLA compilation cache on construction.
    """

    def __init__(
        self,
        model: WeDetectUni,
        *,
        input_size: tuple[int, int] | None = None,
        score_thr: float = 0.1,
        iou_thr: float = 0.7,
        keep_top_k: int = 100,
        enable_cache: bool = False,
    ) -> None:
        self._model = model
        self._input_size = model.config.img_size if input_size is None else input_size
        self.score_thr = score_thr
        self.iou_thr = iou_thr
        self.keep_top_k = keep_top_k
        _enable_cache_if_requested(enable_cache)

    @property
    def model(self) -> WeDetectUni:
        """Underlying :class:`WeDetectUni` module."""
        return self._model

    @property
    def input_size(self) -> tuple[int, int]:
        """Static letterbox ``(height, width)`` input resolution."""
        return self._input_size

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "wedetect_base_uni",
        *,
        weights_path: str | Path | None = None,
        precision: Precision = Precision.FLOAT32,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        score_thr: float = 0.1,
        iou_thr: float = 0.7,
        keep_top_k: int = 100,
        enable_cache: bool = True,
    ) -> WeDetectUniPredictor:
        """Load a pretrained :class:`WeDetectUniPredictor` from Hub or local weights."""
        from wedetect_jax.weights import (
            download_pretrained,
            load_nnx_safetensors,
            load_wedetect_uni_pytorch_weights,
        )

        config = _wedetect_uni_config_for_name(model_name, precision=precision)
        model = WeDetectUni(config, rngs=nnx.Rngs(0))
        resolved_weights = (
            Path(weights_path)
            if weights_path is not None
            else Path(
                download_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    force_download=force_download,
                )
            )
        )
        if resolved_weights.suffix.lower() == ".safetensors":
            load_nnx_safetensors(model, resolved_weights, strict=True)
        else:
            load_wedetect_uni_pytorch_weights(model, resolved_weights, strict=True)

        return cls(
            model,
            score_thr=score_thr,
            iou_thr=iou_thr,
            keep_top_k=keep_top_k,
            enable_cache=enable_cache,
        )

    def extract_proposals(
        self,
        image: Image.Image | np.ndarray | str | Path,
        *,
        score_thr: float | None = None,
        iou_thr: float | None = None,
        keep_top_k: int | None = None,
    ) -> ProposalResult:
        """Extract class-agnostic proposals, BN region embeddings, and retrieval constants."""
        lb = letterbox_image(image, target_size=self._input_size)
        img_jax = jnp.asarray(lb.image, dtype=self._model.config.dtype)

        scores_j, bboxes_j, embeds_j, scale_exp_j, bias_j = _jit_forward_uni(self._model, img_jax)
        scores_np = np.asarray(scores_j, dtype=np.float32)
        bboxes_np = np.asarray(bboxes_j, dtype=np.float32)
        embeds_np = np.asarray(embeds_j[0], dtype=np.float32)

        grid_sizes = self._model.get_level_grid_sizes(self._input_size)
        anchor_scales_j, anchor_biases_j = build_level_constants(grid_sizes, scale_exp_j, bias_j)
        anchor_scales = np.asarray(anchor_scales_j, dtype=np.float32)
        anchor_biases = np.asarray(anchor_biases_j, dtype=np.float32)

        kept_boxes, kept_scores, anchor_idx = proposal_nms(
            scores_np,
            bboxes_np,
            score_thr=self.score_thr if score_thr is None else score_thr,
            iou_thr=self.iou_thr if iou_thr is None else iou_thr,
            keep_top_k=self.keep_top_k if keep_top_k is None else keep_top_k,
        )
        rescaled = rescale_bboxes(
            kept_boxes, lb.ratio, lb.offset_x, lb.offset_y, lb.ori_size, clip=True
        )
        return ProposalResult(
            boxes=rescaled,
            scores=kept_scores,
            embeddings=embeds_np[anchor_idx],
            scales=anchor_scales[anchor_idx],
            biases=anchor_biases[anchor_idx],
            anchor_indices=anchor_idx,
        )

    @staticmethod
    def score_historical_proposals(
        proposals: ProposalResult,
        text_embeddings: jax.Array | np.ndarray,
        *,
        class_names: Sequence[str] | None = None,
        match_thr: float = 0.4,
        normalize_text: bool = False,
    ) -> DetectionResult:
        """Match previously stored :class:`ProposalResult` features against new text queries.

        Enables zero-vision-recomputation historical object retrieval:
        ``prob = sigmoid((proposal_embed @ query_embed^T) * scale + bias)``.
        """
        resolved_names = tuple(class_names) if class_names is not None else None
        if proposals.boxes.shape[0] == 0:
            return DetectionResult(
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                labels=np.empty((0,), dtype=np.int32),
                class_names=resolved_names,
            )

        res = match_proposals_to_vocab(
            jnp.asarray(proposals.embeddings, dtype=jnp.float32),
            jnp.asarray(text_embeddings, dtype=jnp.float32),
            jnp.asarray(proposals.scales, dtype=jnp.float32),
            jnp.asarray(proposals.biases, dtype=jnp.float32),
            proposal_bboxes=jnp.asarray(proposals.boxes, dtype=jnp.float32),
            match_thr=match_thr,
            normalize_text=normalize_text,
            return_all_probs=False,
        )
        keep_mask = np.asarray(res.keep_mask, dtype=np.bool_)
        scores = np.asarray(res.scores, dtype=np.float32)[keep_mask]
        labels = np.asarray(res.labels, dtype=np.int32)[keep_mask]
        boxes = np.asarray(res.bboxes, dtype=np.float32)[keep_mask]
        order = np.argsort(-scores, kind="mergesort")
        return DetectionResult(
            boxes=boxes[order],
            scores=scores[order],
            labels=labels[order],
            class_names=resolved_names,
        )

    @staticmethod
    def compute_retrieval_scores(
        proposals: ProposalResult,
        text_embeddings: jax.Array | np.ndarray,
        *,
        normalize_text: bool = False,
    ) -> np.ndarray:
        """Compute image-level historical retrieval probabilities ``(K,)`` across proposals.

        Matches ``eval_retrieval/retrieval_metric.py``: returns ``max_over_proposals(prob)``
        for each query class embedding ``k in [0, K)``.
        """
        txt = jnp.asarray(text_embeddings, dtype=jnp.float32)
        if normalize_text:
            txt = l2_normalize(txt, axis=-1, eps=1e-12)
        num_classes = txt.shape[0]
        if proposals.boxes.shape[0] == 0:
            return np.zeros((num_classes,), dtype=np.float32)

        res = match_proposals_to_vocab(
            jnp.asarray(proposals.embeddings, dtype=jnp.float32),
            txt,
            jnp.asarray(proposals.scales, dtype=jnp.float32),
            jnp.asarray(proposals.biases, dtype=jnp.float32),
            match_thr=0.0,
            normalize_text=False,
            return_all_probs=True,
        )
        assert res.all_probs is not None
        return np.asarray(jnp.max(res.all_probs, axis=0), dtype=np.float32)


class WeDetectAnythingPredictor:
    """Prompt-free detector pairing :class:`WeDetectUni` with a pre-encoded vocabulary bank.

    Args:
        model: :class:`WeDetectUni` model or :class:`WeDetectUniPredictor`.
        vocab_embeddings: Pre-encoded ``(K, embed_dims)`` text embedding bank (e.g.
            ``prompt_free.npy`` of shape ``(4585, 768)``).
        class_names: Optional sequence of ``K`` category names.
        normalize_vocab: Whether to L2-normalize ``vocab_embeddings`` on construction.
        proposal_thr: Proposal NMS objectness threshold (default ``0.1``).
        iou_thr: Proposal NMS IoU threshold (default ``0.7``).
        keep_top_k: Maximum proposals retained before vocabulary matching (default ``100``).
        match_thr: Minimum vocabulary match confidence (default ``0.4``).
    """

    def __init__(
        self,
        model: WeDetectUni | WeDetectUniPredictor,
        vocab_embeddings: jax.Array | np.ndarray,
        *,
        class_names: Sequence[str] | None = None,
        normalize_vocab: bool = False,
        proposal_thr: float = 0.1,
        iou_thr: float = 0.7,
        keep_top_k: int = 100,
        match_thr: float = 0.4,
    ) -> None:
        self._uni = (
            model
            if isinstance(model, WeDetectUniPredictor)
            else WeDetectUniPredictor(
                model,
                score_thr=proposal_thr,
                iou_thr=iou_thr,
                keep_top_k=keep_top_k,
            )
        )
        emb = jnp.asarray(vocab_embeddings, dtype=jnp.float32)
        expected_dim = self._uni.model.config.embed_dims
        if emb.ndim != 2 or emb.shape[1] != expected_dim:
            msg = f"Expected vocab_embeddings of shape (K, {expected_dim}), got shape {emb.shape}."
            raise ValueError(msg)
        self._vocab_embeddings: jax.Array = (
            l2_normalize(emb, axis=-1, eps=1e-12) if normalize_vocab else emb
        )
        if class_names is not None and len(class_names) != emb.shape[0]:
            msg = (
                f"class_names length ({len(class_names)}) must match "
                f"vocab_embeddings rows ({emb.shape[0]})."
            )
            raise ValueError(msg)
        self._class_names = tuple(class_names) if class_names is not None else None
        self.proposal_thr = proposal_thr
        self.iou_thr = iou_thr
        self.keep_top_k = keep_top_k
        self.match_thr = match_thr

    @property
    def uni_predictor(self) -> WeDetectUniPredictor:
        """Underlying :class:`WeDetectUniPredictor`."""
        return self._uni

    @property
    def vocab_embeddings(self) -> jax.Array:
        """Stored ``(K, embed_dims)`` vocabulary embedding matrix."""
        return self._vocab_embeddings

    @property
    def class_names(self) -> tuple[str, ...] | None:
        """Stored vocabulary class names."""
        return self._class_names

    @classmethod
    def from_pretrained(
        cls,
        vocab_embeddings: jax.Array | np.ndarray | str | Path,
        *,
        class_names: Sequence[str] | None = None,
        model_name: str = "wedetect_base_uni",
        weights_path: str | Path | None = None,
        precision: Precision = Precision.FLOAT32,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        match_thr: float = 0.4,
    ) -> WeDetectAnythingPredictor:
        """Load a pretrained :class:`WeDetectAnythingPredictor` with a vocabulary bank."""
        emb_array: jax.Array | np.ndarray = (
            np.load(vocab_embeddings)
            if isinstance(vocab_embeddings, (str, Path))
            else vocab_embeddings
        )
        uni = WeDetectUniPredictor.from_pretrained(
            model_name=model_name,
            weights_path=weights_path,
            precision=precision,
            cache_dir=cache_dir,
            force_download=force_download,
        )
        return cls(uni, emb_array, class_names=class_names, match_thr=match_thr)

    def predict(
        self,
        image: Image.Image | np.ndarray | str | Path,
        *,
        proposal_thr: float | None = None,
        iou_thr: float | None = None,
        keep_top_k: int | None = None,
        match_thr: float | None = None,
    ) -> DetectionResult:
        """Run prompt-free detection: proposals -> class-agnostic NMS -> vocab matching."""
        proposals = self._uni.extract_proposals(
            image,
            score_thr=self.proposal_thr if proposal_thr is None else proposal_thr,
            iou_thr=self.iou_thr if iou_thr is None else iou_thr,
            keep_top_k=self.keep_top_k if keep_top_k is None else keep_top_k,
        )
        return WeDetectUniPredictor.score_historical_proposals(
            proposals,
            self._vocab_embeddings,
            class_names=self._class_names,
            match_thr=self.match_thr if match_thr is None else match_thr,
            normalize_text=False,
        )


def _encode_ref_prompt_ids(
    tokenizer: Any,
    query: str,
    num_proposals: int,
    num_image_tokens: int,
    *,
    image_token_id: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
    object_token_id: int,
    vocab_size: int,
) -> np.ndarray:
    """Encode a referring expression prompt into ``(1, S)`` ``int32`` token IDs.

    Supports HuggingFace ``tokenizers.Tokenizer`` instances (preferred) as well as
    callable encoders ``(str) -> Sequence[int]`` for tests and custom tokenizers.
    Guarantees exact counts of ``image_token_id`` and ``object_token_id`` placeholders.
    """
    prompt = build_referring_prompt(query, num_proposals, num_image_tokens)

    if tokenizer is not None:
        raw_ids: list[int]
        if hasattr(tokenizer, "encode"):
            try:
                encoded = tokenizer.encode(prompt, add_special_tokens=False)
            except TypeError:
                encoded = tokenizer.encode(prompt)
            raw_ids = list(encoded.ids) if hasattr(encoded, "ids") else [int(i) for i in encoded]
        elif callable(tokenizer):
            called: Any = tokenizer(prompt)
            raw_ids = [int(i) for i in called]
        else:
            msg = "tokenizer must provide an .encode(text) method or be callable."
            raise TypeError(msg)

        ids_arr = np.asarray(raw_ids, dtype=np.int32)
        n_img = int(np.sum(ids_arr == image_token_id))
        n_obj = int(np.sum(ids_arr == object_token_id))
        if n_img == num_image_tokens and n_obj == num_proposals:
            return ids_arr[None, :]

    # Deterministic fallback layout preserving exact Qwen3-VL placeholder semantics
    # when a custom/synthetic tokenizer does not register special tokens.
    reserved = {image_token_id, vision_start_token_id, vision_end_token_id, object_token_id}
    safe_ids = [i for i in range(min(vocab_size, 256)) if i not in reserved]
    if not safe_ids:
        safe_ids = [0]
    query_tokens = [safe_ids[b % len(safe_ids)] for b in query.encode("utf-8")[:64]]
    if not query_tokens:
        query_tokens = [safe_ids[0]]

    assembled = [
        vision_start_token_id,
        *([image_token_id] * num_image_tokens),
        vision_end_token_id,
        *query_tokens,
        *([object_token_id] * num_proposals),
    ]
    return np.asarray(assembled, dtype=np.int32)[None, :]


class WeDetectRefPredictor:
    """End-to-end Referring Expression Comprehension predictor (WeDetect-Uni + WeDetect-Ref).

    Runs a single non-autoregressive :class:`WeDetectRef` forward pass to score all
    proposals in parallel against a natural-language referring expression.

    Args:
        ref_model: Initialized :class:`WeDetectRef` Flax NNX module.
        proposal_predictor: Optional :class:`WeDetectUniPredictor` (or :class:`WeDetectUni`)
            used by :meth:`predict` for automatic proposal generation.
        tokenizer: Optional Qwen3-VL ``tokenizers.Tokenizer`` (or callable) for prompt encoding.
        min_pixels: Optional minimum pixel budget override for :func:`preprocess_ref_image`.
        max_pixels: Optional maximum pixel budget override for :func:`preprocess_ref_image`.
        enable_cache: Activate persistent XLA compilation cache on construction.
    """

    def __init__(
        self,
        ref_model: WeDetectRef,
        *,
        proposal_predictor: WeDetectUniPredictor | WeDetectUni | None = None,
        tokenizer: Any = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        enable_cache: bool = False,
    ) -> None:
        self._ref_model = ref_model
        if isinstance(proposal_predictor, WeDetectUni):
            self._proposal_predictor: WeDetectUniPredictor | None = WeDetectUniPredictor(
                proposal_predictor
            )
        else:
            self._proposal_predictor = proposal_predictor
        self._tokenizer = tokenizer
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        _enable_cache_if_requested(enable_cache)

    @property
    def ref_model(self) -> WeDetectRef:
        """Underlying :class:`WeDetectRef` model."""
        return self._ref_model

    @property
    def proposal_predictor(self) -> WeDetectUniPredictor | None:
        """Attached :class:`WeDetectUniPredictor`, if configured."""
        return self._proposal_predictor

    @classmethod
    def from_pretrained(
        cls,
        ref_model_name: str = "wedetect_ref_2b",
        *,
        ref_weights_path: str | Path | None = None,
        uni_model_name: str | None = "wedetect_base_uni",
        uni_weights_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        precision: Precision = Precision.BFLOAT16,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        enable_cache: bool = True,
    ) -> WeDetectRefPredictor:
        """Load pretrained :class:`WeDetectRef` (and optional :class:`WeDetectUni`) weights."""
        from wedetect_jax.weights import download_pretrained, load_wedetect_ref_weights

        dtype = precision.to_dtype()
        if ref_model_name == "wedetect_ref_2b":
            cfg = wedetect_ref_2b_config(dtype=dtype, param_dtype=dtype)
        elif ref_model_name == "wedetect_ref_4b":
            cfg = wedetect_ref_4b_config(dtype=dtype, param_dtype=dtype)
        else:
            msg = (
                f"Unknown WeDetect-Ref model {ref_model_name!r}; "
                "expected 'wedetect_ref_2b' or 'wedetect_ref_4b'."
            )
            raise ValueError(msg)

        ref_model = WeDetectRef(cfg, rngs=nnx.Rngs(0))
        resolved_ref = (
            Path(ref_weights_path)
            if ref_weights_path is not None
            else Path(
                download_pretrained(
                    ref_model_name,
                    cache_dir=cache_dir,
                    force_download=force_download,
                )
            )
        )
        load_wedetect_ref_weights(ref_model, resolved_ref, strict=True)

        tokenizer: Any = None
        tok_candidate = Path(tokenizer_path) if tokenizer_path is not None else None
        if tok_candidate is None and resolved_ref.is_dir():
            maybe_tok = resolved_ref / "tokenizer.json"
            if maybe_tok.is_file():
                tok_candidate = maybe_tok
        if tok_candidate is not None:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(tok_candidate))

        uni_predictor = (
            WeDetectUniPredictor.from_pretrained(
                model_name=uni_model_name,
                weights_path=uni_weights_path,
                precision=Precision.FLOAT32,
                cache_dir=cache_dir,
                force_download=force_download,
                enable_cache=False,
            )
            if uni_model_name is not None
            else None
        )
        return cls(
            ref_model,
            proposal_predictor=uni_predictor,
            tokenizer=tokenizer,
            enable_cache=enable_cache,
        )

    def score_proposals(
        self,
        image: Image.Image | np.ndarray | str | Path,
        query: str,
        proposals: np.ndarray,
        *,
        proposal_scores: np.ndarray | None = None,
        score_thr: float = 0.0,
        top_k: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        do_resize: bool = True,
    ) -> ReferringResult:
        """Score explicit ``(M, 4)`` candidate ``xyxy`` proposals in one forward pass.

        Args:
            image: Input PIL image, HWC NumPy array, or image file path.
            query: Natural-language referring expression (Chinese or English).
            proposals: ``(M, 4)`` candidate boxes in original image coordinates.
            proposal_scores: Optional ``(M,)`` objectness scores to keep aligned.
            score_thr: Minimum referring probability to retain.
            top_k: Optional maximum number of ranked boxes to return.
            min_pixels: Optional minimum pixel budget override for Qwen3-VL preprocessing.
            max_pixels: Optional maximum pixel budget override for Qwen3-VL preprocessing.
            do_resize: Whether to apply :func:`smart_resize` before patchification.

        Returns:
            :class:`ReferringResult` sorted by descending referring probability.
        """
        boxes_np = np.asarray(proposals, dtype=np.float32)
        if boxes_np.ndim != 2 or boxes_np.shape[1] != 4:
            msg = f"Expected proposals of shape (M, 4), got {boxes_np.shape}."
            raise ValueError(msg)
        if boxes_np.shape[0] == 0:
            return ReferringResult(
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                query=query,
                proposal_scores=(
                    np.empty((0,), dtype=np.float32) if proposal_scores is not None else None
                ),
            )

        pil_rgb = load_image_rgb(image)
        vcfg = self._ref_model.config.vision_config
        prep = preprocess_ref_image(
            pil_rgb,
            patch_size=vcfg.patch_size,
            temporal_patch_size=vcfg.temporal_patch_size,
            merge_size=vcfg.spatial_merge_size,
            min_pixels=self.min_pixels if min_pixels is None else min_pixels,
            max_pixels=self.max_pixels if max_pixels is None else max_pixels,
            do_resize=do_resize,
        )
        grid_thw = (
            int(prep.image_grid_thw[0, 0]),
            int(prep.image_grid_thw[0, 1]),
            int(prep.image_grid_thw[0, 2]),
        )
        merge = vcfg.spatial_merge_size
        num_image_tokens = (grid_thw[0] * grid_thw[1] * grid_thw[2]) // (merge * merge)
        num_proposals = int(boxes_np.shape[0])

        rcfg = self._ref_model.config
        input_ids_np = _encode_ref_prompt_ids(
            self._tokenizer,
            query,
            num_proposals,
            num_image_tokens,
            image_token_id=rcfg.image_token_id,
            vision_start_token_id=rcfg.vision_start_token_id,
            vision_end_token_id=rcfg.vision_end_token_id,
            object_token_id=rcfg.object_token_id,
            vocab_size=rcfg.text_config.vocab_size,
        )

        probs_seq = _jit_forward_ref(
            self._ref_model,
            jnp.asarray(input_ids_np, dtype=jnp.int32),
            jnp.asarray(prep.pixel_values, dtype=rcfg.dtype),
            grid_thw,
            jnp.asarray(boxes_np[None, ...], dtype=jnp.float32),
            jnp.asarray([[prep.ori_size[0], prep.ori_size[1]]], dtype=jnp.float32),
        )
        obj_mask = input_ids_np[0] == rcfg.object_token_id
        ref_scores = np.asarray(probs_seq[0, :, 0], dtype=np.float32)[obj_mask]

        keep = np.nonzero(ref_scores >= score_thr)[0]
        if keep.size == 0:
            return ReferringResult(
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                query=query,
                proposal_scores=(
                    np.empty((0,), dtype=np.float32) if proposal_scores is not None else None
                ),
            )

        order = keep[np.argsort(-ref_scores[keep], kind="mergesort")]
        if top_k is not None and top_k >= 0 and order.size > top_k:
            order = order[:top_k]

        aligned_prop_scores = (
            np.asarray(proposal_scores, dtype=np.float32)[order]
            if proposal_scores is not None
            else None
        )
        return ReferringResult(
            boxes=boxes_np[order],
            scores=ref_scores[order],
            query=query,
            proposal_scores=aligned_prop_scores,
        )

    def predict(
        self,
        image: Image.Image | np.ndarray | str | Path,
        query: str,
        *,
        proposal_thr: float = 0.1,
        proposal_iou_thr: float = 0.7,
        max_proposals: int = 100,
        score_thr: float = 0.3,
        top_k: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        do_resize: bool = True,
    ) -> ReferringResult:
        """Run end-to-end ``WeDetectUni -> WeDetectRef`` referring expression comprehension."""
        if self._proposal_predictor is None:
            msg = (
                "WeDetectRefPredictor.predict() requires a proposal_predictor "
                "(pass proposal_predictor= on init or call score_proposals() with explicit boxes)."
            )
            raise RuntimeError(msg)

        pil_rgb = load_image_rgb(image)
        proposals = self._proposal_predictor.extract_proposals(
            pil_rgb,
            score_thr=proposal_thr,
            iou_thr=proposal_iou_thr,
            keep_top_k=max_proposals,
        )
        return self.score_proposals(
            pil_rgb,
            query,
            proposals.boxes,
            proposal_scores=proposals.scores,
            score_thr=score_thr,
            top_k=top_k,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            do_resize=do_resize,
        )


__all__ = [
    "DetectionResult",
    "ProposalResult",
    "ReferringResult",
    "WeDetectAnythingPredictor",
    "WeDetectPredictor",
    "WeDetectRefPredictor",
    "WeDetectUniPredictor",
]
