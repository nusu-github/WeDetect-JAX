"""Prompt-free open-world vocabulary matching helpers for WeDetect-Anything.

Matches BN-normalized proposal embeddings from :class:`WeDetectUni` against a
precomputed bank of L2-normalized text embeddings using each proposal's
originating FPN level's ``(exp(logit_scale), bias)`` constants:
``sigmoid((emb @ txt^T) * scale + bias)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import jax
import jax.numpy as jnp

from wedetect_jax.backbones._xlm_roberta import l2_normalize
from wedetect_jax.models._config import WeDetectAnythingResult

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from wedetect_jax.models._uni import WeDetectUni


class BaseUniMeta(TypedDict):
    """Per-level anchor counts and retrieval calibration constants."""

    grid_size: tuple[int, ...]
    logit_scale_exp: tuple[float, ...]
    bias: tuple[float, ...]


# Official WeDetect-Base-Uni per-level retrieval constants from upstream
# ``wedetect_anything/infer_anything.py`` (640x640 input -> 80^2, 40^2, 20^2).
DEFAULT_BASE_UNI_META: BaseUniMeta = {
    "grid_size": (6400, 1600, 400),
    "logit_scale_exp": (0.060884383, 0.19966304, 0.27937073),
    "bias": (-12.315344, -10.9335, -9.573644),
}


def build_level_constants(
    grid_sizes: Sequence[int],
    logit_scale_exp: jax.Array | np.ndarray | Sequence[float],
    bias: jax.Array | np.ndarray | Sequence[float],
) -> tuple[jax.Array, jax.Array]:
    """Broadcast per-level ``(exp(logit_scale), bias)`` constants to length ``sum(grid_sizes)``.

    Args:
        grid_sizes: Number of anchor cells per FPN level (e.g. ``(6400, 1600, 400)``).
        logit_scale_exp: Per-level ``exp(logit_scale)`` values of length ``num_levels``.
        bias: Per-level contrastive bias values of length ``num_levels``.

    Returns:
        Tuple ``(anchor_scales, anchor_biases)``, each of shape ``(N,)`` in ``float32``.
    """
    scale_arr = jnp.asarray(logit_scale_exp, dtype=jnp.float32)
    bias_arr = jnp.asarray(bias, dtype=jnp.float32)
    if len(grid_sizes) != scale_arr.shape[0] or len(grid_sizes) != bias_arr.shape[0]:
        msg = (
            f"grid_sizes ({len(grid_sizes)}), logit_scale_exp ({scale_arr.shape[0]}), "
            f"and bias ({bias_arr.shape[0]}) must have equal length."
        )
        raise ValueError(msg)

    scales = jnp.concatenate(
        [jnp.full((n,), scale_arr[i], dtype=jnp.float32) for i, n in enumerate(grid_sizes)],
        axis=0,
    )
    biases = jnp.concatenate(
        [jnp.full((n,), bias_arr[i], dtype=jnp.float32) for i, n in enumerate(grid_sizes)],
        axis=0,
    )
    return scales, biases


def match_proposals_to_vocab(
    proposal_embeds: jax.Array,
    text_embeddings: jax.Array,
    proposal_scales: jax.Array,
    proposal_biases: jax.Array,
    *,
    proposal_bboxes: jax.Array | None = None,
    match_thr: float = 0.4,
    normalize_text: bool = False,
    return_all_probs: bool = False,
) -> WeDetectAnythingResult:
    """Match proposal embeddings against a text vocabulary bank in pure static-shape JAX.

    Computes ``probs = sigmoid((proposal_embeds @ text_embeddings^T) * scale + bias)``
    matching ``wedetect_anything/infer_anything.py`` and ``eval_retrieval/retrieval_metric.py``.
    Uses static shapes and boolean masks so the function can be traced under ``jax.jit``.

    Args:
        proposal_embeds: BN-normalized proposal embeddings of shape ``(..., M, D)``.
        text_embeddings: Pre-encoded (L2-normalized) vocabulary embeddings of shape ``(V, D)``.
        proposal_scales: Per-proposal ``exp(logit_scale)`` of shape ``(..., M)``.
        proposal_biases: Per-proposal contrastive bias of shape ``(..., M)``.
        proposal_bboxes: Optional proposal boxes ``(..., M, 4)``. If ``None``, a zero array
            of shape ``(..., M, 4)`` is placed in the returned result.
        match_thr: Minimum top-1 sigmoid probability to mark a proposal as matched.
        normalize_text: Whether to L2-normalize ``text_embeddings`` before scoring
            (``False`` when ``text_embeddings`` are already unit-norm like ``prompt_free.npy``).
        return_all_probs: If ``True``, include the full ``(..., M, V)`` probability matrix
            (useful for image-level object retrieval evaluation).

    Returns:
        :class:`WeDetectAnythingResult` with ``scores``, ``labels``, ``bboxes``,
        ``keep_mask``, and optional ``all_probs``.
    """
    emb = proposal_embeds.astype(jnp.float32)
    txt = text_embeddings.astype(jnp.float32)
    if normalize_text:
        txt = l2_normalize(txt, axis=-1, eps=1e-12)

    scales = proposal_scales.astype(jnp.float32)
    biases = proposal_biases.astype(jnp.float32)

    sim = jnp.einsum("...md,vd->...mv", emb, txt)
    logits = sim * scales[..., None] + biases[..., None]
    probs = jax.nn.sigmoid(logits)

    labels = jnp.argmax(probs, axis=-1).astype(jnp.int32)
    scores = jnp.max(probs, axis=-1)
    keep_mask = scores >= match_thr

    if proposal_bboxes is None:
        bboxes = jnp.zeros((*proposal_embeds.shape[:-1], 4), dtype=jnp.float32)
    else:
        bboxes = proposal_bboxes

    return WeDetectAnythingResult(
        scores=scores,
        labels=labels,
        bboxes=bboxes,
        keep_mask=keep_mask,
        all_probs=probs if return_all_probs else None,
    )


class WeDetectAnything:
    """Stateless wrapper pairing :class:`WeDetectUni` with a vocabulary embedding bank.

    Args:
        proposal_model: :class:`WeDetectUni` proposal generator.
        text_embeddings: Vocabulary text embeddings of shape ``(V, embed_dims)``.
        vocab_names: Optional sequence of ``V`` human-readable category names.
        normalize_text: Whether to L2-normalize ``text_embeddings`` on initialization.
    """

    def __init__(
        self,
        proposal_model: WeDetectUni,
        text_embeddings: jax.Array | np.ndarray,
        *,
        vocab_names: Sequence[str] | None = None,
        normalize_text: bool = False,
    ) -> None:
        self.proposal_model = proposal_model
        txt = jnp.asarray(text_embeddings, dtype=jnp.float32)
        if txt.ndim != 2 or txt.shape[1] != proposal_model.config.embed_dims:
            msg = (
                f"Expected text_embeddings of shape (V, {proposal_model.config.embed_dims}), "
                f"got {txt.shape}."
            )
            raise ValueError(msg)
        self.text_embeddings: jax.Array = (
            l2_normalize(txt, axis=-1, eps=1e-12) if normalize_text else txt
        )
        if vocab_names is not None and len(vocab_names) != txt.shape[0]:
            msg = (
                f"vocab_names length ({len(vocab_names)}) must match "
                f"text_embeddings rows ({txt.shape[0]})."
            )
            raise ValueError(msg)
        self.vocab_names: tuple[str, ...] | None = (
            tuple(vocab_names) if vocab_names is not None else None
        )

    def match_proposals(
        self,
        proposal_embeds: jax.Array,
        proposal_bboxes: jax.Array,
        proposal_scales: jax.Array,
        proposal_biases: jax.Array,
        *,
        match_thr: float = 0.4,
        return_all_probs: bool = False,
    ) -> WeDetectAnythingResult:
        """Match selected proposals against the stored vocabulary embeddings."""
        return match_proposals_to_vocab(
            proposal_embeds,
            self.text_embeddings,
            proposal_scales,
            proposal_biases,
            proposal_bboxes=proposal_bboxes,
            match_thr=match_thr,
            normalize_text=False,
            return_all_probs=return_all_probs,
        )

    def score_all_anchors(
        self,
        images: jax.Array,
        *,
        match_thr: float = 0.4,
        return_all_probs: bool = False,
    ) -> WeDetectAnythingResult:
        """Run :class:`WeDetectUni` and score every anchor embedding against the vocabulary."""
        out = self.proposal_model(images, train=False)
        h, w = images.shape[1], images.shape[2]
        grid_sizes = self.proposal_model.get_level_grid_sizes((h, w))
        anchor_scales, anchor_biases = build_level_constants(
            grid_sizes, out.logit_scale_exp, out.bias
        )
        batch_size = images.shape[0]
        scales_b = jnp.broadcast_to(anchor_scales[None, :], (batch_size, anchor_scales.shape[0]))
        biases_b = jnp.broadcast_to(anchor_biases[None, :], (batch_size, anchor_biases.shape[0]))
        return match_proposals_to_vocab(
            out.cls_embeds,
            self.text_embeddings,
            scales_b,
            biases_b,
            proposal_bboxes=out.bboxes,
            match_thr=match_thr,
            normalize_text=False,
            return_all_probs=return_all_probs,
        )


__all__ = [
    "DEFAULT_BASE_UNI_META",
    "WeDetectAnything",
    "build_level_constants",
    "match_proposals_to_vocab",
]
