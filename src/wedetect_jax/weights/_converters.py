"""PyTorch / MMDetection state-dict converters for :class:`WeDetect` and :class:`WeDetectUni`.

Supports both official MMDetection checkpoints (``backbone.image_model.model.*``,
``backbone.text_model.*``, ``neck.*``, ``bbox_head.head_module.*``) and standalone
deployment key layouts (``image_model.*`` / ``backbone.*``, ``text_model.*``,
``neck.*``, ``head_module.*`` / ``bbox_head.*``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from wedetect_jax.weights._pytorch_io import (
    WeightLoadReport,
    flatten_nnx_state_dict,
    resolve_state_dict,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from wedetect_jax.models._detector import WeDetect
    from wedetect_jax.models._uni import WeDetectUni

_WRAPPER_PREFIXES = ("module.", "_orig_mod.")
_IGNORED_SUFFIXES = (
    ".num_batches_tracked",
    ".embeddings.position_ids",
    ".embeddings.token_type_ids",
)
_IGNORED_EXACT_KEYS = frozenset(
    {
        "bbox_head.head_module.proj",
        "bbox_head.proj",
        "head_module.proj",
    }
)
_UNUSED_CONVNEXT_HEAD_PREFIXES = (
    "backbone.image_model.model.norm.",
    "backbone.image_model.model.head.",
    "backbone.norm.",
    "backbone.head.",
    "image_model.norm.",
    "image_model.head.",
)

_RE_DOWNSAMPLE = re.compile(r"^image_model\.downsample_layers\.([0-3])\.([01])\.(.+)$")
_RE_XLM_LAYER = re.compile(r"^(text_model\.model\.encoder)\.layer\.(\d+)\.(.+)$")
_RE_HEAD_MMDET_CONV_BN = re.compile(
    r"^(bbox_head\.(?:reg_preds|cls_preds)\.\d+)\.([01])\.(conv|bn)\.(.+)$"
)
_RE_HEAD_MMDET_CONV2 = re.compile(r"^(bbox_head\.(?:reg_preds|cls_preds)\.\d+)\.2\.([^.]+)$")
_RE_HEAD_STANDALONE_SEQ = re.compile(
    r"^(bbox_head\.(?:reg_preds|cls_preds)\.\d+)\.([01346])\.([^.]+)$"
)

_NECK_MODULE_RENAMES: tuple[tuple[str, str], ...] = (
    ("neck.Bifusion0.", "neck.bifusion0."),
    ("neck.Bifusion1.", "neck.bifusion1."),
    ("neck.Rep_p4.", "neck.rep_p4."),
    ("neck.Rep_p3.", "neck.rep_p3."),
    ("neck.Rep_n3.", "neck.rep_n3."),
    ("neck.Rep_n4.", "neck.rep_n4."),
)

_STANDALONE_SEQ_MAP: dict[str, str] = {
    "0": "conv0.conv",
    "1": "conv0.bn",
    "3": "conv1.conv",
    "4": "conv1.bn",
    "6": "conv2",
}


def strip_wrapper_prefixes(key: str) -> str:
    """Strip DDP ``module.`` and ``torch.compile`` ``_orig_mod.`` prefixes."""
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def convert_pytorch_leaf(
    mapped_key: str,
    array: np.ndarray,
    target_vars: Mapping[str, Any],
) -> tuple[str, np.ndarray] | None:
    """Resolve PyTorch leaf name to Flax NNX variable key and transpose kernel axes.

    Axis permutations applied when targeting ``*.kernel``:
    - 2D ``Linear`` ``(O, I)`` -> ``(I, O)`` via ``(1, 0)``.
    - 4D ``Conv2d`` ``(O, I, kH, kW)``, depthwise ``Conv2d`` ``(C, 1, kH, kW)``, and
      ``ConvTranspose2d`` ``(I, O, kH, kW)`` (matching Flax ``transpose_kernel=True``)
      -> ``(2, 3, 1, 0)``.
    - 5D ``Conv3d`` ``(O, I, kD, kH, kW)`` -> ``(kD, kH, kW, I, O)`` via ``(2, 3, 4, 1, 0)``.
    """
    if mapped_key in target_vars:
        return mapped_key, array

    if "." not in mapped_key:
        return None
    prefix, leaf = mapped_key.rsplit(".", 1)

    if leaf == "running_mean":
        cand = f"{prefix}.mean"
        return (cand, array) if cand in target_vars else None
    if leaf == "running_var":
        cand = f"{prefix}.var"
        return (cand, array) if cand in target_vars else None
    if leaf == "weight":
        # Check embedding before kernel so 2D nn.Embedding weights are never transposed.
        embed_key = f"{prefix}.embedding"
        if embed_key in target_vars:
            return embed_key, array
        scale_key = f"{prefix}.scale"
        if scale_key in target_vars:
            return scale_key, array
        kernel_key = f"{prefix}.kernel"
        if kernel_key in target_vars:
            if array.ndim == 4:
                # Conv2d (O, I, kH, kW) -> (kH, kW, I, O) and
                # ConvTranspose2d(transpose_kernel=True) (I, O, kH, kW) -> (kH, kW, O, I).
                return kernel_key, np.transpose(array, (2, 3, 1, 0))
            if array.ndim == 2:
                # Linear (O, I) -> (I, O).
                return kernel_key, np.transpose(array, (1, 0))
            if array.ndim == 5:
                # Conv3d (O, I, kD, kH, kW) -> (kD, kH, kW, I, O).
                return kernel_key, np.transpose(array, (2, 3, 4, 1, 0))
            return kernel_key, array

    return None


def _map_wedetect_key(clean_key: str) -> str:
    """Translate MMDet or standalone WeDetect PyTorch key paths to Flax NNX paths."""
    key = clean_key

    # 1. Top-level prefix normalization.
    if key.startswith("backbone.image_model.model."):
        key = "image_model." + key[len("backbone.image_model.model.") :]
    elif key.startswith("backbone.text_model."):
        key = "text_model." + key[len("backbone.text_model.") :]
    elif key.startswith("backbone."):
        key = "image_model." + key[len("backbone.") :]
    elif key.startswith("bbox_head.head_module."):
        key = "bbox_head." + key[len("bbox_head.head_module.") :]
    elif key.startswith("head_module."):
        key = "bbox_head." + key[len("head_module.") :]

    # 2. ConvNeXt downsample_layers Sequential indexing: {i}.{k}. -> {i}.layers.{k}.
    if (match := _RE_DOWNSAMPLE.match(key)) is not None:
        stage_i, sub_k, tail = match.group(1), match.group(2), match.group(3)
        return f"image_model.downsample_layers.{stage_i}.layers.{sub_k}.{tail}"

    # 3. XLM-RoBERTa structural normalization.
    if key.startswith("text_model."):
        if key.startswith(("text_model.embeddings.", "text_model.encoder.", "text_model.pooler.")):
            key = "text_model.model." + key[len("text_model.") :]
        key = key.replace(".LayerNorm.", ".layer_norm.")
        key = key.replace(".attention.self.", ".attention.self_attn.")
        if (match := _RE_XLM_LAYER.match(key)) is not None:
            key = f"{match.group(1)}.layers.{match.group(2)}.{match.group(3)}"
        return key

    # 4. CSPRepBiFPANNeck casing & ConvBNAct `.block.` unwrap (preserving `.m.block.{k}.`).
    if key.startswith("neck."):
        for src_prefix, dst_prefix in _NECK_MODULE_RENAMES:
            if key.startswith(src_prefix):
                key = dst_prefix + key[len(src_prefix) :]
                break
        key = key.replace(".block.conv.", ".conv.").replace(".block.bn.", ".bn.")
        return key

    # 5. Detection head branch remapping (supports MMDet and standalone Sequential layouts).
    if key.startswith("bbox_head."):
        if (match := _RE_HEAD_MMDET_CONV_BN.match(key)) is not None:
            return f"{match.group(1)}.conv{match.group(2)}.{match.group(3)}.{match.group(4)}"
        if (match := _RE_HEAD_MMDET_CONV2.match(key)) is not None:
            return f"{match.group(1)}.conv2.{match.group(2)}"
        if (match := _RE_HEAD_STANDALONE_SEQ.match(key)) is not None:
            sub = _STANDALONE_SEQ_MAP[match.group(2)]
            return f"{match.group(1)}.{sub}.{match.group(3)}"

    return key


def _is_skipped_vision_key(clean_key: str, *, has_text_model: bool, has_pooler: bool) -> bool:
    if clean_key.endswith(_IGNORED_SUFFIXES) or clean_key in _IGNORED_EXACT_KEYS:
        return True
    if clean_key.startswith(_UNUSED_CONVNEXT_HEAD_PREFIXES):
        return True
    if not has_text_model and clean_key.startswith(("backbone.text_model.", "text_model.")):
        return True
    return not has_pooler and clean_key.startswith(
        (
            "backbone.text_model.model.pooler.",
            "backbone.text_model.pooler.",
            "text_model.model.pooler.",
            "text_model.pooler.",
        )
    )


def _apply_wedetect_state_dict(
    target_vars: Mapping[str, Any],
    state_dict: Mapping[str, np.ndarray | jax.Array],
    *,
    model_label: str,
    has_text_model: bool,
    strict: bool,
) -> WeightLoadReport:
    has_pooler = any(k.startswith("text_model.model.pooler.") for k in target_vars)

    loaded_targets: set[str] = set()
    unexpected_keys: list[str] = []
    skipped_keys: list[str] = []
    updates: dict[str, jax.Array] = {}

    for raw_key, raw_tensor in state_dict.items():
        clean_key = strip_wrapper_prefixes(raw_key)
        if _is_skipped_vision_key(clean_key, has_text_model=has_text_model, has_pooler=has_pooler):
            skipped_keys.append(raw_key)
            continue

        mapped_key = _map_wedetect_key(clean_key)
        arr = np.asarray(raw_tensor)
        resolved = convert_pytorch_leaf(mapped_key, arr, target_vars)
        if resolved is None:
            unexpected_keys.append(raw_key)
            continue

        nnx_key, converted = resolved
        if nnx_key in loaded_targets:
            msg = f"Duplicate mapping to target NNX key '{nnx_key}' from source key '{raw_key}'."
            raise ValueError(msg)

        target_var = target_vars[nnx_key]
        expected_shape = tuple(target_var[...].shape)
        if tuple(converted.shape) != expected_shape:
            msg = (
                f"Shape mismatch loading '{raw_key}' -> '{nnx_key}': "
                f"expected {expected_shape}, got {tuple(converted.shape)}."
            )
            raise ValueError(msg)

        updates[nnx_key] = jnp.asarray(converted, dtype=target_var[...].dtype)
        loaded_targets.add(nnx_key)

    raw_missing = sorted(set(target_vars.keys()) - loaded_targets)
    missing_keys: list[str] = []
    for key in raw_missing:
        # WeDetect uses raw [CLS] hidden state (never pooler_output), so pooler weights are
        # optional if a pruned checkpoint omits them.
        if key.startswith("text_model.model.pooler."):
            skipped_keys.append(key)
        else:
            missing_keys.append(key)

    unexpected_sorted = sorted(unexpected_keys)
    if strict and (missing_keys or unexpected_sorted):
        msg = (
            f"Strict {model_label} weight load failed: "
            f"{len(missing_keys)} missing keys ({missing_keys[:5]}), "
            f"{len(unexpected_sorted)} unexpected keys ({unexpected_sorted[:5]})."
        )
        raise ValueError(msg)

    for nnx_key, value in updates.items():
        target_vars[nnx_key][...] = value

    return WeightLoadReport(
        loaded_count=len(updates),
        missing_keys=tuple(missing_keys),
        unexpected_keys=tuple(unexpected_sorted),
        skipped_keys=tuple(sorted(skipped_keys)),
    )


def load_wedetect_pytorch_weights(
    model: WeDetect,
    state_dict_or_path: Mapping[str, np.ndarray | jax.Array] | str | Path,
    *,
    strict: bool = True,
) -> WeightLoadReport:
    """Load PyTorch / MMDet WeDetect weights into a Flax NNX :class:`WeDetect` model.

    Handles both MMDetection checkpoints (``backbone.image_model.model.*``,
    ``backbone.text_model.*``, ``neck.*``, ``bbox_head.head_module.*``) and standalone
    ``deploy/test_coco_pytorch.py`` key layouts (``image_model.*`` / ``backbone.*``,
    ``text_model.*``, ``neck.*``, ``head_module.*``). Safely skips unused
    ``num_batches_tracked``, ConvNeXt classifier ``norm.*``/``head.*``, and optional
    XLM-RoBERTa ``pooler.*`` entries.

    Args:
        model: Target :class:`WeDetect` instance updated in-place.
        state_dict_or_path: Preloaded state dict or path to a ``.pth`` / ``.safetensors`` file.
        strict: If ``True``, raise ``ValueError`` when any required target variable is missing
            or any non-ignored source key is unexpected.

    Returns:
        :class:`WeightLoadReport` summarizing loaded, missing, unexpected, and skipped keys.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: On shape mismatch, duplicate mapping, or strict key mismatch.
    """
    state_dict = resolve_state_dict(state_dict_or_path)
    target_vars = flatten_nnx_state_dict(model)
    return _apply_wedetect_state_dict(
        target_vars,
        state_dict,
        model_label="WeDetect",
        has_text_model=model.text_model is not None,
        strict=strict,
    )


def load_wedetect_uni_pytorch_weights(
    model: WeDetectUni,
    state_dict_or_path: Mapping[str, np.ndarray | jax.Array] | str | Path,
    *,
    strict: bool = True,
) -> WeightLoadReport:
    """Load PyTorch / MMDet WeDetect-Uni weights into a Flax NNX :class:`WeDetectUni` model.

    Loads the vision backbone, ``CSPRepBiFPANNeck``, ``YOLOWorldHeadModule``, and
    learnable ``embeddings`` (``[256, 768]``), supporting both MMDetection and standalone
    ``wedetect_anything/models.py`` / ``generate_proposal.py`` key layouts.

    Args:
        model: Target :class:`WeDetectUni` instance updated in-place.
        state_dict_or_path: Preloaded state dict or path to a ``.pth`` / ``.safetensors`` file.
        strict: If ``True``, raise ``ValueError`` when any target variable is missing
            or any non-ignored source key is unexpected.

    Returns:
        :class:`WeightLoadReport` summarizing loaded, missing, unexpected, and skipped keys.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: On shape mismatch, duplicate mapping, or strict key mismatch.
    """
    state_dict = resolve_state_dict(state_dict_or_path)
    target_vars = flatten_nnx_state_dict(model)
    return _apply_wedetect_state_dict(
        target_vars,
        state_dict,
        model_label="WeDetectUni",
        has_text_model=False,
        strict=strict,
    )
