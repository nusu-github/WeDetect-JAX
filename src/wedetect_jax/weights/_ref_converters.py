"""HuggingFace / PyTorch state-dict converter for :class:`WeDetectRef` and
:class:`WeDetectRefGrounding` (Qwen3-VL + DeepStack RoIAlign + REC / LM head).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from wedetect_jax.ref._model import WeDetectRef, WeDetectRefGrounding
from wedetect_jax.weights._converters import convert_pytorch_leaf, strip_wrapper_prefixes
from wedetect_jax.weights._pytorch_io import (
    WeightLoadReport,
    flatten_nnx_state_dict,
    resolve_state_dict,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_RE_PROJECTOR_SEQ = re.compile(
    r"^(model\.(?:image_pos_projector|object_vision_projector|object_pos_projector))\.(0|2)\.(.+)$"
)
_IGNORED_REF_SUFFIXES = (".rotary_emb.inv_freq",)


def _map_ref_key(clean_key: str) -> str:
    """Translate HuggingFace Qwen3-VL / WeDetect-Ref key paths to Flax NNX paths."""
    key = clean_key

    # Normalize optional missing `model.` prefix on visual / language_model / custom RoI modules.
    if key.startswith(
        (
            "visual.",
            "language_model.",
            "first_scale_conv1.",
            "first_scale_norm.",
            "first_scale_conv2.",
            "second_scale_conv.",
            "merge.",
            "image_pos_projector.",
            "object_vision_projector.",
            "object_pos_projector.",
        )
    ):
        key = "model." + key

    # PyTorch nn.Sequential(Linear, GELU, Linear) indices {0, 2} -> MLP2xGELU {fc1, fc2}.
    if (match := _RE_PROJECTOR_SEQ.match(key)) is not None:
        layer_name = "fc1" if match.group(2) == "0" else "fc2"
        key = f"{match.group(1)}.{layer_name}.{match.group(3)}"

    return key


def _is_skipped_ref_key(clean_key: str, *, is_referring: bool) -> bool:
    if clean_key.endswith(_IGNORED_REF_SUFFIXES):
        return True
    # Official fushh7/WeDetect-Ref-{2B,4B} checkpoints inherit from Qwen3VLForConditionalGeneration
    # and include an unused lm_head.weight alongside out_proj.{weight,bias}.
    if is_referring and clean_key.startswith("lm_head."):
        return True
    return not is_referring and clean_key.startswith("out_proj.")


def load_wedetect_ref_weights(
    model: WeDetectRef | WeDetectRefGrounding,
    state_dict_or_path: Mapping[str, np.ndarray | jax.Array] | str | Path,
    *,
    strict: bool = True,
) -> WeightLoadReport:
    """Load HuggingFace / PyTorch WeDetect-Ref weights into :class:`WeDetectRef` or
    :class:`WeDetectRefGrounding`.

    Maps all Qwen3-VL vision encoder weights (including 5D ``Conv3d`` patch projection
    transposed via ``(2, 3, 4, 1, 0)``), DeepStack ``ConvTranspose2d`` upsamplers
    (``transpose_kernel=True`` -> ``(2, 3, 1, 0)``), RoI/position ``MLP2xGELU``
    projectors (``{0, 2} -> {fc1, fc2}``), Qwen3 LLM decoder layers, and ``out_proj``
    (for :class:`WeDetectRef`) or ``lm_head`` (for :class:`WeDetectRefGrounding`, with
    automatic tied-embedding fallback from ``model.language_model.embed_tokens.weight``
    when ``lm_head.weight`` is omitted).

    Args:
        model: Target :class:`WeDetectRef` or :class:`WeDetectRefGrounding` updated in-place.
        state_dict_or_path: State dict mapping or path to a ``.safetensors`` file,
            ``model.safetensors.index.json``, sharded snapshot directory, or ``.pth`` file.
        strict: If ``True``, raise ``ValueError`` on missing or unexpected keys.

    Returns:
        :class:`WeightLoadReport` summarizing loaded, missing, unexpected, and skipped keys.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: On shape mismatch, duplicate mapping, or strict key mismatch.
    """
    state_dict = resolve_state_dict(state_dict_or_path)
    target_vars = flatten_nnx_state_dict(model)
    is_referring = isinstance(model, WeDetectRef)
    is_grounding = isinstance(model, WeDetectRefGrounding)

    loaded_targets: set[str] = set()
    unexpected_keys: list[str] = []
    skipped_keys: list[str] = []
    updates: dict[str, jax.Array] = {}
    embed_tokens_raw: np.ndarray | None = None

    for raw_key, raw_tensor in state_dict.items():
        clean_key = strip_wrapper_prefixes(raw_key)
        if _is_skipped_ref_key(clean_key, is_referring=is_referring):
            skipped_keys.append(raw_key)
            continue

        mapped_key = _map_ref_key(clean_key)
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
        if nnx_key == "model.language_model.embed_tokens.embedding":
            embed_tokens_raw = converted

    # Tied word embeddings fallback: HuggingFace checkpoints with tie_word_embeddings=True
    # often omit lm_head.weight, sharing embed_tokens.weight (V, D) transposed to (D, V).
    if (
        is_grounding
        and "lm_head.kernel" in target_vars
        and "lm_head.kernel" not in loaded_targets
        and embed_tokens_raw is not None
    ):
        tied = np.transpose(embed_tokens_raw, (1, 0))
        lm_var = target_vars["lm_head.kernel"]
        if tuple(tied.shape) == tuple(lm_var[...].shape):
            updates["lm_head.kernel"] = jnp.asarray(tied, dtype=lm_var[...].dtype)
            loaded_targets.add("lm_head.kernel")

    missing_keys = sorted(set(target_vars.keys()) - loaded_targets)
    unexpected_sorted = sorted(unexpected_keys)

    if strict and (missing_keys or unexpected_sorted):
        label = "WeDetectRef" if is_referring else "WeDetectRefGrounding"
        msg = (
            f"Strict {label} weight load failed: "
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
