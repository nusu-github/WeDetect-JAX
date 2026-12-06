"""Python-less StableHLO, Orbax serving bundle, and raw PJRT AOT export for WeDetect-JAX.

Implements all three deployment formats across all four WeDetect export modes:
- ``"wedetect_reparam"``: Reparameterized closed-vocabulary detector (``images -> scores, bboxes``)
- ``"wedetect_ov"``: Open-vocabulary vision tower (``images, text_embeddings -> scores, bboxes``)
- ``"wedetect_uni"``: Universal proposal & retrieval tower (``images -> scores, bboxes, embeds``)
- ``"wedetect_text"``: XLM-RoBERTa text tower (``input_ids, attention_mask -> text_embeddings``)

``export_pjrt_bundle`` emits ``metadata.json`` strictly conforming to the ``wedetect_pjrt_v1``
schema validated by the native Rust PJRT runtime (``native/wedetect-pjrt-rs/src/bundle.rs``).
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint.experimental.v1 as ocp_v1
from flax import nnx

from wedetect_jax.backbones._xlm_roberta import XLMRobertaLanguageBackbone
from wedetect_jax.kernels._backend import force_portable_kernels
from wedetect_jax.models._detector import WeDetect
from wedetect_jax.models._fold import optimize_for_inference
from wedetect_jax.models._head import RepBNContrastiveHead
from wedetect_jax.models._uni import WeDetectUni

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BUNDLE_FORMAT_V1 = "wedetect_pjrt_v1"
_PJRT_IFRT_TAG = b"pjrt_ifrt"
_DEFAULT_EXPORT_PLATFORMS: tuple[str, ...] = ("cpu", "cuda", "tpu")
_NNX_STATE_SERIALIZED_NAME = "flax.nnx.State"
_NNX_STATE_REGISTERED = False


class ExportMode(StrEnum):
    """Supported WeDetect export modes matching ``BundleMode`` in ``wedetect-pjrt-rs``."""

    WEDETECT_REPARAM = "wedetect_reparam"
    WEDETECT_OV = "wedetect_ov"
    WEDETECT_UNI = "wedetect_uni"
    WEDETECT_TEXT = "wedetect_text"


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Static tensor specification matching ``TensorSpec`` in ``bundle.rs``."""

    name: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TensorSpec:
        """Reconstruct :class:`TensorSpec` from a decoded JSON mapping."""
        return cls(
            name=str(data["name"]),
            shape=tuple(int(d) for d in data["shape"]),
            dtype=str(data["dtype"]),
        )


@dataclass(frozen=True, slots=True)
class PjrtBundleMetadata:
    """Metadata matching ``wedetect_pjrt_v1`` ``BundleMetadata`` in ``bundle.rs``."""

    mode: ExportMode
    model_name: str
    platform: str
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    format: str = BUNDLE_FORMAT_V1
    device_kind: str = ""
    jax_version: str = ""
    jaxlib_version: str = ""
    executable_file: str = "executable.pjrt"
    const_args: int = 0
    stripped_ifrt_header_bytes: int = 0
    input_size: tuple[int, int] | None = None
    grid_sizes: tuple[int, ...] | None = None
    logit_scale_exp: tuple[float, ...] | None = None
    bias: tuple[float, ...] | None = None
    class_names: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the exact ``wedetect_pjrt_v1`` JSON schema."""
        data: dict[str, Any] = {
            "format": self.format,
            "mode": self.mode.value,
            "model_name": self.model_name,
            "platform": self.platform,
            "device_kind": self.device_kind,
            "jax_version": self.jax_version,
            "jaxlib_version": self.jaxlib_version,
            "executable_file": self.executable_file,
            "const_args": self.const_args,
            "stripped_ifrt_header_bytes": self.stripped_ifrt_header_bytes,
            "inputs": [spec.to_dict() for spec in self.inputs],
            "outputs": [spec.to_dict() for spec in self.outputs],
        }
        if self.input_size is not None:
            data["input_size"] = [self.input_size[0], self.input_size[1]]
        if self.grid_sizes is not None:
            data["grid_sizes"] = list(self.grid_sizes)
        if self.logit_scale_exp is not None:
            data["logit_scale_exp"] = [float(v) for v in self.logit_scale_exp]
        if self.bias is not None:
            data["bias"] = [float(v) for v in self.bias]
        if self.class_names is not None:
            data["class_names"] = list(self.class_names)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PjrtBundleMetadata:
        """Reconstruct :class:`PjrtBundleMetadata` from a decoded JSON mapping."""
        raw_input_size = data.get("input_size")
        input_size: tuple[int, int] | None = None
        if raw_input_size is not None:
            input_size = (int(raw_input_size[0]), int(raw_input_size[1]))

        raw_grids = data.get("grid_sizes")
        raw_scales = data.get("logit_scale_exp")
        raw_bias = data.get("bias")
        raw_names = data.get("class_names")

        return cls(
            format=str(data.get("format", BUNDLE_FORMAT_V1)),
            mode=ExportMode(str(data["mode"])),
            model_name=str(data["model_name"]),
            platform=str(data["platform"]),
            device_kind=str(data.get("device_kind", "")),
            jax_version=str(data.get("jax_version", "")),
            jaxlib_version=str(data.get("jaxlib_version", "")),
            executable_file=str(data.get("executable_file", "executable.pjrt")),
            const_args=int(data.get("const_args", 0)),
            stripped_ifrt_header_bytes=int(data.get("stripped_ifrt_header_bytes", 0)),
            input_size=input_size,
            inputs=tuple(TensorSpec.from_dict(s) for s in data["inputs"]),
            outputs=tuple(TensorSpec.from_dict(s) for s in data["outputs"]),
            grid_sizes=tuple(int(v) for v in raw_grids) if raw_grids is not None else None,
            logit_scale_exp=(
                tuple(float(v) for v in raw_scales) if raw_scales is not None else None
            ),
            bias=tuple(float(v) for v in raw_bias) if raw_bias is not None else None,
            class_names=tuple(str(v) for v in raw_names) if raw_names is not None else None,
        )


@dataclass(frozen=True, slots=True)
class OrbaxServingMetadata:
    """Metadata describing a stateless StableHLO + Orbax v1 TensorStore serving bundle."""

    mode: ExportMode
    model_name: str
    platforms: tuple[str, ...]
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    jax_version: str
    stablehlo_filename: str = "model.stablehlo"
    weights_dirname: str = "weights"
    stablehlo_bytes: int = 0
    num_weight_tensors: int = 0
    input_size: tuple[int, int] | None = None
    grid_sizes: tuple[int, ...] | None = None
    logit_scale_exp: tuple[float, ...] | None = None
    bias: tuple[float, ...] | None = None
    class_names: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "mode": self.mode.value,
            "model_name": self.model_name,
            "platforms": list(self.platforms),
            "inputs": [spec.to_dict() for spec in self.inputs],
            "outputs": [spec.to_dict() for spec in self.outputs],
            "jax_version": self.jax_version,
            "stablehlo_filename": self.stablehlo_filename,
            "weights_dirname": self.weights_dirname,
            "stablehlo_bytes": self.stablehlo_bytes,
            "num_weight_tensors": self.num_weight_tensors,
        }
        if self.input_size is not None:
            data["input_size"] = [self.input_size[0], self.input_size[1]]
        if self.grid_sizes is not None:
            data["grid_sizes"] = list(self.grid_sizes)
        if self.logit_scale_exp is not None:
            data["logit_scale_exp"] = [float(v) for v in self.logit_scale_exp]
        if self.bias is not None:
            data["bias"] = [float(v) for v in self.bias]
        if self.class_names is not None:
            data["class_names"] = list(self.class_names)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OrbaxServingMetadata:
        """Reconstruct :class:`OrbaxServingMetadata` from a decoded JSON mapping."""
        raw_input_size = data.get("input_size")
        input_size: tuple[int, int] | None = None
        if raw_input_size is not None:
            input_size = (int(raw_input_size[0]), int(raw_input_size[1]))

        raw_grids = data.get("grid_sizes")
        raw_scales = data.get("logit_scale_exp")
        raw_bias = data.get("bias")
        raw_names = data.get("class_names")

        return cls(
            mode=ExportMode(str(data["mode"])),
            model_name=str(data["model_name"]),
            platforms=tuple(str(p) for p in data["platforms"]),
            inputs=tuple(TensorSpec.from_dict(s) for s in data["inputs"]),
            outputs=tuple(TensorSpec.from_dict(s) for s in data["outputs"]),
            jax_version=str(data.get("jax_version", "")),
            stablehlo_filename=str(data.get("stablehlo_filename", "model.stablehlo")),
            weights_dirname=str(data.get("weights_dirname", "weights")),
            stablehlo_bytes=int(data.get("stablehlo_bytes", 0)),
            num_weight_tensors=int(data.get("num_weight_tensors", 0)),
            input_size=input_size,
            grid_sizes=tuple(int(v) for v in raw_grids) if raw_grids is not None else None,
            logit_scale_exp=(
                tuple(float(v) for v in raw_scales) if raw_scales is not None else None
            ),
            bias=tuple(float(v) for v in raw_bias) if raw_bias is not None else None,
            class_names=tuple(str(v) for v in raw_names) if raw_names is not None else None,
        )


def _jaxlib_version() -> str:
    """Return the installed ``jaxlib`` distribution version."""
    try:
        return importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _ensure_nnx_state_export_registered() -> None:
    """Register ``flax.nnx.State`` for ``jax.export`` FlatBuffers serialization once."""
    global _NNX_STATE_REGISTERED
    if _NNX_STATE_REGISTERED:
        return
    try:
        jax.export.register_pytree_node_serialization(
            nnx.State,
            serialized_name=_NNX_STATE_SERIALIZED_NAME,
            serialize_auxdata=lambda keys: json.dumps([str(k) for k in keys]).encode("utf-8"),
            deserialize_auxdata=lambda raw: tuple(json.loads(raw.decode("utf-8"))),
        )
    except ValueError as exc:
        if _NNX_STATE_SERIALIZED_NAME not in str(exc):
            raise
    _NNX_STATE_REGISTERED = True


def _freeze_leaf_to_host(leaf: Any) -> Any:
    """Convert numeric JAX arrays to NumPy constants while leaving PRNGKey leaves untouched."""
    if isinstance(leaf, jax.Array) and not jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        return np.asarray(leaf)
    return leaf


def _stringify_tree_keys(node: Any) -> Any:
    """Convert nested dictionary keys (e.g. ``nnx.List`` integer indices) to strings."""
    if isinstance(node, dict):
        return {str(k): _stringify_tree_keys(v) for k, v in node.items()}
    return node


def _rebuild_nnx_state_from_pure(template: nnx.State, pure_state: nnx.State) -> nnx.State:
    """Populate a template ``nnx.State`` (with ``Variable`` wrappers) from string-keyed leaves."""
    pure_dict = nnx.to_pure_dict(pure_state)
    rebuilt_flat: list[tuple[tuple[Any, ...], Any]] = []
    for path, val in nnx.to_flat_state(template):
        cursor: Any = pure_dict
        for key in path:
            cursor = cursor[str(key)]
        if isinstance(val, nnx.Variable):
            rebuilt_flat.append((path, val.replace(value=cursor)))
        else:
            rebuilt_flat.append((path, cursor))
    return nnx.from_flat_state(rebuilt_flat)


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _strip_ifrt_executable_header(raw: bytes) -> tuple[bytes, int]:
    """Strip JAX's leading varint-delimited ``SerializedXlaExecutableMetadata`` envelope.

    JAX's ``runtime_executable().serialize()`` prepends a length-delimited protobuf header
    identifying ``pjrt_ifrt`` before the raw PJRT serialized executable payload. Removing this
    envelope yields raw bytes accepted directly by ``PJRT_Executable_DeserializeAndLoad``.

    Returns:
        Tuple ``(raw_pjrt_bytes, stripped_byte_count)``.
    """
    pos = 0
    shift = 0
    header_len = 0
    max_varint_bytes = min(10, len(raw))
    while pos < max_varint_bytes:
        byte = raw[pos]
        pos += 1
        header_len |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            break
        shift += 7
    else:
        return raw, 0

    end = pos + header_len
    if header_len <= 0 or end >= len(raw):
        return raw, 0

    header = raw[pos:end]
    if _PJRT_IFRT_TAG in header:
        return raw[end:], end
    return raw, 0


def _infer_export_mode(model: nnx.Module, mode: ExportMode | str | None) -> ExportMode:
    if mode is not None:
        return ExportMode(mode)
    if isinstance(model, WeDetectUni):
        return ExportMode.WEDETECT_UNI
    if isinstance(model, XLMRobertaLanguageBackbone):
        return ExportMode.WEDETECT_TEXT
    if isinstance(model, WeDetect):
        if model.bbox_head.cls_contrasts and isinstance(
            model.bbox_head.cls_contrasts[0], RepBNContrastiveHead
        ):
            return ExportMode.WEDETECT_REPARAM
        return ExportMode.WEDETECT_OV
    msg = (
        f"Cannot infer export mode for {type(model).__name__}; pass mode= explicitly "
        f"({', '.join(m.value for m in ExportMode)})."
    )
    raise TypeError(msg)


def _infer_model_dtype(model: nnx.Module, dtype: jnp.dtype | None) -> jnp.dtype:
    if dtype is not None:
        return jnp.dtype(dtype)
    cfg = getattr(model, "config", None)
    cfg_dtype = getattr(cfg, "dtype", None)
    if cfg_dtype is not None:
        return jnp.dtype(cfg_dtype)
    return jnp.dtype(jnp.float32)


def _resolve_target_for_mode(model: nnx.Module, mode: ExportMode) -> nnx.Module:
    """Validate and resolve the sub-module corresponding to ``mode``."""
    if mode is ExportMode.WEDETECT_TEXT:
        if isinstance(model, XLMRobertaLanguageBackbone):
            return model
        if isinstance(model, WeDetect):
            if model.text_model is None:
                msg = (
                    "Cannot export mode='wedetect_text' from a WeDetect model with text_model=None."
                )
                raise ValueError(msg)
            return model.text_model
        msg = (
            f"mode='wedetect_text' requires XLMRobertaLanguageBackbone or WeDetect, "
            f"got {type(model).__name__}."
        )
        raise TypeError(msg)

    if mode is ExportMode.WEDETECT_UNI:
        if not isinstance(model, WeDetectUni):
            msg = f"mode='wedetect_uni' requires WeDetectUni, got {type(model).__name__}."
            raise TypeError(msg)
        return model

    if not isinstance(model, WeDetect):
        msg = f"mode={mode.value!r} requires WeDetect, got {type(model).__name__}."
        raise TypeError(msg)

    is_rep = bool(
        model.bbox_head.cls_contrasts
        and isinstance(model.bbox_head.cls_contrasts[0], RepBNContrastiveHead)
    )
    if mode is ExportMode.WEDETECT_REPARAM and not is_rep:
        msg = (
            "mode='wedetect_reparam' requires a reparameterized WeDetect model "
            "(call model.reparameterize(text_embeddings) first)."
        )
        raise ValueError(msg)
    if mode is ExportMode.WEDETECT_OV and is_rep:
        msg = (
            "mode='wedetect_ov' requires an open-vocabulary WeDetect model with "
            "BNContrastiveHead / ContrastiveHead, not a reparameterized model."
        )
        raise ValueError(msg)
    return model


def _split_serving_module(
    model: nnx.Module,
    mode: ExportMode,
) -> tuple[Any, nnx.State, Any]:
    """Split only the parameters needed by ``mode`` (omitting unused text tower in vision modes)."""
    target = _resolve_target_for_mode(model, mode)
    if isinstance(target, WeDetect) and mode in (
        ExportMode.WEDETECT_OV,
        ExportMode.WEDETECT_REPARAM,
    ):
        # Exclude unused text_model so vision serving bundles do not store ~278M text weights.
        vision_tuple = (target.image_model, target.neck, target.bbox_head)
        graphdef, weights_state, rng_state = nnx.split(
            vision_tuple, nnx.Not(nnx.RngState), nnx.RngState
        )
        return graphdef, weights_state, rng_state
    graphdef, weights_state, rng_state = nnx.split(target, nnx.Not(nnx.RngState), nnx.RngState)
    return graphdef, weights_state, rng_state


def extract_serving_state(
    model: nnx.Module,
    *,
    mode: ExportMode | str | None = None,
    optimize: bool = False,
) -> nnx.State:
    """Extract a pure string-keyed :class:`nnx.State` of non-RNG weights for stateless serving.

    The returned :class:`nnx.State` matches the exact input PyTree expected by a stateless
    :class:`jax.export.Exported` graph created by :func:`export_orbax_serving_bundle`, enabling
    zero-re-export weight swapping across compatible checkpoints. Pass ``optimize=True`` when
    swapping weights into an Orbax bundle exported with ``optimize=True``.
    """
    resolved_mode = _infer_export_mode(model, mode)
    source = optimize_for_inference(model) if optimize else model
    _, weights_state, _ = _split_serving_module(source, resolved_mode)
    return nnx.State(_stringify_tree_keys(nnx.to_pure_dict(weights_state)))


def _build_input_specs(
    model: nnx.Module,
    mode: ExportMode,
    *,
    height: int | None,
    width: int | None,
    batch_size: int,
    num_classes: int,
    seq_len: int,
    dtype: jnp.dtype,
) -> tuple[tuple[jax.ShapeDtypeStruct, ...], tuple[TensorSpec, ...], tuple[int, int] | None]:
    if mode is ExportMode.WEDETECT_TEXT:
        if batch_size <= 0 or seq_len <= 0:
            msg = f"batch_size and seq_len must be positive, got ({batch_size}, {seq_len})."
            raise ValueError(msg)
        ids_spec = jax.ShapeDtypeStruct((batch_size, seq_len), jnp.dtype(jnp.int32))
        mask_spec = jax.ShapeDtypeStruct((batch_size, seq_len), jnp.dtype(jnp.int32))
        tensor_specs = (
            TensorSpec(name="input_ids", shape=(batch_size, seq_len), dtype="int32"),
            TensorSpec(name="attention_mask", shape=(batch_size, seq_len), dtype="int32"),
        )
        return (ids_spec, mask_spec), tensor_specs, None

    default_h, default_w = getattr(getattr(model, "config", None), "img_size", (640, 640))
    resolved_h = default_h if height is None else height
    resolved_w = default_w if width is None else width
    if batch_size <= 0 or resolved_h <= 0 or resolved_w <= 0:
        msg = (
            f"batch_size, height, width must be positive, "
            f"got ({batch_size}, {resolved_h}, {resolved_w})."
        )
        raise ValueError(msg)
    if resolved_h % 32 != 0 or resolved_w % 32 != 0:
        msg = f"height and width must be multiples of 32, got ({resolved_h}, {resolved_w})."
        raise ValueError(msg)

    img_spec = jax.ShapeDtypeStruct((batch_size, resolved_h, resolved_w, 3), dtype)
    img_tensor = TensorSpec(
        name="images",
        shape=(batch_size, resolved_h, resolved_w, 3),
        dtype=str(dtype),
    )

    if mode is ExportMode.WEDETECT_OV:
        if num_classes <= 0:
            msg = f"num_classes must be positive, got {num_classes}."
            raise ValueError(msg)
        embed_dims = int(getattr(getattr(model, "config", None), "embed_dims", 768))
        txt_spec = jax.ShapeDtypeStruct((num_classes, embed_dims), dtype)
        txt_tensor = TensorSpec(
            name="text_embeddings",
            shape=(num_classes, embed_dims),
            dtype=str(dtype),
        )
        return (img_spec, txt_spec), (img_tensor, txt_tensor), (resolved_h, resolved_w)

    return (img_spec,), (img_tensor,), (resolved_h, resolved_w)


def _output_names_for_mode(mode: ExportMode) -> tuple[str, ...]:
    if mode is ExportMode.WEDETECT_REPARAM:
        return ("scores", "bboxes")
    if mode is ExportMode.WEDETECT_OV:
        return ("scores", "bboxes")
    if mode is ExportMode.WEDETECT_UNI:
        return ("scores", "bboxes", "embeds")
    return ("text_embeddings",)


def _extract_uni_constants(
    model: nnx.Module,
    mode: ExportMode,
    input_size: tuple[int, int] | None,
) -> tuple[tuple[int, ...] | None, tuple[float, ...] | None, tuple[float, ...] | None]:
    if mode is not ExportMode.WEDETECT_UNI or not isinstance(model, WeDetectUni):
        return None, None, None
    assert input_size is not None
    grid_sizes = model.get_level_grid_sizes(input_size)
    scale_exp_j, bias_j = model.bbox_head.get_scale_bias()
    scale_exp = tuple(float(v) for v in np.asarray(scale_exp_j, dtype=np.float32))
    bias = tuple(float(v) for v in np.asarray(bias_j, dtype=np.float32))
    return grid_sizes, scale_exp, bias


def _make_closed_over_infer_fn(model: nnx.Module, mode: ExportMode) -> jax.stages.Wrapped:
    """Create a pure ``jax.jit`` function embedding all model weights as HLO constants."""
    graphdef, weights_state, rng_state = _split_serving_module(model, mode)
    # Capture numeric leaves as host NumPy arrays and lift via ``jnp.asarray`` inside ``jit`` so
    # XLA embeds weights as inline HLO constants (const_args == 0) while preserving JAX tracing.
    np_state = jax.tree.map(_freeze_leaf_to_host, weights_state)

    def _lift_state() -> nnx.State:
        return jax.tree.map(
            lambda leaf: jnp.asarray(leaf) if isinstance(leaf, np.ndarray) else leaf,
            np_state,
        )

    if mode is ExportMode.WEDETECT_REPARAM:

        def infer_reparam(images: jax.Array) -> tuple[jax.Array, jax.Array]:
            image_model, neck, bbox_head = nnx.merge(graphdef, _lift_state(), rng_state)
            feats = neck(image_model(images, train=False), train=False)
            scores, bboxes, _ = bbox_head.forward_infer(
                feats, None, train=False, return_embeds=False
            )
            return scores, bboxes

        return jax.jit(infer_reparam)

    if mode is ExportMode.WEDETECT_OV:

        def infer_ov(images: jax.Array, text_embeddings: jax.Array) -> tuple[jax.Array, jax.Array]:
            image_model, neck, bbox_head = nnx.merge(graphdef, _lift_state(), rng_state)
            feats = neck(image_model(images, train=False), train=False)
            scores, bboxes, _ = bbox_head.forward_infer(
                feats, text_embeddings, train=False, normalize_text=True, return_embeds=False
            )
            return scores, bboxes

        return jax.jit(infer_ov)

    if mode is ExportMode.WEDETECT_UNI:

        def infer_uni(images: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            merged = nnx.merge(graphdef, _lift_state(), rng_state)
            out = merged(images, train=False)
            return out.scores, out.bboxes, out.cls_embeds

        return jax.jit(infer_uni)

    # ExportMode.WEDETECT_TEXT
    def infer_text(input_ids: jax.Array, attention_mask: jax.Array) -> jax.Array:
        merged = nnx.merge(graphdef, _lift_state(), rng_state)
        return merged(input_ids, attention_mask, train=False)

    return jax.jit(infer_text)


def _build_output_specs(
    out_avals: Sequence[Any],
    mode: ExportMode,
) -> tuple[TensorSpec, ...]:
    names = _output_names_for_mode(mode)
    if len(out_avals) != len(names):
        msg = (
            f"Export mode {mode.value!r} expected {len(names)} output(s) {names}, "
            f"got {len(out_avals)}."
        )
        raise ValueError(msg)
    return tuple(
        TensorSpec(
            name=name,
            shape=tuple(int(d) for d in aval.shape),
            dtype=str(jnp.dtype(aval.dtype)),
        )
        for name, aval in zip(names, out_avals, strict=True)
    )


def save_stablehlo(
    exported: jax.export.Exported,
    path: str | Path,
    *,
    mlirbc_path: str | Path | None = None,
) -> Path:
    """Serialize a :class:`jax.export.Exported` artifact atomically via FlatBuffers.

    Args:
        exported: Exported StableHLO object produced by :func:`export_stablehlo`.
        path: Destination FlatBuffers file path (e.g. ``model.stablehlo``).
        mlirbc_path: Optional path to also write raw VHLO MLIR bytecode
            (``exported.mlir_module_serialized``, e.g. ``model.mlirbc``).

    Returns:
        Resolved path to the saved FlatBuffers file.
    """
    _ensure_nnx_state_export_registered()
    resolved = Path(path)
    saved = _atomic_write_bytes(resolved, bytes(exported.serialize()))
    if mlirbc_path is not None:
        _atomic_write_bytes(Path(mlirbc_path), exported.mlir_module_serialized)
    return saved


def load_stablehlo(path: str | Path) -> jax.export.Exported:
    """Load a FlatBuffers-serialized :class:`jax.export.Exported` artifact from disk.

    Args:
        path: Path to a ``.stablehlo`` artifact saved by :func:`save_stablehlo` or
            :func:`export_stablehlo`.

    Returns:
        Deserialized :class:`jax.export.Exported` callable via ``.call(...)``.
    """
    _ensure_nnx_state_export_registered()
    resolved = Path(path)
    if not resolved.is_file():
        msg = f"Exported StableHLO artifact not found: {resolved}"
        raise FileNotFoundError(msg)
    return jax.export.deserialize(bytearray(resolved.read_bytes()))


def export_stablehlo(
    model: nnx.Module,
    *,
    mode: ExportMode | str | None = None,
    height: int | None = None,
    width: int | None = None,
    batch_size: int = 1,
    num_classes: int = 80,
    seq_len: int = 32,
    dtype: jnp.dtype | None = None,
    platforms: Sequence[str] = _DEFAULT_EXPORT_PLATFORMS,
    optimize: bool = True,
    output_path: str | Path | None = None,
    mlirbc_path: str | Path | None = None,
) -> jax.export.Exported:
    """Export a WeDetect model to multi-platform StableHLO (FlatBuffers + optional VHLO bytecode).

    Args:
        model: :class:`WeDetect`, :class:`WeDetectUni`, or :class:`XLMRobertaLanguageBackbone`.
        mode: Export mode (inferred from ``model`` when ``None``).
        height: Static image height (defaults to ``model.config.img_size[0]`` for vision modes).
        width: Static image width (defaults to ``model.config.img_size[1]`` for vision modes).
        batch_size: Static batch size (number of images or text prompts).
        num_classes: Static class count for ``"wedetect_ov"`` text embeddings input.
        seq_len: Static sequence length for ``"wedetect_text"`` token inputs.
        dtype: Optional compute dtype override.
        platforms: Target XLA lowering platforms (default ``("cpu", "cuda", "tpu")``).
        optimize: Apply portable, hardware-agnostic algebraic inference optimizations
            (:func:`optimize_for_inference`: Conv+BN folding, ConvNeXt LayerScale/LayerNorm
            folding, and reparameterized head fusion) prior to StableHLO tracing.
        output_path: Optional file path to serialize FlatBuffers ``model.stablehlo``.
        mlirbc_path: Optional file path to write raw VHLO bytecode ``model.mlirbc``.

    Returns:
        Serialization-ready :class:`jax.export.Exported` artifact with weights embedded.
    """
    platform_tuple = tuple(platforms)
    if not platform_tuple:
        msg = "platforms must contain at least one target platform."
        raise ValueError(msg)

    resolved_mode = _infer_export_mode(model, mode)
    export_model = optimize_for_inference(model) if optimize else model
    target = _resolve_target_for_mode(export_model, resolved_mode)
    resolved_dtype = _infer_model_dtype(target, dtype)

    input_specs, _, _ = _build_input_specs(
        target,
        resolved_mode,
        height=height,
        width=width,
        batch_size=batch_size,
        num_classes=num_classes,
        seq_len=seq_len,
        dtype=resolved_dtype,
    )
    infer_fn = _make_closed_over_infer_fn(export_model, resolved_mode)
    # Unconditionally disable hardware-specific FFI kernels so StableHLO stays 100% portable.
    with force_portable_kernels():
        exported = jax.export.export(infer_fn, platforms=platform_tuple)(*input_specs)

    if output_path is not None:
        save_stablehlo(exported, output_path, mlirbc_path=mlirbc_path)
    elif mlirbc_path is not None:
        _atomic_write_bytes(Path(mlirbc_path), exported.mlir_module_serialized)
    return exported


def export_orbax_serving_bundle(
    model: nnx.Module,
    output_dir: str | Path,
    *,
    mode: ExportMode | str | None = None,
    height: int | None = None,
    width: int | None = None,
    batch_size: int = 1,
    num_classes: int = 80,
    seq_len: int = 32,
    dtype: jnp.dtype | None = None,
    platforms: Sequence[str] = _DEFAULT_EXPORT_PLATFORMS,
    model_name: str = "custom",
    class_names: Sequence[str] | None = None,
    optimize: bool = False,
    emit_mlirbc: bool = False,
) -> OrbaxServingMetadata:
    """Export a stateless StableHLO graph + Orbax v1 TensorStore weights serving bundle.

    Separates the pure StableHLO computation graph (``model.stablehlo``, taking
    ``(params_state, *inputs)`` with zero baked-in weight constants) from model parameters
    stored via ``orbax.checkpoint.experimental.v1`` in ``weights/``, alongside
    ``metadata.json``. Enables zero-re-export weight swapping via :func:`extract_serving_state`.

    Args:
        model: :class:`WeDetect`, :class:`WeDetectUni`, or :class:`XLMRobertaLanguageBackbone`.
        output_dir: Target directory for ``model.stablehlo``, ``weights/``, and ``metadata.json``.
        mode: Export mode (inferred from ``model`` when ``None``).
        height: Static image height (vision modes).
        width: Static image width (vision modes).
        batch_size: Static batch size.
        num_classes: Static class count (``"wedetect_ov"`` mode).
        seq_len: Static token sequence length (``"wedetect_text"`` mode).
        dtype: Optional compute dtype override.
        platforms: Target XLA lowering platforms (default ``("cpu", "cuda", "tpu")``).
        model_name: Logical model identifier recorded in ``metadata.json``.
        class_names: Optional baked-in class names (typically for ``"wedetect_reparam"``).
        optimize: Apply portable :func:`optimize_for_inference` algebraic fusions prior to
            splitting weights and tracing StableHLO. Defaults to ``False`` so raw checkpoints
            can be swapped via ``extract_serving_state(other_model)`` without pre-folding;
            pass ``optimize=True`` to both functions for smaller/faster serving bundles.
        emit_mlirbc: Also save raw VHLO bytecode as ``model.mlirbc``.

    Returns:
        :class:`OrbaxServingMetadata` describing the exported serving bundle.
    """
    platform_tuple = tuple(platforms)
    if not platform_tuple:
        msg = "platforms must contain at least one target platform."
        raise ValueError(msg)

    _ensure_nnx_state_export_registered()
    resolved_mode = _infer_export_mode(model, mode)
    export_model = optimize_for_inference(model) if optimize else model
    target = _resolve_target_for_mode(export_model, resolved_mode)
    resolved_dtype = _infer_model_dtype(target, dtype)

    input_specs, input_tensors, input_size = _build_input_specs(
        target,
        resolved_mode,
        height=height,
        width=width,
        batch_size=batch_size,
        num_classes=num_classes,
        seq_len=seq_len,
        dtype=resolved_dtype,
    )

    graphdef, weights_state, rng_state = _split_serving_module(export_model, resolved_mode)
    str_weights_dict = _stringify_tree_keys(nnx.to_pure_dict(weights_state))
    pure_weights_state = nnx.State(str_weights_dict)

    infer_stateless: Any
    if resolved_mode is ExportMode.WEDETECT_REPARAM:

        def _infer_reparam(
            params_state: nnx.State,
            images: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            rebuilt = _rebuild_nnx_state_from_pure(weights_state, params_state)
            image_model, neck, bbox_head = nnx.merge(graphdef, rebuilt, rng_state)
            feats = neck(image_model(images, train=False), train=False)
            scores, bboxes, _ = bbox_head.forward_infer(
                feats, None, train=False, return_embeds=False
            )
            return scores, bboxes

        infer_stateless = _infer_reparam
    elif resolved_mode is ExportMode.WEDETECT_OV:

        def _infer_ov(
            params_state: nnx.State,
            images: jax.Array,
            text_embeddings: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            rebuilt = _rebuild_nnx_state_from_pure(weights_state, params_state)
            image_model, neck, bbox_head = nnx.merge(graphdef, rebuilt, rng_state)
            feats = neck(image_model(images, train=False), train=False)
            scores, bboxes, _ = bbox_head.forward_infer(
                feats, text_embeddings, train=False, normalize_text=True, return_embeds=False
            )
            return scores, bboxes

        infer_stateless = _infer_ov
    elif resolved_mode is ExportMode.WEDETECT_UNI:

        def _infer_uni(
            params_state: nnx.State,
            images: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            rebuilt = _rebuild_nnx_state_from_pure(weights_state, params_state)
            merged = nnx.merge(graphdef, rebuilt, rng_state)
            out = merged(images, train=False)
            return out.scores, out.bboxes, out.cls_embeds

        infer_stateless = _infer_uni
    else:

        def _infer_text(
            params_state: nnx.State,
            input_ids: jax.Array,
            attention_mask: jax.Array,
        ) -> jax.Array:
            rebuilt = _rebuild_nnx_state_from_pure(weights_state, params_state)
            merged = nnx.merge(graphdef, rebuilt, rng_state)
            return merged(input_ids, attention_mask, train=False)

        infer_stateless = _infer_text

    state_spec = jax.tree.map(
        lambda arr: jax.ShapeDtypeStruct(arr.shape, arr.dtype),
        pure_weights_state,
    )
    # Unconditionally disable hardware-specific FFI kernels so Orbax StableHLO stays portable.
    with force_portable_kernels():
        exported = jax.export.export(jax.jit(infer_stateless), platforms=platform_tuple)(
            state_spec,
            *input_specs,
        )
    output_tensors = _build_output_specs(exported.out_avals, resolved_mode)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stablehlo_filename = "model.stablehlo"
    weights_dirname = "weights"
    mlirbc_dest = out_dir / "model.mlirbc" if emit_mlirbc else None
    stablehlo_path = save_stablehlo(
        exported,
        out_dir / stablehlo_filename,
        mlirbc_path=mlirbc_dest,
    )
    ocp_v1.save(str(out_dir / weights_dirname), str_weights_dict, overwrite=True)

    grid_sizes, logit_scale_exp, bias = _extract_uni_constants(target, resolved_mode, input_size)
    metadata = OrbaxServingMetadata(
        mode=resolved_mode,
        model_name=model_name,
        platforms=platform_tuple,
        inputs=input_tensors,
        outputs=output_tensors,
        jax_version=jax.__version__,
        stablehlo_filename=stablehlo_filename,
        weights_dirname=weights_dirname,
        stablehlo_bytes=stablehlo_path.stat().st_size,
        num_weight_tensors=len(jax.tree.leaves(pure_weights_state)),
        input_size=input_size,
        grid_sizes=grid_sizes,
        logit_scale_exp=logit_scale_exp,
        bias=bias,
        class_names=tuple(class_names) if class_names is not None else None,
    )
    meta_json = json.dumps(metadata.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(out_dir / "metadata.json", meta_json)
    return metadata


def load_orbax_serving_bundle(
    bundle_dir: str | Path,
) -> tuple[jax.export.Exported, nnx.State, OrbaxServingMetadata]:
    """Load a stateless StableHLO + Orbax v1 TensorStore serving bundle from disk.

    Reconstructs the abstract parameter PyTree directly from ``exported.in_tree`` and
    ``exported.in_avals`` so Orbax restores tensors cleanly onto the active device.

    Args:
        bundle_dir: Directory created by :func:`export_orbax_serving_bundle`.

    Returns:
        Tuple ``(exported, weights_state, metadata)`` where
        ``exported.call(weights_state, *inputs)`` runs stateless inference.
    """
    _ensure_nnx_state_export_registered()
    resolved = Path(bundle_dir)
    meta_path = resolved / "metadata.json"
    if not meta_path.is_file():
        msg = f"Orbax serving bundle metadata not found: {meta_path}"
        raise FileNotFoundError(msg)

    metadata = OrbaxServingMetadata.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
    stablehlo_path = resolved / metadata.stablehlo_filename
    weights_path = resolved / metadata.weights_dirname
    if not stablehlo_path.is_file():
        msg = f"Orbax serving bundle StableHLO artifact not found: {stablehlo_path}"
        raise FileNotFoundError(msg)
    if not weights_path.exists():
        msg = f"Orbax serving bundle weights directory not found: {weights_path}"
        raise FileNotFoundError(msg)

    exported = load_stablehlo(stablehlo_path)
    target_sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    in_specs = [
        jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=target_sharding)
        for aval in exported.in_avals
    ]
    abstract_args, _ = jax.tree.unflatten(exported.in_tree, in_specs)
    abstract_weights_dict: Any = nnx.to_pure_dict(abstract_args[0])
    loaded_weights_dict = cast(
        "Mapping[str, Any]",
        ocp_v1.load(str(weights_path), abstract_weights_dict),
    )
    return exported, nnx.State(loaded_weights_dict), metadata


def export_pjrt_bundle(
    model: nnx.Module,
    output_dir: str | Path,
    *,
    mode: ExportMode | str | None = None,
    height: int | None = None,
    width: int | None = None,
    batch_size: int = 1,
    num_classes: int = 80,
    seq_len: int = 32,
    dtype: jnp.dtype | None = None,
    model_name: str = "custom",
    class_names: Sequence[str] | None = None,
    optimize: bool = True,
    emit_mlirbc: bool = False,
) -> PjrtBundleMetadata:
    """Compile a WeDetect model into a self-contained raw PJRT AOT bundle (``wedetect_pjrt_v1``).

    All weights are embedded inline as HLO constants (verified ``const_args == 0``), and JAX's
    leading varint-delimited ``pjrt_ifrt`` metadata envelope is stripped so ``executable.pjrt``
    loads directly via ``PJRT_Executable_DeserializeAndLoad`` in C++/Rust/Go runtimes without
    Python. Writes ``executable.pjrt`` and ``metadata.json`` atomically into ``output_dir``.

    Args:
        model: :class:`WeDetect`, :class:`WeDetectUni`, or :class:`XLMRobertaLanguageBackbone`.
        output_dir: Directory where ``executable.pjrt`` and ``metadata.json`` are written.
        mode: Export mode (inferred from ``model`` when ``None``).
        height: Static image height (vision modes).
        width: Static image width (vision modes).
        batch_size: Static batch size (``1`` required by ``wedetect-pjrt-rs`` vision modes).
        num_classes: Static class count (``"wedetect_ov"`` mode).
        seq_len: Static sequence length (``"wedetect_text"`` mode).
        dtype: Optional compute dtype override.
        model_name: Logical model identifier recorded in ``metadata.json``.
        class_names: Optional baked-in class names for ``"wedetect_reparam"``.
        optimize: Apply portable :func:`optimize_for_inference` algebraic graph fusions prior
            to AOT compilation (reduces executable size and speeds up CPU/GPU/TPU PJRT runtimes).
        emit_mlirbc: Optional flag to also save portable VHLO bytecode as ``model.mlirbc``.

    Returns:
        :class:`PjrtBundleMetadata` conforming strictly to ``wedetect_pjrt_v1``.

    Raises:
        RuntimeError: If ``jax``/``jaxlib`` internals differ from expected IFRT layout or if
            external constant args remain (``const_args != 0``).
    """
    resolved_mode = _infer_export_mode(model, mode)
    export_model = optimize_for_inference(model) if optimize else model
    target = _resolve_target_for_mode(export_model, resolved_mode)
    resolved_dtype = _infer_model_dtype(target, dtype)

    input_specs, input_tensors, input_size = _build_input_specs(
        target,
        resolved_mode,
        height=height,
        width=width,
        batch_size=batch_size,
        num_classes=num_classes,
        seq_len=seq_len,
        dtype=resolved_dtype,
    )
    infer_fn = _make_closed_over_infer_fn(export_model, resolved_mode)

    # Export through StableHLO for the active platform so XLA embeds all closed-over model weights
    # inline as HLO constants (const_args == 0) rather than hoisting them as runtime arguments.
    # Hardware-specific FFI kernels are forced off so PJRT bundles execute in zero-Python runtimes
    # without external FFI handler symbols.
    with force_portable_kernels():
        exported = jax.export.export(
            infer_fn,
            platforms=(jax.export.default_export_platform(),),
        )(*input_specs)
        lowered = jax.jit(exported.call).lower(*input_specs)
    compiled = lowered.compile()

    jaxlib_ver = _jaxlib_version()
    compiled_params = getattr(compiled, "_params", None)
    if compiled_params is None or not hasattr(compiled_params, "const_args"):
        msg = (
            f"Unsupported jax/jaxlib internal layout (jax=={jax.__version__}, "
            f"jaxlib=={jaxlib_ver}): compiled executable does not expose '_params.const_args'. "
            "Use export_orbax_serving_bundle() or export_stablehlo() for public-API serving."
        )
        raise RuntimeError(msg)
    const_args_count = len(compiled_params.const_args)
    if const_args_count != 0:
        msg = (
            f"Expected all model weights to be embedded as HLO constants (const_args == 0), "
            f"but compiled executable retained {const_args_count} external constant args."
        )
        raise RuntimeError(msg)

    runtime_exec = compiled.runtime_executable()
    if runtime_exec is None or not hasattr(runtime_exec, "serialize"):
        msg = (
            f"Compiled executable under jax=={jax.__version__} / jaxlib=={jaxlib_ver} "
            "does not expose a serializable PJRT runtime executable."
        )
        raise RuntimeError(msg)
    raw_serialized = bytes(runtime_exec.serialize())
    if not raw_serialized:
        msg = f"PJRT runtime_executable().serialize() returned empty bytes (jaxlib=={jaxlib_ver})."
        raise RuntimeError(msg)

    pjrt_bytes, stripped_bytes = _strip_ifrt_executable_header(raw_serialized)
    if _PJRT_IFRT_TAG in raw_serialized[:256] and stripped_bytes == 0:
        msg = (
            f"Detected 'pjrt_ifrt' envelope under jaxlib=={jaxlib_ver}, but failed to strip "
            "its varint-delimited header. Use export_orbax_serving_bundle() instead."
        )
        raise RuntimeError(msg)

    output_tensors = _build_output_specs(exported.out_avals, resolved_mode)
    grid_sizes, logit_scale_exp, bias = _extract_uni_constants(target, resolved_mode, input_size)

    device = jax.devices()[0]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_file = "executable.pjrt"
    _atomic_write_bytes(out_dir / exec_file, pjrt_bytes)
    if emit_mlirbc:
        _atomic_write_bytes(out_dir / "model.mlirbc", exported.mlir_module_serialized)

    metadata = PjrtBundleMetadata(
        format=BUNDLE_FORMAT_V1,
        mode=resolved_mode,
        model_name=model_name,
        platform=device.platform,
        device_kind=device.device_kind,
        jax_version=jax.__version__,
        jaxlib_version=jaxlib_ver,
        executable_file=exec_file,
        const_args=const_args_count,
        stripped_ifrt_header_bytes=stripped_bytes,
        input_size=input_size,
        inputs=input_tensors,
        outputs=output_tensors,
        grid_sizes=grid_sizes,
        logit_scale_exp=logit_scale_exp,
        bias=bias,
        class_names=tuple(class_names) if class_names is not None else None,
    )
    meta_json = json.dumps(metadata.to_dict(), indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(out_dir / "metadata.json", meta_json)
    return metadata


__all__ = [
    "BUNDLE_FORMAT_V1",
    "ExportMode",
    "OrbaxServingMetadata",
    "PjrtBundleMetadata",
    "TensorSpec",
    "export_orbax_serving_bundle",
    "export_pjrt_bundle",
    "export_stablehlo",
    "extract_serving_state",
    "load_orbax_serving_bundle",
    "load_stablehlo",
    "save_stablehlo",
]
