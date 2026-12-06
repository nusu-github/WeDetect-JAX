"""Zero-``torch`` PyTorch ZIP pickle, safetensors (single & sharded), and NNX I/O.

Canonical import path: ``wedetect_jax.weights``.
"""

from __future__ import annotations

import collections
import datetime
import io
import json
import os
import pickle
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from safetensors import safe_open
from safetensors.flax import save_file as save_flax_safetensors
from safetensors.numpy import save_file as save_numpy_safetensors

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class WeightLoadReport:
    """Summary returned by weight loaders and PyTorch-to-NNX converters.

    Attributes:
        loaded_count: Number of target NNX variables populated from the source.
        missing_keys: Target NNX keys that had no matching source entry.
        unexpected_keys: Source keys that were neither mapped nor explicitly skipped.
        skipped_keys: Intentionally ignored source/optional keys (e.g. ``num_batches_tracked``,
            unused classifier heads, or unused XLM-RoBERTa pooler).
    """

    loaded_count: int
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    skipped_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _StorageDescriptor:
    dtype_name: str
    np_dtype: np.dtype[Any]
    itemsize: int
    is_bfloat16: bool = False


_TORCH_STORAGE_TYPES: dict[str, _StorageDescriptor] = {
    "FloatStorage": _StorageDescriptor("float32", np.dtype("<f4"), 4),
    "DoubleStorage": _StorageDescriptor("float64", np.dtype("<f8"), 8),
    "HalfStorage": _StorageDescriptor("float16", np.dtype("<f2"), 2),
    # NumPy has no native bfloat16 dtype; read raw IEEE-754 bf16 bits as uint16
    # and widen losslessly to float32 by shifting left 16 bits.
    "BFloat16Storage": _StorageDescriptor("bfloat16", np.dtype("<u2"), 2, is_bfloat16=True),
    "LongStorage": _StorageDescriptor("int64", np.dtype("<i8"), 8),
    "IntStorage": _StorageDescriptor("int32", np.dtype("<i4"), 4),
    "ShortStorage": _StorageDescriptor("int16", np.dtype("<i2"), 2),
    "CharStorage": _StorageDescriptor("int8", np.dtype("<i1"), 1),
    "ByteStorage": _StorageDescriptor("uint8", np.dtype("<u1"), 1),
    "BoolStorage": _StorageDescriptor("bool", np.dtype("?"), 1),
}


@dataclass(slots=True)
class _RawStorage:
    data: np.ndarray
    is_bfloat16: bool = False


class _IgnoredCheckpointObject:
    """Inert sink for benign MMEngine metadata objects (e.g. ``HistoryBuffer``)."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def __setstate__(self, _state: Any) -> None:
        pass

    def __call__(self, *_args: Any, **_kwargs: Any) -> _IgnoredCheckpointObject:
        return _IgnoredCheckpointObject()


def _safe_codecs_encode(obj: Any, encoding: str = "utf-8") -> bytes:
    """Safely handle pickle protocol-2 bytes encoding (e.g. ``_codecs.encode(s, 'latin1')``)."""
    if not isinstance(obj, str) or not isinstance(encoding, str):
        msg = (
            "Disallowed _codecs.encode argument types: "
            f"({type(obj).__name__}, {type(encoding).__name__})."
        )
        raise pickle.UnpicklingError(msg)
    norm_enc = encoding.lower().replace("-", "").replace("_", "")
    if norm_enc not in {"latin1", "iso88591", "utf8", "ascii"}:
        msg = f"Disallowed _codecs.encode encoding '{encoding}' in PyTorch checkpoint."
        raise pickle.UnpicklingError(msg)
    return obj.encode(encoding)


def _safe_getattr(obj: Any, attr: Any) -> _IgnoredCheckpointObject:
    """Permit ``getattr`` strictly on inert :class:`_IgnoredCheckpointObject` stubs."""
    is_stub = obj is _IgnoredCheckpointObject or isinstance(obj, _IgnoredCheckpointObject)
    if not is_stub or not isinstance(attr, str) or attr.startswith("_"):
        msg = f"Disallowed getattr({type(obj).__name__}, {attr!r}) in PyTorch checkpoint."
        raise pickle.UnpicklingError(msg)
    return _IgnoredCheckpointObject()


def _bfloat16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw IEEE bfloat16 uint16 bit-patterns into float32 NumPy arrays."""
    u32 = np.asarray(arr_u16, dtype=np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _rebuild_tensor(
    storage: _RawStorage,
    storage_offset: int,
    size: tuple[int, ...] | list[int],
    stride: tuple[int, ...] | list[int],
    *_extra: Any,
) -> np.ndarray:
    """Reconstruct a contiguous NumPy array from a PyTorch storage + offset/size/stride."""
    shape = tuple(size)
    strides_elems = tuple(stride)
    offset = storage_offset

    if len(shape) != len(strides_elems):
        msg = f"Mismatched tensor shape {shape} and stride {strides_elems}."
        raise ValueError(msg)

    raw = storage.data
    if any(d < 0 for d in shape):
        msg = f"Negative dimension in tensor shape {shape}."
        raise ValueError(msg)

    if 0 in shape:
        out_dtype = np.float32 if storage.is_bfloat16 else raw.dtype
        return np.empty(shape, dtype=out_dtype)

    # Validate bounds before strided view to prevent out-of-bounds reads on corrupt archives.
    min_idx = offset
    max_idx = offset
    for dim, st in zip(shape, strides_elems, strict=True):
        span = (dim - 1) * st
        if span >= 0:
            max_idx += span
        else:
            min_idx += span
    if min_idx < 0 or max_idx >= raw.size:
        msg = (
            f"Tensor view (offset={offset}, shape={shape}, stride={strides_elems}) "
            f"exceeds storage length {raw.size}."
        )
        raise ValueError(msg)

    itemsize = raw.strides[0]
    byte_strides = tuple(st * itemsize for st in strides_elems)
    view = np.lib.stride_tricks.as_strided(
        raw[offset:],
        shape=shape,
        strides=byte_strides,
        writeable=False,
    )
    arr = np.array(view, copy=True, order="C")
    if storage.is_bfloat16:
        return _bfloat16_u16_to_f32(arr)
    return arr


def _rebuild_parameter(data: np.ndarray, *_extra: Any) -> np.ndarray:
    return data


def _safe_np_reconstruct(subtype: Any, shape: Any, dtype: Any) -> np.ndarray:
    if subtype is not np.ndarray:
        msg = f"Disallowed ndarray subtype '{subtype!r}' in checkpoint."
        raise pickle.UnpicklingError(msg)
    return np.ndarray(shape, dtype=dtype)


def _safe_np_scalar(dtype: np.dtype[Any], raw_bytes: bytes) -> Any:
    return np.frombuffer(raw_bytes, dtype=dtype, count=1)[0]


def _build_storage_class(name: str) -> type:
    return type(name, (), {"_storage_name": name})


_SAFE_STORAGE_CLASSES: dict[str, type] = {
    name: _build_storage_class(name) for name in _TORCH_STORAGE_TYPES
}

_SAFE_BUILTINS: dict[str, Any] = {
    "dict": dict,
    "list": list,
    "tuple": tuple,
    "set": set,
    "frozenset": frozenset,
    "slice": slice,
    "bytes": bytes,
    "bytearray": bytearray,
    "complex": complex,
}


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Restricted unpickler permitting only PyTorch tensor/storage and passive data types."""

    def __init__(self, file_obj: io.BytesIO, zf: zipfile.ZipFile, data_prefix: str) -> None:
        super().__init__(file_obj)
        self._zf = zf
        self._data_prefix = data_prefix
        self._storage_cache: dict[tuple[str, str], _RawStorage] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "collections" and name == "deque":
            return collections.deque
        if module in {"builtins", "__builtin__"}:
            if name in _SAFE_BUILTINS:
                return _SAFE_BUILTINS[name]
            if name == "getattr":
                return _safe_getattr
        if module == "_codecs" and name == "encode":
            return _safe_codecs_encode
        if module == "torch._utils" and name in {
            "_rebuild_tensor",
            "_rebuild_tensor_v2",
            "_rebuild_tensor_v3",
        }:
            return _rebuild_tensor
        if module == "torch._utils" and name in {
            "_rebuild_parameter",
            "_rebuild_parameter_with_state",
        }:
            return _rebuild_parameter
        if module in {"torch", "torch.storage"} and name in _SAFE_STORAGE_CLASSES:
            return _SAFE_STORAGE_CLASSES[name]
        if module == "torch" and name == "Size":
            return tuple
        if module == "torch.torch_version" and name == "TorchVersion":
            return str
        if module == "numpy" and name == "ndarray":
            return np.ndarray
        if module == "numpy" and name == "dtype":
            return np.dtype
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            if name == "_reconstruct":
                return _safe_np_reconstruct
            if name == "scalar":
                return _safe_np_scalar
        if module == "datetime" and name == "datetime":
            return datetime.datetime
        if module == "datetime" and name == "date":
            return datetime.date
        if (module, name) in {
            ("mmengine.config.config", "ConfigDict"),
            ("mmcv.utils.config", "ConfigDict"),
            ("addict.addict", "Dict"),
        }:
            return dict
        if (module, name) in {
            ("mmengine.logging.history_buffer", "HistoryBuffer"),
        }:
            return _IgnoredCheckpointObject
        msg = f"Disallowed pickle global '{module}.{name}' in PyTorch checkpoint."
        raise pickle.UnpicklingError(msg)

    def persistent_load(self, pid: Any) -> _RawStorage:
        if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage"):
            msg = f"Unsupported persistent_load reference: {pid!r}"
            raise pickle.UnpicklingError(msg)
        storage_cls = pid[1]
        key = str(pid[2])
        numel = int(pid[4])
        storage_name = getattr(storage_cls, "_storage_name", None)
        if storage_name not in _TORCH_STORAGE_TYPES:
            msg = f"Unsupported PyTorch storage type: {storage_cls!r}"
            raise pickle.UnpicklingError(msg)

        cache_key = (storage_name, key)
        if cache_key in self._storage_cache:
            return self._storage_cache[cache_key]

        desc = _TORCH_STORAGE_TYPES[storage_name]
        member_name = f"{self._data_prefix}data/{key}"
        raw_bytes = self._zf.read(member_name)
        expected_bytes = numel * desc.itemsize
        if len(raw_bytes) < expected_bytes:
            msg = (
                f"Storage '{member_name}' truncated: expected at least "
                f"{expected_bytes} bytes, found {len(raw_bytes)}."
            )
            raise ValueError(msg)
        arr = np.frombuffer(raw_bytes, dtype=desc.np_dtype, count=numel)
        storage = _RawStorage(data=arr, is_bfloat16=desc.is_bfloat16)
        self._storage_cache[cache_key] = storage
        return storage


def _unwrap_state_dict(obj: Any) -> dict[str, np.ndarray]:
    """Extract a flat ``{name: np.ndarray}`` mapping from a decoded checkpoint object."""
    if not isinstance(obj, dict):
        msg = f"Expected checkpoint top-level dict, got {type(obj).__name__}."
        raise ValueError(msg)

    for wrapper_key in ("state_dict", "model", "model_state_dict"):
        candidate = obj.get(wrapper_key)
        if isinstance(candidate, dict) and candidate:
            tensors = {str(k): v for k, v in candidate.items() if isinstance(v, np.ndarray)}
            if tensors:
                return tensors

    tensors = {str(k): v for k, v in obj.items() if isinstance(v, np.ndarray)}
    if not tensors:
        msg = "Checkpoint dictionary does not contain any tensor arrays."
        raise ValueError(msg)
    return tensors


def load_torch_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Load a PyTorch ZIP checkpoint (``.pth`` / ``.pt``) into NumPy arrays without ``torch``.

    Supports both wrapped MMDet/PyTorch checkpoints (``ckpt["state_dict"]``) and raw
    state dicts. Uses a restricted ``pickle.Unpickler`` that rejects arbitrary globals
    and decodes ``BFloat16Storage`` tensors losslessly to ``float32``.

    Args:
        path: Path to a PyTorch ZIP checkpoint file.

    Returns:
        Mapping from tensor names to contiguous ``np.ndarray`` arrays.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the archive is not a valid PyTorch ZIP file or contains no tensors.
        pickle.UnpicklingError: If the pickle stream references disallowed globals.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        msg = f"PyTorch checkpoint not found: {ckpt_path}"
        raise FileNotFoundError(msg)
    if not zipfile.is_zipfile(ckpt_path):
        msg = f"Expected a PyTorch ZIP checkpoint archive, got non-zip file: {ckpt_path}"
        raise ValueError(msg)

    with zipfile.ZipFile(ckpt_path, mode="r") as zf:
        pkl_candidates = [name for name in zf.namelist() if name.endswith("data.pkl")]
        if not pkl_candidates:
            msg = f"Archive '{ckpt_path}' does not contain a PyTorch 'data.pkl' entry."
            raise ValueError(msg)
        pkl_name = pkl_candidates[0]
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)
        unpickler = _RestrictedTorchUnpickler(io.BytesIO(pkl_bytes), zf, prefix)
        decoded = unpickler.load()

    return _unwrap_state_dict(decoded)


def _load_single_safetensors_file(sf_path: Path) -> dict[str, np.ndarray]:
    """Load one ``.safetensors`` file into NumPy arrays with BF16 -> float32 fallback."""
    result: dict[str, np.ndarray] = {}
    bf16_keys: list[str] = []

    with safe_open(str(sf_path), framework="numpy") as handle:
        for key in handle.keys():  # noqa: SIM118
            try:
                result[key] = np.asarray(handle.get_tensor(key))
            except TypeError:
                bf16_keys.append(key)

    if bf16_keys:
        with safe_open(str(sf_path), framework="flax") as handle:
            for key in bf16_keys:
                arr = handle.get_tensor(key)
                result[key] = np.asarray(arr.astype(jnp.float32))

    return result


def _load_sharded_safetensors_index(index_path: Path) -> dict[str, np.ndarray]:
    """Load a sharded HuggingFace ``model.safetensors.index.json`` checkpoint."""
    with index_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        msg = f"Invalid safetensors index file '{index_path}': missing non-empty 'weight_map'."
        raise ValueError(msg)

    base_dir = index_path.parent.resolve()
    shard_to_keys: dict[str, list[str]] = collections.defaultdict(list)
    for tensor_name, shard_rel in weight_map.items():
        if not isinstance(tensor_name, str) or not isinstance(shard_rel, str):
            msg = f"Invalid weight_map entry in '{index_path}': {tensor_name!r} -> {shard_rel!r}."
            raise ValueError(msg)
        shard_to_keys[shard_rel].append(tensor_name)

    combined: dict[str, np.ndarray] = {}
    for shard_rel in sorted(shard_to_keys):
        shard_path = (base_dir / shard_rel).resolve()
        try:
            shard_path.relative_to(base_dir)
        except ValueError as exc:
            msg = f"Shard path '{shard_rel}' escapes index directory '{base_dir}'."
            raise ValueError(msg) from exc
        if not shard_path.is_file():
            msg = f"Missing safetensors shard '{shard_path}' referenced by '{index_path}'."
            raise FileNotFoundError(msg)

        shard_tensors = _load_single_safetensors_file(shard_path)
        for key in shard_to_keys[shard_rel]:
            if key not in shard_tensors:
                msg = (
                    f"Tensor '{key}' listed in '{index_path}' was not found in shard "
                    f"'{shard_path.name}'."
                )
                raise KeyError(msg)
            combined[key] = shard_tensors[key]

    return combined


def load_safetensors_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """Load a single ``.safetensors`` file, sharded index JSON, or HuggingFace directory.

    ``BF16`` tensors (which NumPy does not represent natively) are decoded via
    ``safetensors``'s Flax backend and returned as ``float32`` NumPy arrays.

    Args:
        path: Path to a ``.safetensors`` file, a ``*.safetensors.index.json`` file,
            or a directory containing ``model.safetensors.index.json`` or ``*.safetensors``
            files.

    Returns:
        Dictionary mapping tensor names to ``np.ndarray`` values.

    Raises:
        FileNotFoundError: If ``path`` or any referenced shard does not exist.
        ValueError: On malformed index files or duplicate tensor keys across shards.
    """
    target = Path(path)
    if not target.exists():
        msg = f"Safetensors path not found: {target}"
        raise FileNotFoundError(msg)

    if target.is_dir():
        default_index = target / "model.safetensors.index.json"
        if default_index.is_file():
            return _load_sharded_safetensors_index(default_index)

        index_candidates = sorted(target.glob("*.safetensors.index.json"))
        if len(index_candidates) == 1:
            return _load_sharded_safetensors_index(index_candidates[0])
        if len(index_candidates) > 1:
            names = [p.name for p in index_candidates]
            msg = f"Multiple safetensors index files found in '{target}': {names}."
            raise ValueError(msg)

        single_file = target / "model.safetensors"
        if single_file.is_file():
            return _load_single_safetensors_file(single_file)

        sf_files = sorted(target.glob("*.safetensors"))
        if not sf_files:
            msg = f"No .safetensors files or index found in directory: {target}"
            raise FileNotFoundError(msg)
        combined: dict[str, np.ndarray] = {}
        for sf_file in sf_files:
            shard = _load_single_safetensors_file(sf_file)
            overlap = combined.keys() & shard.keys()
            if overlap:
                msg = (
                    f"Duplicate tensor keys {sorted(overlap)[:5]} across safetensors shards "
                    f"in '{target}'."
                )
                raise ValueError(msg)
            combined.update(shard)
        return combined

    if target.suffix == ".json":
        return _load_sharded_safetensors_index(target)

    return _load_single_safetensors_file(target)


def resolve_state_dict(
    state_dict_or_path: Mapping[str, np.ndarray | jax.Array] | str | Path,
) -> Mapping[str, np.ndarray | jax.Array]:
    """Load a state dict from disk when given a path, or return an existing mapping."""
    if not isinstance(state_dict_or_path, (str, Path)):
        return state_dict_or_path

    path = Path(state_dict_or_path)
    if path.is_dir() or path.suffix in {".safetensors", ".json"}:
        return load_safetensors_state_dict(path)
    return load_torch_state_dict(path)


def flatten_nnx_state_dict(model: nnx.Module) -> dict[str, nnx.Variable[Any]]:
    """Return a dotted-path mapping of all ``Param`` and ``BatchStat`` variables in ``model``."""
    state = nnx.state(model, (nnx.Param, nnx.BatchStat))
    flat: dict[str, nnx.Variable[Any]] = {}
    for path, var in nnx.to_flat_state(state):
        key = ".".join(str(part) for part in path)
        flat[key] = var
    return flat


def save_nnx_safetensors(
    model: nnx.Module,
    path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Atomically serialize a Flax NNX model's ``Param`` and ``BatchStat`` state to safetensors.

    Writes to a sibling temporary file and commits via ``os.replace`` so interrupted
    writes never leave a partial checkpoint on disk.

    Args:
        model: Flax NNX module to save.
        path: Destination ``.safetensors`` path (parent directories created if needed).
        metadata: Optional string metadata dictionary stored in the safetensors header.

    Returns:
        Destination :class:`pathlib.Path`.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    flat_vars = flatten_nnx_state_dict(model)

    has_bf16 = any(var[...].dtype == jnp.bfloat16 for var in flat_vars.values())
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_", suffix=".safetensors")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if has_bf16:
            tensors_jax: dict[str, jax.Array] = {
                k: jnp.asarray(v[...]) for k, v in flat_vars.items()
            }
            save_flax_safetensors(tensors_jax, str(tmp_path), metadata=metadata)
        else:
            tensors_np: dict[str, np.ndarray] = {
                k: np.asarray(v[...]) for k, v in flat_vars.items()
            }
            save_numpy_safetensors(tensors_np, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def load_nnx_safetensors(
    model: nnx.Module,
    path: str | Path,
    *,
    strict: bool = True,
) -> WeightLoadReport:
    """Load NNX-native safetensors weights produced by :func:`save_nnx_safetensors`.

    Validates all shapes and key sets before mutating ``model`` so a failed strict load
    leaves the module untouched.

    Args:
        model: Target Flax NNX module updated in-place.
        path: Path to an NNX ``.safetensors`` file, index JSON, or directory.
        strict: If ``True``, raise ``ValueError`` on any missing or unexpected keys.

    Returns:
        :class:`WeightLoadReport` summarizing loaded, missing, and unexpected keys.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: On shape mismatch, or when ``strict=True`` and keys do not match exactly.
    """
    loaded = load_safetensors_state_dict(path)
    target_vars = flatten_nnx_state_dict(model)

    missing_keys: list[str] = []
    unexpected_keys = sorted(set(loaded.keys()) - set(target_vars.keys()))
    updates: dict[str, jax.Array] = {}

    for key, var in target_vars.items():
        if key not in loaded:
            missing_keys.append(key)
            continue
        arr = loaded[key]
        expected_shape = tuple(var[...].shape)
        if tuple(arr.shape) != expected_shape:
            msg = (
                f"Shape mismatch for NNX key '{key}': "
                f"expected {expected_shape}, got {tuple(arr.shape)}."
            )
            raise ValueError(msg)
        updates[key] = jnp.asarray(arr, dtype=var[...].dtype)

    if strict and (missing_keys or unexpected_keys):
        msg = (
            f"Strict NNX safetensors load failed: "
            f"{len(missing_keys)} missing keys ({missing_keys[:5]}), "
            f"{len(unexpected_keys)} unexpected keys ({unexpected_keys[:5]})."
        )
        raise ValueError(msg)

    for key, value in updates.items():
        target_vars[key][...] = value

    return WeightLoadReport(
        loaded_count=len(updates),
        missing_keys=tuple(sorted(missing_keys)),
        unexpected_keys=tuple(unexpected_keys),
        skipped_keys=(),
    )
