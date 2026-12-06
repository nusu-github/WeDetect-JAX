"""Official WeDetect pretrained model registry and atomic HuggingFace Hub downloader."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from wedetect_jax.models._config import (
    WeDetectConfig,
    WeDetectUniConfig,
    wedetect_base_config,
    wedetect_base_uni_config,
    wedetect_large_config,
    wedetect_large_uni_config,
    wedetect_tiny_config,
)
from wedetect_jax.ref._config import (
    WeDetectRefConfig,
    wedetect_ref_2b_config,
    wedetect_ref_4b_config,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_HF_BASE_URL = "https://huggingface.co"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer for atomic Hub downloads.

# Standard optional HuggingFace config/tokenizer files downloaded alongside sharded weights.
_OPTIONAL_SNAPSHOT_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.json",
)

type ModelFamily = Literal["wedetect", "wedetect_uni", "wedetect_ref"]
type PretrainedConfig = WeDetectConfig | WeDetectUniConfig | WeDetectRefConfig


@dataclass(frozen=True, slots=True)
class PretrainedModelSpec:
    """Registry entry describing an official pretrained WeDetect / WeDetect-Ref checkpoint.

    Attributes:
        name: Short registry name (e.g. ``"wedetect_base"``, ``"wedetect_ref_2b"``).
        repo_id: HuggingFace Hub repository ID (e.g. ``"fushh7/WeDetect"``).
        filename: Single checkpoint filename inside ``repo_id``, or ``None`` for sharded
            HuggingFace snapshot repositories (``WeDetect-Ref-2B`` / ``4B``).
        model_family: Model family tag (``"wedetect"``, ``"wedetect_uni"``, ``"wedetect_ref"``).
        config: Matching frozen configuration dataclass for this checkpoint.
        default_resolution: Recommended inference ``(height, width)``, or ``None`` for
            dynamic-resolution Qwen3-VL referring models.
        description: Concise summary of backbone, text encoder, and intended use.
    """

    name: str
    repo_id: str
    filename: str | None
    model_family: ModelFamily
    config: PretrainedConfig
    default_resolution: tuple[int, int] | None
    description: str


PRETRAINED_MODELS: dict[str, PretrainedModelSpec] = {
    "wedetect_tiny": PretrainedModelSpec(
        name="wedetect_tiny",
        repo_id="fushh7/WeDetect",
        filename="wedetect_tiny.pth",
        model_family="wedetect",
        config=wedetect_tiny_config(),
        default_resolution=(640, 640),
        description="WeDetect-Tiny open-vocabulary detector (ConvNeXt-Tiny + XLM-R-Base, 640x640).",
    ),
    "wedetect_base": PretrainedModelSpec(
        name="wedetect_base",
        repo_id="fushh7/WeDetect",
        filename="wedetect_base.pth",
        model_family="wedetect",
        config=wedetect_base_config(),
        default_resolution=(640, 640),
        description="WeDetect-Base open-vocabulary detector (ConvNeXt-Base + XLM-R-Base, 640x640).",
    ),
    "wedetect_large": PretrainedModelSpec(
        name="wedetect_large",
        repo_id="fushh7/WeDetect",
        filename="wedetect_large.pth",
        model_family="wedetect",
        config=wedetect_large_config(),
        default_resolution=(1280, 1280),
        description=(
            "WeDetect-Large open-vocabulary detector (ConvNeXt-Large + XLM-R-Large, 1280x1280)."
        ),
    ),
    "wedetect_base_uni": PretrainedModelSpec(
        name="wedetect_base_uni",
        repo_id="fushh7/WeDetect",
        filename="wedetect_base_uni.pth",
        model_family="wedetect_uni",
        config=wedetect_base_uni_config(),
        default_resolution=(640, 640),
        description=(
            "WeDetect-Base-Uni class-agnostic proposal & retrieval encoder "
            "(ConvNeXt-Base, 640x640)."
        ),
    ),
    "wedetect_large_uni": PretrainedModelSpec(
        name="wedetect_large_uni",
        repo_id="fushh7/WeDetect",
        filename="wedetect_large_uni.pth",
        model_family="wedetect_uni",
        config=wedetect_large_uni_config(),
        default_resolution=(1280, 1280),
        description=(
            "WeDetect-Large-Uni class-agnostic proposal & retrieval encoder "
            "(ConvNeXt-Large, 1280x1280)."
        ),
    ),
    "wedetect_ref_2b": PretrainedModelSpec(
        name="wedetect_ref_2b",
        repo_id="fushh7/WeDetect-Ref-2B",
        filename=None,
        model_family="wedetect_ref",
        config=wedetect_ref_2b_config(),
        default_resolution=None,
        description="WeDetect-Ref-2B referring expression comprehension model (Qwen3-VL-2B).",
    ),
    "wedetect_ref_4b": PretrainedModelSpec(
        name="wedetect_ref_4b",
        repo_id="fushh7/WeDetect-Ref-4B",
        filename=None,
        model_family="wedetect_ref",
        config=wedetect_ref_4b_config(),
        default_resolution=None,
        description="WeDetect-Ref-4B referring expression comprehension model (Qwen3-VL-4B).",
    ),
}


def default_cache_dir() -> Path:
    """Return the local cache directory for downloaded WeDetect-JAX checkpoints."""
    env_dir = os.environ.get("WEDETECT_JAX_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "wedetect_jax"


def _repo_cache_dir(repo_id: str, revision: str, cache_dir: str | Path | None) -> Path:
    if "/" not in repo_id or repo_id.startswith("/") or ".." in repo_id:
        msg = f"Invalid HuggingFace repository ID '{repo_id}'; expected 'org/repo'."
        raise ValueError(msg)
    root = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    safe_repo_dir = repo_id.replace("/", "--")
    return root / safe_repo_dir / revision


def _validate_relative_filename(filename: str) -> str:
    rel = filename.strip().lstrip("/")
    if not rel or ".." in Path(rel).parts:
        msg = f"Invalid relative filename '{filename}'."
        raise ValueError(msg)
    return rel


def _build_hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "wedetect-jax/0.1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    return headers


def download_hf_file(
    repo_id: str,
    filename: str,
    *,
    cache_dir: str | Path | None = None,
    revision: str = "main",
    force_download: bool = False,
    timeout: float = 60.0,
    base_url: str = _HF_BASE_URL,
) -> Path:
    """Atomically download a single file from a HuggingFace Hub repository.

    Streams the payload to a sibling temporary file, calls ``flush()`` and
    ``os.fsync()``, and commits via ``os.replace()`` so interrupted downloads
    never leave partial files in the cache.

    Args:
        repo_id: HuggingFace repository identifier (e.g. ``"fushh7/WeDetect"``).
        filename: Relative file path inside the repository.
        cache_dir: Local cache root; defaults to ``$WEDETECT_JAX_CACHE_DIR`` or
            ``~/.cache/wedetect_jax``.
        revision: Git branch, tag, or commit hash on HuggingFace Hub.
        force_download: Re-download even if the cached file already exists.
        timeout: HTTP socket timeout in seconds.
        base_url: Hub base URL (overridable for mirrors or local test servers).

    Returns:
        Path to the cached local file.

    Raises:
        ValueError: If ``repo_id`` or ``filename`` is invalid or the downloaded file is empty.
        urllib.error.URLError: On network or HTTP errors.
    """
    rel_filename = _validate_relative_filename(filename)
    repo_dir = _repo_cache_dir(repo_id, revision, cache_dir)
    dest_path = repo_dir / rel_filename

    if dest_path.is_file() and not force_download:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{repo_id}/resolve/{revision}/{rel_filename}"
    request = urllib.request.Request(url, headers=_build_hf_headers())

    fd, tmp_name = tempfile.mkstemp(dir=dest_path.parent, prefix=".download_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    total_bytes = 0
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(request, timeout=timeout) as resp:
            while True:
                chunk = resp.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out_f.write(chunk)
                total_bytes += len(chunk)
            out_f.flush()
            os.fsync(out_f.fileno())
        if total_bytes == 0:
            msg = f"Downloaded empty file from '{url}'."
            raise ValueError(msg)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return dest_path


def download_hf_snapshot(
    repo_id: str,
    *,
    filenames: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    revision: str = "main",
    force_download: bool = False,
    timeout: float = 60.0,
    base_url: str = _HF_BASE_URL,
    include_configs: bool = True,
) -> Path:
    """Atomically download a sharded or single-file HuggingFace snapshot directory.

    When ``filenames`` is ``None``, checks for ``model.safetensors.index.json`` first
    and downloads every referenced shard; otherwise falls back to ``model.safetensors``.
    Optionally fetches standard HF config and tokenizer files when ``include_configs=True``.

    Args:
        repo_id: HuggingFace repository identifier (e.g. ``"fushh7/WeDetect-Ref-2B"``).
        filenames: Explicit list of relative filenames to download; if omitted, resolves
            safetensors shards automatically from ``model.safetensors.index.json``.
        cache_dir: Local cache root; defaults to ``$WEDETECT_JAX_CACHE_DIR`` or
            ``~/.cache/wedetect_jax``.
        revision: Git revision on HuggingFace Hub.
        force_download: Re-download files even if already cached.
        timeout: HTTP socket timeout per file in seconds.
        base_url: Hub base URL (overridable in tests).
        include_configs: When ``filenames`` is ``None``, also fetch optional HF config
            and tokenizer metadata files (ignoring 404s for absent files).

    Returns:
        Path to the local snapshot directory containing all downloaded files.
    """
    snapshot_dir = _repo_cache_dir(repo_id, revision, cache_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    if filenames is not None:
        for fname in filenames:
            download_hf_file(
                repo_id,
                fname,
                cache_dir=cache_dir,
                revision=revision,
                force_download=force_download,
                timeout=timeout,
                base_url=base_url,
            )
        return snapshot_dir

    # Discover sharded safetensors via model.safetensors.index.json; fall back to single file.
    try:
        index_path = download_hf_file(
            repo_id,
            "model.safetensors.index.json",
            cache_dir=cache_dir,
            revision=revision,
            force_download=force_download,
            timeout=timeout,
            base_url=base_url,
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        download_hf_file(
            repo_id,
            "model.safetensors",
            cache_dir=cache_dir,
            revision=revision,
            force_download=force_download,
            timeout=timeout,
            base_url=base_url,
        )
    else:
        with index_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            msg = f"Invalid safetensors index downloaded from '{repo_id}': missing 'weight_map'."
            raise ValueError(msg)
        for shard_name in sorted({str(v) for v in weight_map.values()}):
            download_hf_file(
                repo_id,
                shard_name,
                cache_dir=cache_dir,
                revision=revision,
                force_download=force_download,
                timeout=timeout,
                base_url=base_url,
            )

    if include_configs:
        for cfg_name in _OPTIONAL_SNAPSHOT_CONFIG_FILES:
            try:
                download_hf_file(
                    repo_id,
                    cfg_name,
                    cache_dir=cache_dir,
                    revision=revision,
                    force_download=force_download,
                    timeout=timeout,
                    base_url=base_url,
                )
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise

    return snapshot_dir


def download_pretrained(
    model_name: str,
    *,
    cache_dir: str | Path | None = None,
    revision: str = "main",
    force_download: bool = False,
    timeout: float = 60.0,
    base_url: str = _HF_BASE_URL,
) -> Path:
    """Download a registered pretrained model checkpoint from :data:`PRETRAINED_MODELS`.

    Returns the cached ``.pth`` file path for ``wedetect_*`` / ``wedetect_*_uni``
    models, or the cached sharded snapshot directory for ``wedetect_ref_*`` models.

    Args:
        model_name: Registry key in :data:`PRETRAINED_MODELS` (e.g. ``"wedetect_base"``,
            ``"wedetect_base_uni"``, ``"wedetect_ref_2b"``).
        cache_dir: Local cache root; defaults to ``$WEDETECT_JAX_CACHE_DIR`` or
            ``~/.cache/wedetect_jax``.
        revision: Git revision on HuggingFace Hub.
        force_download: Re-download even if cached files already exist.
        timeout: HTTP socket timeout per file in seconds.
        base_url: Hub base URL (overridable in tests).

    Returns:
        Path to the local checkpoint file or sharded snapshot directory.

    Raises:
        ValueError: If ``model_name`` is not registered in :data:`PRETRAINED_MODELS`.
    """
    if model_name not in PRETRAINED_MODELS:
        known = ", ".join(sorted(PRETRAINED_MODELS))
        msg = f"Unknown pretrained model '{model_name}'. Available: [{known}]."
        raise ValueError(msg)

    spec = PRETRAINED_MODELS[model_name]
    if spec.filename is not None:
        return download_hf_file(
            spec.repo_id,
            spec.filename,
            cache_dir=cache_dir,
            revision=revision,
            force_download=force_download,
            timeout=timeout,
            base_url=base_url,
        )
    return download_hf_snapshot(
        spec.repo_id,
        cache_dir=cache_dir,
        revision=revision,
        force_download=force_download,
        timeout=timeout,
        base_url=base_url,
    )
