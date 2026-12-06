"""Persistent XLA compilation cache and XProf profiling trace utilities."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import jax
from jax.experimental.compilation_cache import compilation_cache

if TYPE_CHECKING:
    from collections.abc import Generator

_CACHE_ENV_VAR = "WEDETECT_JAX_CACHE_DIR"


def enable_compilation_cache(cache_dir: str | Path | None = None) -> Path:
    """Enable JAX's persistent on-disk XLA compilation cache.

    Defaults to ``$WEDETECT_JAX_CACHE_DIR/xla_cache`` when ``WEDETECT_JAX_CACHE_DIR`` is set,
    otherwise ``~/.cache/wedetect_jax/xla_cache``.

    Args:
        cache_dir: Optional explicit cache directory path.

    Returns:
        Resolved directory path passed to ``compilation_cache.set_cache_dir``.
    """
    if cache_dir is not None:
        resolved = Path(cache_dir).expanduser().resolve()
    else:
        env_root = os.environ.get(_CACHE_ENV_VAR)
        base = Path(env_root).expanduser() if env_root else Path.home() / ".cache" / "wedetect_jax"
        resolved = (base / "xla_cache").resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    compilation_cache.set_cache_dir(str(resolved))
    return resolved


@contextmanager
def trace_to(logdir: str | Path) -> Generator[Path]:
    """Context manager recording a JAX/XProf performance trace into ``logdir``.

    Args:
        logdir: Output directory where XProf trace files will be written.

    Yields:
        Resolved path to ``logdir``.
    """
    resolved = Path(logdir).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(resolved)):
        yield resolved


__all__ = [
    "enable_compilation_cache",
    "trace_to",
]
