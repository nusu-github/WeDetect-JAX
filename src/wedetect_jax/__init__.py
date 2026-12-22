"""Pure JAX 0.12 / Flax NNX implementation of the WeDetect model family."""

import importlib


def _ensure_flax_jax_compat() -> None:
    """Bridge ``jax>=0.12.2`` ``default_registry.is_node`` for ``flax<=0.12.12`` ``graphlib``."""
    tu = importlib.import_module("jax._src.tree_util")
    if not hasattr(tu, "_registry") and hasattr(tu, "default_registry"):

        class _PyTreeRegistryCompat:
            def __contains__(self, cls: object) -> bool:
                return isinstance(cls, type) and bool(tu.default_registry.is_node(cls))

        tu._registry = _PyTreeRegistryCompat()  # type: ignore[attr-defined]


_ensure_flax_jax_compat()

from wedetect_jax.config import (  # noqa: E402
    Qwen3VLRefConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    WeDetectConfig,
    XLMRobertaConfig,
)
from wedetect_jax.types import (  # noqa: E402
    DetectionOutput,
    DetectorTrainPreds,
    RefKVCache,
    RefVisualCache,
    TrainMetrics,
)

__all__ = [
    "DetectionOutput",
    "DetectorTrainPreds",
    "Qwen3VLRefConfig",
    "Qwen3VLTextConfig",
    "Qwen3VLVisionConfig",
    "RefKVCache",
    "RefVisualCache",
    "TrainMetrics",
    "WeDetectConfig",
    "XLMRobertaConfig",
]
