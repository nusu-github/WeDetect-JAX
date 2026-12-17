"""Pure JAX 0.12 / Flax NNX implementation of the WeDetect model family."""

from wedetect_jax.config import (
    Qwen3VLRefConfig,
    WeDetectConfig,
    XLMRobertaConfig,
)

__all__ = [
    "WeDetectConfig",
    "XLMRobertaConfig",
    "Qwen3VLRefConfig",
]
