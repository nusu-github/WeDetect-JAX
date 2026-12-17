"""Pure JAX 0.12 / Flax NNX implementation of the WeDetect model family."""

from wedetect_jax.config import (
    Qwen3VLRefConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
    WeDetectConfig,
    XLMRobertaConfig,
)
from wedetect_jax.types import (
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
