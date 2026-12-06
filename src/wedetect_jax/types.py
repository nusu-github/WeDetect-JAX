"""Domain tensor types and compute precision enums for WeDetect-JAX.

Canonical import path: ``wedetect_jax.types``.
"""

from enum import StrEnum

import jax.numpy as jnp
from jax import Array
from jaxtyping import Float, Int

type ImageNHWC = Float[Array, "batch height width channels"]
type ImageHWC = Float[Array, "height width channels"]
type FeatureMap = Float[Array, "batch height width channels"]
type BoxesXYXY = Float[Array, "batch num_boxes 4"]
type SingleBoxesXYXY = Float[Array, "num_boxes 4"]
type Scores = Float[Array, "batch num_anchors num_classes"]
type Embeddings = Float[Array, "batch num_tokens embed_dim"]
type ClassEmbeddings = Float[Array, "num_classes embed_dim"]
type TokenIds = Int[Array, "batch seq_len"]
type AttentionMask = Int[Array, "batch seq_len"]
type PRNGKey = Array


class Precision(StrEnum):
    """Floating-point compute precision for accelerator execution."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"

    def to_dtype(self) -> jnp.dtype:
        """Convert this precision enum to the corresponding ``jax.numpy`` dtype."""
        return _PRECISION_TO_DTYPE[self]


_PRECISION_TO_DTYPE: dict[Precision, jnp.dtype] = {
    Precision.FLOAT32: jnp.dtype(jnp.float32),
    Precision.FLOAT16: jnp.dtype(jnp.float16),
    Precision.BFLOAT16: jnp.dtype(jnp.bfloat16),
}

__all__ = [
    "AttentionMask",
    "BoxesXYXY",
    "ClassEmbeddings",
    "Embeddings",
    "FeatureMap",
    "ImageHWC",
    "ImageNHWC",
    "PRNGKey",
    "Precision",
    "Scores",
    "SingleBoxesXYXY",
    "TokenIds",
]
