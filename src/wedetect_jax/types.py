"""Typed PyTree data contracts for WeDetect, WeDetect-Uni/Anything, WeDetect-Ref, and training."""

from flax import struct
from jaxtyping import Array, Bool, Float, Int


@struct.dataclass
class DetectionOutput:
    """Static-shape on-device detection output after NMS."""

    bboxes: Float[Array, "max_dets 4"]
    scores: Float[Array, "max_dets"]  # noqa: F821
    labels: Int[Array, "max_dets"]  # noqa: F821
    valid_mask: Bool[Array, "max_dets"]  # noqa: F821


@struct.dataclass
class DetectorTrainPreds:
    """Raw multi-level concatenated predictions consumed by ``yolo_world_loss``."""

    cls_logits: Float[Array, "b n k"]
    pred_bboxes: Float[Array, "b n 4"]
    dfl_logits: Float[Array, "b n 4 reg_max"]
    priors_xy: Float[Array, "n 2"]
    strides: Float[Array, "n 1"]


@struct.dataclass
class RefVisualCache:
    """Cached query-independent image, DeepStack, and RoI object tokens for one image."""

    img_tokens: Float[Array, "n_img d"]
    deepstack_embeds: tuple[Float[Array, "n_img d"], ...]
    obj_tokens: Float[Array, "r_pad d"]
    proposal_valid_mask: Bool[Array, "r_pad"]  # noqa: F821


@struct.dataclass
class RefKVCache:
    """Static-shape KV cache for autoregressive ``WeDetect-Ref`` generative decoding.

    Supports full-precision BF16/FP16 (``k_scale=v_scale=None``) as well as 2× smaller
    per-token-head ``float8_e4m3fn`` or ``int8`` quantized KV caches.
    """

    k: Array
    v: Array
    cache_pos: Int[Array, ""]
    rope_delta: Int[Array, ""]
    k_scale: Array | None = None
    v_scale: Array | None = None


@struct.dataclass
class TrainMetrics:
    """Pure device scalar training telemetry (logged outside ``@jax.jit`` per ``J-ASYNC-HOTPATH``)."""

    loss_total: Float[Array, ""]
    loss_cls: Float[Array, ""]
    loss_bbox: Float[Array, ""]
    loss_dfl: Float[Array, ""]
    grad_norm: Float[Array, ""]
