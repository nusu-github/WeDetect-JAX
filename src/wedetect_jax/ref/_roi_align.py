"""Pure-JAX differentiable NHWC RoIAlign matching ``torchvision.ops.roi_align``.

Implements exact separable 1D-then-1D bilinear interpolation with static JIT shapes
for both fixed (``sampling_ratio > 0``) and adaptive (``sampling_ratio <= 0``)
sub-bin sampling grids.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp


def _axis_interpolation_weights(
    starts: jax.Array,
    sizes: jax.Array,
    dim_size: int,
    pooled_size: int,
    sampling_ratio: int,
    max_sampling_ratio: int | None,
) -> jax.Array:
    """Compute exact 1D RoIAlign bilinear weights along one spatial axis.

    Matches ``torchvision`` C++ ``roi_align_forward_kernel``:
    - Adaptive grid count when ``sampling_ratio <= 0``: ``G = ceil(size / pooled_size)``
      (clamped to ``[0, max_grid]``; ``G = 0`` for non-positive ``aligned=True`` RoIs).
    - Sample coordinates:
      ``c = start + bin_idx * bin_size + (i + 0.5) * bin_size / G``.
    - Out-of-bounds rule: samples strictly outside ``[-1.0, dim_size]`` contribute ``0``.
    - Boundary clamping inside ``[-1.0, dim_size]``: coordinates in ``[-1.0, 0)`` clamp
      to ``0``; coordinates with ``floor(c) >= dim_size - 1`` clamp to ``dim_size - 1``.

    Because both the validity condition ``(y in [-1, H]) & (x in [-1, W])`` and the
    bilinear weights factor cleanly across Y and X, precomputing ``W_y`` of shape
    ``(M, pooled_h, H)`` and ``W_x`` of shape ``(M, pooled_w, W)`` preserves exact
    numerical equivalence to 2D ``roi_align`` while avoiding ``O(M * P^2 * G^2 * C)``
    intermediate tensors and enabling MXU/GEMM execution.

    Args:
        starts: ``(M,)`` float32 RoI start coordinates along this axis.
        sizes: ``(M,)`` float32 RoI extents along this axis.
        dim_size: Static input feature-map extent (``H`` or ``W``).
        pooled_size: Static output pooled extent (``pooled_h`` or ``pooled_w``).
        sampling_ratio: Fixed samples per bin if ``> 0``, else adaptive
            ``ceil(size / pooled_size)``.
        max_sampling_ratio: Optional static cap on adaptive grid points per bin.

    Returns:
        ``(M, pooled_size, dim_size)`` float32 interpolation weight matrix.
    """
    bin_size = sizes / float(pooled_size)
    if sampling_ratio > 0:
        max_grid = sampling_ratio
        grid = jnp.full(sizes.shape, sampling_ratio, dtype=jnp.int32)
    else:
        # +2 headroom above ceil(dim_size / pooled_size) covers boxes slightly exceeding
        # image borders while keeping static weight-construction memory tiny (no C axis).
        default_cap = max(math.ceil(dim_size / pooled_size) + 2, 1)
        max_grid = default_cap if max_sampling_ratio is None else max(max_sampling_ratio, 1)
        grid = jnp.clip(jnp.ceil(sizes / float(pooled_size)).astype(jnp.int32), 0, max_grid)

    bin_idx = jnp.arange(pooled_size, dtype=jnp.float32)[None, :, None]  # (1, P, 1)
    sample_idx = jnp.arange(max_grid, dtype=jnp.float32)[None, None, :]  # (1, 1, G)
    active = sample_idx < grid[:, None, None]  # (M, 1, G)
    safe_grid = jnp.maximum(grid, 1).astype(jnp.float32)[:, None, None]  # (M, 1, 1)

    coords = (
        starts[:, None, None]
        + bin_idx * bin_size[:, None, None]
        + (sample_idx + 0.5) * bin_size[:, None, None] / safe_grid
    )  # (M, P, G)
    # Match torchvision bilinear_interpolate: points outside [-1.0, dim_size] evaluate to 0.
    valid = active & (coords >= -1.0) & (coords <= float(dim_size))

    # Inside [-1.0, 0.0], torchvision clamps coordinate to 0.0 (index 0, weight 1.0).
    clamped = jnp.maximum(coords, 0.0)
    low = jnp.floor(clamped).astype(jnp.int32)
    # At or beyond dim_size - 1 (i.e. [dim_size - 1, dim_size]), both low and high clamp to end.
    at_end = low >= (dim_size - 1)
    low = jnp.where(at_end, dim_size - 1, low)
    high = jnp.where(at_end, dim_size - 1, low + 1)
    eff_coord = jnp.where(at_end, low.astype(jnp.float32), clamped)

    frac = eff_coord - low.astype(jnp.float32)
    w_low = jnp.where(valid, 1.0 - frac, 0.0) / safe_grid
    w_high = jnp.where(valid, frac, 0.0) / safe_grid

    oh_low = jax.nn.one_hot(low, dim_size, dtype=jnp.float32)
    oh_high = jax.nn.one_hot(high, dim_size, dtype=jnp.float32)
    return jnp.sum(oh_low * w_low[..., None] + oh_high * w_high[..., None], axis=2)


def roi_align(
    features: jax.Array,
    boxes: jax.Array,
    output_size: int | tuple[int, int] = 7,
    spatial_scale: float = 1.0,
    sampling_ratio: int = -1,
    aligned: bool = False,
    *,
    max_sampling_ratio: int | None = None,
) -> jax.Array:
    """Pure-JAX, JIT-able, differentiable NHWC RoIAlign matching ``torchvision.ops.roi_align``.

    Args:
        features: NHWC feature map of shape ``(B, H, W, C)``.
        boxes: Proposal boxes of shape ``(M, 4)`` as ``[x1, y1, x2, y2]`` (requires ``B == 1``)
            or ``(M, 5)`` as ``[batch_idx, x1, y1, x2, y2]``.
        output_size: Pooled output height and width as an ``int`` or ``(pooled_h, pooled_w)``.
        spatial_scale: Scale factor mapping box coordinates to feature-map coordinates
            (e.g. ``1/8``, ``1/16``, ``1/32``).
        sampling_ratio: Number of sampling points per bin per axis. Values ``<= 0`` use
            torchvision's adaptive ``ceil(roi_size / pooled_size)`` rule.
        aligned: If ``True``, shift box coordinates by ``-0.5`` and do not clamp RoI size
            to ``1.0``. WeDetect-Ref uses ``aligned=False`` (torchvision's default).
        max_sampling_ratio: Optional static upper bound on adaptive grid points per bin
            when ``sampling_ratio <= 0``. Defaults to ``ceil(dim / pooled) + 2``.

    Returns:
        Pooled NHWC RoI features of shape ``(M, pooled_h, pooled_w, C)`` with the same
        dtype as ``features`` (accumulated in ``float32``).

    Raises:
        ValueError: If ``features`` is not 4D, ``boxes`` last dim is not 4 or 5,
            ``boxes`` has 4 columns when ``B != 1``, or ``output_size`` is non-positive.
    """
    if features.ndim != 4:
        msg = f"features must be 4D NHWC (B, H, W, C), got shape {features.shape}."
        raise ValueError(msg)
    if boxes.ndim != 2 or boxes.shape[1] not in (4, 5):
        msg = f"boxes must have shape (M, 4) or (M, 5), got shape {boxes.shape}."
        raise ValueError(msg)

    pooled_h, pooled_w = (output_size, output_size) if isinstance(output_size, int) else output_size
    if pooled_h <= 0 or pooled_w <= 0:
        msg = f"output_size must be positive, got {(pooled_h, pooled_w)}."
        raise ValueError(msg)

    batch_size, height, width, _ = features.shape
    if boxes.shape[1] == 4 and batch_size != 1:
        msg = (
            f"4-column boxes [x1, y1, x2, y2] require batch_size == 1 (got {batch_size}); "
            "pass 5-column [batch_idx, x1, y1, x2, y2] boxes for multi-image batches."
        )
        raise ValueError(msg)

    orig_dtype = features.dtype
    feat_f32 = features.astype(jnp.float32)
    boxes_f32 = boxes.astype(jnp.float32)

    if boxes.shape[1] == 5:
        batch_indices = jnp.clip(jnp.round(boxes_f32[:, 0]).astype(jnp.int32), 0, batch_size - 1)
        coords = boxes_f32[:, 1:5]
    else:
        batch_indices = None
        coords = boxes_f32

    offset = 0.5 if aligned else 0.0
    roi_start_w = coords[:, 0] * spatial_scale - offset
    roi_start_h = coords[:, 1] * spatial_scale - offset
    roi_end_w = coords[:, 2] * spatial_scale - offset
    roi_end_h = coords[:, 3] * spatial_scale - offset

    roi_width = roi_end_w - roi_start_w
    roi_height = roi_end_h - roi_start_h
    if not aligned:
        # Match torchvision: clamp degenerate RoIs to >= 1.0 when aligned=False.
        roi_width = jnp.maximum(roi_width, 1.0)
        roi_height = jnp.maximum(roi_height, 1.0)

    wy = _axis_interpolation_weights(
        roi_start_h, roi_height, height, pooled_h, sampling_ratio, max_sampling_ratio
    )  # (M, pooled_h, H)
    wx = _axis_interpolation_weights(
        roi_start_w, roi_width, width, pooled_w, sampling_ratio, max_sampling_ratio
    )  # (M, pooled_w, W)

    # Use Precision.HIGHEST for bilinear interpolation contractions so NVIDIA GPUs do not
    # truncate spatial weights to 10-bit TF32 (~2^-12 error), preserving exact torchvision
    # RoIAlign parity and accurate box-coordinate gradients.
    highest = jax.lax.Precision.HIGHEST
    if batch_size == 1 or batch_indices is None:
        # Single-feature-map GEMM path: avoids duplicating (H, W, C) per proposal.
        tmp = jnp.einsum("mph,hwc->mpwc", wy, feat_f32[0], precision=highest)
        out = jnp.einsum("mqw,mpwc->mpqc", wx, tmp, precision=highest)
    else:

        def _pool_single(args: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            b_idx, wy_m, wx_m = args
            feat_b = feat_f32[b_idx]
            tmp_m = jnp.einsum("ph,hwc->pwc", wy_m, feat_b, precision=highest)
            return jnp.einsum("qw,pwc->pqc", wx_m, tmp_m, precision=highest)

        out = jax.lax.map(_pool_single, (batch_indices, wy, wx))

    return out.astype(orig_dtype)
