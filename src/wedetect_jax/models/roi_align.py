"""Pure static-shape JAX bilinear RoIAlign matching ``torchvision.ops.roi_align``."""

import jax
import jax.numpy as jnp


def _bilinear_interpolate_nhwc(
    feat: jax.Array, y: jax.Array, x: jax.Array
) -> jax.Array:
    """Exact torchvision C++ bilinear_interpolate semantics on an ``(H, W, C)`` map.

    Args:
        feat: ``(H, W, C)`` float32 feature map.
        y, x: Broadcastable float32 coordinate arrays of arbitrary shape ``(...)``.

    Returns:
        Interpolated features of shape ``(..., C)``.
    """
    h, w, _ = feat.shape
    h_f = jnp.asarray(h, dtype=jnp.float32)
    w_f = jnp.asarray(w, dtype=jnp.float32)

    in_bounds = (y >= -1.0) & (y <= h_f) & (x >= -1.0) & (x <= w_f)
    y_c = jnp.maximum(y, 0.0)
    x_c = jnp.maximum(x, 0.0)

    y_low = jnp.floor(y_c).astype(jnp.int32)
    x_low = jnp.floor(x_c).astype(jnp.int32)

    y_at_end = y_low >= (h - 1)
    x_at_end = x_low >= (w - 1)

    y_low = jnp.where(y_at_end, h - 1, y_low)
    y_high = jnp.where(y_at_end, h - 1, y_low + 1)
    y_eff = jnp.where(y_at_end, jnp.asarray(h - 1, dtype=jnp.float32), y_c)

    x_low = jnp.where(x_at_end, w - 1, x_low)
    x_high = jnp.where(x_at_end, w - 1, x_low + 1)
    x_eff = jnp.where(x_at_end, jnp.asarray(w - 1, dtype=jnp.float32), x_c)

    ly = y_eff - y_low.astype(jnp.float32)
    lx = x_eff - x_low.astype(jnp.float32)
    hy = 1.0 - ly
    hx = 1.0 - lx

    v1 = feat[y_low, x_low]
    v2 = feat[y_low, x_high]
    v3 = feat[y_high, x_low]
    v4 = feat[y_high, x_high]

    w1 = (hy * hx)[..., None]
    w2 = (hy * lx)[..., None]
    w3 = (ly * hx)[..., None]
    w4 = (ly * lx)[..., None]

    val = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4
    return jnp.where(in_bounds[..., None], val, jnp.zeros_like(val))


def roi_align_nhwc(
    feat: jax.Array,
    boxes: jax.Array,
    output_size: int = 7,
    spatial_scale: float = 1.0,
    sampling_ratio: int = -1,
    aligned: bool = False,
    max_adaptive_grid: int = 16,
) -> jax.Array:
    """Static-shape pure JAX RoIAlign for a single image ``(H, W, C)``.

    Reproduces ``torchvision.ops.roi_align`` (including adaptive ``sampling_ratio=-1``
    and ``aligned=False``) using static shapes compatible with ``@jax.jit`` and
    ``jax.export``.

    Args:
        feat: ``(H, W, C)`` feature map.
        boxes: ``(R, 4)`` xyxy boxes in input pixel coordinates.
        output_size: Pooled square spatial size (7 in WeDetect-Ref).
        spatial_scale: Coordinate scale factor (e.g. ``1/8``, ``1/16``, ``1/32``).
        sampling_ratio: Fixed samples per bin if ``> 0``, or adaptive ``ceil(size / out)``
            when ``<= 0`` (capped at ``max_adaptive_grid``).
        aligned: Subtract 0.5 pixel offset if True (False matches WeDetect-Ref).
        max_adaptive_grid: Static upper bound on adaptive grid taps per axis.

    Returns:
        Pooled RoI features of shape ``(R, output_size, output_size, C)`` in float32.
    """
    feat_f = feat.astype(jnp.float32)
    boxes_f = boxes.astype(jnp.float32)

    offset = 0.5 if aligned else 0.0
    roi_start_w = boxes_f[:, 0] * spatial_scale - offset
    roi_start_h = boxes_f[:, 1] * spatial_scale - offset
    roi_end_w = boxes_f[:, 2] * spatial_scale - offset
    roi_end_h = boxes_f[:, 3] * spatial_scale - offset

    if aligned:
        roi_width = roi_end_w - roi_start_w
        roi_height = roi_end_h - roi_start_h
    else:
        roi_width = jnp.maximum(roi_end_w - roi_start_w, 1.0)
        roi_height = jnp.maximum(roi_end_h - roi_start_h, 1.0)

    bin_size_h = roi_height / float(output_size)  # (R,)
    bin_size_w = roi_width / float(output_size)   # (R,)

    if sampling_ratio > 0:
        grid_cap = sampling_ratio
        grid_h = jnp.full_like(roi_height, float(sampling_ratio))
        grid_w = jnp.full_like(roi_width, float(sampling_ratio))
    else:
        grid_cap = max_adaptive_grid
        grid_h = jnp.clip(jnp.ceil(roi_height / float(output_size)), 1.0, float(grid_cap))
        grid_w = jnp.clip(jnp.ceil(roi_width / float(output_size)), 1.0, float(grid_cap))

    ph = jnp.arange(output_size, dtype=jnp.float32)  # (P,)
    pw = jnp.arange(output_size, dtype=jnp.float32)  # (P,)
    iy = jnp.arange(grid_cap, dtype=jnp.float32)     # (G,)
    ix = jnp.arange(grid_cap, dtype=jnp.float32)     # (G,)

    # Shapes:
    # y_coords: (R, P, G), x_coords: (R, P, G)
    y_coords = (
        roi_start_h[:, None, None]
        + ph[None, :, None] * bin_size_h[:, None, None]
        + (iy[None, None, :] + 0.5) * (bin_size_h / grid_h)[:, None, None]
    )
    x_coords = (
        roi_start_w[:, None, None]
        + pw[None, :, None] * bin_size_w[:, None, None]
        + (ix[None, None, :] + 0.5) * (bin_size_w / grid_w)[:, None, None]
    )

    valid_y = iy[None, :] < grid_h[:, None]  # (R, G)
    valid_x = ix[None, :] < grid_w[:, None]  # (R, G)

    # Accumulate over (gy, gx) via jax.lax.fori_loop to avoid materializing (R, P, P, G, G, C).
    r_count = boxes_f.shape[0]
    c_dim = feat_f.shape[-1]
    init_acc = jnp.zeros((r_count, output_size, output_size, c_dim), dtype=jnp.float32)

    def _outer_y(gy, acc):
        y_g = y_coords[:, :, gy][:, :, None]  # (R, P, 1)
        vy = valid_y[:, gy]  # (R,)

        def _inner_x(gx, acc_inner):
            x_g = x_coords[:, :, gx][:, None, :]  # (R, 1, P)
            vx = valid_x[:, gx]  # (R,)
            mask = (vy & vx)[:, None, None, None].astype(jnp.float32)
            yy = jnp.broadcast_to(y_g, (r_count, output_size, output_size))
            xx = jnp.broadcast_to(x_g, (r_count, output_size, output_size))
            sampled = _bilinear_interpolate_nhwc(feat_f, yy, xx)
            return acc_inner + sampled * mask

        return jax.lax.fori_loop(0, grid_cap, _inner_x, acc)

    total = jax.lax.fori_loop(0, grid_cap, _outer_y, init_acc)
    denom = jnp.maximum(grid_h * grid_w, 1.0)[:, None, None, None]
    return total / denom
