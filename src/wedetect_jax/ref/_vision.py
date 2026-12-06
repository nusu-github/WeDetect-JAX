"""Pure Flax NNX Qwen3-VL Vision Encoder (ViT + 2D Axial RoPE + PatchMerger + DeepStack).

Implements the exact mathematics of ``transformers.models.qwen3_vl.modeling_qwen3_vl``
without importing ``transformers`` or PyTorch. All spatial metadata (bilinear position
interpolation taps, 2D rotary coordinates, and per-frame segment attention masks) are
computed in traceable static-shape JAX so the full vision tower is JIT-able.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
from flax import nnx

if TYPE_CHECKING:
    from wedetect_jax.ref._config import Qwen3VLVisionConfig


def rotate_half(x: jax.Array) -> jax.Array:
    """Rotate the second half of the last dimension into the negated first half."""
    half = x.shape[-1] // 2
    return jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def _select_attention_impl(dtype: jnp.dtype, head_dim: int) -> Literal["cudnn", "xla"]:
    """Select cuDNN FlashAttention on GPU for supported low-precision head dims, else XLA."""
    # cuDNN FlashAttention requires fp16/bf16 and head_dim in [32, 256] divisible by 8 on GPU.
    if (
        dtype in (jnp.bfloat16, jnp.float16)
        and 32 <= head_dim <= 256
        and head_dim % 8 == 0
        and jax.default_backend() == "gpu"
    ):
        return "cudnn"
    return "xla"


def apply_rotary_pos_emb_vision(
    q: jax.Array,
    k: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply 2D axial rotary position embeddings to vision Q and K in float32.

    Args:
        q: Query tensor of shape ``(num_patches, num_heads, head_dim)``.
        k: Key tensor of shape ``(num_patches, num_heads, head_dim)``.
        cos: Cosine frequencies of shape ``(num_patches, head_dim)``.
        sin: Sine frequencies of shape ``(num_patches, head_dim)``.

    Returns:
        Rotated ``(q_embed, k_embed)`` cast back to their original dtypes.
    """
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q_f32 = q.astype(jnp.float32)
    k_f32 = k.astype(jnp.float32)
    cos_f32 = cos[:, None, :].astype(jnp.float32)
    sin_f32 = sin[:, None, :].astype(jnp.float32)
    q_embed = (q_f32 * cos_f32) + (rotate_half(q_f32) * sin_f32)
    k_embed = (k_f32 * cos_f32) + (rotate_half(k_f32) * sin_f32)
    return q_embed.astype(orig_q_dtype), k_embed.astype(orig_k_dtype)


def _bilinear_axis_taps_weights(
    coord: jax.Array,
    size: jax.Array,
    side: int,
) -> tuple[jax.Array, jax.Array]:
    """Compute align_corners=True bilinear interpolation taps and weights along one axis."""
    src = coord.astype(jnp.float32) * float(side - 1) / jnp.maximum(size - 1, 1).astype(jnp.float32)
    floor_src = jnp.floor(src)
    offsets = jnp.array([0, 1], dtype=jnp.int32)
    taps = jnp.clip(floor_src.astype(jnp.int32)[:, None] + offsets[None, :], 0, side - 1)
    dist = jnp.abs(src[:, None] - floor_src[:, None] - offsets[None, :].astype(jnp.float32))
    weights = jnp.maximum(1.0 - dist, 0.0)
    return taps, weights


def compute_vision_grid_metadata(
    grid_thw: jax.Array,
    num_patches: int,
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute traceable bilinear pos-embed taps, 2D RoPE coords, and segment mask.

    Matches HuggingFace ``get_vision_interpolation_indices_and_weights(mode='bilinear',
    align_corners=True)``, ``get_vision_position_ids``, and ``get_vision_cu_seqlens``
    in static-shape JAX without Python loops or host synchronization.

    Args:
        grid_thw: ``(num_images, 3)`` integer array of ``(T, H_grid, W_grid)`` per image.
        num_patches: Static total patch count ``sum(T * H_grid * W_grid)``.
        num_grid_per_side: Learned square position-embedding grid side length (48 in Qwen3-VL).
        spatial_merge_size: Spatial merge block size (2 in Qwen3-VL).

    Returns:
        Tuple ``(interp_indices, interp_weights, position_ids, segment_mask)`` with shapes:
        - ``interp_indices``: ``(num_patches, 4)`` int32
        - ``interp_weights``: ``(num_patches, 4)`` float32
        - ``position_ids``: ``(num_patches, 2)`` int32 (``[row, col]``)
        - ``segment_mask``: ``(num_patches, num_patches)`` bool (True within same frame)
    """
    grid = jnp.asarray(grid_thw, dtype=jnp.int32)
    if grid.ndim == 1:
        grid = grid[None, :]
    num_images = grid.shape[0]
    merge = spatial_merge_size

    counts = grid[:, 0] * grid[:, 1] * grid[:, 2]
    ends = jnp.cumsum(counts)
    starts = ends - counts
    frame_offsets = jnp.cumsum(grid[:, 0]) - grid[:, 0]

    patch_idx = jnp.arange(num_patches, dtype=jnp.int32)
    img_idx = jnp.clip(jnp.searchsorted(ends, patch_idx, side="right"), 0, num_images - 1)

    heights = grid[img_idx, 1]
    widths = grid[img_idx, 2]
    tok_starts = starts[img_idx]
    hw = heights * widths
    rel = patch_idx - tok_starts
    within = rel % hw
    frame_idx = rel // hw
    segment_id = frame_offsets[img_idx] + frame_idx

    # Decode block-major spatial-merge order (block_row, block_col, in_row, in_col).
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _bilinear_axis_taps_weights(row, heights, num_grid_per_side)
    w_taps, w_weights = _bilinear_axis_taps_weights(col, widths, num_grid_per_side)
    interp_indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(
        num_patches, 4
    )
    interp_weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(num_patches, 4)
    position_ids = jnp.stack((row, col), axis=-1)
    segment_mask = segment_id[:, None] == segment_id[None, :]
    return interp_indices, interp_weights, position_ids, segment_mask


def compute_vision_rotary_emb(
    position_ids: jax.Array,
    head_dim: int,
    rope_theta: float = 10_000.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute 2D axial rotary ``(cos, sin)`` embeddings for vision patches.

    Args:
        position_ids: ``(num_patches, 2)`` integer ``(row, col)`` patch coordinates.
        head_dim: Per-head width of vision attention.
        rope_theta: Base rotary frequency (``10000.0`` in Qwen3-VL).

    Returns:
        ``(cos, sin)`` float32 arrays of shape ``(num_patches, head_dim)``.
    """
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (jnp.arange(0, spatial_dim, 2, dtype=jnp.float32) / float(spatial_dim))
    )
    freqs = position_ids[:, :, None].astype(jnp.float32) * inv_freq[None, None, :]
    freqs = freqs.reshape(position_ids.shape[0], spatial_dim)
    emb = jnp.concatenate((freqs, freqs), axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


class Qwen3VLVisionPatchEmbed(nnx.Module):
    """3D patch tubelet embedding matching HuggingFace ``Qwen3VLVisionPatchEmbed``."""

    def __init__(self, config: Qwen3VLVisionConfig, *, rngs: nnx.Rngs) -> None:
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nnx.Conv(
            in_features=self.in_channels,
            out_features=self.embed_dim,
            kernel_size=kernel_size,
            strides=kernel_size,
            padding="VALID",
            use_bias=True,
            dtype=jnp.dtype(config.dtype),
            param_dtype=jnp.dtype(config.param_dtype),
            rngs=rngs,
        )

    def __call__(self, pixel_values: jax.Array) -> jax.Array:
        """Project flattened ``(N, C * T_p * P * P)`` patches to ``(N, hidden_size)``."""
        num_patches = pixel_values.shape[0]
        # Upstream patchify packs each patch as (C, T_p, P, P); transpose to NDHWC for Flax Conv.
        x = pixel_values.reshape(
            num_patches,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        x = jnp.transpose(x, (0, 2, 3, 4, 1)).astype(self.proj.dtype)
        out = self.proj(x)
        return out.reshape(num_patches, self.embed_dim)


class Qwen3VLVisionMLP(nnx.Module):
    """Two-layer GELU feed-forward block used inside each Qwen3-VL ViT layer."""

    def __init__(self, config: Qwen3VLVisionConfig, *, rngs: nnx.Rngs) -> None:
        self.approximate_gelu = config.hidden_act == "gelu_pytorch_tanh"
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)
        self.linear_fc1 = nnx.Linear(
            config.hidden_size,
            config.intermediate_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.linear_fc2 = nnx.Linear(
            config.intermediate_size,
            config.hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, hidden_states: jax.Array) -> jax.Array:
        h = jax.nn.gelu(self.linear_fc1(hidden_states), approximate=self.approximate_gelu)
        return self.linear_fc2(h)


class Qwen3VLVisionAttention(nnx.Module):
    """Multi-head bidirectional vision attention with 2D axial RoPE and segment masking."""

    def __init__(self, config: Qwen3VLVisionConfig, *, rngs: nnx.Rngs) -> None:
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.scaling = float(self.head_dim**-0.5)
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)
        self.qkv = nnx.Linear(
            self.dim,
            self.dim * 3,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.proj = nnx.Linear(
            self.dim,
            self.dim,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        segment_mask: jax.Array | None = None,
    ) -> jax.Array:
        seq_len = hidden_states.shape[0]
        qkv = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        # Native (1, S, H, D) SDPA avoids transposes and dispatches to cuDNN FlashAttention on GPU.
        attn_mask = segment_mask[None, None, :, :] if segment_mask is not None else None
        impl = _select_attention_impl(q.dtype, self.head_dim)
        attn_out = jax.nn.dot_product_attention(
            q[None, ...],
            k[None, ...],
            v[None, ...],
            mask=attn_mask,
            scale=self.scaling,
            is_causal=False,
            implementation=impl,
        )[0]
        return self.proj(attn_out.reshape(seq_len, self.dim))


class Qwen3VLVisionBlock(nnx.Module):
    """Pre-LayerNorm Vision Transformer block with 2D axial RoPE attention and GELU MLP."""

    def __init__(self, config: Qwen3VLVisionConfig, *, rngs: nnx.Rngs) -> None:
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)
        self.norm1 = nnx.LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.norm2 = nnx.LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.attn = Qwen3VLVisionAttention(config, rngs=rngs)
        self.mlp = Qwen3VLVisionMLP(config, rngs=rngs)

    def __call__(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        segment_mask: jax.Array | None = None,
    ) -> jax.Array:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            position_embeddings=position_embeddings,
            segment_mask=segment_mask,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


@nnx.remat
def _run_vision_block_remat(
    block: Qwen3VLVisionBlock,
    hidden_states: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    segment_mask: jax.Array,
) -> jax.Array:
    return block(hidden_states, position_embeddings=(cos, sin), segment_mask=segment_mask)


class Qwen3VLVisionPatchMerger(nnx.Module):
    """2x2 spatial patch merger projecting ViT tokens to LLM hidden dimension ``D``.

    Final merger uses ``use_postshuffle_norm=False`` (LayerNorm over ``hidden_size``
    before grouping 4 patches), whereas DeepStack mergers use ``use_postshuffle_norm=True``
    (LayerNorm over ``4 * hidden_size`` after grouping). Uses exact GELU (``nn.GELU``).
    """

    def __init__(
        self,
        config: Qwen3VLVisionConfig,
        *,
        use_postshuffle_norm: bool = False,
        rngs: nnx.Rngs,
    ) -> None:
        self.merged_hidden_size = config.hidden_size * config.spatial_merge_unit
        self.use_postshuffle_norm = use_postshuffle_norm
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)
        norm_dim = self.merged_hidden_size if use_postshuffle_norm else config.hidden_size
        self.norm = nnx.LayerNorm(
            norm_dim,
            epsilon=config.layer_norm_eps,
            use_fast_variance=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.linear_fc1 = nnx.Linear(
            self.merged_hidden_size,
            self.merged_hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.linear_fc2 = nnx.Linear(
            self.merged_hidden_size,
            config.out_hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, hidden_states: jax.Array) -> jax.Array:
        if self.use_postshuffle_norm:
            x = self.norm(hidden_states.reshape(-1, self.merged_hidden_size))
        else:
            x = self.norm(hidden_states).reshape(-1, self.merged_hidden_size)
        # Upstream Qwen3VLVisionPatchMerger uses exact nn.GELU() (not tanh approx).
        return self.linear_fc2(jax.nn.gelu(self.linear_fc1(x), approximate=False))


class Qwen3VLVisionModel(nnx.Module):
    """Pure Flax NNX Qwen3-VL Vision Transformer with DeepStack multi-level mergers.

    Args:
        config: :class:`Qwen3VLVisionConfig` specifying depth, widths, and DeepStack taps.
        rngs: Flax NNX random number generator state.
    """

    def __init__(self, config: Qwen3VLVisionConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = config.spatial_merge_unit
        self.num_grid_per_side = config.num_grid_per_side
        self.deepstack_visual_indexes = config.deepstack_visual_indexes

        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)

        self.patch_embed = Qwen3VLVisionPatchEmbed(config, rngs=rngs)
        self.pos_embed = nnx.Embed(
            num_embeddings=config.num_position_embeddings,
            features=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.blocks = nnx.List([Qwen3VLVisionBlock(config, rngs=rngs) for _ in range(config.depth)])
        self.merger = Qwen3VLVisionPatchMerger(
            config,
            use_postshuffle_norm=False,
            rngs=rngs,
        )
        self.deepstack_merger_list = nnx.List(
            [
                Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=True, rngs=rngs)
                for _ in config.deepstack_visual_indexes
            ]
        )

    def __call__(
        self,
        pixel_values: jax.Array,
        grid_thw: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """Encode packed image patches into merged visual tokens and DeepStack features.

        Args:
            pixel_values: ``(num_patches, in_channels * temporal_patch_size * patch_size^2)``
                flattened patch tensor in Qwen3-VL spatial-merge block order.
            grid_thw: ``(num_images, 3)`` integer array of ``(T, H_grid, W_grid)`` per image.

        Returns:
            Tuple ``(image_embeds, deepstack_image_embeds)`` where:
            - ``image_embeds`` has shape ``(num_patches // merge_unit, out_hidden_size)``.
            - ``deepstack_image_embeds`` is a tuple of ``len(deepstack_visual_indexes)``
              arrays, each of shape ``(num_patches // merge_unit, out_hidden_size)``.
        """
        num_patches = pixel_values.shape[0]
        interp_indices, interp_weights, position_ids, segment_mask = compute_vision_grid_metadata(
            grid_thw=grid_thw,
            num_patches=num_patches,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.spatial_merge_size,
        )

        hidden_states = self.patch_embed(pixel_values)
        pos_embeds = jnp.sum(
            self.pos_embed(interp_indices).astype(jnp.float32) * interp_weights[:, :, None],
            axis=1,
        )
        hidden_states = hidden_states + pos_embeds.astype(hidden_states.dtype)

        cos, sin = compute_vision_rotary_emb(
            position_ids,
            head_dim=self.config.head_dim,
            rope_theta=self.config.rope_theta,
        )

        deepstack_map = {
            layer_idx: idx for idx, layer_idx in enumerate(self.deepstack_visual_indexes)
        }
        deepstack_features: list[jax.Array] = []

        for layer_idx, block in enumerate(self.blocks):
            if self.config.remat:
                hidden_states = _run_vision_block_remat(
                    block, hidden_states, cos, sin, segment_mask
                )
            else:
                hidden_states = block(
                    hidden_states,
                    position_embeddings=(cos, sin),
                    segment_mask=segment_mask,
                )
            if layer_idx in deepstack_map:
                merger = self.deepstack_merger_list[deepstack_map[layer_idx]]
                deepstack_features.append(merger(hidden_states))

        image_embeds = self.merger(hidden_states)
        return image_embeds, tuple(deepstack_features)
