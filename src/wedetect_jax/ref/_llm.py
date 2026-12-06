"""Pure Flax NNX Qwen3-VL Language Model (GQA, QK-RMSNorm, 3D M-RoPE, DeepStack).

Implements the exact Qwen3-VL text decoder mathematics from
``transformers.models.qwen3_vl.modeling_qwen3_vl`` in pure Flax NNX with static-shape
JIT-compatible 3D M-RoPE indexing and DeepStack visual feature injection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from wedetect_jax.ref._vision import _select_attention_impl, rotate_half

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wedetect_jax.ref._config import Qwen3VLTextConfig

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)


def masked_scatter_tokens(
    base: jax.Array,
    mask: jax.Array,
    values: jax.Array,
) -> jax.Array:
    """Static-shape JIT-able equivalent of PyTorch ``base.masked_scatter(mask, values)``.

    Replaces positions where ``mask`` is ``True`` (in row-major scan order across
    ``(B, S)``) with consecutive rows of ``values`` of shape ``(N, D)``.

    Args:
        base: Target embeddings of shape ``(B, S, D)``.
        mask: Boolean mask of shape ``(B, S)``.
        values: Source vectors of shape ``(N, D)`` (or ``(B, M, D)`` for per-batch scatter).

    Returns:
        Updated embeddings of shape ``(B, S, D)``.
    """
    if values.ndim == 3:
        # Per-batch scatter: each batch row b consumes values[b, 0..k_b-1].
        return jax.vmap(_masked_scatter_1d)(base, mask, values)

    batch_size, seq_len, hidden = base.shape
    mask_flat = mask.reshape(-1)
    idx = jnp.cumsum(mask_flat.astype(jnp.int32)) - 1
    safe_idx = jnp.clip(idx, 0, max(values.shape[0] - 1, 0))
    gathered = values[safe_idx].reshape(batch_size, seq_len, hidden).astype(base.dtype)
    return jnp.where(mask[:, :, None], gathered, base)


def _masked_scatter_1d(base_1d: jax.Array, mask_1d: jax.Array, values_1d: jax.Array) -> jax.Array:
    idx = jnp.cumsum(mask_1d.astype(jnp.int32)) - 1
    safe_idx = jnp.clip(idx, 0, max(values_1d.shape[0] - 1, 0))
    gathered = values_1d[safe_idx].astype(base_1d.dtype)
    return jnp.where(mask_1d[:, None], gathered, base_1d)


def masked_add_tokens(
    base: jax.Array,
    mask: jax.Array,
    values: jax.Array,
) -> jax.Array:
    """Static-shape JIT-able equivalent of ``base[mask] += values`` for DeepStack injection.

    Args:
        base: Hidden states of shape ``(B, S, D)``.
        mask: Boolean visual position mask of shape ``(B, S)``.
        values: Visual features of shape ``(N_vis, D)`` or ``(B, N_vis_per_img, D)``.

    Returns:
        Hidden states of shape ``(B, S, D)`` with visual features added at ``mask``.
    """
    if values.ndim == 3:
        return jax.vmap(_masked_add_1d)(base, mask, values)

    batch_size, seq_len, hidden = base.shape
    mask_flat = mask.reshape(-1)
    idx = jnp.cumsum(mask_flat.astype(jnp.int32)) - 1
    safe_idx = jnp.clip(idx, 0, max(values.shape[0] - 1, 0))
    gathered = values[safe_idx].reshape(batch_size, seq_len, hidden).astype(base.dtype)
    zeros = jnp.zeros_like(base)
    return base + jnp.where(mask[:, :, None], gathered, zeros)


def _masked_add_1d(base_1d: jax.Array, mask_1d: jax.Array, values_1d: jax.Array) -> jax.Array:
    idx = jnp.cumsum(mask_1d.astype(jnp.int32)) - 1
    safe_idx = jnp.clip(idx, 0, max(values_1d.shape[0] - 1, 0))
    gathered = values_1d[safe_idx].astype(base_1d.dtype)
    return base_1d + jnp.where(mask_1d[:, None], gathered, jnp.zeros_like(base_1d))


def compute_mrope_position_ids(
    input_ids: jax.Array,
    image_grid_thw: jax.Array,
    *,
    image_token_id: int,
    spatial_merge_size: int = 2,
    attention_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact 3D Qwen3-VL M-RoPE position IDs in pure JIT-able JAX.

    Designed for the standard WeDetect-Ref layout with one contiguous image span per
    batch item (``image_grid_thw`` of shape ``(B, 3)``). Matches HuggingFace
    ``Qwen3VLModel.get_rope_index`` exactly.

    Args:
        input_ids: ``(B, S)`` token IDs.
        image_grid_thw: ``(B, 3)`` integer array of ``(T, H_grid, W_grid)`` per batch item.
        image_token_id: Visual placeholder token ID (``<|image_pad|>``).
        spatial_merge_size: Vision spatial merge factor (``2`` in Qwen3-VL).
        attention_mask: Optional ``(B, S)`` binary mask (1 = valid, 0 = padding).

    Returns:
        Tuple ``(position_ids, rope_deltas)`` where ``position_ids`` has shape
        ``(3, B, S)`` int32 (axes T, H, W) and ``rope_deltas`` has shape ``(B, 1)`` int32.
    """
    grid = jnp.asarray(image_grid_thw, dtype=jnp.int32)
    if grid.ndim == 1:
        grid = grid[None, :]
    batch_size, seq_len = input_ids.shape
    if grid.shape[0] == 1 and batch_size > 1:
        grid = jnp.broadcast_to(grid, (batch_size, 3))

    valid_mask = (
        jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
        if attention_mask is None
        else attention_mask.astype(jnp.bool_)
    )

    def _single_item(
        ids_b: jax.Array,
        valid_b: jax.Array,
        thw_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        llm_h = thw_b[1] // spatial_merge_size
        llm_w = thw_b[2] // spatial_merge_size
        llm_hw = jnp.maximum(llm_h * llm_w, 1)
        n_img = thw_b[0] * llm_h * llm_w
        img_span = jnp.maximum(llm_h, llm_w)

        is_img = (ids_b == image_token_id) & valid_b
        img_cumsum = jnp.cumsum(is_img.astype(jnp.int32))
        valid_pos = jnp.cumsum(valid_b.astype(jnp.int32)) - 1

        before_img = (img_cumsum == 0) & valid_b
        after_img = (~is_img) & (img_cumsum > 0) & valid_b
        img_start = jnp.sum(before_img.astype(jnp.int32))

        k = jnp.maximum(img_cumsum - 1, 0)
        t_img = img_start + (k // llm_hw)
        h_img = img_start + ((k // jnp.maximum(llm_w, 1)) % jnp.maximum(llm_h, 1))
        w_img = img_start + (k % jnp.maximum(llm_w, 1))

        # Text positions after the image advance by max(llm_h, llm_w) instead of n_img.
        after_pos = valid_pos - n_img + img_span
        text_pos = jnp.where(after_img, after_pos, valid_pos)

        pos_t = jnp.where(valid_b, jnp.where(is_img, t_img, text_pos), 0)
        pos_h = jnp.where(valid_b, jnp.where(is_img, h_img, text_pos), 0)
        pos_w = jnp.where(valid_b, jnp.where(is_img, w_img, text_pos), 0)
        pos_3d = jnp.stack((pos_t, pos_h, pos_w), axis=0)

        max_pos = jnp.max(jnp.where(valid_b[None, :], pos_3d, -1))
        valid_len = jnp.sum(valid_b.astype(jnp.int32))
        delta = (max_pos + 1 - valid_len).reshape(1)
        return pos_3d, delta

    pos_b3s, deltas = jax.vmap(_single_item)(input_ids, valid_mask, grid)
    position_ids = jnp.transpose(pos_b3s, (1, 0, 2))
    return position_ids, deltas


def get_rope_index(
    input_ids: np.ndarray | jax.Array,
    image_grid_thw: np.ndarray | jax.Array | None = None,
    *,
    image_token_id: int = 151655,
    spatial_merge_size: int = 2,
    attention_mask: np.ndarray | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Host-side general 3D M-RoPE position ID computation supporting multiple images per prompt.

    Matches ``transformers.Qwen3VLModel.get_rope_index`` for arbitrary multi-image or
    text-only sequences. For single-image-per-example JIT execution, prefer
    :func:`compute_mrope_position_ids`.
    """
    ids_np = np.asarray(input_ids, dtype=np.int64)
    batch_size, seq_len = ids_np.shape
    mask_np = (
        np.ones((batch_size, seq_len), dtype=bool)
        if attention_mask is None
        else np.asarray(attention_mask, dtype=bool)
    )
    grids_np = (
        None
        if image_grid_thw is None
        else np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
    )

    pos_out = np.zeros((3, batch_size, seq_len), dtype=np.int32)
    deltas = np.zeros((batch_size, 1), dtype=np.int32)
    grid_cursor = 0

    for b in range(batch_size):
        valid_indices = np.flatnonzero(mask_np[b])
        if valid_indices.size == 0:
            continue
        tokens = ids_np[b, valid_indices]
        is_img = tokens == image_token_id
        current_pos = 0
        pos_chunks: list[np.ndarray] = []

        idx = 0
        while idx < tokens.size:
            if not is_img[idx]:
                start = idx
                while idx < tokens.size and not is_img[idx]:
                    idx += 1
                text_len = idx - start
                ar = np.arange(text_len, dtype=np.int32) + current_pos
                pos_chunks.append(np.broadcast_to(ar[None, :], (3, text_len)).copy())
                current_pos += text_len
            else:
                if grids_np is None or grid_cursor >= grids_np.shape[0]:
                    msg = "Found image placeholder tokens without matching image_grid_thw entry."
                    raise ValueError(msg)
                grid_t, grid_h, grid_w = (int(v) for v in grids_np[grid_cursor])
                grid_cursor += 1
                llm_t = grid_t
                llm_h = grid_h // spatial_merge_size
                llm_w = grid_w // spatial_merge_size
                n_img = llm_t * llm_h * llm_w
                t_grid, h_grid, w_grid = np.meshgrid(
                    np.arange(llm_t, dtype=np.int32) + current_pos,
                    np.arange(llm_h, dtype=np.int32) + current_pos,
                    np.arange(llm_w, dtype=np.int32) + current_pos,
                    indexing="ij",
                )
                pos_chunks.append(np.stack((t_grid, h_grid, w_grid), axis=0).reshape(3, n_img))
                current_pos += max(llm_h, llm_w)
                idx += n_img

        llm_pos = np.concatenate(pos_chunks, axis=1)
        pos_out[:, b, valid_indices] = llm_pos
        deltas[b, 0] = int(llm_pos.max()) + 1 - int(tokens.size)

    return jnp.asarray(pos_out), jnp.asarray(deltas)


def compute_text_rotary_emb(
    position_ids: jax.Array,
    *,
    head_dim: int,
    rope_theta: float,
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool = True,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> tuple[jax.Array, jax.Array]:
    """Compute Qwen3-VL 3D M-RoPE ``(cos, sin)`` embeddings of shape ``(B, S, head_dim)``.

    Supports both Qwen3-VL's interleaved M-RoPE (``mrope_interleaved=True``, where
    ``H`` occupies ``1::3`` up to ``3 * s_h`` and ``W`` occupies ``2::3`` up to ``3 * s_w``)
    and contiguous M-RoPE (``mrope_interleaved=False``).
    """
    if position_ids.ndim == 2:
        pos_3d = jnp.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))
    elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
        pos_3d = position_ids
    elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
        # HuggingFace Qwen3-VL also allows [text_pos, T, H, W]; slices 1:4 are M-RoPE.
        pos_3d = position_ids[1:]
    else:
        msg = (
            "Expected position_ids of shape (B, S), (3, B, S), or (4, B, S), "
            f"got {position_ids.shape}."
        )
        raise ValueError(msg)

    inv_freq = 1.0 / (
        rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
    )
    freqs = pos_3d[..., None].astype(jnp.float32) * inv_freq[None, None, None, :]

    if mrope_interleaved:
        _, s_h, s_w = mrope_section
        freqs_thw = freqs[0]
        if s_h > 0:
            freqs_thw = freqs_thw.at[..., 1 : s_h * 3 : 3].set(freqs[1, ..., 1 : s_h * 3 : 3])
        if s_w > 0:
            freqs_thw = freqs_thw.at[..., 2 : s_w * 3 : 3].set(freqs[2, ..., 2 : s_w * 3 : 3])
    else:
        s_t, s_h, s_w = mrope_section
        freqs_thw = jnp.concatenate(
            (
                freqs[0, ..., :s_t],
                freqs[1, ..., s_t : s_t + s_h],
                freqs[2, ..., s_t + s_h : s_t + s_h + s_w],
            ),
            axis=-1,
        )

    emb = jnp.concatenate((freqs_thw, freqs_thw), axis=-1)
    return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def apply_rotary_pos_emb(
    q: jax.Array,
    k: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply rotary position embeddings to ``(B, H, S, head_dim)`` Q and K tensors."""
    cos_b = cos[:, None, :, :]
    sin_b = sin[:, None, :, :]
    q_embed = (q * cos_b) + (rotate_half(q) * sin_b)
    k_embed = (k * cos_b) + (rotate_half(k) * sin_b)
    return q_embed, k_embed


def _apply_rotary_pos_emb_bshd(
    q: jax.Array,
    k: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply rotary position embeddings directly in ``(B, S, H, head_dim)`` SDPA layout."""
    cos_b = cos[:, :, None, :]
    sin_b = sin[:, :, None, :]
    q_embed = (q * cos_b) + (rotate_half(q) * sin_b)
    k_embed = (k * cos_b) + (rotate_half(k) * sin_b)
    return q_embed, k_embed


class Qwen3VLRMSNorm(nnx.Module):
    """RMSNorm matching ``Qwen3VLTextRMSNorm`` (float32 variance + rsqrt, then cast)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        eps: float = 1e-6,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
    ) -> None:
        self.eps = eps
        self.scale = nnx.Param(jnp.ones((hidden_size,), dtype=param_dtype))

    def __call__(self, hidden_states: jax.Array) -> jax.Array:
        input_dtype = hidden_states.dtype
        x = hidden_states.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
        x = x * jax.lax.rsqrt(variance + self.eps)
        return self.scale[...].astype(input_dtype) * x.astype(input_dtype)


class Qwen3VLAttention(nnx.Module):
    """Grouped-Query Attention with per-head QK-RMSNorm and 3D M-RoPE."""

    def __init__(self, config: Qwen3VLTextConfig, *, rngs: nnx.Rngs) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scaling = float(self.head_dim**-0.5)

        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)

        self.q_proj = nnx.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.k_proj = nnx.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.v_proj = nnx.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.o_proj = nnx.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.q_norm = Qwen3VLRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, param_dtype=param_dtype
        )
        self.k_norm = Qwen3VLRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, param_dtype=param_dtype
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        causal_mask: jax.Array | None = None,
    ) -> jax.Array:
        batch_size, seq_len, _ = hidden_states.shape
        q = self.q_norm(
            self.q_proj(hidden_states).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        )
        k = self.k_norm(
            self.k_proj(hidden_states).reshape(
                batch_size, seq_len, self.num_kv_heads, self.head_dim
            )
        )
        v = self.v_proj(hidden_states).reshape(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        )

        # Apply RoPE directly in (B, S, H, D) layout and run native GQA SDPA (cuDNN FlashAttention
        # on GPU for bf16/fp16) without head-transpose or KV-repeat memory traffic.
        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb_bshd(q, k, cos, sin)

        impl = _select_attention_impl(q.dtype, self.head_dim)
        if causal_mask is None:
            attn_out = jax.nn.dot_product_attention(
                q,
                k,
                v,
                scale=self.scaling,
                is_causal=True,
                implementation=impl,
            )
        else:
            attn_out = jax.nn.dot_product_attention(
                q,
                k,
                v,
                mask=causal_mask,
                scale=self.scaling,
                is_causal=False,
                implementation=impl,
            )
        attn_out = attn_out.reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Qwen3VLMLP(nnx.Module):
    """SwiGLU feed-forward network used in each Qwen3-VL decoder layer."""

    def __init__(self, config: Qwen3VLTextConfig, *, rngs: nnx.Rngs) -> None:
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)
        self.gate_proj = nnx.Linear(
            config.hidden_size,
            config.intermediate_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.up_proj = nnx.Linear(
            config.hidden_size,
            config.intermediate_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.down_proj = nnx.Linear(
            config.intermediate_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, hidden_states: jax.Array) -> jax.Array:
        return self.down_proj(nnx.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Qwen3VLDecoderLayer(nnx.Module):
    """Pre-RMSNorm Qwen3-VL Transformer decoder layer."""

    def __init__(self, config: Qwen3VLTextConfig, *, rngs: nnx.Rngs) -> None:
        param_dtype = jnp.dtype(config.param_dtype)
        self.self_attn = Qwen3VLAttention(config, rngs=rngs)
        self.mlp = Qwen3VLMLP(config, rngs=rngs)
        self.input_layernorm = Qwen3VLRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype
        )
        self.post_attention_layernorm = Qwen3VLRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        position_embeddings: tuple[jax.Array, jax.Array],
        causal_mask: jax.Array | None = None,
    ) -> jax.Array:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            causal_mask=causal_mask,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


@nnx.remat
def _run_decoder_layer_remat(
    layer: Qwen3VLDecoderLayer,
    hidden_states: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    causal_mask: jax.Array | None,
) -> jax.Array:
    return layer(hidden_states, position_embeddings=(cos, sin), causal_mask=causal_mask)


def _build_causal_mask(
    batch_size: int,
    seq_len: int,
    attention_mask: jax.Array | None,
) -> jax.Array:
    """Build boolean causal mask of shape ``(B, 1, S, S)`` (True = attend)."""
    tril = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    mask = tril[None, None, :, :]
    if attention_mask is None:
        return jnp.broadcast_to(mask, (batch_size, 1, seq_len, seq_len))
    if attention_mask.ndim == 2:
        key_valid = attention_mask.astype(jnp.bool_)[:, None, None, :]
        # Keep self-position valid on fully-padded query rows to avoid all-masked NaN softmax.
        diag = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]
        combined = mask & key_valid
        any_valid = jnp.any(combined, axis=-1, keepdims=True)
        return jnp.where(any_valid, combined, diag)
    if attention_mask.ndim == 4:
        return attention_mask.astype(jnp.bool_)
    msg = f"Expected 2D or 4D attention_mask, got shape {attention_mask.shape}."
    raise ValueError(msg)


class Qwen3VLTextModel(nnx.Module):
    """Pure Flax NNX Qwen3-VL Language Model with 3D M-RoPE and DeepStack injection.

    Args:
        config: :class:`Qwen3VLTextConfig` specifying layers, heads, M-RoPE, and dtype.
        rngs: Flax NNX random number generator state.
    """

    def __init__(self, config: Qwen3VLTextConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        dtype = jnp.dtype(config.dtype)
        param_dtype = jnp.dtype(config.param_dtype)

        self.embed_tokens = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.layers = nnx.List(
            [Qwen3VLDecoderLayer(config, rngs=rngs) for _ in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3VLRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype
        )

    def __call__(
        self,
        input_ids: jax.Array | None = None,
        *,
        inputs_embeds: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        visual_pos_masks: jax.Array | None = None,
        deepstack_visual_embeds: Sequence[jax.Array] | None = None,
    ) -> jax.Array:
        """Run a full causal forward pass with optional DeepStack visual injection.

        Args:
            input_ids: ``(B, S)`` token IDs (mutually exclusive with ``inputs_embeds``).
            inputs_embeds: ``(B, S, D)`` precomputed input embeddings.
            attention_mask: Optional ``(B, S)`` padding mask (1 = attend, 0 = pad) or
                ``(B, 1, S, S)`` boolean attention mask.
            position_ids: Optional ``(3, B, S)``, ``(4, B, S)``, or ``(B, S)`` positions.
                Defaults to standard 1D ``0..S-1`` positions broadcast across ``(T, H, W)``.
            visual_pos_masks: Optional ``(B, S)`` boolean mask of visual token slots.
            deepstack_visual_embeds: Optional sequence of DeepStack visual features,
                injected after decoder layers ``0..len(deepstack_visual_embeds)-1``.

        Returns:
            Final RMS-normalized hidden states of shape ``(B, S, D)``.
        """
        if (input_ids is None) == (inputs_embeds is None):
            msg = "Specify exactly one of input_ids or inputs_embeds."
            raise ValueError(msg)

        if inputs_embeds is None:
            assert input_ids is not None
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        batch_size, seq_len, _ = hidden_states.shape
        if position_ids is None:
            ar = jnp.arange(seq_len, dtype=jnp.int32)
            position_ids = jnp.broadcast_to(ar[None, None, :], (3, batch_size, seq_len))

        cos, sin = compute_text_rotary_emb(
            position_ids,
            head_dim=self.config.head_dim,
            rope_theta=self.config.rope_theta,
            mrope_section=self.config.mrope_section,
            mrope_interleaved=self.config.mrope_interleaved,
            dtype=hidden_states.dtype,
        )
        causal_mask = (
            None
            if attention_mask is None
            else _build_causal_mask(batch_size, seq_len, attention_mask)
        )

        num_deepstack = 0 if deepstack_visual_embeds is None else len(deepstack_visual_embeds)
        for layer_idx, layer in enumerate(self.layers):
            if self.config.remat:
                hidden_states = _run_decoder_layer_remat(
                    layer, hidden_states, cos, sin, causal_mask
                )
            else:
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=(cos, sin),
                    causal_mask=causal_mask,
                )
            if (
                deepstack_visual_embeds is not None
                and visual_pos_masks is not None
                and layer_idx < num_deepstack
            ):
                hidden_states = masked_add_tokens(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        return self.norm(hidden_states)
