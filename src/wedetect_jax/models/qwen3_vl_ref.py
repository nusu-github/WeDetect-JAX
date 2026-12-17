"""Pure Flax NNX WeDetect-Ref (Qwen3-VL + Multi-Scale RoIAlign + Single-Pass Classifier).

Designed for static-shape ``@jax.jit``, ``jax.export`` (StableHLO VHLO), and zero-Python
Direct PJRT C API execution on NVIDIA Blackwell/Hopper GPUs.

All data-dependent grid/token layout indexing (``interp_indices``, ``interp_weights``,
``vision_pos_ids``, ``text_pos_ids``, ``image_token_indices``, ``object_token_indices``)
is precomputed on host via ``prepare_ref_inputs`` (following ``J-SANS-IO-STEP``) so the
compiled JAX graph is 100% static-shape with zero dynamic boolean indexing or recompilation.
"""

import math
from typing import Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from wedetect_jax.config import Qwen3VLRefConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from wedetect_jax.models.roi_align import roi_align_nhwc

AttnImpl = Literal["cudnn", "xla", "turing_chunked"] | None


# --------------------------------------------------------------------------- #
#  Host-side static-shape input preparation (J-SANS-IO-STEP)                  #
# --------------------------------------------------------------------------- #
def _interp_axis_taps_np(index: np.ndarray, size: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """NumPy equivalent of HF bilinear align_corners=True axis taps."""
    src = index.astype(np.float32) * (side - 1) / max(size - 1, 1)
    floor = np.floor(src)
    offsets = np.array([0, 1], dtype=np.int32)
    taps = np.clip(floor.astype(np.int32)[:, None] + offsets[None, :], 0, side - 1)
    dist = np.abs(src[:, None] - floor[:, None] - offsets[None, :].astype(np.float32))
    weights = np.clip(1.0 - dist, 0.0, None)
    return taps, weights


def precompute_vision_grid_arrays(
    grid_h: int,
    grid_w: int,
    num_position_embeddings: int = 2304,
    spatial_merge_size: int = 2,
) -> dict[str, np.ndarray]:
    """Precompute bilinear pos-embed gather tables and 2D RoPE coords for a single image."""
    side = round(math.sqrt(num_position_embeddings))
    merge = spatial_merge_size
    n_patches = grid_h * grid_w
    within = np.arange(n_patches, dtype=np.int32)

    blocks_w = grid_w // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_w = _interp_axis_taps_np(row, grid_h, side)
    w_taps, w_w = _interp_axis_taps_np(col, grid_w, side)
    interp_indices = (
        (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4).astype(np.int32)
    )
    interp_weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4).astype(np.float32)
    vision_pos_ids = np.stack([row, col], axis=-1).astype(np.int32)
    return {
        "interp_indices": interp_indices,
        "interp_weights": interp_weights,
        "vision_pos_ids": vision_pos_ids,
    }


def compute_mrope_position_ids_single(
    input_ids: np.ndarray,
    grid_h: int,
    grid_w: int,
    image_token_id: int = 151655,
    vision_start_token_id: int = 151652,
    spatial_merge_size: int = 2,
) -> np.ndarray:
    """Compute Qwen3-VL 3D M-RoPE ``position_ids`` of shape ``(3, 1, S)`` for one image."""
    ids = input_ids[0] if input_ids.ndim == 2 else input_ids
    seq_len = int(ids.shape[0])
    llm_h = grid_h // spatial_merge_size
    llm_w = grid_w // spatial_merge_size
    n_img = llm_h * llm_w

    # Locate the first image_token_id position.
    img_locs = np.nonzero(ids == image_token_id)[0]
    if img_locs.size == 0:
        p = np.arange(seq_len, dtype=np.int32)
        return np.broadcast_to(p[None, None, :], (3, 1, seq_len)).copy()

    img_start = int(img_locs[0])
    img_end = img_start + n_img
    assert img_locs.size == n_img, f"Expected {n_img} image tokens, got {img_locs.size}"

    # Prefix text tokens: 0 .. img_start - 1
    prefix = np.arange(img_start, dtype=np.int32)
    prefix_3 = np.broadcast_to(prefix[None, :], (3, img_start))

    # Image grid tokens: T=img_start, H=img_start + 0..llm_h-1, W=img_start + 0..llm_w-1
    t_idx = np.full((n_img,), img_start, dtype=np.int32)
    h_idx = np.repeat(np.arange(llm_h, dtype=np.int32), llm_w) + img_start
    w_idx = np.tile(np.arange(llm_w, dtype=np.int32), llm_h) + img_start
    img_3 = np.stack([t_idx, h_idx, w_idx], axis=0)

    # Suffix text + <object> tokens start at max(img_3) + 1 = img_start + max(llm_h, llm_w)
    suffix_start = img_start + max(llm_h, llm_w)
    suffix_len = seq_len - img_end
    suffix = np.arange(suffix_len, dtype=np.int32) + suffix_start
    suffix_3 = np.broadcast_to(suffix[None, :], (3, suffix_len))

    pos_3 = np.concatenate([prefix_3, img_3, suffix_3], axis=1)
    return pos_3[:, None, :]


# --------------------------------------------------------------------------- #
#  Math helpers (RoPE, Sine Positional Embeddings, RMSNorm)                   #
# --------------------------------------------------------------------------- #
def _rotate_half(x: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def gen_sineembed_for_position(pos_tensor: jax.Array, embedding_dim: int) -> jax.Array:
    """2D/4D sinusoidal positional encoding matching ``qwen3vl_referring.py``."""
    last_dim = pos_tensor.shape[-1]
    dim = embedding_dim // last_dim
    scale = 2.0 * math.pi
    dim_t = jnp.arange(dim, dtype=jnp.float32)
    dim_t = 10000.0 ** (2.0 * jnp.floor(dim_t / 2.0) / float(dim))

    def _encode_axis(coord: jax.Array) -> jax.Array:
        angles = (coord.astype(jnp.float32) * scale)[:, None] / dim_t[None, :]
        s = jnp.sin(angles[:, 0::2])
        c = jnp.cos(angles[:, 1::2])
        return jnp.stack([s, c], axis=2).reshape(coord.shape[0], -1)

    pos_x = _encode_axis(pos_tensor[:, 0])
    pos_y = _encode_axis(pos_tensor[:, 1])
    if last_dim == 2:
        return jnp.concatenate([pos_y, pos_x], axis=1).astype(pos_tensor.dtype)
    if last_dim == 4:
        pos_w = _encode_axis(pos_tensor[:, 2])
        pos_h = _encode_axis(pos_tensor[:, 3])
        return jnp.concatenate([pos_y, pos_x, pos_w, pos_h], axis=1).astype(pos_tensor.dtype)
    raise ValueError(f"Unsupported pos_tensor last dim: {last_dim}")


def box_xyxy_to_cxcywh(boxes: jax.Array) -> jax.Array:
    x0, y0, x1, y1 = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    return jnp.stack([(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0], axis=-1)


class Qwen3RMSNorm(nnx.Module):
    """RMSNorm computing variance in float32 matching ``Qwen3VLTextRMSNorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        param_dtype: DTypeLike = jnp.bfloat16,
    ):
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((hidden_size,), dtype=param_dtype))

    def __call__(self, x: jax.Array) -> jax.Array:
        in_dtype = x.dtype
        xf = x.astype(jnp.float32)
        var = jnp.mean(xf * xf, axis=-1, keepdims=True)
        normed = (xf * jax.lax.rsqrt(var + self.eps)).astype(in_dtype)
        return self.weight[...].astype(in_dtype) * normed


# --------------------------------------------------------------------------- #
#  Turing-portable Q-chunked attention (SM 7.5+, zero cuDNN FMHA custom call) #
# --------------------------------------------------------------------------- #
def _choose_q_chunk(seq_len: int) -> int:
    """Choose a static Q chunk size <= 384 minimizing padding for ViT bidirectional attention.

    On Turing (SM 7.5), cuDNN FMHA is unsupported and naive XLA materializes a full
    (H, N, N) FP32 softmax buffer (~867 MB for N=3680). Chunking Q to ~256-368 tokens
    keeps intermediate logits in L2 cache (14x lower VRAM, 2.3-2.7x faster than XLA).
    """
    for cand in (368, 256, 230, 192, 128):
        if seq_len >= cand and seq_len % cand == 0:
            return cand
    return min(256, seq_len)


def q_chunked_bidirectional_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, q_chunk: int | None = None
) -> jax.Array:
    """Memory-efficient pure-StableHLO bidirectional attention for ViT (Turing SM 7.5+).

    Args:
        q, k, v: ``(B, T, H, D)`` in ``float16`` / ``bfloat16`` / ``float32``.
    """
    b, t, h, d = q.shape
    chunk = _choose_q_chunk(t) if q_chunk is None else q_chunk
    pad = (-t) % chunk
    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
    nq = q.shape[1] // chunk

    # FP16-accumulate Tensor Core HMMA runs at 2x throughput on Turing SM 7.5;
    # softmax always runs in float32 to guarantee zero exp/sum overflow.
    acc_dtype = jnp.float16 if q.dtype == jnp.float16 else jnp.float32
    scale = jnp.asarray(1.0 / math.sqrt(d), dtype=q.dtype)
    q_blks = (q * scale).reshape(b, nq, chunk, h, d)

    def _body(carry, q_blk):
        logits = jnp.einsum("bqhd,bkhd->bhqk", q_blk, k, preferred_element_type=acc_dtype)
        probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(q.dtype)
        out = jnp.einsum("bhqk,bkhd->bqhd", probs, v, preferred_element_type=acc_dtype).astype(
            q.dtype
        )
        return carry, out

    _, outs = jax.lax.scan(_body, None, jnp.swapaxes(q_blks, 0, 1))
    outs = jnp.swapaxes(outs, 0, 1).reshape(b, nq * chunk, h, d)
    return outs[:, :t, :, :]


# --------------------------------------------------------------------------- #
#  Qwen3-VL Vision Encoder                                                    #
# --------------------------------------------------------------------------- #
class Qwen3VLVisionBlock(nnx.Module):
    """Vision Transformer block with 2D axial RoPE and gelu_pytorch_tanh MLP."""

    def __init__(
        self,
        cfg: Qwen3VLVisionConfig,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        attn_impl: AttnImpl = "cudnn",
        *,
        rngs: nnx.Rngs,
    ):
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.attn_impl = attn_impl
        self.norm1 = nnx.LayerNorm(
            cfg.hidden_size,
            epsilon=cfg.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.norm2 = nnx.LayerNorm(
            cfg.hidden_size,
            epsilon=cfg.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.qkv = nnx.Linear(
            cfg.hidden_size,
            cfg.hidden_size * 3,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.proj = nnx.Linear(
            cfg.hidden_size,
            cfg.hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.mlp_fc1 = nnx.Linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.mlp_fc2 = nnx.Linear(
            cfg.intermediate_size,
            cfg.hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
        # x: (N_patches, D), cos/sin: (N_patches, 1, head_dim) in x.dtype
        h = self.norm1(x)
        n = h.shape[0]
        qkv = self.qkv(h).reshape(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        q = ((q * cos) + (_rotate_half(q) * sin)).astype(h.dtype)
        k = ((k * cos) + (_rotate_half(k) * sin)).astype(h.dtype)

        if self.attn_impl == "turing_chunked":
            attn_out = q_chunked_bidirectional_attention(q[None, ...], k[None, ...], v[None, ...])[
                0
            ].reshape(n, -1)
        else:
            # Single-image bidirectional attention via cuDNN FlashAttention (SM80+) or XLA.
            dpa_impl: Literal["cudnn", "xla"] | None = self.attn_impl
            attn_out = jax.nn.dot_product_attention(
                q[None, ...],
                k[None, ...],
                v[None, ...],
                is_causal=False,
                implementation=dpa_impl,
            )[0].reshape(n, -1)
        x = x + self.proj(attn_out)

        m = self.norm2(x)
        m = self.mlp_fc2(jax.nn.gelu(self.mlp_fc1(m), approximate=True))
        return x + m


class Qwen3VLVisionMerger(nnx.Module):
    """2x2 spatial patch merger projecting to LLM hidden size."""

    def __init__(
        self,
        cfg: Qwen3VLVisionConfig,
        use_postshuffle_norm: bool = False,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        *,
        rngs: nnx.Rngs,
    ):
        self.merged_dim = cfg.hidden_size * (cfg.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.merged_dim if use_postshuffle_norm else cfg.hidden_size
        self.norm = nnx.LayerNorm(
            norm_dim, epsilon=cfg.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.fc1 = nnx.Linear(
            self.merged_dim,
            self.merged_dim,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.fc2 = nnx.Linear(
            self.merged_dim,
            cfg.out_hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.use_postshuffle_norm:
            x = self.norm(x.reshape(-1, self.merged_dim))
        else:
            x = self.norm(x).reshape(-1, self.merged_dim)
        return self.fc2(jax.nn.gelu(self.fc1(x), approximate=False))


class Qwen3VLVisionEncoder(nnx.Module):
    """Full Qwen3-VL ViT with DeepStack multi-level mergers."""

    def __init__(
        self,
        cfg: Qwen3VLVisionConfig,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        attn_impl: AttnImpl = "cudnn",
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        patch_in = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        self.patch_embed = nnx.Linear(
            patch_in,
            cfg.hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.pos_embed = nnx.Embed(
            cfg.num_position_embeddings,
            cfg.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.blocks = nnx.List(
            [
                Qwen3VLVisionBlock(
                    cfg, dtype=dtype, param_dtype=param_dtype, attn_impl=attn_impl, rngs=rngs
                )
                for _ in range(cfg.depth)
            ]
        )
        self.merger = Qwen3VLVisionMerger(
            cfg, use_postshuffle_norm=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.deepstack_mergers = nnx.List(
            [
                Qwen3VLVisionMerger(
                    cfg, use_postshuffle_norm=True, dtype=dtype, param_dtype=param_dtype, rngs=rngs
                )
                for _ in cfg.deepstack_visual_indexes
            ]
        )

    def _compute_2d_rope(
        self, vision_pos_ids: jax.Array, dtype: jnp.dtype
    ) -> tuple[jax.Array, jax.Array]:
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (jnp.arange(0, spatial_dim, 2, dtype=jnp.float32) / float(spatial_dim))
        )
        freqs = vision_pos_ids.astype(jnp.float32)[..., None] * inv_freq[None, None, :]
        freq_hw = jnp.concatenate([freqs[:, 0, :], freqs[:, 1, :]], axis=-1)
        emb = jnp.concatenate([freq_hw, freq_hw], axis=-1)
        return jnp.cos(emb)[:, None, :].astype(dtype), jnp.sin(emb)[:, None, :].astype(dtype)

    def __call__(
        self,
        pixel_values: jax.Array,
        interp_indices: jax.Array,
        interp_weights: jax.Array,
        vision_pos_ids: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        x = self.patch_embed(pixel_values)
        pos = jnp.sum(
            self.pos_embed(interp_indices).astype(jnp.float32)
            * interp_weights.astype(jnp.float32)[:, :, None],
            axis=1,
        ).astype(x.dtype)
        x = x + pos
        cos, sin = self._compute_2d_rope(vision_pos_ids, x.dtype)

        ds_map = {idx: i for i, idx in enumerate(self.cfg.deepstack_visual_indexes)}
        deepstack_feats = []
        for layer_idx, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            if layer_idx in ds_map:
                deepstack_feats.append(self.deepstack_mergers[ds_map[layer_idx]](x))

        merged = self.merger(x)
        return merged, tuple(deepstack_feats)


# --------------------------------------------------------------------------- #
#  Qwen3-VL Text Decoder (GQA + QK-RMSNorm + Interleaved M-RoPE + DeepStack)  #
# --------------------------------------------------------------------------- #
class Qwen3VLDecoderLayer(nnx.Module):
    """Qwen3-VL Transformer decoder layer with optional fused QKV & Gate+Up projections."""

    def __init__(
        self,
        cfg: Qwen3VLTextConfig,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        attn_impl: AttnImpl = "cudnn",
        fused_proj: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.intermediate_size = cfg.intermediate_size
        self.attn_impl = attn_impl
        self.fused_proj = fused_proj

        self.input_layernorm = Qwen3RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps, param_dtype=param_dtype
        )
        self.post_attention_layernorm = Qwen3RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps, param_dtype=param_dtype
        )

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        if fused_proj:
            self.qkv_proj = nnx.Linear(
                cfg.hidden_size,
                q_dim + 2 * kv_dim,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.gate_up_proj = nnx.Linear(
                cfg.hidden_size,
                cfg.intermediate_size * 2,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.q_proj = nnx.Linear(
                cfg.hidden_size,
                q_dim,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.k_proj = nnx.Linear(
                cfg.hidden_size,
                kv_dim,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.v_proj = nnx.Linear(
                cfg.hidden_size,
                kv_dim,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.gate_proj = nnx.Linear(
                cfg.hidden_size,
                cfg.intermediate_size,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.up_proj = nnx.Linear(
                cfg.hidden_size,
                cfg.intermediate_size,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        self.o_proj = nnx.Linear(
            q_dim, cfg.hidden_size, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, cfg.rms_norm_eps, param_dtype=param_dtype)
        self.k_norm = Qwen3RMSNorm(self.head_dim, cfg.rms_norm_eps, param_dtype=param_dtype)
        self.down_proj = nnx.Linear(
            cfg.intermediate_size,
            cfg.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _project_qkv(self, h: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        b, s, _ = h.shape
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        if self.fused_proj:
            qkv = self.qkv_proj(h)
            q_raw = qkv[..., :q_dim]
            k_raw = qkv[..., q_dim : q_dim + kv_dim]
            v_raw = qkv[..., q_dim + kv_dim :]
        else:
            q_raw = self.q_proj(h)
            k_raw = self.k_proj(h)
            v_raw = self.v_proj(h)
        q = self.q_norm(q_raw.reshape(b, s, self.num_heads, self.head_dim))
        k = self.k_norm(k_raw.reshape(b, s, self.num_kv_heads, self.head_dim))
        v = v_raw.reshape(b, s, self.num_kv_heads, self.head_dim)
        return q, k, v

    def _mlp(self, m: jax.Array) -> jax.Array:
        if self.fused_proj:
            gu = self.gate_up_proj(m)
            gate = gu[..., : self.intermediate_size]
            up = gu[..., self.intermediate_size :]
            return self.down_proj(jax.nn.silu(gate) * up)
        return self.down_proj(jax.nn.silu(self.gate_proj(m)) * self.up_proj(m))

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
    ) -> jax.Array:
        b, s, _ = x.shape
        h = self.input_layernorm(x)
        q, k, v = self._project_qkv(h)

        # cos, sin: (B, S, 1, head_dim)
        q = (q * cos + _rotate_half(q) * sin).astype(h.dtype)
        k = (k * cos + _rotate_half(k) * sin).astype(h.dtype)

        # For Turing SM 7.5 ('turing_chunked'), XLA native GQA on S<=1024 is fast (~4ms/28L) and 100% portable.
        llm_impl: Literal["cudnn", "xla"] | None = (
            "xla" if self.attn_impl == "turing_chunked" else self.attn_impl
        )
        attn_out = jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation=llm_impl)
        attn_out = self.o_proj(attn_out.reshape(b, s, self.num_heads * self.head_dim))
        x = x + attn_out

        m = self.post_attention_layernorm(x)
        return x + self._mlp(m)

    def forward_subset(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        query_indices: jax.Array,
    ) -> jax.Array:
        """Exact causal decoder forward returning only ``output[:, query_indices, :]``.

        In WeDetect-Ref's final decoder layer, only the ``R`` ``<object>`` tokens are read
        by ``norm -> out_proj``. Skipping attention, ``o_proj``, and SwiGLU MLP on the
        other ``S - R`` tokens (~96%) is mathematically identical and saves ~1 full layer.
        """
        b, s, _ = x.shape
        r = query_indices.shape[0]
        h = self.input_layernorm(x)
        q_all, k, v = self._project_qkv(h)

        # Slice Q to the R target positions before RoPE and attention.
        q = q_all[:, query_indices, :, :]  # (B, R, Hq, D)
        cos_q = cos[:, query_indices, :, :]
        sin_q = sin[:, query_indices, :, :]
        q = (q * cos_q + _rotate_half(q) * sin_q).astype(h.dtype)
        k = (k * cos + _rotate_half(k) * sin).astype(h.dtype)

        # Exact GQA causal attention: query at query_indices[i] attends to key j <= query_indices[i].
        g = self.num_heads // self.num_kv_heads
        q_g = q.reshape(b, r, self.num_kv_heads, g, self.head_dim)
        scale = jnp.asarray(1.0 / math.sqrt(self.head_dim), dtype=jnp.float32)
        logits = jnp.einsum("brhgd,bshd->bhgrs", q_g, k, preferred_element_type=jnp.float32) * scale
        causal_mask = jnp.arange(s, dtype=jnp.int32)[None, :] <= query_indices[:, None]  # (R, S)
        logits = jnp.where(causal_mask[None, None, None, :, :], logits, -1e9)
        probs = jax.nn.softmax(logits, axis=-1).astype(h.dtype)
        ctx = jnp.einsum("bhgrs,bshd->brhgd", probs, v, preferred_element_type=jnp.float32).astype(
            h.dtype
        )
        attn_out = self.o_proj(ctx.reshape(b, r, self.num_heads * self.head_dim))

        x_sub = x[:, query_indices, :] + attn_out
        m_sub = self.post_attention_layernorm(x_sub)
        return x_sub + self._mlp(m_sub)


class MLP2xGELU(nnx.Module):
    """2-layer GELU MLP used for image_pos / object_vision / object_pos projectors."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        *,
        rngs: nnx.Rngs,
    ):
        self.fc1 = nnx.Linear(
            in_dim, out_dim, use_bias=True, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.fc2 = nnx.Linear(
            out_dim, out_dim, use_bias=True, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jax.nn.gelu(self.fc1(x), approximate=False))


# --------------------------------------------------------------------------- #
#  WeDetect-Ref Full Grounding Model                                          #
# --------------------------------------------------------------------------- #
class WeDetectRefModel(nnx.Module):
    """Pure Flax NNX WeDetect-Ref (Qwen3-VL + Multi-Scale RoIAlign + Single-Pass Classifier).

    All inputs are static-shape tensors so the full model compiles once with ``@jax.jit``
    and exports cleanly via ``jax.export`` to StableHLO VHLO / Direct PJRT C++ GPU binaries.
    """

    def __init__(
        self,
        cfg: Qwen3VLRefConfig,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        attn_impl: AttnImpl = "cudnn",
        roi_sampling_ratio: int = 2,
        fused_proj: bool = False,
        prune_last_layer: bool = True,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.roi_sampling_ratio = roi_sampling_ratio
        self.fused_proj = fused_proj
        self.prune_last_layer = prune_last_layer
        d = cfg.text.hidden_size

        self.visual = Qwen3VLVisionEncoder(
            cfg.vision, dtype=dtype, param_dtype=param_dtype, attn_impl=attn_impl, rngs=rngs
        )
        self.embed_tokens = nnx.Embed(
            cfg.text.vocab_size, d, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.layers = nnx.List(
            [
                Qwen3VLDecoderLayer(
                    cfg.text,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    attn_impl=attn_impl,
                    fused_proj=fused_proj,
                    rngs=rngs,
                )
                for _ in range(cfg.text.num_hidden_layers)
            ]
        )
        self.norm = Qwen3RMSNorm(d, cfg.text.rms_norm_eps, param_dtype=param_dtype)

        # Grounding multi-scale upsamplers + RoI fusion + projectors
        self.second_scale_conv = nnx.ConvTranspose(
            in_features=d,
            out_features=d // 2,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.first_scale_conv1 = nnx.ConvTranspose(
            in_features=d,
            out_features=d // 2,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.first_scale_norm = nnx.LayerNorm(
            d // 2, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.first_scale_conv2 = nnx.ConvTranspose(
            in_features=d // 2,
            out_features=d // 4,
            kernel_size=(2, 2),
            strides=(2, 2),
            padding="VALID",
            transpose_kernel=True,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.merge = nnx.Linear(
            d // 4 + d // 2 + d, d, use_bias=True, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.image_pos_projector = MLP2xGELU(d, d, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.object_vision_projector = MLP2xGELU(
            d * cfg.roi_output_size * cfg.roi_output_size,
            d,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.object_pos_projector = MLP2xGELU(d, d, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.out_proj = nnx.Linear(
            d, 1, use_bias=True, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _compute_text_mrope(
        self, position_ids: jax.Array, dtype: jnp.dtype
    ) -> tuple[jax.Array, jax.Array]:
        """Interleaved 3D M-RoPE matching ``Qwen3VLTextRotaryEmbedding``."""
        head_dim = self.cfg.text.head_dim
        inv_freq = 1.0 / (
            self.cfg.text.rope_theta
            ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
        )
        # position_ids: (3, B, S) -> freqs: (3, B, S, head_dim // 2)
        freqs = position_ids.astype(jnp.float32)[..., None] * inv_freq[None, None, None, :]
        cos_all = jnp.cos(freqs)
        sin_all = jnp.sin(freqs)

        def _recompose(arr: jax.Array) -> jax.Array:
            # Overwrite indices 1,4,7,... (up to mrope_section[1]*3) with H,
            # and indices 2,5,8,... (up to mrope_section[2]*3) with W.
            out = arr[0]
            h_end = self.cfg.text.mrope_section[1] * 3
            w_end = self.cfg.text.mrope_section[2] * 3
            out = out.at[..., 1:h_end:3].set(arr[1, ..., 1:h_end:3])
            out = out.at[..., 2:w_end:3].set(arr[2, ..., 2:w_end:3])
            return jnp.concatenate([out, out], axis=-1)

        cos = _recompose(cos_all)[:, :, None, :].astype(dtype)
        sin = _recompose(sin_all)[:, :, None, :].astype(dtype)
        return cos, sin

    def __call__(
        self,
        input_ids: jax.Array,
        pixel_values: jax.Array,
        interp_indices: jax.Array,
        interp_weights: jax.Array,
        vision_pos_ids: jax.Array,
        text_pos_ids: jax.Array,
        bboxes: jax.Array,
        ori_wh: jax.Array,
        image_token_indices: jax.Array,
        object_token_indices: jax.Array,
        grid_hm: int,
        grid_wm: int,
    ) -> jax.Array:
        """Single-pass referring grounding returning per-proposal sigmoid scores ``(R,)``.

        Args:
            input_ids: ``(1, S)`` int32 prompt tokens including ``N_img`` image tokens
                and ``R`` ``<object>`` tokens.
            pixel_values: ``(N_patches, 1536)`` float32/bf16 patchified image pixels.
            interp_indices: ``(N_patches, 4)`` int32 precomputed bilinear pos-embed taps.
            interp_weights: ``(N_patches, 4)`` float32 bilinear pos-embed weights.
            vision_pos_ids: ``(N_patches, 2)`` int32 2D vision RoPE coords.
            text_pos_ids: ``(3, 1, S)`` int32 3D M-RoPE positions.
            bboxes: ``(R, 4)`` float32 xyxy proposals in original image pixel coords.
            ori_wh: ``(2,)`` float32 ``[ori_w, ori_h]``.
            image_token_indices: ``(N_img,)`` int32 positions of image tokens in ``input_ids[0]``.
            object_token_indices: ``(R,)`` int32 positions of ``<object>`` tokens in ``input_ids[0]``.
            grid_hm: Static merged feature height ``grid_h // 2``.
            grid_wm: Static merged feature width ``grid_w // 2``.

        Returns:
            ``scores`` of shape ``(R,)`` float32 sigmoid grounding probabilities.
        """
        d = self.cfg.text.hidden_size
        inputs_embeds = self.embed_tokens(input_ids)  # (1, S, D)
        model_dtype = inputs_embeds.dtype

        image_embeds, deepstack_embeds = self.visual(
            pixel_values.astype(model_dtype),
            interp_indices,
            interp_weights,
            vision_pos_ids,
        )

        # Multi-scale feature pyramid in NHWC: (1, H_m, W_m, D)
        scale3 = image_embeds.reshape(1, grid_hm, grid_wm, d)
        scale2 = deepstack_embeds[-1].reshape(1, grid_hm, grid_wm, d)
        scale1 = deepstack_embeds[-2].reshape(1, grid_hm, grid_wm, d)

        scale1 = self.first_scale_conv1(scale1)
        scale1 = jax.nn.gelu(self.first_scale_norm(scale1), approximate=False)
        scale1 = self.first_scale_conv2(scale1)  # (1, 4*H_m, 4*W_m, D//4)
        scale2 = self.second_scale_conv(scale2)  # (1, 2*H_m, 2*W_m, D//2)

        # Rescale boxes from original image coords -> [W_m*32, H_m*32] feature pixel coords.
        feat_w = float(grid_wm * 32)
        feat_h = float(grid_hm * 32)
        scale_xy = jnp.array(
            [feat_w / ori_wh[0], feat_h / ori_wh[1], feat_w / ori_wh[0], feat_h / ori_wh[1]],
            dtype=jnp.float32,
        )
        gt_bbox = bboxes.astype(jnp.float32) * scale_xy[None, :]

        roi1 = roi_align_nhwc(
            scale1[0],
            gt_bbox,
            self.cfg.roi_output_size,
            1.0 / 8.0,
            sampling_ratio=self.roi_sampling_ratio,
        ).astype(model_dtype)
        roi2 = roi_align_nhwc(
            scale2[0],
            gt_bbox,
            self.cfg.roi_output_size,
            1.0 / 16.0,
            sampling_ratio=self.roi_sampling_ratio,
        ).astype(model_dtype)
        roi3 = roi_align_nhwc(
            scale3[0],
            gt_bbox,
            self.cfg.roi_output_size,
            1.0 / 32.0,
            sampling_ratio=self.roi_sampling_ratio,
        ).astype(model_dtype)

        # Image 2D sine positional embedding (matches generate_coordinate + 0.5 in PyTorch)
        x_range = jnp.linspace(0.0, float(grid_wm - 1), grid_wm, dtype=jnp.float32) / float(grid_wm)
        y_range = jnp.linspace(0.0, float(grid_hm - 1), grid_hm, dtype=jnp.float32) / float(grid_hm)
        yy, xx = jnp.meshgrid(y_range, x_range, indexing="ij")
        img_coord = (jnp.stack([xx, yy], axis=-1).reshape(-1, 2) + 0.5).astype(model_dtype)
        img_pos = self.image_pos_projector(gen_sineembed_for_position(img_coord, d))
        img_tokens = image_embeds + img_pos

        # Object RoI features + 4D box positional embedding
        roi_cat = jnp.concatenate([roi1, roi2, roi3], axis=-1)  # (R, 7, 7, 7D/4)
        roi_merged = self.merge(roi_cat)  # (R, 7, 7, D)
        obj_vis = self.object_vision_projector(roi_merged.reshape(gt_bbox.shape[0], -1))

        norm_wh = jnp.array([feat_w, feat_h, feat_w, feat_h], dtype=jnp.float32)
        box_coord = (box_xyxy_to_cxcywh(gt_bbox) / norm_wh[None, :]).astype(model_dtype)
        obj_pos = self.object_pos_projector(gen_sineembed_for_position(box_coord, d))
        obj_tokens = obj_vis + obj_pos

        # Static-shape scatter into sequence embeddings
        inputs_embeds = inputs_embeds.at[0, image_token_indices, :].set(img_tokens)
        inputs_embeds = inputs_embeds.at[0, object_token_indices, :].set(obj_tokens)

        cos, sin = self._compute_text_mrope(text_pos_ids, model_dtype)
        hidden = inputs_embeds
        num_layers = len(self.layers)
        if self.prune_last_layer and num_layers > len(deepstack_embeds):
            for layer_idx in range(num_layers - 1):
                hidden = self.layers[layer_idx](hidden, cos, sin)
                if layer_idx < len(deepstack_embeds):
                    hidden = hidden.at[0, image_token_indices, :].add(
                        deepstack_embeds[layer_idx].astype(hidden.dtype)
                    )
            # Final layer: exact causal pruning to only the R <object> tokens.
            obj_hidden = self.layers[num_layers - 1].forward_subset(
                hidden, cos, sin, object_token_indices
            )
            obj_hidden = self.norm(obj_hidden)[0]  # (R, D)
        else:
            for layer_idx, layer in enumerate(self.layers):
                hidden = layer(hidden, cos, sin)
                if layer_idx < len(deepstack_embeds):
                    hidden = hidden.at[0, image_token_indices, :].add(
                        deepstack_embeds[layer_idx].astype(hidden.dtype)
                    )
            hidden = self.norm(hidden)
            obj_hidden = hidden[0, object_token_indices, :]  # (R, D)

        logits = self.out_proj(obj_hidden).squeeze(-1).astype(jnp.float32)
        return jax.nn.sigmoid(logits)
