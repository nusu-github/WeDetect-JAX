"""Pure Flax NNX WeDetect-Ref (Qwen3-VL + Multi-Scale RoIAlign + Referring & Generative VLM).

Supports both:
1. **Stage 3 Single-Pass Referring Detection** (``__call__``, ``encode_image_and_rois``,
   ``score_proposals_from_cached``, ``forward_train_referring``) via ``out_proj``.
2. **Stage 1/2 Generative Region VLM** (``qwen3vl_grounding.py`` port: ``compute_lm_logits`` with
   tied ``embed_tokens`` or untied ``lm_head``, static ``RefKVCache`` ``prefill_for_generation``
   + ``decode_one_token``, ``generate_text``, ``forward_train_lm``, and video frame inputs).

Designed for static-shape ``@jax.jit``, ``jax.export`` (StableHLO VHLO), and zero-Python
Direct PJRT C API execution from Turing (SM 7.5) through Blackwell (SM 12.0).
"""

import functools
import math
from typing import Any, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from wedetect_jax.config import Qwen3VLRefConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from wedetect_jax.models.qwen3_vl_preprocess import (
    EOS_TOKEN_IDS,
    compute_mrope_position_ids,
    load_qwen3_vl_tokenizer,
)
from wedetect_jax.models.roi_align import roi_align_nhwc
from wedetect_jax.runtime.quantize_int8 import QuantizedEmbed, _explicit_safe_gather
from wedetect_jax.types import RefKVCache, RefVisualCache

AttnImpl = Literal["cudnn", "xla", "turing_chunked"] | None
KVQuantMode = Literal["none", "fp8", "int8"]


def _embed_lookup(emb_mod: Any, indices: jax.Array) -> jax.Array:
    """Lookup embeddings from ``nnx.Embed`` or ``QuantizedEmbed`` safely under ``AxisType.Explicit``."""
    if isinstance(emb_mod, nnx.Embed):
        out = _explicit_safe_gather(emb_mod.embedding[...], indices)
        return out.astype(emb_mod.dtype) if emb_mod.dtype is not None else out
    return emb_mod(indices)


def _quantize_kv(x: jax.Array, mode: KVQuantMode) -> tuple[jax.Array, jax.Array | None]:
    """Optionally quantize K/V tensors per token-head to ``float8_e4m3fn`` or ``int8`` (2× smaller)."""
    if mode == "none":
        return x, None
    xf = x.astype(jnp.float32)
    if mode == "fp8":
        scale = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / 448.0
        q = jnp.clip(xf / scale, -448.0, 448.0).astype(jnp.float8_e4m3fn)
        return q, scale.astype(x.dtype)
    if mode == "int8":
        scale = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True), 1e-8) / 127.0
        q = jnp.clip(jnp.round(xf / scale), -127.0, 127.0).astype(jnp.int8)
        return q, scale.astype(x.dtype)
    raise ValueError(f"Unsupported kv_quant mode: {mode!r} (expected 'none', 'fp8', or 'int8')")


def _infer_kv_quant_mode(kv_cache: RefKVCache) -> KVQuantMode:
    if kv_cache.k_scale is None or kv_cache.v_scale is None:
        return "none"
    if kv_cache.k.dtype == jnp.float8_e4m3fn:
        return "fp8"
    if kv_cache.k.dtype == jnp.int8:
        return "int8"
    raise ValueError(f"Unsupported quantized KV cache dtype: {kv_cache.k.dtype}")


def _dpa_with_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    is_causal: bool,
    attn_impl: AttnImpl,
    seq_lens: jax.Array | None = None,
) -> jax.Array:
    """Run ``jax.nn.dot_product_attention`` with cross-platform CPU export fallback."""
    resolved: Literal["cudnn", "xla"] | None = "xla" if attn_impl == "turing_chunked" else attn_impl
    if resolved == "cudnn" and q.dtype == jnp.float32:
        resolved = "xla"

    def _call(impl: Literal["cudnn", "xla"] | None) -> jax.Array:
        if seq_lens is not None:
            return jax.nn.dot_product_attention(
                q,
                k,
                v,
                is_causal=is_causal,
                query_seq_lengths=seq_lens,
                key_value_seq_lengths=seq_lens,
                implementation=impl,
            )
        return jax.nn.dot_product_attention(q, k, v, is_causal=is_causal, implementation=impl)

    if resolved == "cudnn":
        return jax.lax.platform_dependent(
            cpu=lambda: _call("xla"),
            default=lambda: _call("cudnn"),
        )
    return _call(resolved)


def compute_mrope_position_ids_single(
    input_ids: np.ndarray,
    grid_h: int,
    grid_w: int,
    image_token_id: int = 151655,
    vision_start_token_id: int = 151652,
    spatial_merge_size: int = 2,
    attention_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Qwen3-VL 3D M-RoPE ``position_ids`` of shape ``(3, 1, S)`` for one image."""
    del vision_start_token_id
    ids_2d = input_ids[None, :] if input_ids.ndim == 1 else input_ids[:1]
    has_img = bool(np.any(ids_2d == image_token_id))
    pos_ids, _ = compute_mrope_position_ids(
        ids_2d,
        attention_mask=attention_mask,
        image_grid_thw=[(1, grid_h, grid_w)] if has_img else None,
        image_token_id=image_token_id,
        spatial_merge_size=spatial_merge_size,
    )
    return pos_ids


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
        w = self.weight[...].astype(in_dtype).reshape((1,) * (normed.ndim - 1) + (-1,))
        return w * normed


# --------------------------------------------------------------------------- #
#  Turing-portable Q-chunked attention (SM 7.5+, zero cuDNN FMHA custom call) #
# --------------------------------------------------------------------------- #
def _choose_q_chunk(seq_len: int) -> int:
    """Choose a static Q chunk size <= 384 minimizing padding for ViT bidirectional attention."""
    for cand in (368, 256, 230, 192, 128):
        if seq_len >= cand and seq_len % cand == 0:
            return cand
    return min(256, seq_len)


def q_chunked_bidirectional_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_chunk: int | None = None,
    key_valid_mask: jax.Array | None = None,
) -> jax.Array:
    """Memory-efficient pure-StableHLO bidirectional attention for ViT (Turing SM 7.5+).

    Accumulates ``probs @ V`` in ``jnp.float32`` (native FP32-accumulate Tensor Core HMMA on
    SM 7.5+) to prevent FP16 mantissa loss across 3,680+ patches, with optional ``key_valid_mask``.
    """
    b, t, h, d = q.shape
    chunk = _choose_q_chunk(t) if q_chunk is None else q_chunk
    pad = (-t) % chunk
    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
    nq = q.shape[1] // chunk

    logits_acc = jnp.float16 if q.dtype == jnp.float16 else jnp.float32
    scale = jnp.asarray(1.0 / math.sqrt(d), dtype=q.dtype)
    q_blks = (q * scale).reshape(b, nq, chunk, h, d)

    kmask: jax.Array | None = None
    if key_valid_mask is not None:
        km = key_valid_mask.astype(jnp.bool_)
        kmask = km[None, None, None, :] if km.ndim == 1 else km[:, None, None, :]

    def _body(carry: None, q_blk: jax.Array) -> tuple[None, jax.Array]:
        logits = jnp.einsum("bqhd,bkhd->bhqk", q_blk, k, preferred_element_type=logits_acc).astype(
            jnp.float32
        )
        if kmask is not None:
            logits = jnp.where(kmask, logits, -1e9)
        probs = jax.nn.softmax(logits, axis=-1).astype(q.dtype)
        # Always accumulate probs @ V in float32 to preserve precision over 3,680+ patches.
        out = jnp.einsum("bhqk,bkhd->bqhd", probs, v, preferred_element_type=jnp.float32).astype(
            q.dtype
        )
        return carry, out

    _, outs = jax.lax.scan(_body, None, jnp.swapaxes(q_blks, 0, 1))
    outs = jnp.swapaxes(outs, 0, 1).reshape(b, nq * chunk, h, d)
    return outs[:, :t, :, :]


def q_chunked_causal_gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    attention_mask: jax.Array | None = None,
    chunk_size: int = 256,
) -> jax.Array:
    """Memory-efficient 1D Q-chunked causal GQA attention in 100% portable StableHLO (SM 7.5+).

    Processes ``Q`` in static blocks of ``chunk_size=256`` via a single ``jax.lax.scan`` (keeping
    KV resident in L2 cache while avoiding nested ``while`` launch overhead). Cuts Turing LLM
    attention temp VRAM by ~9.5x (e.g. 805 MB -> 84.5 MB on Ref-4B S=2048) AND runs 1.2x–1.45x
    faster than XLA dense attention with zero cuDNN FMHA custom calls and ``max_diff < 1e-3``.
    """
    b, s, hq, d = q.shape
    hkv = k.shape[2]
    g = hq // hkv
    chunk = min(chunk_size, s)
    pad = (-s) % chunk
    s_pad = s + pad
    nq = s_pad // chunk

    if pad:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))

    logits_acc = jnp.float16 if q.dtype == jnp.float16 else jnp.float32
    scale = jnp.asarray(1.0 / math.sqrt(d), dtype=q.dtype)
    q_blks = jnp.swapaxes(
        (q * scale).reshape(b, nq, chunk, hkv, g, d), 0, 1
    )  # (nq, B, chunk, Hkv, g, D)
    k_pos = jnp.arange(s, dtype=jnp.int32)[None, :]  # (1, S)
    ar_c = jnp.arange(chunk, dtype=jnp.int32)
    km = (
        attention_mask.astype(jnp.bool_)[:, None, None, None, :]
        if attention_mask is not None
        else None
    )

    def _q_body(carry: None, xs: tuple[jax.Array, jax.Array]) -> tuple[None, jax.Array]:
        q_idx, q_blk = xs
        q_pos = (q_idx * chunk + ar_c)[:, None]  # (chunk, 1)
        logits = jnp.einsum(
            "bqhgd,bshd->bhgqs", q_blk, k, preferred_element_type=logits_acc
        ).astype(jnp.float32)
        valid = (k_pos <= q_pos)[None, None, None, :, :]
        if km is not None:
            valid = valid & km
        logits = jnp.where(valid, logits, -1e9)
        probs = jnp.where(valid, jax.nn.softmax(logits, axis=-1), 0.0).astype(q.dtype)
        # Accumulate probs @ V in float32 to preserve mantissa precision across long sequences.
        out_blk = jnp.einsum(
            "bhgqs,bshd->bqhgd", probs, v, preferred_element_type=jnp.float32
        ).astype(q.dtype)
        return carry, out_blk

    _, outs = jax.lax.scan(_q_body, None, (jnp.arange(nq, dtype=jnp.int32), q_blks))
    outs = jnp.swapaxes(outs, 0, 1).reshape(b, s_pad, hq, d)
    return outs[:, :s, :, :]


# --------------------------------------------------------------------------- #
#  Qwen3-VL Vision Encoder (Image + Video Temporal Slice Batching)            #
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

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        key_valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        # Supports both 2D (N_patches, D) image and 3D (T_grid, N_patches, D) video frames.
        squeeze_batch = x.ndim == 2
        xb = x[None, ...] if squeeze_batch else x
        bsz, n_patches, _ = xb.shape

        h = self.norm1(xb)
        qkv = self.qkv(h).reshape(bsz, n_patches, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        # cos, sin: (N_patches, 1, head_dim) -> broadcast across batch/temporal axis
        cos_b = cos[None, ...]
        sin_b = sin[None, ...]
        q = ((q * cos_b) + (_rotate_half(q) * sin_b)).astype(h.dtype)
        k = ((k * cos_b) + (_rotate_half(k) * sin_b)).astype(h.dtype)

        if self.attn_impl == "turing_chunked" or key_valid_mask is not None:
            attn_out = q_chunked_bidirectional_attention(
                q, k, v, key_valid_mask=key_valid_mask
            ).reshape(bsz, n_patches, -1)
        else:
            attn_out = _dpa_with_impl(q, k, v, is_causal=False, attn_impl=self.attn_impl).reshape(
                bsz, n_patches, -1
            )
        xb = xb + self.proj(attn_out)

        m = self.norm2(xb)
        m = self.mlp_fc2(jax.nn.gelu(self.mlp_fc1(m), approximate=True))
        out = xb + m
        return out[0] if squeeze_batch else out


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
    """Full Qwen3-VL ViT with DeepStack multi-level mergers and optional ``lax.scan``."""

    def __init__(
        self,
        cfg: Qwen3VLVisionConfig,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        attn_impl: AttnImpl = "cudnn",
        use_scan: bool = False,
        use_remat: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.use_scan = use_scan
        self.use_remat = use_remat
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

    def _run_block_segment(
        self,
        x: jax.Array,
        start: int,
        end: int,
        cos: jax.Array,
        sin: jax.Array,
        key_valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        seg = [self.blocks[i] for i in range(start, end)]
        if not self.use_scan or len(seg) <= 1:
            for blk in seg:
                if self.use_remat:
                    x = nnx.remat(lambda mod, inp, c, s, m: mod(inp, c, s, key_valid_mask=m))(
                        blk, x, cos, sin, key_valid_mask
                    )
                else:
                    x = blk(x, cos, sin, key_valid_mask=key_valid_mask)
            return x
        gdefs, states = zip(*(nnx.split(b) for b in seg), strict=True)
        pure_states = [nnx.to_pure_dict(s) for s in states]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pure_states)

        def _body(carry: jax.Array, pst: Any) -> tuple[jax.Array, None]:
            blk = nnx.merge(gdefs[0], pst)
            return blk(carry, cos, sin, key_valid_mask=key_valid_mask), None

        body_fn = jax.checkpoint(_body) if self.use_remat else _body
        out, _ = jax.lax.scan(body_fn, x, stacked)
        return out

    def __call__(
        self,
        pixel_values: jax.Array,
        interp_indices: jax.Array,
        interp_weights: jax.Array,
        vision_pos_ids: jax.Array,
        key_valid_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """Encode 2D image patches ``(N_patches, 1536)`` or 3D video ``(T_grid, N_patches, 1536)``."""
        x = self.patch_embed(pixel_values)
        pos = jnp.sum(
            _embed_lookup(self.pos_embed, interp_indices).astype(jnp.float32)
            * interp_weights.astype(jnp.float32)[:, :, None],
            axis=1,
        ).astype(x.dtype)
        x = x + (pos[None, :, :] if x.ndim == 3 else pos)
        cos, sin = self._compute_2d_rope(vision_pos_ids, x.dtype)

        deepstack_feats: list[jax.Array] = []
        prev_idx = 0
        for merger_idx, ds_layer_idx in enumerate(self.cfg.deepstack_visual_indexes):
            x = self._run_block_segment(
                x, prev_idx, ds_layer_idx + 1, cos, sin, key_valid_mask=key_valid_mask
            )
            deepstack_feats.append(self.deepstack_mergers[merger_idx](x))
            prev_idx = ds_layer_idx + 1
        if prev_idx < len(self.blocks):
            x = self._run_block_segment(
                x, prev_idx, len(self.blocks), cos, sin, key_valid_mask=key_valid_mask
            )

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

    def forward_prefill_with_kv(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        attention_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Causal prefill returning ``(out, k_rot, v)`` with right-padding ``attention_mask``."""
        b, s, _ = x.shape
        h = self.input_layernorm(x)
        q, k, v = self._project_qkv(h)

        q = (q * cos + _rotate_half(q) * sin).astype(h.dtype)
        k = (k * cos + _rotate_half(k) * sin).astype(h.dtype)

        if self.attn_impl == "turing_chunked":
            attn_out = q_chunked_causal_gqa_attention(q, k, v, attention_mask=attention_mask)
        else:
            seq_lens = (
                jnp.sum(attention_mask.astype(jnp.int32), axis=-1)
                if attention_mask is not None
                else None
            )
            attn_out = _dpa_with_impl(
                q, k, v, is_causal=True, attn_impl=self.attn_impl, seq_lens=seq_lens
            )
        attn_out = self.o_proj(attn_out.reshape(b, s, self.num_heads * self.head_dim))
        x = x + attn_out
        m = self.post_attention_layernorm(x)
        return x + self._mlp(m), k, v

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        attention_mask: jax.Array | None = None,
    ) -> jax.Array:
        out, _, _ = self.forward_prefill_with_kv(x, cos, sin, attention_mask=attention_mask)
        return out

    def _decode_prepare_qkv(
        self,
        x_step: jax.Array,
        cos_step: jax.Array,
        sin_step: jax.Array,
        kv_quant: KVQuantMode = "none",
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None, Any]:
        h = self.input_layernorm(x_step)
        q, k, v = self._project_qkv(h)  # (B, 1, H, D)
        q = (q * cos_step + _rotate_half(q) * sin_step).astype(h.dtype)
        k = (k * cos_step + _rotate_half(k) * sin_step).astype(h.dtype)
        k_q, k_sc = _quantize_kv(k, kv_quant)
        v_q, v_sc = _quantize_kv(v, kv_quant)
        return q, k_q, v_q, k_sc, v_sc, h.dtype

    def _decode_attn_and_mlp(
        self,
        x_step: jax.Array,
        q: jax.Array,
        layer_k_cache: jax.Array,
        layer_v_cache: jax.Array,
        cache_pos: jax.Array,
        h_dtype: Any,
        layer_k_scale: jax.Array | None = None,
        layer_v_scale: jax.Array | None = None,
    ) -> jax.Array:
        b = x_step.shape[0]
        g = self.num_heads // self.num_kv_heads
        q_g = q.reshape(b, 1, self.num_kv_heads, g, self.head_dim)
        scale = jnp.asarray(1.0 / math.sqrt(self.head_dim), dtype=jnp.float32)

        if layer_k_scale is not None:
            k_eff = layer_k_cache.astype(h_dtype)
            logits = (
                jnp.einsum("bqhgd,bshd->bhgqs", q_g, k_eff, preferred_element_type=jnp.float32)
                * scale
            )
            k_sc = jnp.swapaxes(layer_k_scale[..., 0], 1, 2)[:, :, None, None, :].astype(
                jnp.float32
            )
            logits = logits * k_sc
        else:
            logits = (
                jnp.einsum(
                    "bqhgd,bshd->bhgqs", q_g, layer_k_cache, preferred_element_type=jnp.float32
                )
                * scale
            )

        valid_kv = jnp.arange(layer_k_cache.shape[1], dtype=jnp.int32) <= cache_pos
        logits = jnp.where(valid_kv[None, None, None, None, :], logits, -1e9)
        probs = jax.nn.softmax(logits, axis=-1)

        if layer_v_scale is not None:
            v_sc = jnp.swapaxes(layer_v_scale[..., 0], 1, 2)[:, :, None, None, :].astype(
                jnp.float32
            )
            # Keep probs * v_sc in FP32 when h_dtype is float16 to avoid FP16 subnormal underflow.
            pv_dt = jnp.float32 if jnp.dtype(h_dtype) == jnp.float16 else h_dtype
            ctx = jnp.einsum(
                "bhgqs,bshd->bqhgd",
                (probs * v_sc).astype(pv_dt),
                layer_v_cache.astype(pv_dt),
                preferred_element_type=jnp.float32,
            ).astype(h_dtype)
        else:
            ctx = jnp.einsum(
                "bhgqs,bshd->bqhgd",
                probs.astype(h_dtype),
                layer_v_cache,
                preferred_element_type=jnp.float32,
            ).astype(h_dtype)

        attn_out = self.o_proj(ctx.reshape(b, 1, self.num_heads * self.head_dim))
        y = x_step + attn_out
        m = self.post_attention_layernorm(y)
        return y + self._mlp(m)

    def forward_decode_one(
        self,
        x_step: jax.Array,
        cos_step: jax.Array,
        sin_step: jax.Array,
        layer_k_cache: jax.Array,
        layer_v_cache: jax.Array,
        cache_pos: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Single-token autoregressive step updating static ``(B, max_len, kv_heads, head_dim)`` KV cache."""
        q, k, v, _, _, h_dtype = self._decode_prepare_qkv(x_step, cos_step, sin_step, "none")
        new_k = jax.lax.dynamic_update_slice(
            layer_k_cache, k.astype(layer_k_cache.dtype), (0, cache_pos, 0, 0)
        )
        new_v = jax.lax.dynamic_update_slice(
            layer_v_cache, v.astype(layer_v_cache.dtype), (0, cache_pos, 0, 0)
        )
        out = self._decode_attn_and_mlp(x_step, q, new_k, new_v, cache_pos, h_dtype)
        return out, new_k, new_v

    def forward_subset(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        query_indices: jax.Array,
        attention_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Exact causal decoder forward returning only ``output[:, query_indices, :]``.

        ``query_indices`` may be 1D ``(R,)`` (shared across batch) or 2D ``(B, R)``
        (per-query ``<object>`` positions when batching variable-length text queries).
        """
        b, s, _ = x.shape
        q_idx = (
            jnp.broadcast_to(query_indices[None, :], (b, query_indices.shape[0]))
            if query_indices.ndim == 1
            else query_indices
        )
        r = q_idx.shape[1]
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

        h = self.input_layernorm(x)
        q_all, k, v = self._project_qkv(h)

        q = q_all[batch_idx, q_idx, :, :]  # (B, R, Hq, D)
        cos_q = cos[batch_idx, q_idx, :, :]
        sin_q = sin[batch_idx, q_idx, :, :]
        q = (q * cos_q + _rotate_half(q) * sin_q).astype(h.dtype)
        k = (k * cos + _rotate_half(k) * sin).astype(h.dtype)

        g = self.num_heads // self.num_kv_heads
        q_g = q.reshape(b, r, self.num_kv_heads, g, self.head_dim)
        scale = jnp.asarray(1.0 / math.sqrt(self.head_dim), dtype=jnp.float32)
        logits = jnp.einsum("brhgd,bshd->bhgrs", q_g, k, preferred_element_type=jnp.float32) * scale

        causal_mask = (
            jnp.arange(s, dtype=jnp.int32)[None, None, :] <= q_idx[:, :, None]
        )  # (B, R, S)
        if attention_mask is not None:
            causal_mask = causal_mask & attention_mask[:, None, :].astype(jnp.bool_)
        logits = jnp.where(causal_mask[:, None, None, :, :], logits, -1e9)
        probs = jax.nn.softmax(logits, axis=-1).astype(h.dtype)
        ctx = jnp.einsum("bhgrs,bshd->brhgd", probs, v, preferred_element_type=jnp.float32).astype(
            h.dtype
        )
        attn_out = self.o_proj(ctx.reshape(b, r, self.num_heads * self.head_dim))

        x_sub = x[batch_idx, q_idx, :] + attn_out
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
#  WeDetect-Ref Full Model (Referring Classifier + Generative Region VLM)     #
# --------------------------------------------------------------------------- #
class WeDetectRefModel(nnx.Module):
    """Pure Flax NNX WeDetect-Ref supporting Stage 3 Referring and Stage 1/2 Generative VLM."""

    def __init__(
        self,
        cfg: Qwen3VLRefConfig,
        dtype: DTypeLike = jnp.bfloat16,
        param_dtype: DTypeLike = jnp.bfloat16,
        attn_impl: AttnImpl = "cudnn",
        roi_sampling_ratio: int = 4,
        fused_proj: bool = False,
        prune_last_layer: bool = True,
        use_scan: bool = False,
        use_remat: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.roi_sampling_ratio = roi_sampling_ratio
        self.fused_proj = fused_proj
        self.prune_last_layer = prune_last_layer
        self.use_scan = use_scan
        self.use_remat = use_remat
        d = cfg.text.hidden_size

        self.visual = Qwen3VLVisionEncoder(
            cfg.vision,
            dtype=dtype,
            param_dtype=param_dtype,
            attn_impl=attn_impl,
            use_scan=use_scan,
            use_remat=use_remat,
            rngs=rngs,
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
        obj_vis_in_dim = d if d > 4000 else d * cfg.roi_output_size * cfg.roi_output_size
        self.object_vision_projector = MLP2xGELU(
            obj_vis_in_dim,
            d,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.object_pos_projector = MLP2xGELU(d, d, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.out_proj = nnx.Linear(
            d, 1, use_bias=True, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.lm_head: nnx.Linear | None = (
            None
            if cfg.text.tie_word_embeddings
            else nnx.Linear(
                d,
                cfg.text.vocab_size,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        )

    def compute_lm_logits(self, hidden: jax.Array) -> jax.Array:
        """Project decoder hidden states ``(..., D)`` to vocabulary logits ``(..., V)`` in float32."""
        if self.lm_head is not None:
            return self.lm_head(hidden).astype(jnp.float32)
        if isinstance(self.embed_tokens, QuantizedEmbed):
            return self.embed_tokens.attend(hidden)
        emb_w = self.embed_tokens.embedding[...].astype(hidden.dtype)
        return jnp.einsum("...d,vd->...v", hidden, emb_w, preferred_element_type=jnp.float32)

    def _compute_text_mrope(
        self, position_ids: jax.Array, dtype: jnp.dtype
    ) -> tuple[jax.Array, jax.Array]:
        """Interleaved 3D M-RoPE matching ``Qwen3VLTextRotaryEmbedding``."""
        head_dim = self.cfg.text.head_dim
        inv_freq = 1.0 / (
            self.cfg.text.rope_theta
            ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
        )
        freqs = position_ids.astype(jnp.float32)[..., None] * inv_freq[None, None, None, :]
        cos_all = jnp.cos(freqs)
        sin_all = jnp.sin(freqs)

        def _recompose(arr: jax.Array) -> jax.Array:
            out = arr[0]
            h_end = self.cfg.text.mrope_section[1] * 3
            w_end = self.cfg.text.mrope_section[2] * 3
            out = out.at[..., 1:h_end:3].set(arr[1, ..., 1:h_end:3])
            out = out.at[..., 2:w_end:3].set(arr[2, ..., 2:w_end:3])
            return jnp.concatenate([out, out], axis=-1)

        cos = _recompose(cos_all)[:, :, None, :].astype(dtype)
        sin = _recompose(sin_all)[:, :, None, :].astype(dtype)
        return cos, sin

    def _call_decoder_layer(
        self,
        lyr: Qwen3VLDecoderLayer,
        hidden: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        attention_mask: jax.Array | None,
    ) -> jax.Array:
        if self.use_remat:
            return nnx.remat(lambda mod, inp, c, s, m: mod(inp, c, s, attention_mask=m))(
                lyr, hidden, cos, sin, attention_mask
            )
        return lyr(hidden, cos, sin, attention_mask=attention_mask)

    def _run_decoder_range(
        self,
        hidden: jax.Array,
        start: int,
        end: int,
        cos: jax.Array,
        sin: jax.Array,
        attention_mask: jax.Array | None = None,
    ) -> jax.Array:
        sub = [self.layers[i] for i in range(start, end)]
        if not self.use_scan or len(sub) <= 1:
            for lyr in sub:
                hidden = self._call_decoder_layer(lyr, hidden, cos, sin, attention_mask)
            return hidden
        gdefs, states = zip(*(nnx.split(lyr) for lyr in sub), strict=True)
        pure_states = [nnx.to_pure_dict(s) for s in states]
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *pure_states)

        def _body(carry: jax.Array, pst: Any) -> tuple[jax.Array, None]:
            lyr = nnx.merge(gdefs[0], pst)
            return lyr(carry, cos, sin, attention_mask=attention_mask), None

        body_fn = jax.checkpoint(_body) if self.use_remat else _body
        out, _ = jax.lax.scan(body_fn, hidden, stacked)
        return out

    def encode_image_and_rois(
        self,
        pixel_values: jax.Array,
        interp_indices: jax.Array,
        interp_weights: jax.Array,
        vision_pos_ids: jax.Array,
        bboxes: jax.Array,
        ori_wh: jax.Array,
        grid_hm: int,
        grid_wm: int,
        proposal_valid_mask: jax.Array | None = None,
    ) -> RefVisualCache:
        """Encode query-independent ViT features, DeepStack tokens, and multi-scale RoI tokens once."""
        d = self.cfg.text.hidden_size
        model_dtype = self.norm.weight[...].dtype

        image_embeds, deepstack_embeds = self.visual(
            pixel_values.astype(model_dtype),
            interp_indices,
            interp_weights,
            vision_pos_ids,
        )

        scale3 = image_embeds.reshape(1, grid_hm, grid_wm, d)
        scale2 = deepstack_embeds[-1].reshape(1, grid_hm, grid_wm, d)
        scale1 = deepstack_embeds[-2].reshape(1, grid_hm, grid_wm, d)

        scale1 = self.first_scale_conv1(scale1)
        scale1 = jax.nn.gelu(self.first_scale_norm(scale1), approximate=False)
        scale1 = self.first_scale_conv2(scale1)  # (1, 4*H_m, 4*W_m, D//4)
        scale2 = self.second_scale_conv(scale2)  # (1, 2*H_m, 2*W_m, D//2)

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

        x_range = jnp.linspace(0.0, float(grid_wm - 1), grid_wm, dtype=jnp.float32) / float(grid_wm)
        y_range = jnp.linspace(0.0, float(grid_hm - 1), grid_hm, dtype=jnp.float32) / float(grid_hm)
        yy, xx = jnp.meshgrid(y_range, x_range, indexing="ij")
        img_coord = (jnp.stack([xx, yy], axis=-1).reshape(-1, 2) + 0.5).astype(model_dtype)
        img_pos = self.image_pos_projector(gen_sineembed_for_position(img_coord, d))
        img_tokens = image_embeds + img_pos

        roi_cat = jnp.concatenate([roi1, roi2, roi3], axis=-1)
        roi_merged = self.merge(roi_cat)
        if d > 4000:
            obj_vis = self.object_vision_projector(jnp.mean(roi_merged, axis=(1, 2)))
        else:
            obj_vis = self.object_vision_projector(roi_merged.reshape(gt_bbox.shape[0], -1))

        norm_wh = jnp.array([feat_w, feat_h, feat_w, feat_h], dtype=jnp.float32)
        box_coord = (box_xyxy_to_cxcywh(gt_bbox) / norm_wh[None, :]).astype(model_dtype)
        obj_pos = self.object_pos_projector(gen_sineembed_for_position(box_coord, d))
        obj_tokens = obj_vis + obj_pos

        valid_mask = (
            jnp.ones((bboxes.shape[0],), dtype=jnp.bool_)
            if proposal_valid_mask is None
            else proposal_valid_mask.astype(jnp.bool_)
        )
        return RefVisualCache(
            img_tokens=img_tokens,
            deepstack_embeds=deepstack_embeds,
            obj_tokens=obj_tokens,
            proposal_valid_mask=valid_mask,
        )

    def score_proposals_batch_from_cached(
        self,
        visual_cache: RefVisualCache,
        input_ids: jax.Array,
        text_pos_ids: jax.Array,
        image_token_indices: jax.Array,
        object_token_indices: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        return_logits: bool = False,
    ) -> jax.Array:
        """Score ``B`` queries sharing ``visual_cache`` in a single batched LLM forward ``(B, R)``."""
        inputs_embeds = _embed_lookup(self.embed_tokens, input_ids)  # (B, S, D)
        b = inputs_embeds.shape[0]
        model_dtype = inputs_embeds.dtype
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

        img_idx = (
            jnp.broadcast_to(image_token_indices[None, :], (b, image_token_indices.shape[0]))
            if image_token_indices.ndim == 1
            else image_token_indices
        )
        obj_idx = (
            jnp.broadcast_to(object_token_indices[None, :], (b, object_token_indices.shape[0]))
            if object_token_indices.ndim == 1
            else object_token_indices
        )

        img_tok_b = jnp.broadcast_to(
            visual_cache.img_tokens.astype(model_dtype)[None, :, :],
            (b, img_idx.shape[1], inputs_embeds.shape[-1]),
        )
        obj_tok_b = jnp.broadcast_to(
            visual_cache.obj_tokens.astype(model_dtype)[None, :, :],
            (b, obj_idx.shape[1], inputs_embeds.shape[-1]),
        )
        inputs_embeds = inputs_embeds.at[batch_idx, img_idx, :].set(img_tok_b)
        inputs_embeds = inputs_embeds.at[batch_idx, obj_idx, :].set(obj_tok_b)

        cos, sin = self._compute_text_mrope(text_pos_ids, model_dtype)
        hidden = inputs_embeds
        deepstack_embeds = visual_cache.deepstack_embeds
        num_layers = len(self.layers)
        ds_len = min(len(deepstack_embeds), num_layers)

        if self.prune_last_layer and num_layers > len(deepstack_embeds):
            for layer_idx in range(ds_len):
                hidden = self._call_decoder_layer(
                    self.layers[layer_idx], hidden, cos, sin, attention_mask
                )
                ds_b = jnp.broadcast_to(
                    deepstack_embeds[layer_idx].astype(hidden.dtype)[None, :, :],
                    (b, img_idx.shape[1], hidden.shape[-1]),
                )
                hidden = hidden.at[batch_idx, img_idx, :].add(ds_b)
            if ds_len < num_layers - 1:
                hidden = self._run_decoder_range(
                    hidden, ds_len, num_layers - 1, cos, sin, attention_mask=attention_mask
                )
            obj_hidden = self.layers[num_layers - 1].forward_subset(
                hidden, cos, sin, obj_idx, attention_mask=attention_mask
            )
            obj_hidden = self.norm(obj_hidden)  # (B, R, D)
        else:
            for layer_idx in range(ds_len):
                hidden = self._call_decoder_layer(
                    self.layers[layer_idx], hidden, cos, sin, attention_mask
                )
                ds_b = jnp.broadcast_to(
                    deepstack_embeds[layer_idx].astype(hidden.dtype)[None, :, :],
                    (b, img_idx.shape[1], hidden.shape[-1]),
                )
                hidden = hidden.at[batch_idx, img_idx, :].add(ds_b)
            if ds_len < num_layers:
                hidden = self._run_decoder_range(
                    hidden, ds_len, num_layers, cos, sin, attention_mask=attention_mask
                )
            hidden = self.norm(hidden)
            obj_hidden = hidden[batch_idx, obj_idx, :]  # (B, R, D)

        logits = self.out_proj(obj_hidden).squeeze(-1).astype(jnp.float32)  # (B, R)
        if return_logits:
            return logits
        probs = jax.nn.sigmoid(logits)
        return jnp.where(visual_cache.proposal_valid_mask[None, :], probs, 0.0)

    def score_proposals_from_cached(
        self,
        visual_cache: RefVisualCache,
        input_ids: jax.Array,
        text_pos_ids: jax.Array,
        image_token_indices: jax.Array,
        object_token_indices: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        return_logits: bool = False,
    ) -> jax.Array:
        """Score cached image + RoI proposals for a single text query ``(R,)``."""
        return self.score_proposals_batch_from_cached(
            visual_cache,
            input_ids=input_ids,
            text_pos_ids=text_pos_ids,
            image_token_indices=image_token_indices,
            object_token_indices=object_token_indices,
            attention_mask=attention_mask,
            return_logits=return_logits,
        )[0]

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
        attention_mask: jax.Array | None = None,
        proposal_valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Single-pass referring grounding returning per-proposal sigmoid scores ``(R,)``."""
        visual_cache = self.encode_image_and_rois(
            pixel_values=pixel_values,
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            vision_pos_ids=vision_pos_ids,
            bboxes=bboxes,
            ori_wh=ori_wh,
            grid_hm=grid_hm,
            grid_wm=grid_wm,
            proposal_valid_mask=proposal_valid_mask,
        )
        return self.score_proposals_from_cached(
            visual_cache=visual_cache,
            input_ids=input_ids,
            text_pos_ids=text_pos_ids,
            image_token_indices=image_token_indices,
            object_token_indices=object_token_indices,
            attention_mask=attention_mask,
            return_logits=False,
        )

    def forward_train_referring(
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
        attention_mask: jax.Array | None = None,
        proposal_valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Stage 3 SFT forward returning raw pre-sigmoid ``<object>`` logits ``(R,)`` in float32."""
        visual_cache = self.encode_image_and_rois(
            pixel_values=pixel_values,
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            vision_pos_ids=vision_pos_ids,
            bboxes=bboxes,
            ori_wh=ori_wh,
            grid_hm=grid_hm,
            grid_wm=grid_wm,
            proposal_valid_mask=proposal_valid_mask,
        )
        return self.score_proposals_from_cached(
            visual_cache=visual_cache,
            input_ids=input_ids,
            text_pos_ids=text_pos_ids,
            image_token_indices=image_token_indices,
            object_token_indices=object_token_indices,
            attention_mask=attention_mask,
            return_logits=True,
        )

    def _build_multimodal_embeds(
        self,
        input_ids: jax.Array,
        pixel_values: jax.Array | None,
        interp_indices: jax.Array | None,
        interp_weights: jax.Array | None,
        vision_pos_ids: jax.Array | None,
        bboxes: jax.Array | None,
        ori_wh: jax.Array | None,
        image_token_indices: jax.Array | None,
        object_token_indices: jax.Array | None,
        grid_hm: int,
        grid_wm: int,
        video_pixel_values: jax.Array | None = None,
        video_interp_indices: jax.Array | None = None,
        video_interp_weights: jax.Array | None = None,
        video_pos_ids: jax.Array | None = None,
        video_token_indices: jax.Array | None = None,
    ) -> tuple[jax.Array, list[tuple[jax.Array, tuple[jax.Array, ...]]]]:
        """Build token embeddings with scattered image, ``<object>`` RoI, and/or video tokens."""
        inputs_embeds = _embed_lookup(self.embed_tokens, input_ids)  # (1, S, D)
        model_dtype = inputs_embeds.dtype
        deepstack_targets: list[tuple[jax.Array, tuple[jax.Array, ...]]] = []

        if (
            pixel_values is not None
            and interp_indices is not None
            and interp_weights is not None
            and vision_pos_ids is not None
            and image_token_indices is not None
            and image_token_indices.shape[0] > 0
        ):
            if (
                bboxes is not None
                and ori_wh is not None
                and object_token_indices is not None
                and object_token_indices.shape[0] > 0
            ):
                vcache = self.encode_image_and_rois(
                    pixel_values=pixel_values,
                    interp_indices=interp_indices,
                    interp_weights=interp_weights,
                    vision_pos_ids=vision_pos_ids,
                    bboxes=bboxes,
                    ori_wh=ori_wh,
                    grid_hm=grid_hm,
                    grid_wm=grid_wm,
                )
                inputs_embeds = inputs_embeds.at[0, image_token_indices, :].set(
                    vcache.img_tokens.astype(model_dtype)
                )
                inputs_embeds = inputs_embeds.at[0, object_token_indices, :].set(
                    vcache.obj_tokens.astype(model_dtype)
                )
                deepstack_targets.append((image_token_indices, vcache.deepstack_embeds))
            else:
                img_embeds, img_deepstack = self.visual(
                    pixel_values.astype(model_dtype),
                    interp_indices,
                    interp_weights,
                    vision_pos_ids,
                )
                inputs_embeds = inputs_embeds.at[0, image_token_indices, :].set(
                    img_embeds.astype(model_dtype)
                )
                deepstack_targets.append((image_token_indices, img_deepstack))

        if (
            video_pixel_values is not None
            and video_interp_indices is not None
            and video_interp_weights is not None
            and video_pos_ids is not None
            and video_token_indices is not None
            and video_token_indices.shape[0] > 0
        ):
            vid_embeds, vid_deepstack = self.visual(
                video_pixel_values.astype(model_dtype),
                video_interp_indices,
                video_interp_weights,
                video_pos_ids,
            )
            inputs_embeds = inputs_embeds.at[0, video_token_indices, :].set(
                vid_embeds.astype(model_dtype)
            )
            deepstack_targets.append((video_token_indices, vid_deepstack))

        return inputs_embeds, deepstack_targets

    def forward_train_lm(
        self,
        input_ids: jax.Array,
        text_pos_ids: jax.Array,
        *,
        attention_mask: jax.Array | None = None,
        pixel_values: jax.Array | None = None,
        interp_indices: jax.Array | None = None,
        interp_weights: jax.Array | None = None,
        vision_pos_ids: jax.Array | None = None,
        bboxes: jax.Array | None = None,
        ori_wh: jax.Array | None = None,
        image_token_indices: jax.Array | None = None,
        object_token_indices: jax.Array | None = None,
        grid_hm: int = 0,
        grid_wm: int = 0,
        video_pixel_values: jax.Array | None = None,
        video_interp_indices: jax.Array | None = None,
        video_interp_weights: jax.Array | None = None,
        video_pos_ids: jax.Array | None = None,
        video_token_indices: jax.Array | None = None,
    ) -> jax.Array:
        """Stage 1/2 generative SFT forward returning full sequence logits ``(1, S, V)`` float32."""
        inputs_embeds, deepstack_targets = self._build_multimodal_embeds(
            input_ids=input_ids,
            pixel_values=pixel_values,
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            vision_pos_ids=vision_pos_ids,
            bboxes=bboxes,
            ori_wh=ori_wh,
            image_token_indices=image_token_indices,
            object_token_indices=object_token_indices,
            grid_hm=grid_hm,
            grid_wm=grid_wm,
            video_pixel_values=video_pixel_values,
            video_interp_indices=video_interp_indices,
            video_interp_weights=video_interp_weights,
            video_pos_ids=video_pos_ids,
            video_token_indices=video_token_indices,
        )
        model_dtype = inputs_embeds.dtype
        cos, sin = self._compute_text_mrope(text_pos_ids, model_dtype)
        hidden = inputs_embeds
        num_layers = len(self.layers)
        ds_len = max((len(ds) for _, ds in deepstack_targets), default=0)
        ds_len = min(ds_len, num_layers)

        for layer_idx in range(ds_len):
            hidden = self._call_decoder_layer(
                self.layers[layer_idx], hidden, cos, sin, attention_mask
            )
            for tok_indices, ds_tuple in deepstack_targets:
                if layer_idx < len(ds_tuple):
                    hidden = hidden.at[0, tok_indices, :].add(
                        ds_tuple[layer_idx].astype(hidden.dtype)
                    )
        if ds_len < num_layers:
            hidden = self._run_decoder_range(
                hidden, ds_len, num_layers, cos, sin, attention_mask=attention_mask
            )
        hidden = self.norm(hidden)
        return self.compute_lm_logits(hidden)

    # ----------------------------------------------------------------------- #
    #  Autoregressive Generative Region VLM (Static RefKVCache + 3D M-RoPE)   #
    # ----------------------------------------------------------------------- #
    def init_kv_cache(
        self,
        batch_size: int = 1,
        max_cache_len: int = 2048,
        dtype: DTypeLike | None = None,
        kv_quant: KVQuantMode = "none",
    ) -> RefKVCache:
        """Allocate a static-shape ``RefKVCache`` (BF16/FP16 or 2× smaller FP8/INT8)."""
        scale_dtype = self.norm.weight[...].dtype if dtype is None else dtype
        if kv_quant == "fp8":
            cache_dtype: DTypeLike = jnp.float8_e4m3fn
        elif kv_quant == "int8":
            cache_dtype = jnp.int8
        elif kv_quant == "none":
            cache_dtype = scale_dtype
        else:
            raise ValueError(f"Unsupported kv_quant mode: {kv_quant!r}")
        shape = (
            len(self.layers),
            batch_size,
            max_cache_len,
            self.cfg.text.num_key_value_heads,
            self.cfg.text.head_dim,
        )
        if kv_quant != "none":
            sc_shape = (
                len(self.layers),
                batch_size,
                max_cache_len,
                self.cfg.text.num_key_value_heads,
                1,
            )
            k_scale: jax.Array | None = jnp.ones(sc_shape, dtype=scale_dtype)
            v_scale: jax.Array | None = jnp.ones(sc_shape, dtype=scale_dtype)
        else:
            k_scale = None
            v_scale = None
        return RefKVCache(
            k=jnp.zeros(shape, dtype=cache_dtype),
            v=jnp.zeros(shape, dtype=cache_dtype),
            cache_pos=jnp.asarray(0, dtype=jnp.int32),
            rope_delta=jnp.asarray(0, dtype=jnp.int32),
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def prefill_for_generation(
        self,
        input_ids: jax.Array,
        text_pos_ids: jax.Array,
        valid_seq_len: jax.Array,
        rope_delta: jax.Array,
        *,
        attention_mask: jax.Array | None = None,
        max_cache_len: int = 2048,
        kv_quant: KVQuantMode = "none",
        pixel_values: jax.Array | None = None,
        interp_indices: jax.Array | None = None,
        interp_weights: jax.Array | None = None,
        vision_pos_ids: jax.Array | None = None,
        bboxes: jax.Array | None = None,
        ori_wh: jax.Array | None = None,
        image_token_indices: jax.Array | None = None,
        object_token_indices: jax.Array | None = None,
        grid_hm: int = 0,
        grid_wm: int = 0,
        video_pixel_values: jax.Array | None = None,
        video_interp_indices: jax.Array | None = None,
        video_interp_weights: jax.Array | None = None,
        video_pos_ids: jax.Array | None = None,
        video_token_indices: jax.Array | None = None,
    ) -> tuple[jax.Array, RefKVCache]:
        """Prefill prompt + multimodal features into static ``RefKVCache``, returning ``(logits, cache)``."""
        s_pad = input_ids.shape[1]
        if max_cache_len < s_pad:
            raise ValueError(
                f"max_cache_len ({max_cache_len}) must be >= padded prompt length ({s_pad})"
            )

        inputs_embeds, deepstack_targets = self._build_multimodal_embeds(
            input_ids=input_ids,
            pixel_values=pixel_values,
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            vision_pos_ids=vision_pos_ids,
            bboxes=bboxes,
            ori_wh=ori_wh,
            image_token_indices=image_token_indices,
            object_token_indices=object_token_indices,
            grid_hm=grid_hm,
            grid_wm=grid_wm,
            video_pixel_values=video_pixel_values,
            video_interp_indices=video_interp_indices,
            video_interp_weights=video_interp_weights,
            video_pos_ids=video_pos_ids,
            video_token_indices=video_token_indices,
        )
        model_dtype = inputs_embeds.dtype
        cos, sin = self._compute_text_mrope(text_pos_ids, model_dtype)
        hidden = inputs_embeds

        pad_len = max_cache_len - s_pad
        k_layers: list[jax.Array] = []
        v_layers: list[jax.Array] = []
        ks_layers: list[jax.Array] = []
        vs_layers: list[jax.Array] = []
        for layer_idx, layer in enumerate(self.layers):
            hidden, k_rot, v_cur = layer.forward_prefill_with_kv(
                hidden, cos, sin, attention_mask=attention_mask
            )
            k_q, k_sc = _quantize_kv(k_rot, kv_quant)
            v_q, v_sc = _quantize_kv(v_cur, kv_quant)
            if pad_len > 0:
                k_q = jnp.pad(k_q, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
                v_q = jnp.pad(v_q, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
                if k_sc is not None and v_sc is not None:
                    k_sc = jnp.pad(
                        k_sc, ((0, 0), (0, pad_len), (0, 0), (0, 0)), constant_values=1.0
                    )
                    v_sc = jnp.pad(
                        v_sc, ((0, 0), (0, pad_len), (0, 0), (0, 0)), constant_values=1.0
                    )
            k_layers.append(k_q)
            v_layers.append(v_q)
            if k_sc is not None and v_sc is not None:
                ks_layers.append(k_sc)
                vs_layers.append(v_sc)
            for tok_indices, ds_tuple in deepstack_targets:
                if layer_idx < len(ds_tuple):
                    hidden = hidden.at[0, tok_indices, :].add(
                        ds_tuple[layer_idx].astype(hidden.dtype)
                    )

        val_len = jnp.asarray(valid_seq_len, dtype=jnp.int32)
        last_idx = jnp.maximum(val_len - 1, 0).reshape(1, 1, 1)
        last_hidden = self.norm(jnp.take_along_axis(hidden, last_idx, axis=1))  # (1, 1, D)
        first_logits = self.compute_lm_logits(last_hidden)[:, 0, :]  # (1, V)

        kv_cache = RefKVCache(
            k=jnp.stack(k_layers, axis=0),
            v=jnp.stack(v_layers, axis=0),
            cache_pos=val_len,
            rope_delta=jnp.asarray(rope_delta, dtype=jnp.int32),
            k_scale=jnp.stack(ks_layers, axis=0) if ks_layers else None,
            v_scale=jnp.stack(vs_layers, axis=0) if vs_layers else None,
        )
        return first_logits, kv_cache

    def decode_one_token(
        self,
        token_ids: jax.Array,
        kv_cache: RefKVCache,
    ) -> tuple[jax.Array, RefKVCache]:
        """Single-step autoregressive decode updating 5D ``RefKVCache`` in-place (zero-copy with ``donate_argnums``)."""
        bsz = token_ids.shape[0]
        hidden = _embed_lookup(self.embed_tokens, token_ids)  # (B, 1, D)
        model_dtype = hidden.dtype

        pos_val = kv_cache.cache_pos + kv_cache.rope_delta
        step_pos_ids = jnp.broadcast_to(pos_val.reshape(1, 1, 1), (3, bsz, 1))
        cos_step, sin_step = self._compute_text_mrope(step_pos_ids, model_dtype)

        kv_quant = _infer_kv_quant_mode(kv_cache)
        k_buf = kv_cache.k
        v_buf = kv_cache.v
        ks_buf = kv_cache.k_scale
        vs_buf = kv_cache.v_scale
        pos = kv_cache.cache_pos

        for layer_idx, layer in enumerate(self.layers):
            q, k_q, v_q, k_sc, v_sc, h_dtype = layer._decode_prepare_qkv(
                hidden, cos_step, sin_step, kv_quant
            )
            k_buf = jax.lax.dynamic_update_slice(
                k_buf,
                k_q.astype(k_buf.dtype)[None, ...],
                (layer_idx, 0, pos, 0, 0),
            )
            v_buf = jax.lax.dynamic_update_slice(
                v_buf,
                v_q.astype(v_buf.dtype)[None, ...],
                (layer_idx, 0, pos, 0, 0),
            )
            if ks_buf is not None and vs_buf is not None and k_sc is not None and v_sc is not None:
                ks_buf = jax.lax.dynamic_update_slice(
                    ks_buf,
                    k_sc.astype(ks_buf.dtype)[None, ...],
                    (layer_idx, 0, pos, 0, 0),
                )
                vs_buf = jax.lax.dynamic_update_slice(
                    vs_buf,
                    v_sc.astype(vs_buf.dtype)[None, ...],
                    (layer_idx, 0, pos, 0, 0),
                )
                layer_ks: jax.Array | None = ks_buf[layer_idx]
                layer_vs: jax.Array | None = vs_buf[layer_idx]
            else:
                layer_ks = None
                layer_vs = None

            hidden = layer._decode_attn_and_mlp(
                hidden,
                q,
                k_buf[layer_idx],
                v_buf[layer_idx],
                pos,
                h_dtype,
                layer_k_scale=layer_ks,
                layer_v_scale=layer_vs,
            )

        hidden = self.norm(hidden)
        logits = self.compute_lm_logits(hidden)[:, 0, :]  # (B, V)
        next_cache = RefKVCache(
            k=k_buf,
            v=v_buf,
            cache_pos=pos + jnp.asarray(1, dtype=jnp.int32),
            rope_delta=kv_cache.rope_delta,
            k_scale=ks_buf,
            v_scale=vs_buf,
        )
        return logits, next_cache


def sample_next_token(
    logits: jax.Array,
    *,
    rng_key: jax.Array | None = None,
    temperature: float | jax.Array = 0.0,
    top_k: int = 50,
    top_p: float | jax.Array = 1.0,
    greedy: bool | None = None,
    use_top_p: bool | None = None,
) -> jax.Array:
    """Sample or argmax next token ``(B, 1)`` int32 from ``(B, V)`` float32 logits."""
    logits = logits.astype(jnp.float32)
    is_greedy = (float(temperature) <= 0.0) if greedy is None else greedy
    if is_greedy or rng_key is None:
        return jnp.argmax(logits, axis=-1, keepdims=True).astype(jnp.int32)

    temp_f = jnp.asarray(temperature, dtype=jnp.float32)
    scaled = logits / jnp.maximum(temp_f, 1e-6)
    vocab_size = scaled.shape[-1]
    if 0 < top_k < vocab_size:
        topk_vals, _ = jax.lax.top_k(scaled, top_k)
        kth = topk_vals[:, -1:]
        scaled = jnp.where(scaled >= kth, scaled, -1e9)
    apply_top_p = (0.0 < float(top_p) < 1.0) if use_top_p is None else use_top_p
    if apply_top_p:
        top_p_f = jnp.asarray(top_p, dtype=jnp.float32)
        sorted_logits = jnp.sort(scaled, axis=-1)[:, ::-1]
        sorted_probs = jax.nn.softmax(sorted_logits, axis=-1)
        cum_probs = jnp.cumsum(sorted_probs, axis=-1)
        # Keep the first token that crosses top_p
        keep = (cum_probs - sorted_probs) < top_p_f
        min_kept = jnp.min(jnp.where(keep, sorted_logits, 1e9), axis=-1, keepdims=True)
        scaled = jnp.where(scaled >= min_kept, scaled, -1e9)
    sampled = jax.random.categorical(rng_key, scaled, axis=-1)
    return sampled[:, None].astype(jnp.int32)


@functools.partial(
    jax.jit,
    static_argnames=("graphdef", "max_cache_len", "kv_quant", "grid_hm", "grid_wm"),
)
def _jit_prefill_top(
    graphdef: Any,
    st: Any,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    text_pos_ids: jax.Array,
    valid_seq_len: jax.Array,
    rope_delta: jax.Array,
    bboxes: jax.Array,
    ori_wh: jax.Array,
    image_token_indices: jax.Array,
    object_token_indices: jax.Array,
    pixel_values: jax.Array | None,
    interp_indices: jax.Array | None,
    interp_weights: jax.Array | None,
    vision_pos_ids: jax.Array | None,
    video_pixel_values: jax.Array | None,
    video_interp_indices: jax.Array | None,
    video_interp_weights: jax.Array | None,
    video_pos_ids: jax.Array | None,
    video_token_indices: jax.Array,
    *,
    max_cache_len: int,
    kv_quant: KVQuantMode,
    grid_hm: int,
    grid_wm: int,
) -> tuple[jax.Array, RefKVCache]:
    m = nnx.merge(graphdef, st)
    return m.prefill_for_generation(
        input_ids=input_ids,
        text_pos_ids=text_pos_ids,
        valid_seq_len=valid_seq_len,
        rope_delta=rope_delta,
        attention_mask=attention_mask,
        max_cache_len=max_cache_len,
        kv_quant=kv_quant,
        pixel_values=pixel_values,
        interp_indices=interp_indices,
        interp_weights=interp_weights,
        vision_pos_ids=vision_pos_ids,
        bboxes=bboxes,
        ori_wh=ori_wh,
        image_token_indices=image_token_indices,
        object_token_indices=object_token_indices,
        grid_hm=grid_hm,
        grid_wm=grid_wm,
        video_pixel_values=video_pixel_values,
        video_interp_indices=video_interp_indices,
        video_interp_weights=video_interp_weights,
        video_pos_ids=video_pos_ids,
        video_token_indices=video_token_indices,
    )


@functools.partial(
    jax.jit,
    donate_argnames=("cache",),
    static_argnames=("graphdef", "greedy", "top_k", "use_top_p"),
)
def _jit_decode_step_top(
    graphdef: Any,
    st: Any,
    tok: jax.Array,
    cache: RefKVCache,
    step_key: jax.Array,
    temperature_arr: jax.Array,
    top_p_arr: jax.Array,
    *,
    greedy: bool,
    top_k: int,
    use_top_p: bool,
) -> tuple[jax.Array, RefKVCache]:
    m = nnx.merge(graphdef, st)
    step_logits, next_cache = m.decode_one_token(tok, cache)
    sampled = sample_next_token(
        step_logits,
        rng_key=None if greedy else step_key,
        temperature=temperature_arr,
        top_k=top_k,
        top_p=top_p_arr,
        greedy=greedy,
        use_top_p=use_top_p,
    )
    return sampled, next_cache


def generate_text(
    model: WeDetectRefModel,
    prepared_inputs: dict[str, Any],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 50,
    top_p: float = 1.0,
    seed: int = 0,
    kv_quant: KVQuantMode = "none",
    eos_token_ids: tuple[int, ...] = EOS_TOKEN_IDS,
    tokenizer_path: str | None = None,
) -> tuple[str, list[int]]:
    """Run JIT-compiled 2-phase ``prefill_for_generation`` + in-place ``decode_one_token``."""
    s_pad = int(prepared_inputs["input_ids"].shape[1])
    max_cache_len = math.ceil((s_pad + max_new_tokens + 1) / 128) * 128
    grid_hm = int(prepared_inputs.get("grid_hm", 0))
    grid_wm = int(prepared_inputs.get("grid_wm", 0))
    greedy = temperature <= 0.0
    use_top_p = 0.0 < top_p < 1.0
    temperature_arr = jnp.asarray(temperature, dtype=jnp.float32)
    top_p_arr = jnp.asarray(top_p, dtype=jnp.float32)

    graphdef, state = nnx.split(model)

    def _opt_arr(key: str) -> jax.Array | None:
        val = prepared_inputs.get(key)
        return None if val is None else jnp.asarray(val)

    logits, kv_cache = _jit_prefill_top(
        graphdef,
        state,
        jnp.asarray(prepared_inputs["input_ids"]),
        jnp.asarray(prepared_inputs["attention_mask"]),
        jnp.asarray(prepared_inputs["text_pos_ids"]),
        jnp.asarray(prepared_inputs["valid_seq_len"]),
        jnp.asarray(prepared_inputs["rope_delta"]),
        jnp.asarray(prepared_inputs["bboxes"]),
        jnp.asarray(prepared_inputs["ori_wh"]),
        jnp.asarray(prepared_inputs["image_token_indices"]),
        jnp.asarray(prepared_inputs["object_token_indices"]),
        _opt_arr("pixel_values"),
        _opt_arr("interp_indices"),
        _opt_arr("interp_weights"),
        _opt_arr("vision_pos_ids"),
        _opt_arr("video_pixel_values"),
        _opt_arr("video_interp_indices"),
        _opt_arr("video_interp_weights"),
        _opt_arr("video_pos_ids"),
        jnp.asarray(prepared_inputs["video_token_indices"]),
        max_cache_len=max_cache_len,
        kv_quant=kv_quant,
        grid_hm=grid_hm,
        grid_wm=grid_wm,
    )

    rng = jax.random.key(seed)
    generated_ids: list[int] = []
    eos_set = set(eos_token_ids)

    rng, first_key = jax.random.split(rng)
    next_tok = sample_next_token(
        logits,
        rng_key=None if greedy else first_key,
        temperature=temperature_arr,
        top_k=top_k,
        top_p=top_p_arr,
        greedy=greedy,
        use_top_p=use_top_p,
    )
    for _ in range(max_new_tokens):
        tok_id = int(jax.device_get(next_tok)[0, 0])
        if tok_id in eos_set:
            break
        generated_ids.append(tok_id)
        if len(generated_ids) >= max_new_tokens:
            break
        rng, step_key = jax.random.split(rng)
        next_tok, kv_cache = _jit_decode_step_top(
            graphdef,
            state,
            next_tok,
            kv_cache,
            step_key,
            temperature_arr,
            top_p_arr,
            greedy=greedy,
            top_k=top_k,
            use_top_p=use_top_p,
        )

    tok = load_qwen3_vl_tokenizer(tokenizer_path)
    text = tok.decode(generated_ids, skip_special_tokens=True)
    return text, generated_ids
