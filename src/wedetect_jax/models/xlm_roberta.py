"""Pure Flax NNX XLM-RoBERTa text tower for WeDetect (no HF Flax* dependency)."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from wedetect_jax.config import XLMRobertaConfig


def create_roberta_position_ids(input_ids: jax.Array, pad_token_id: int = 1) -> jax.Array:
    """Compute RoBERTa position IDs matching HF ``create_position_ids_from_input_ids``."""
    mask = (input_ids != pad_token_id).astype(jnp.int32)
    incremental_indices = jnp.cumsum(mask, axis=1) * mask
    return incremental_indices + pad_token_id


class XLMRobertaEmbeddings(nnx.Module):
    """Word + position + token-type embeddings followed by LayerNorm."""

    def __init__(
        self,
        cfg: XLMRobertaConfig,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.pad_token_id = cfg.pad_token_id
        self.word_embeddings = nnx.Embed(
            cfg.vocab_size,
            cfg.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.position_embeddings = nnx.Embed(
            cfg.max_position_embeddings,
            cfg.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.token_type_embeddings = nnx.Embed(
            cfg.type_vocab_size,
            cfg.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.layer_norm = nnx.LayerNorm(
            cfg.hidden_size,
            epsilon=cfg.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, input_ids: jax.Array) -> jax.Array:
        pos_ids = create_roberta_position_ids(input_ids, self.pad_token_id)
        token_type_ids = jnp.zeros_like(input_ids)
        x = (
            self.word_embeddings(input_ids)
            + self.token_type_embeddings(token_type_ids)
            + self.position_embeddings(pos_ids)
        )
        return self.layer_norm(x)


class XLMRobertaLayer(nnx.Module):
    """Post-LN Transformer encoder layer matching HF ``XLMRobertaLayer``."""

    def __init__(
        self,
        cfg: XLMRobertaConfig,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads

        self.query = nnx.Linear(
            cfg.hidden_size, cfg.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.key = nnx.Linear(
            cfg.hidden_size, cfg.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.value = nnx.Linear(
            cfg.hidden_size, cfg.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.attn_out = nnx.Linear(
            cfg.hidden_size, cfg.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.attn_ln = nnx.LayerNorm(
            cfg.hidden_size,
            epsilon=cfg.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        self.intermediate = nnx.Linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.output_dense = nnx.Linear(
            cfg.intermediate_size,
            cfg.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.output_ln = nnx.LayerNorm(
            cfg.hidden_size,
            epsilon=cfg.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, attention_bias: jax.Array) -> jax.Array:
        b, s, d = x.shape
        q = self.query(x).reshape(b, s, self.num_heads, self.head_dim)
        k = self.key(x).reshape(b, s, self.num_heads, self.head_dim)
        v = self.value(x).reshape(b, s, self.num_heads, self.head_dim)

        scale = self.head_dim**-0.5
        attn_weights = (
            jnp.einsum("bshd,bthd->bhst", q, k, preferred_element_type=jnp.float32) * scale
        )
        attn_weights = attn_weights + attention_bias
        attn_probs = jax.nn.softmax(attn_weights, axis=-1).astype(x.dtype)
        context = jnp.einsum("bhst,bthd->bshd", attn_probs, v).reshape(b, s, d)

        hidden = self.attn_ln(self.attn_out(context) + x)
        ffn = self.output_dense(jax.nn.gelu(self.intermediate(hidden), approximate=False))
        return self.output_ln(ffn + hidden)


class XLMRobertaTextTower(nnx.Module):
    """WeDetect text tower: XLM-RoBERTa CLS pooling -> Linear -> optional L2 norm."""

    def __init__(
        self,
        cfg: XLMRobertaConfig,
        dtype: DTypeLike = jnp.float32,
        param_dtype: DTypeLike = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.embeddings = XLMRobertaEmbeddings(cfg, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.layers = nnx.List(
            [
                XLMRobertaLayer(cfg, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.head = nnx.Linear(
            cfg.hidden_size,
            cfg.embed_dims,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        input_ids: jax.Array,
        attention_mask: jax.Array,
        l2_normalize: bool = True,
    ) -> jax.Array:
        """Encode tokenized class prompts into ``(K, embed_dims)`` embeddings.

        Args:
            input_ids: Int32 array of shape ``(K, L)``.
            attention_mask: Int32/bool array of shape ``(K, L)`` (1 for valid, 0 for pad).
            l2_normalize: Whether to L2-normalize the output embeddings.
        """
        x = self.embeddings(input_ids)
        # Float32 additive mask avoids FP16 underflow/overflow (0.0 * -inf -> NaN in FP16).
        mask_f = jnp.where(attention_mask.astype(jnp.bool_), 0.0, -1e9).astype(jnp.float32)
        attn_bias = mask_f[:, None, None, :]  # (K, 1, 1, L)

        for layer in self.layers:
            x = layer(x, attn_bias)

        cls_feat = self.head(x[:, 0, :])
        if l2_normalize:
            norm = jnp.linalg.norm(cls_feat.astype(jnp.float32), axis=-1, keepdims=True)
            cls_feat = (cls_feat.astype(jnp.float32) / jnp.maximum(norm, 1e-12)).astype(
                cls_feat.dtype
            )
        return cls_feat
