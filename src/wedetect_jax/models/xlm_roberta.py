"""Pure Flax NNX XLM-RoBERTa text tower + PyTorch-free fast Rust tokenizer helper."""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from tokenizers import Tokenizer

from wedetect_jax.config import XLMRobertaConfig
from wedetect_jax.data.vocab import assets_dir
from wedetect_jax.runtime.quantize_int8 import _explicit_safe_gather


@lru_cache(maxsize=4)
def _load_xlmr_tokenizer(tokenizer_dir: str) -> Any:
    p = Path(tokenizer_dir) / "tokenizer.json"
    tok: Any = Tokenizer.from_file(str(p))
    if hasattr(tok, "no_padding"):
        tok.no_padding()
        tok.no_truncation()
        return tok
    tok.padding = None
    tok.truncation = None
    return tok.compile()


def tokenize_xlmr_prompts(
    texts: Sequence[str],
    lang_variant: str = "base",
    tokenizer_dir: str | Path | None = None,
    max_length: int = 512,
    pad_to_multiple: int | None = 16,
    *,
    max_len: int | None = None,
    fixed_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize class prompts via Rust ``tokenizers`` (zero ``torch`` / ``transformers`` needed).

    Clamps ``max_length <= 512`` so RoBERTa position IDs (``2 .. L + 1``) never exceed
    ``max_position_embeddings = 514``, and pads sequence length to ``pad_to_multiple`` (or exact
    ``fixed_length``) to prevent ``@jax.jit`` recompilations across varying prompt lengths.
    """
    tdir = (
        Path(tokenizer_dir)
        if tokenizer_dir is not None
        else assets_dir() / f"tokenizers/xlm-roberta-{lang_variant}"
    )
    tok = _load_xlmr_tokenizer(str(tdir.resolve()))
    req_max = max_len if max_len is not None else max_length
    eff_max = min(req_max, 512)

    encs = tok.encode_batch(list(texts))
    if fixed_length is not None:
        target_len = min(fixed_length, 512)
    elif max_len is not None:
        target_len = eff_max
    else:
        max_obs = max((len(e.ids) for e in encs), default=2)
        target_len = max(2, min(max_obs, eff_max))
        if pad_to_multiple is not None and pad_to_multiple > 1:
            target_len = min(
                eff_max, ((target_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
            )

    n = len(encs)
    ids = np.full((n, target_len), 1, dtype=np.int32)  # XLM-R pad_token_id == 1
    mask = np.zeros((n, target_len), dtype=np.int32)
    for i, e in enumerate(encs):
        raw = list(e.ids)
        if len(raw) > target_len:
            raw = [*raw[: target_len - 1], 2]  # preserve </s> EOS token 2
        ln = len(raw)
        ids[i, :ln] = np.asarray(raw, dtype=np.int32)
        mask[i, :ln] = 1
    return ids, mask


def create_roberta_position_ids(
    input_ids: jax.Array,
    pad_token_id: int = 1,
    max_position_embeddings: int = 514,
) -> jax.Array:
    """Compute RoBERTa position IDs matching HF ``create_position_ids_from_input_ids``."""
    mask = (input_ids != pad_token_id).astype(jnp.int32)
    incremental_indices = jnp.cumsum(mask, axis=1) * mask
    pos_ids = incremental_indices + pad_token_id
    return jnp.minimum(pos_ids, max_position_embeddings - 1)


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
        self.max_position_embeddings = cfg.max_position_embeddings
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
        pos_ids = create_roberta_position_ids(
            input_ids, self.pad_token_id, self.max_position_embeddings
        )
        token_type_ids = jnp.zeros_like(input_ids)

        def _emb(mod: nnx.Embed, idx: jax.Array) -> jax.Array:
            out = _explicit_safe_gather(mod.embedding[...], idx)
            return out.astype(mod.dtype) if mod.dtype is not None else out

        x = (
            _emb(self.word_embeddings, input_ids)
            + _emb(self.token_type_embeddings, token_type_ids)
            + _emb(self.position_embeddings, pos_ids)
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
        self.approx_gelu = False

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
        ffn = self.output_dense(
            jax.nn.gelu(self.intermediate(hidden), approximate=self.approx_gelu)
        )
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
        """Encode tokenized class prompts into ``(K, embed_dims)`` embeddings."""
        x = self.embeddings(input_ids)
        # Float32 additive mask avoids FP16 underflow/overflow (0.0 * -inf -> NaN in FP16).
        mask_f = jnp.where(attention_mask.astype(jnp.bool_), 0.0, -1e9).astype(jnp.float32)
        attn_bias = mask_f[:, None, None, :]  # (K, 1, 1, L)

        for layer in self.layers:
            x = layer(x, attn_bias)

        cls_feat = self.head(x[:, 0, :])
        if l2_normalize:
            cf = cls_feat.astype(jnp.float32)
            inv_norm = jax.lax.rsqrt(jnp.sum(cf * cf, axis=-1, keepdims=True) + 1e-12)
            cls_feat = (cf * inv_norm).astype(cls_feat.dtype)
        return cls_feat
