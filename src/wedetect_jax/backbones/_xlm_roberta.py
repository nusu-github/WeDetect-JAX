"""Pure Flax NNX XLM-RoBERTa text encoder and language backbone for WeDetect.

Implements exact HuggingFace XLM-RoBERTa encoder semantics (RoBERTa shifted
position IDs, Post-LN Transformer blocks with exact erf GELU, optional pooler)
plus WeDetect's linear projection head and L2 normalization, without importing
``transformers``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

_DEFAULT_DTYPE: jnp.dtype = jnp.dtype(jnp.float32)

# Additive attention bias for masked padding tokens in float32 softmax.
# Using a large negative finite value (rather than -inf) avoids NaN if an
# entire sequence were ever masked out, while exp(-1e9) == 0.0 in float32.
_ATTN_MASK_VALUE: float = -1e9


@dataclass(frozen=True, slots=True)
class XLMRobertaConfig:
    """Configuration for :class:`XLMRobertaModel` and :class:`XLMRobertaLanguageBackbone`.

    Attributes:
        vocab_size: Vocabulary size (XLM-RoBERTa SentencePiece BPE: ``250002``).
        hidden_size: Hidden representation dimension (``768`` base, ``1024`` large).
        num_hidden_layers: Number of Transformer encoder layers (``12`` base, ``24`` large).
        num_attention_heads: Number of multi-head self-attention heads (``12`` base, ``16`` large).
        intermediate_size: Feed-forward inner dimension (``3072`` base, ``4096`` large).
        max_position_embeddings: Maximum position embedding table size (``514``).
        type_vocab_size: Token type vocabulary size (``1`` for XLM-RoBERTa).
        pad_token_id: Token ID used for padding (``1`` for XLM-RoBERTa).
        layer_norm_eps: Epsilon for LayerNorm (``1e-5`` matching HuggingFace XLM-RoBERTa).
        hidden_dropout_prob: Dropout probability on embeddings and residual projections.
        attention_probs_dropout_prob: Dropout probability on attention weights.
        initializer_range: Standard deviation for truncated normal weight initialization.
        add_pooling_layer: Whether to instantiate the ``[CLS]`` tanh pooler module
            (kept ``True`` by default so official checkpoints load with ``strict=True``).
        remat: Whether to apply ``nnx.remat`` per encoder layer during training.
        dtype: Compute dtype for activations.
        param_dtype: Storage dtype for learnable parameters.
    """

    vocab_size: int = 250002
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    pad_token_id: int = 1
    layer_norm_eps: float = 1e-5
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    initializer_range: float = 0.02
    add_pooling_layer: bool = True
    remat: bool = False
    dtype: jnp.dtype = _DEFAULT_DTYPE
    param_dtype: jnp.dtype = _DEFAULT_DTYPE

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.num_hidden_layers <= 0:
            msg = "vocab_size, hidden_size, and num_hidden_layers must be positive."
            raise ValueError(msg)
        if self.num_attention_heads <= 0 or self.hidden_size % self.num_attention_heads != 0:
            msg = (
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
            raise ValueError(msg)
        if self.intermediate_size <= 0 or self.max_position_embeddings <= 0:
            msg = "intermediate_size and max_position_embeddings must be positive."
            raise ValueError(msg)
        if self.type_vocab_size <= 0 or self.layer_norm_eps <= 0.0:
            msg = "type_vocab_size and layer_norm_eps must be positive."
            raise ValueError(msg)

    @property
    def head_dim(self) -> int:
        """Per-head projection dimension."""
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        remat: bool = False,
        dtype: jnp.dtype = _DEFAULT_DTYPE,
        param_dtype: jnp.dtype = _DEFAULT_DTYPE,
    ) -> XLMRobertaConfig:
        """Build an :class:`XLMRobertaConfig` from a named preset."""
        builders = {
            "base": xlm_roberta_base_config,
            "large": xlm_roberta_large_config,
            "micro": xlm_roberta_micro_config,
        }
        if preset not in builders:
            msg = f"Unknown XLM-RoBERTa preset {preset!r}; expected one of {tuple(builders)}."
            raise ValueError(msg)
        return builders[preset](remat=remat, dtype=dtype, param_dtype=param_dtype)


def xlm_roberta_base_config(
    *,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> XLMRobertaConfig:
    """Create the ``xlm-roberta-base`` config (used by ``WeDetect-Tiny`` and ``WeDetect-Base``)."""
    return XLMRobertaConfig(
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


def xlm_roberta_large_config(
    *,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> XLMRobertaConfig:
    """Create the ``xlm-roberta-large`` config (used by ``WeDetect-Large``)."""
    return XLMRobertaConfig(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        intermediate_size=4096,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


def xlm_roberta_micro_config(
    *,
    remat: bool = False,
    dtype: jnp.dtype = _DEFAULT_DTYPE,
    param_dtype: jnp.dtype = _DEFAULT_DTYPE,
) -> XLMRobertaConfig:
    """Create a tiny XLM-RoBERTa config for fast CPU unit tests."""
    return XLMRobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        remat=remat,
        dtype=dtype,
        param_dtype=param_dtype,
    )


class XLMRobertaOutput(NamedTuple):
    """Outputs of :class:`XLMRobertaModel`.

    Attributes:
        last_hidden_state: Sequence hidden states of shape ``(B, L, hidden_size)``.
        pooler_output: Pooled ``[CLS]`` representation of shape ``(B, hidden_size)``,
            or ``None`` when ``add_pooling_layer=False``.
    """

    last_hidden_state: jax.Array
    pooler_output: jax.Array | None = None


def create_position_ids_from_input_ids(
    input_ids: jax.Array,
    padding_idx: int = 1,
) -> jax.Array:
    """Compute RoBERTa/XLM-RoBERTa shifted position IDs from token IDs.

    Non-padding tokens receive incremental indices starting at ``padding_idx + 1``
    (``2`` for XLM-RoBERTa), while padding tokens remain at ``padding_idx`` (``1``).

    Args:
        input_ids: Integer token IDs of shape ``(B, L)``.
        padding_idx: Padding token ID (``1`` for XLM-RoBERTa).

    Returns:
        Integer position IDs of shape ``(B, L)`` with dtype ``int32``.
    """
    mask = (input_ids != padding_idx).astype(jnp.int32)
    incremental_indices = jnp.cumsum(mask, axis=1, dtype=jnp.int32) * mask
    return incremental_indices + jnp.asarray(padding_idx, dtype=jnp.int32)


class XLMRobertaEmbeddings(nnx.Module):
    """Word, position, and token-type embeddings with Post-LN and dropout."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        self.pad_token_id = config.pad_token_id
        self.dtype = config.dtype
        embed_init = nnx.initializers.normal(stddev=config.initializer_range)

        self.word_embeddings = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=config.hidden_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            embedding_init=embed_init,
            rngs=rngs,
        )
        self.position_embeddings = nnx.Embed(
            num_embeddings=config.max_position_embeddings,
            features=config.hidden_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            embedding_init=embed_init,
            rngs=rngs,
        )
        self.token_type_embeddings = nnx.Embed(
            num_embeddings=config.type_vocab_size,
            features=config.hidden_size,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            embedding_init=embed_init,
            rngs=rngs,
        )
        self.layer_norm = nnx.LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.dropout = nnx.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        token_type_ids: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        deterministic: bool = True,
    ) -> jax.Array:
        if position_ids is None:
            position_ids = create_position_ids_from_input_ids(input_ids, self.pad_token_id)
        if token_type_ids is None:
            token_type_ids = jnp.zeros_like(input_ids, dtype=jnp.int32)

        inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeds = self.token_type_embeddings(token_type_ids)
        position_embeds = self.position_embeddings(position_ids)
        embeddings = inputs_embeds + token_type_embeds + position_embeds
        embeddings = self.layer_norm(embeddings)
        return self.dropout(embeddings, deterministic=deterministic)


class XLMRobertaSelfAttention(nnx.Module):
    """Multi-head scaled dot-product self-attention."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        kernel_init = nnx.initializers.normal(stddev=config.initializer_range)
        bias_init = nnx.initializers.zeros_init()

        self.query = nnx.Linear(
            config.hidden_size,
            config.hidden_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.key = nnx.Linear(
            config.hidden_size,
            config.hidden_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.value = nnx.Linear(
            config.hidden_size,
            config.hidden_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.dropout = nnx.Dropout(rate=config.attention_probs_dropout_prob, rngs=rngs)

    def _split_heads(self, x: jax.Array) -> jax.Array:
        b, seq_len, _ = x.shape
        x = x.reshape(b, seq_len, self.num_attention_heads, self.head_dim)
        return jnp.transpose(x, (0, 2, 1, 3))

    def __call__(
        self,
        hidden_states: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        deterministic: bool = True,
    ) -> jax.Array:
        b, seq_len, _ = hidden_states.shape
        q = self._split_heads(self.query(hidden_states))
        k = self._split_heads(self.key(hidden_states))
        v = self._split_heads(self.value(hidden_states))

        # Accumulate attention logits and softmax in float32 for numerical stability.
        scores = jnp.einsum(
            "bhqd,bhkd->bhqk",
            q.astype(jnp.float32),
            k.astype(jnp.float32),
        ) * jnp.asarray(self.scale, dtype=jnp.float32)

        if attention_mask is not None:
            mask_bias = jnp.where(
                attention_mask[:, None, None, :] > 0,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(_ATTN_MASK_VALUE, dtype=jnp.float32),
            )
            scores = scores + mask_bias

        attn_probs = jax.nn.softmax(scores, axis=-1).astype(hidden_states.dtype)
        attn_probs = self.dropout(attn_probs, deterministic=deterministic)

        context = jnp.einsum("bhqk,bhkd->bhqd", attn_probs, v)
        context = jnp.transpose(context, (0, 2, 1, 3)).reshape(b, seq_len, self.hidden_size)
        return context


class XLMRobertaSelfOutput(nnx.Module):
    """Attention output projection with dropout, residual add, and Post-LN."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        kernel_init = nnx.initializers.normal(stddev=config.initializer_range)
        bias_init = nnx.initializers.zeros_init()

        self.dense = nnx.Linear(
            config.hidden_size,
            config.hidden_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.layer_norm = nnx.LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.dropout = nnx.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)

    def __call__(
        self,
        hidden_states: jax.Array,
        input_tensor: jax.Array,
        *,
        deterministic: bool = True,
    ) -> jax.Array:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states, deterministic=deterministic)
        return self.layer_norm(hidden_states + input_tensor)


class XLMRobertaAttention(nnx.Module):
    """Combined self-attention and output projection block."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        self.self_attn = XLMRobertaSelfAttention(config, rngs=rngs)
        self.output = XLMRobertaSelfOutput(config, rngs=rngs)

    def __call__(
        self,
        hidden_states: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        deterministic: bool = True,
    ) -> jax.Array:
        self_out = self.self_attn(hidden_states, attention_mask, deterministic=deterministic)
        return self.output(self_out, hidden_states, deterministic=deterministic)


class XLMRobertaIntermediate(nnx.Module):
    """Feed-forward expansion layer with exact erf GELU."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        kernel_init = nnx.initializers.normal(stddev=config.initializer_range)
        bias_init = nnx.initializers.zeros_init()

        self.dense = nnx.Linear(
            config.hidden_size,
            config.intermediate_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )

    def __call__(self, hidden_states: jax.Array) -> jax.Array:
        # HuggingFace XLM-RoBERTa hidden_act="gelu" uses exact erf GELU.
        return nnx.gelu(self.dense(hidden_states), approximate=False)


class XLMRobertaLayerOutput(nnx.Module):
    """Feed-forward projection back to ``hidden_size`` with residual add and Post-LN."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        kernel_init = nnx.initializers.normal(stddev=config.initializer_range)
        bias_init = nnx.initializers.zeros_init()

        self.dense = nnx.Linear(
            config.intermediate_size,
            config.hidden_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )
        self.layer_norm = nnx.LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.dropout = nnx.Dropout(rate=config.hidden_dropout_prob, rngs=rngs)

    def __call__(
        self,
        hidden_states: jax.Array,
        input_tensor: jax.Array,
        *,
        deterministic: bool = True,
    ) -> jax.Array:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states, deterministic=deterministic)
        return self.layer_norm(hidden_states + input_tensor)


class XLMRobertaLayer(nnx.Module):
    """Single XLM-RoBERTa Transformer encoder layer."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        self.attention = XLMRobertaAttention(config, rngs=rngs)
        self.intermediate = XLMRobertaIntermediate(config, rngs=rngs)
        self.output = XLMRobertaLayerOutput(config, rngs=rngs)

    def __call__(
        self,
        hidden_states: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        deterministic: bool = True,
    ) -> jax.Array:
        attn_output = self.attention(hidden_states, attention_mask, deterministic=deterministic)
        intermediate_output = self.intermediate(attn_output)
        return self.output(intermediate_output, attn_output, deterministic=deterministic)


@nnx.remat(static_argnums=(3,))
def _run_xlmr_layer_remat(
    layer: XLMRobertaLayer,
    hidden_states: jax.Array,
    attention_mask: jax.Array | None,
    deterministic: bool,
) -> jax.Array:
    return layer(hidden_states, attention_mask, deterministic=deterministic)


class XLMRobertaEncoder(nnx.Module):
    """Stack of :class:`XLMRobertaLayer` encoder layers with optional remat."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        self.remat = config.remat
        self.layers = nnx.List(
            [XLMRobertaLayer(config, rngs=rngs) for _ in range(config.num_hidden_layers)]
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        train: bool = False,
    ) -> jax.Array:
        deterministic = not train
        for layer in self.layers:
            if self.remat and train:
                hidden_states = _run_xlmr_layer_remat(
                    layer, hidden_states, attention_mask, deterministic
                )
            else:
                hidden_states = layer(hidden_states, attention_mask, deterministic=deterministic)
        return hidden_states


class XLMRobertaPooler(nnx.Module):
    """Pools the ``[CLS]`` token through a dense projection and ``tanh``."""

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        kernel_init = nnx.initializers.normal(stddev=config.initializer_range)
        bias_init = nnx.initializers.zeros_init()

        self.dense = nnx.Linear(
            config.hidden_size,
            config.hidden_size,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            kernel_init=kernel_init,
            bias_init=bias_init,
            rngs=rngs,
        )

    def __call__(self, hidden_states: jax.Array) -> jax.Array:
        first_token = hidden_states[:, 0]
        return jnp.tanh(self.dense(first_token))


class XLMRobertaModel(nnx.Module):
    """Pure Flax NNX XLM-RoBERTa encoder model.

    Args:
        config: Frozen :class:`XLMRobertaConfig`.
        rngs: NNX RNG collection for parameter and dropout initialization.
    """

    def __init__(self, config: XLMRobertaConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        self.embeddings = XLMRobertaEmbeddings(config, rngs=rngs)
        self.encoder = XLMRobertaEncoder(config, rngs=rngs)
        self.pooler: XLMRobertaPooler | None = (
            XLMRobertaPooler(config, rngs=rngs) if config.add_pooling_layer else None
        )

    def __call__(
        self,
        input_ids: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        token_type_ids: jax.Array | None = None,
        position_ids: jax.Array | None = None,
        train: bool = False,
    ) -> XLMRobertaOutput:
        """Encode token IDs into contextual sequence hidden states.

        Args:
            input_ids: Integer token IDs of shape ``(B, L)``.
            attention_mask: Optional binary mask of shape ``(B, L)`` where ``1`` marks
                valid tokens and ``0`` marks padding. If omitted, inferred from
                ``input_ids != config.pad_token_id``.
            token_type_ids: Optional token type IDs of shape ``(B, L)``.
            position_ids: Optional explicit position IDs of shape ``(B, L)``.
            train: Enables dropout and per-layer activation checkpointing when ``True``.

        Returns:
            :class:`XLMRobertaOutput` containing ``last_hidden_state`` of shape
            ``(B, L, hidden_size)`` and optional ``pooler_output`` of shape
            ``(B, hidden_size)``.
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).astype(jnp.int32)
        hidden_states = self.embeddings(
            input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            deterministic=not train,
        )
        sequence_output = self.encoder(hidden_states, attention_mask, train=train)
        pooled = self.pooler(sequence_output) if self.pooler is not None else None
        return XLMRobertaOutput(last_hidden_state=sequence_output, pooler_output=pooled)


def l2_normalize(x: jax.Array, *, axis: int = -1, eps: float = 1e-12) -> jax.Array:
    """L2-normalize along ``axis`` matching ``torch.nn.functional.normalize(eps=1e-12)``."""
    x_f32 = x.astype(jnp.float32)
    norm = jnp.maximum(jnp.linalg.norm(x_f32, axis=axis, keepdims=True), eps)
    return (x_f32 / norm).astype(x.dtype)


class XLMRobertaLanguageBackbone(nnx.Module):
    """WeDetect language tower: ``XLMRobertaModel`` ``[CLS]`` -> ``Linear`` -> L2 norm.

    Args:
        config: Frozen :class:`XLMRobertaConfig`.
        embed_dims: Shared vision-language embedding dimension (``768`` in WeDetect).
        normalize: Whether to L2-normalize output embeddings along the last axis.
        l2_eps: Clamp floor for L2 norm matching PyTorch ``F.normalize(..., eps=1e-12)``.
        rngs: NNX RNG collection.
    """

    def __init__(
        self,
        config: XLMRobertaConfig,
        *,
        embed_dims: int = 768,
        normalize: bool = True,
        l2_eps: float = 1e-12,
        rngs: nnx.Rngs,
    ) -> None:
        self.config = config
        self.embed_dims = embed_dims
        self.normalize = normalize
        self.l2_eps = l2_eps
        self.model = XLMRobertaModel(config, rngs=rngs)
        self.head = nnx.Linear(
            config.hidden_size,
            embed_dims,
            use_bias=True,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        input_ids: jax.Array,
        attention_mask: jax.Array | None = None,
        *,
        train: bool = False,
        normalize: bool | None = None,
    ) -> jax.Array:
        """Encode tokenized class prompts into ``(K, embed_dims)`` text embeddings.

        Args:
            input_ids: Integer token IDs of shape ``(K, L)``.
            attention_mask: Optional binary attention mask of shape ``(K, L)``.
            train: Enables dropout and remat when ``True``.
            normalize: Optional override for L2 normalization (defaults to ``self.normalize``).

        Returns:
            Text embeddings of shape ``(K, embed_dims)``.
        """
        out = self.model(input_ids, attention_mask, train=train)
        # WeDetect uses the raw [CLS] token hidden state (not pooler_output).
        cls_hidden = out.last_hidden_state[:, 0, :]
        txt_feats = self.head(cls_hidden)
        do_norm = self.normalize if normalize is None else normalize
        if do_norm:
            txt_feats = l2_normalize(txt_feats, axis=-1, eps=self.l2_eps)
        return txt_feats


__all__ = [
    "XLMRobertaAttention",
    "XLMRobertaConfig",
    "XLMRobertaEmbeddings",
    "XLMRobertaEncoder",
    "XLMRobertaIntermediate",
    "XLMRobertaLanguageBackbone",
    "XLMRobertaLayer",
    "XLMRobertaLayerOutput",
    "XLMRobertaModel",
    "XLMRobertaOutput",
    "XLMRobertaPooler",
    "XLMRobertaSelfAttention",
    "XLMRobertaSelfOutput",
    "create_position_ids_from_input_ids",
    "l2_normalize",
    "xlm_roberta_base_config",
    "xlm_roberta_large_config",
    "xlm_roberta_micro_config",
]
