"""Unit tests for pure Flax NNX XLM-RoBERTa encoder, language backbone, and tokenizer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from wedetect_jax.backbones import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    UNK_TOKEN_ID,
    XLMRobertaConfig,
    XLMRobertaLanguageBackbone,
    XLMRobertaModel,
    XLMRobertaTokenizer,
    create_position_ids_from_input_ids,
    xlm_roberta_base_config,
    xlm_roberta_large_config,
    xlm_roberta_micro_config,
)

_UPSTREAM_ROOT = Path(
    os.environ.get("WEDETECT_UPSTREAM_DIR", str(Path(__file__).resolve().parents[2] / "WeDetect"))
)
_BUNDLED_XLMR_BASE_DIR = _UPSTREAM_ROOT / "xlm-roberta-base"


def test_xlm_roberta_no_transformers_import() -> None:
    """Pure JAX/NNX backbones never import HuggingFace transformers."""
    assert "transformers" not in sys.modules


def test_xlm_roberta_config_presets_and_validation() -> None:
    """Validate base, large, micro configs and error paths."""
    base = xlm_roberta_base_config()
    assert (base.hidden_size, base.num_hidden_layers, base.num_attention_heads) == (768, 12, 12)
    assert base.intermediate_size == 3072
    assert base.vocab_size == 250002
    assert base.max_position_embeddings == 514
    assert base.pad_token_id == 1
    assert base.layer_norm_eps == 1e-5

    large = xlm_roberta_large_config()
    assert (large.hidden_size, large.num_hidden_layers, large.num_attention_heads) == (1024, 24, 16)
    assert large.intermediate_size == 4096

    assert XLMRobertaConfig.from_preset("base") == base
    assert XLMRobertaConfig.from_preset("large") == large

    with pytest.raises(ValueError, match="divisible"):
        XLMRobertaConfig(hidden_size=30, num_attention_heads=4)
    with pytest.raises(ValueError, match="Unknown XLM-RoBERTa preset"):
        XLMRobertaConfig.from_preset("giant")


@pytest.mark.parametrize(
    ("cfg_fn", "expected_hidden"),
    [
        (xlm_roberta_base_config, 768),
        (xlm_roberta_large_config, 1024),
    ],
)
def test_xlm_roberta_presets_eval_shape(cfg_fn: object, expected_hidden: int) -> None:
    """Zero-HBM shape verification for xlm-roberta-base and xlm-roberta-large backbones."""
    assert callable(cfg_fn)
    cfg = cfg_fn()
    assert isinstance(cfg, XLMRobertaConfig)

    def _trace() -> tuple[jax.Array, jax.Array, jax.Array]:
        lang = XLMRobertaLanguageBackbone(cfg, embed_dims=768, rngs=nnx.Rngs(0))
        ids = jnp.zeros((4, 12), dtype=jnp.int32)
        mask = jnp.ones((4, 12), dtype=jnp.int32)
        raw = lang.model(ids, mask, train=False)
        proj = lang(ids, mask, train=False)
        assert raw.pooler_output is not None
        return raw.last_hidden_state, raw.pooler_output, proj

    hidden_av, pool_av, proj_av = nnx.eval_shape(_trace)
    assert hidden_av.shape == (4, 12, expected_hidden)
    assert pool_av.shape == (4, expected_hidden)
    assert proj_av.shape == (4, 768)


def test_roberta_position_ids_exact_semantics() -> None:
    """RoBERTa position IDs increment from pad_token_id + 1 = 2 and keep pads at 1."""
    input_ids = jnp.array(
        [
            [0, 3445, 2, 1, 1],
            [0, 6, 487, 2, 1],
            [0, 10, 20, 30, 2],
        ],
        dtype=jnp.int32,
    )
    pos_ids = create_position_ids_from_input_ids(input_ids, padding_idx=PAD_TOKEN_ID)
    expected = np.array(
        [
            [2, 3, 4, 1, 1],
            [2, 3, 4, 5, 1],
            [2, 3, 4, 5, 6],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(np.asarray(pos_ids), expected)


def test_xlm_roberta_padding_invariance() -> None:
    """Appending right-side padding tokens does not affect non-pad token representations."""
    cfg = xlm_roberta_micro_config()
    backbone = XLMRobertaLanguageBackbone(cfg, embed_dims=32, rngs=nnx.Rngs(0))

    short_ids = jnp.array([[0, 15, 27, 2]], dtype=jnp.int32)
    short_mask = jnp.ones_like(short_ids)

    padded_ids = jnp.array([[0, 15, 27, 2, 1, 1, 1]], dtype=jnp.int32)
    padded_mask = jnp.array([[1, 1, 1, 1, 0, 0, 0]], dtype=jnp.int32)

    out_short = backbone.model(short_ids, short_mask, train=False)
    out_padded = backbone.model(padded_ids, padded_mask, train=False)
    # Tolerance 5e-5 accommodates GPU cuBLAS GEMM tiling order differences across sequence lengths.
    np.testing.assert_allclose(
        np.asarray(out_padded.last_hidden_state[:, :4, :]),
        np.asarray(out_short.last_hidden_state),
        atol=5e-5,
        rtol=5e-5,
    )

    emb_short = backbone(short_ids, short_mask, train=False)
    emb_padded = backbone(padded_ids, padded_mask, train=False)
    np.testing.assert_allclose(np.asarray(emb_padded), np.asarray(emb_short), atol=5e-5, rtol=5e-5)


def test_xlm_roberta_l2_norm_and_backward() -> None:
    """XLMRobertaLanguageBackbone produces unit-L2 embeddings and finite gradients."""
    cfg = xlm_roberta_micro_config()
    backbone = XLMRobertaLanguageBackbone(cfg, embed_dims=48, rngs=nnx.Rngs(params=0, dropout=1))
    ids = jnp.array([[0, 10, 20, 2, 1], [0, 5, 2, 1, 1]], dtype=jnp.int32)
    mask = (ids != PAD_TOKEN_ID).astype(jnp.int32)

    normed = backbone(ids, mask, train=False)
    assert normed.shape == (2, 48)
    norms = jnp.linalg.norm(normed, axis=-1)
    np.testing.assert_allclose(np.asarray(norms), np.ones(2), atol=1e-5)

    unnormed = backbone(ids, mask, train=False, normalize=False)
    assert not np.allclose(np.asarray(jnp.linalg.norm(unnormed, axis=-1)), np.ones(2))

    def _loss(m: XLMRobertaLanguageBackbone) -> jax.Array:
        return jnp.mean(m(ids, mask, train=True) ** 2)

    loss, grads = nnx.value_and_grad(_loss)(backbone)
    assert bool(jnp.isfinite(loss))
    grad_leaves = jax.tree.leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)


def test_xlm_roberta_remat_parity() -> None:
    """XLMRobertaEncoder remat=True matches remat=False on outputs and gradients."""
    cfg_plain = XLMRobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        remat=False,
    )
    cfg_remat = XLMRobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        remat=True,
    )
    m_plain = XLMRobertaModel(cfg_plain, rngs=nnx.Rngs(13))
    m_remat = XLMRobertaModel(cfg_remat, rngs=nnx.Rngs(13))

    ids = jnp.array([[0, 12, 34, 2, 1], [0, 56, 78, 90, 2]], dtype=jnp.int32)
    mask = (ids != PAD_TOKEN_ID).astype(jnp.int32)

    def _loss(m: XLMRobertaModel) -> jax.Array:
        return jnp.mean(m(ids, mask, train=True).last_hidden_state ** 2)

    loss_p, grads_p = nnx.value_and_grad(_loss)(m_plain)
    loss_r, grads_r = nnx.value_and_grad(_loss)(m_remat)

    np.testing.assert_allclose(np.asarray(loss_r), np.asarray(loss_p), atol=1e-6, rtol=1e-5)
    for g_p, g_r in zip(jax.tree.leaves(grads_p), jax.tree.leaves(grads_r), strict=True):
        np.testing.assert_allclose(np.asarray(g_r), np.asarray(g_p), atol=1e-5, rtol=1e-5)


def test_xlm_roberta_jit_parity_and_single_trace() -> None:
    """XLMRobertaLanguageBackbone matches under jax.jit and compiles only once."""
    backbone = XLMRobertaLanguageBackbone(
        xlm_roberta_micro_config(), embed_dims=32, rngs=nnx.Rngs(3)
    )
    ids1 = jnp.array([[0, 5, 6, 2, 1], [0, 7, 2, 1, 1]], dtype=jnp.int32)
    mask1 = (ids1 != PAD_TOKEN_ID).astype(jnp.int32)
    ids2 = jnp.array([[0, 8, 9, 10, 2], [0, 11, 12, 2, 1]], dtype=jnp.int32)
    mask2 = (ids2 != PAD_TOKEN_ID).astype(jnp.int32)

    eager = backbone(ids1, mask1, train=False)
    graphdef, state = nnx.split(backbone)

    @jax.jit
    @chex.assert_max_traces(n=1)
    def _jit_encode(st: nnx.State, ids: jax.Array, mask: jax.Array) -> jax.Array:
        return nnx.merge(graphdef, st)(ids, mask, train=False)

    out1 = _jit_encode(state, ids1, mask1)
    out2 = _jit_encode(state, ids2, mask2)
    np.testing.assert_allclose(np.asarray(out1), np.asarray(eager), atol=1e-5, rtol=1e-5)
    assert out2.shape == (2, 32)
    assert bool(jnp.all(jnp.isfinite(out2)))


def test_xlm_roberta_tokenizer_synthetic_json(tmp_path: Path) -> None:
    """XLMRobertaTokenizer loads a tokenizer.json, pads, truncates, and returns int32 arrays."""
    vocab = {
        "<s>": BOS_TOKEN_ID,
        "<pad>": PAD_TOKEN_ID,
        "</s>": EOS_TOKEN_ID,
        "<unk>": UNK_TOKEN_ID,
        "cat": 4,
        "dog": 5,
        "red": 6,
        "car": 7,
    }
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = Whitespace()
    raw_tok.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", BOS_TOKEN_ID), ("</s>", EOS_TOKEN_ID)],
    )
    tok_path = tmp_path / "tokenizer.json"
    raw_tok.save(str(tok_path))

    tok = XLMRobertaTokenizer.from_pretrained(tmp_path)
    assert tok.backend == "tokenizers"

    batch = tok(["cat", "red car dog"])
    assert batch.input_ids.dtype == np.int32
    assert batch.attention_mask.dtype == np.int32
    np.testing.assert_array_equal(batch.input_ids, [[0, 4, 2, 1, 1], [0, 6, 7, 5, 2]])
    np.testing.assert_array_equal(batch.attention_mask, [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])

    # Truncation keeps BOS and EOS.
    trunc = tok(["red car dog"], max_length=4, truncation=True)
    np.testing.assert_array_equal(trunc.input_ids, [[0, 6, 7, 2]])

    # pad_to_multiple_of pads length cleanly.
    mult = tok(["cat"], pad_to_multiple_of=8)
    assert mult.input_ids.shape == (1, 8)
    assert int(mult.attention_mask.sum()) == 3

    with pytest.raises(ValueError, match="non-empty"):
        tok.encode_batch([])


@pytest.mark.skipif(
    not _BUNDLED_XLMR_BASE_DIR.is_dir(),
    reason="Bundled upstream xlm-roberta-base tokenizer assets not present",
)
def test_xlm_roberta_tokenizer_json_vs_sentencepiece_parity() -> None:
    """tokenizers (tokenizer.json) and sentencepiece (.model) produce identical XLM-R IDs."""
    tok_json = XLMRobertaTokenizer.from_pretrained(
        _BUNDLED_XLMR_BASE_DIR, prefer_sentencepiece=False
    )
    tok_sp = XLMRobertaTokenizer.from_pretrained(_BUNDLED_XLMR_BASE_DIR, prefer_sentencepiece=True)
    assert tok_json.backend == "tokenizers"
    assert tok_sp.backend == "sentencepiece"

    prompts = ["人", "自行车", "公共汽车", "泰迪熊小熊", "person", "traffic light", "red bus"]
    b_json = tok_json(prompts)
    b_sp = tok_sp(prompts)
    np.testing.assert_array_equal(b_json.input_ids, b_sp.input_ids)
    np.testing.assert_array_equal(b_json.attention_mask, b_sp.attention_mask)
    # Verify exact known XLM-R IDs for "人" and "person".
    assert tok_json.encode_single("人") == [0, 6, 487, 2]
    assert tok_json.encode_single("person") == [0, 3445, 2]
