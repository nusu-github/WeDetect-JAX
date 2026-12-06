"""Numerical parity tests for XLM-RoBERTa encoder, language backbone, and tokenizer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.backbones import (
    XLMRobertaConfig,
    XLMRobertaLanguageBackbone,
    XLMRobertaModel,
    XLMRobertaTokenizer,
    create_position_ids_from_input_ids,
    xlm_roberta_micro_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tests.parity._torch_refs import (  # noqa: E402
    cleanup_memory,
    copy_xlm_roberta_language_backbone,
    copy_xlm_roberta_model,
    max_abs_diff,
    randomize_module_params,
)
from tests.parity.conftest import get_upstream_root  # noqa: E402

pytestmark = pytest.mark.parity


def test_xlm_roberta_position_ids_parity() -> None:
    """Verify RoBERTa shifted position IDs match HuggingFace exactly."""
    from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaEmbeddings

    input_ids = np.array(
        [
            [0, 12, 345, 67, 2, 1, 1, 1],
            [0, 99, 2, 1, 1, 1, 1, 1],
            [0, 5, 6, 7, 8, 9, 10, 2],
        ],
        dtype=np.int32,
    )
    pt_pos = XLMRobertaEmbeddings.create_position_ids_from_input_ids(
        torch.from_numpy(input_ids).long(), padding_idx=1
    ).numpy()
    jx_pos = np.asarray(create_position_ids_from_input_ids(jnp.asarray(input_ids), padding_idx=1))
    np.testing.assert_array_equal(jx_pos, pt_pos)
    print("[parity] create_position_ids_from_input_ids: exact match")


def test_xlm_roberta_model_forward_and_backward_parity() -> None:
    """Verify XLMRobertaModel hidden states, pooler output, and gradients vs HF PyTorch."""
    torch.manual_seed(0)
    jx_cfg = XLMRobertaConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
        layer_norm_eps=1e-5,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        add_pooling_layer=True,
    )
    hf_cfg = transformers.XLMRobertaConfig(
        vocab_size=jx_cfg.vocab_size,
        hidden_size=jx_cfg.hidden_size,
        num_hidden_layers=jx_cfg.num_hidden_layers,
        num_attention_heads=jx_cfg.num_attention_heads,
        intermediate_size=jx_cfg.intermediate_size,
        max_position_embeddings=jx_cfg.max_position_embeddings,
        type_vocab_size=jx_cfg.type_vocab_size,
        pad_token_id=jx_cfg.pad_token_id,
        layer_norm_eps=jx_cfg.layer_norm_eps,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        attn_implementation="eager",
    )
    pt_model = transformers.XLMRobertaModel(hf_cfg, add_pooling_layer=True)
    randomize_module_params(pt_model, seed=10)
    pt_model.eval()

    jx_model = XLMRobertaModel(jx_cfg, rngs=nnx.Rngs(0))
    copy_xlm_roberta_model(pt_model, jx_model)

    input_ids_np = np.array(
        [
            [0, 15, 240, 88, 12, 2, 1, 1, 1],
            [0, 77, 13, 2, 1, 1, 1, 1, 1],
            [0, 4, 5, 6, 7, 8, 9, 10, 2],
        ],
        dtype=np.int32,
    )
    attn_mask_np = (input_ids_np != 1).astype(np.int32)
    mask_f32 = attn_mask_np[..., None].astype(np.float32)

    pt_out = pt_model(
        input_ids=torch.from_numpy(input_ids_np).long(),
        attention_mask=torch.from_numpy(attn_mask_np).long(),
    )
    loss_pt = (
        pt_out.last_hidden_state * pt_out.last_hidden_state * torch.from_numpy(mask_f32)
    ).mean() + (pt_out.pooler_output * pt_out.pooler_output).mean()
    loss_pt.backward()

    @nnx.jit
    def jx_step(
        m: XLMRobertaModel,
    ) -> tuple[tuple[jax.Array, tuple[jax.Array, jax.Array]], nnx.State]:
        def loss_fn(mod: XLMRobertaModel) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            out = mod(jnp.asarray(input_ids_np), jnp.asarray(attn_mask_np), train=False)
            assert out.pooler_output is not None
            loss = jnp.mean((out.last_hidden_state**2) * jnp.asarray(mask_f32)) + jnp.mean(
                out.pooler_output**2
            )
            return loss, (out.last_hidden_state, out.pooler_output)

        return nnx.value_and_grad(loss_fn, has_aux=True)(m)

    (_, (jx_lhs, jx_pool)), grads_jx = jx_step(jx_model)

    lhs_diff = max_abs_diff(jx_lhs, pt_out.last_hidden_state.detach().numpy())
    pool_diff = max_abs_diff(jx_pool, pt_out.pooler_output.detach().numpy())
    emb_grad_diff = max_abs_diff(
        grads_jx.embeddings.word_embeddings.embedding[...],
        pt_model.embeddings.word_embeddings.weight.grad.detach().numpy(),
    )
    q_grad_diff = max_abs_diff(
        grads_jx.encoder.layers[0].attention.self_attn.query.kernel[...],
        pt_model.encoder.layer[0].attention.self.query.weight.grad.detach().numpy().T,
    )
    print(
        f"[parity] XLMRobertaModel: last_hidden={lhs_diff:.3e}, pooler={pool_diff:.3e}, "
        f"word_emb_grad={emb_grad_diff:.3e}, layer0_q_grad={q_grad_diff:.3e}"
    )
    assert lhs_diff < 1e-5
    assert pool_diff < 1e-5
    assert emb_grad_diff < 1e-5
    assert q_grad_diff < 1e-5
    cleanup_memory()


def test_xlm_roberta_language_backbone_parity() -> None:
    """Verify XLMRobertaLanguageBackbone ([CLS] -> Linear -> L2 norm) forward & grads."""
    torch.manual_seed(1)
    jx_cfg = xlm_roberta_micro_config()
    hf_cfg = transformers.XLMRobertaConfig(
        vocab_size=jx_cfg.vocab_size,
        hidden_size=jx_cfg.hidden_size,
        num_hidden_layers=jx_cfg.num_hidden_layers,
        num_attention_heads=jx_cfg.num_attention_heads,
        intermediate_size=jx_cfg.intermediate_size,
        max_position_embeddings=jx_cfg.max_position_embeddings,
        type_vocab_size=jx_cfg.type_vocab_size,
        pad_token_id=jx_cfg.pad_token_id,
        layer_norm_eps=jx_cfg.layer_norm_eps,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        attn_implementation="eager",
    )
    pt_model = transformers.XLMRobertaModel(hf_cfg, add_pooling_layer=True)
    pt_head = torch.nn.Linear(jx_cfg.hidden_size, 48, bias=True)
    randomize_module_params(pt_model, seed=11)
    pt_model.eval()

    jx_lang = XLMRobertaLanguageBackbone(jx_cfg, embed_dims=48, normalize=True, rngs=nnx.Rngs(1))
    copy_xlm_roberta_language_backbone(pt_model, pt_head, jx_lang)

    input_ids_np = np.array(
        [
            [0, 10, 20, 30, 2, 1, 1],
            [0, 40, 2, 1, 1, 1, 1],
            [0, 5, 6, 7, 8, 9, 2],
        ],
        dtype=np.int32,
    )
    attn_mask_np = (input_ids_np != 1).astype(np.int32)
    rng = np.random.default_rng(7)
    target_np = rng.standard_normal((3, 48), dtype=np.float32)

    # PyTorch forward + backward
    pt_cls = pt_model(
        input_ids=torch.from_numpy(input_ids_np).long(),
        attention_mask=torch.from_numpy(attn_mask_np).long(),
    ).last_hidden_state[:, 0]
    pt_raw = pt_head(pt_cls)
    pt_norm = torch.nn.functional.normalize(pt_raw, dim=-1, p=2)
    loss_pt = ((pt_norm - torch.from_numpy(target_np)) ** 2).mean()
    loss_pt.backward()

    # JAX forward + backward
    def loss_fn(m: XLMRobertaLanguageBackbone) -> tuple[jax.Array, jax.Array]:
        emb = m(jnp.asarray(input_ids_np), jnp.asarray(attn_mask_np), train=False)
        return jnp.mean((emb - jnp.asarray(target_np)) ** 2), emb

    (_, jx_norm), grads_jx = nnx.value_and_grad(loss_fn, has_aux=True)(jx_lang)
    jx_raw = jx_lang(
        jnp.asarray(input_ids_np), jnp.asarray(attn_mask_np), train=False, normalize=False
    )

    raw_diff = max_abs_diff(jx_raw, pt_raw.detach().numpy())
    norm_diff = max_abs_diff(jx_norm, pt_norm.detach().numpy())
    head_grad_diff = max_abs_diff(grads_jx.head.kernel[...], pt_head.weight.grad.detach().numpy().T)
    print(
        f"[parity] XLMRobertaLanguageBackbone: raw={raw_diff:.3e}, "
        f"l2_normed={norm_diff:.3e}, head_grad={head_grad_diff:.3e}"
    )
    assert raw_diff < 1e-5
    assert norm_diff < 1e-5
    assert head_grad_diff < 1e-5
    cleanup_memory()


def test_xlm_roberta_tokenizer_exact_parity_with_huggingface() -> None:
    """Verify XLMRobertaTokenizer matches HuggingFace AutoTokenizer 100% on ZH/EN/mixed prompts."""
    tok_dir = get_upstream_root() / "xlm-roberta-base"
    if not tok_dir.is_dir():
        pytest.skip(f"Upstream xlm-roberta-base tokenizer dir not found at {tok_dir}")

    hf_tok = transformers.AutoTokenizer.from_pretrained(str(tok_dir))
    jx_tok_json = XLMRobertaTokenizer.from_pretrained(tok_dir, prefer_sentencepiece=False)
    jx_tok_sp = XLMRobertaTokenizer.from_pretrained(tok_dir, prefer_sentencepiece=True)

    assert jx_tok_json.backend == "tokenizers"
    assert jx_tok_sp.backend == "sentencepiece"

    prompts = [
        # Chinese COCO classes
        "人",
        "自行车",
        "交通灯",
        "电视显示器",
        "泰迪熊小熊",
        # English prompts
        "person",
        "traffic light",
        "potted plant",
        "remote control",
        # Mixed Chinese + English + punctuation + digits
        "红色 sports car (2025)",
        "a small cat 小猫 sitting on chair!",
        "MacBook Pro 笔记本电脑",
    ]

    hf_batch = hf_tok(text=prompts, return_tensors="np", padding=True)
    jx_json_batch = jx_tok_json(prompts, padding=True)
    jx_sp_batch = jx_tok_sp(prompts, padding=True)

    np.testing.assert_array_equal(jx_json_batch.input_ids, hf_batch["input_ids"])
    np.testing.assert_array_equal(jx_json_batch.attention_mask, hf_batch["attention_mask"])
    np.testing.assert_array_equal(jx_sp_batch.input_ids, hf_batch["input_ids"])
    np.testing.assert_array_equal(jx_sp_batch.attention_mask, hf_batch["attention_mask"])

    print(
        "[parity] XLMRobertaTokenizer (tokenizers + sentencepiece vs HF AutoTokenizer): "
        f"100% exact match across {len(prompts)} ZH/EN/mixed prompts "
        f"(shape={jx_json_batch.input_ids.shape})"
    )
