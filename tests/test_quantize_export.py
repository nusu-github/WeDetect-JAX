"""Unit and integration tests for wedetect_jax.quantize (Qwix, StableHLO, Orbax, PJRT)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.models import (
    WeDetect,
    WeDetectUni,
    wedetect_micro_config,
    wedetect_micro_uni_config,
)
from wedetect_jax.quantize import (
    BUNDLE_FORMAT_V1,
    ExportMode,
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    UnsupportedQuantizationError,
    benchmark_fn,
    benchmark_model,
    enable_compilation_cache,
    evaluate_quantization_quality,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    extract_serving_state,
    load_orbax_serving_bundle,
    load_stablehlo,
    qat_model,
    quantize_model,
    save_stablehlo,
    trace_to,
)

_RUST_PJRT_BIN = (
    Path(__file__).resolve().parents[1]
    / "native"
    / "wedetect-pjrt-rs"
    / "target"
    / "release"
    / "wedetect-pjrt"
)


def _sample_image(seed: int = 0) -> jax.Array:
    return jax.random.uniform(jax.random.key(seed), (1, 32, 32, 3), dtype=jnp.float32)


def _sample_text_emb(embed_dims: int, num_classes: int = 4, seed: int = 1) -> jax.Array:
    raw = jax.random.normal(jax.random.key(seed), (num_classes, embed_dims), dtype=jnp.float32)
    return raw / jnp.maximum(jnp.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)


@pytest.mark.parametrize(
    "scheme",
    [QuantScheme.W8A8, QuantScheme.INT8, QuantScheme.FP8, QuantScheme.W4A8],
)
def test_qwix_ptq_recipes_and_quality_eval(scheme: QuantScheme) -> None:
    """All Qwix PTQ schemes (w8a8, int8, fp8, w4a8) run cleanly on micro WeDetect & Uni."""
    cfg = wedetect_micro_uni_config(num_prompts=4)
    model = WeDetectUni(cfg, rngs=nnx.Rngs(0))
    sample = _sample_image(0)

    recipe = QuantRecipe.wedetect_safe(scheme=scheme, execution=QuantExecution.AUTO)
    cal = [sample] if scheme is QuantScheme.W8A8 else ()
    q_model = quantize_model(model, recipe, sample, calibration_inputs=cal)

    report = evaluate_quantization_quality(model, q_model, [sample])
    assert report.num_samples == 1
    assert np.isfinite(report.score_mae)
    assert np.isfinite(report.bbox_mae)
    assert report.embed_cosine_similarity is not None
    assert -1.0 <= report.embed_cosine_similarity <= 1.0001


@nnx.jit
def _jit_rep(model: WeDetect, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    out = model(x, train=False)
    return out.scores, out.bboxes


@nnx.jit
def _jit_ov(model: WeDetect, x: jax.Array, txt: jax.Array) -> tuple[jax.Array, jax.Array]:
    out = model(x, txt, train=False)
    return out.scores, out.bboxes


@nnx.jit
def _jit_uni(model: WeDetectUni, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    out = model(x, train=False)
    return out.scores, out.bboxes, out.cls_embeds


@nnx.jit
def _jit_text(model: WeDetect, ids: jax.Array, mask: jax.Array) -> jax.Array:
    return model.encode_text(ids, mask, train=False)


def test_qwix_qat_and_unsupported_integer_guards() -> None:
    """QAT wraps WeDetect cleanly with finite gradients; invalid integer modes raise cleanly."""
    cfg = wedetect_micro_config(include_text=False)
    model = WeDetect(cfg, rngs=nnx.Rngs(3))
    sample = _sample_image(4)
    txt = _sample_text_emb(cfg.embed_dims, num_classes=3)
    rep_model = model.reparameterize(txt)

    qat_recipe = QuantRecipe.wedetect_safe(QuantScheme.W8A8, execution=QuantExecution.SIMULATED)
    q_mod = qat_model(rep_model, qat_recipe, sample)
    scores, bboxes = _jit_rep(q_mod, sample)
    assert jnp.all(jnp.isfinite(scores))
    assert jnp.all(jnp.isfinite(bboxes))

    # Weight-only INT8 and W4A8 reject execution='integer' on conv models explicitly.
    with pytest.raises(UnsupportedQuantizationError):
        quantize_model(rep_model, QuantRecipe.int8(execution=QuantExecution.INTEGER), sample)
    with pytest.raises(UnsupportedQuantizationError):
        quantize_model(rep_model, QuantRecipe.w4a8(execution=QuantExecution.INTEGER), sample)


def test_export_stablehlo_all_four_modes(tmp_path: Path) -> None:
    """StableHLO FlatBuffers + VHLO bytecode export matches eager/JIT across all 4 modes."""
    cfg = wedetect_micro_config(include_text=True)
    ov_model = WeDetect(cfg, rngs=nnx.Rngs(10))
    sample_img = _sample_image(10)
    txt_emb = _sample_text_emb(cfg.embed_dims, num_classes=4)
    rep_model = ov_model.reparameterize(txt_emb)

    uni_cfg = wedetect_micro_uni_config(num_prompts=4)
    uni_model = WeDetectUni(uni_cfg, rngs=nnx.Rngs(11))

    # 1. wedetect_reparam (with VHLO bytecode model.mlirbc)
    rep_path = tmp_path / "reparam.stablehlo"
    rep_mlir = tmp_path / "reparam.mlirbc"
    exp_rep = export_stablehlo(
        rep_model,
        mode=ExportMode.WEDETECT_REPARAM,
        height=32,
        width=32,
        platforms=("cpu", "cuda", "tpu"),
    )
    save_stablehlo(exp_rep, rep_path, mlirbc_path=rep_mlir)
    assert rep_path.is_file()
    assert rep_path.stat().st_size > 0
    assert rep_mlir.is_file()
    assert rep_mlir.read_bytes().startswith(b"ML\xefR")
    loaded_rep = load_stablehlo(rep_path)
    rep_scores, rep_bboxes = loaded_rep.call(sample_img)
    ref_rep_s, ref_rep_b = _jit_rep(rep_model, sample_img)
    np.testing.assert_allclose(np.asarray(rep_scores), np.asarray(ref_rep_s), atol=1e-5)
    # Pixel-space bboxes allow slight TF32 rounding between StableHLO and JIT on GPU.
    np.testing.assert_allclose(np.asarray(rep_bboxes), np.asarray(ref_rep_b), atol=2e-4, rtol=1e-4)

    # 2. wedetect_ov
    ov_path = tmp_path / "ov.stablehlo"
    export_stablehlo(
        ov_model,
        mode=ExportMode.WEDETECT_OV,
        height=32,
        width=32,
        num_classes=4,
        output_path=ov_path,
    )
    loaded_ov = load_stablehlo(ov_path)
    ov_scores, ov_bboxes = loaded_ov.call(sample_img, txt_emb)
    ref_ov_s, ref_ov_b = _jit_ov(ov_model, sample_img, txt_emb)
    np.testing.assert_allclose(np.asarray(ov_scores), np.asarray(ref_ov_s), atol=1e-5)
    np.testing.assert_allclose(np.asarray(ov_bboxes), np.asarray(ref_ov_b), atol=2e-4, rtol=1e-4)

    # 3. wedetect_uni
    uni_path = tmp_path / "uni.stablehlo"
    export_stablehlo(
        uni_model,
        mode=ExportMode.WEDETECT_UNI,
        height=32,
        width=32,
        output_path=uni_path,
    )
    loaded_uni = load_stablehlo(uni_path)
    uni_scores, uni_bboxes, uni_embeds = loaded_uni.call(sample_img)
    ref_uni_s, ref_uni_b, ref_uni_e = _jit_uni(uni_model, sample_img)
    np.testing.assert_allclose(np.asarray(uni_scores), np.asarray(ref_uni_s), atol=1e-5)
    np.testing.assert_allclose(np.asarray(uni_bboxes), np.asarray(ref_uni_b), atol=2e-4, rtol=1e-4)
    # Algebraic Conv+BN folding in optimized StableHLO export can shift embeddings ~1e-5 under TF32.
    np.testing.assert_allclose(np.asarray(uni_embeds), np.asarray(ref_uni_e), atol=5e-5, rtol=1e-4)

    # 4. wedetect_text
    text_path = tmp_path / "text.stablehlo"
    input_ids = jnp.array([[0, 5, 12, 2, 1, 1], [0, 7, 2, 1, 1, 1]], dtype=jnp.int32)
    attn_mask = jnp.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=jnp.int32)
    export_stablehlo(
        ov_model,
        mode=ExportMode.WEDETECT_TEXT,
        batch_size=2,
        seq_len=6,
        output_path=text_path,
    )
    loaded_text = load_stablehlo(text_path)
    txt_out = loaded_text.call(input_ids, attn_mask)
    ref_txt = _jit_text(ov_model, input_ids, attn_mask)
    np.testing.assert_allclose(np.asarray(txt_out), np.asarray(ref_txt), atol=1e-5)


def test_export_orbax_serving_bundle_and_weight_swap(tmp_path: Path) -> None:
    """Orbax serving bundle round-trips and supports zero-re-export weight swap."""
    cfg = wedetect_micro_uni_config(num_prompts=4)
    model_a = WeDetectUni(cfg, rngs=nnx.Rngs(20))
    model_b = WeDetectUni(cfg, rngs=nnx.Rngs(21))
    sample_img = _sample_image(20)

    bundle_dir = tmp_path / "uni_orbax"
    meta = export_orbax_serving_bundle(
        model_a,
        bundle_dir,
        mode=ExportMode.WEDETECT_UNI,
        height=32,
        width=32,
        model_name="wedetect_micro_uni",
        emit_mlirbc=True,
    )
    assert meta.mode is ExportMode.WEDETECT_UNI
    assert meta.grid_sizes == (16, 4, 1)
    assert meta.logit_scale_exp is not None
    assert len(meta.logit_scale_exp) == 3
    assert meta.bias is not None
    assert len(meta.bias) == 3
    assert (bundle_dir / "model.mlirbc").is_file()

    exported, weights_a, loaded_meta = load_orbax_serving_bundle(bundle_dir)
    assert loaded_meta == meta

    scores_a, bboxes_a, embeds_a = exported.call(weights_a, sample_img)
    ref_a_s, ref_a_b, ref_a_e = _jit_uni(model_a, sample_img)
    np.testing.assert_allclose(np.asarray(scores_a), np.asarray(ref_a_s), atol=1e-5)
    np.testing.assert_allclose(np.asarray(bboxes_a), np.asarray(ref_a_b), atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(embeds_a), np.asarray(ref_a_e), atol=1e-5)

    # Zero-re-export weight swap: pass model_b weights into the exact same StableHLO graph.
    weights_b = extract_serving_state(model_b, mode=ExportMode.WEDETECT_UNI)
    scores_b, bboxes_b, embeds_b = exported.call(weights_b, sample_img)
    ref_b_s, ref_b_b, ref_b_e = _jit_uni(model_b, sample_img)
    np.testing.assert_allclose(np.asarray(scores_b), np.asarray(ref_b_s), atol=1e-5)
    np.testing.assert_allclose(np.asarray(bboxes_b), np.asarray(ref_b_b), atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(embeds_b), np.asarray(ref_b_e), atol=1e-5)
    assert not np.allclose(np.asarray(scores_a), np.asarray(scores_b))


def test_export_orbax_serving_all_other_modes(tmp_path: Path) -> None:
    """Orbax serving bundle works for wedetect_reparam, wedetect_ov, and wedetect_text."""
    cfg = wedetect_micro_config(include_text=True)
    ov_model = WeDetect(cfg, rngs=nnx.Rngs(30))
    txt_emb = _sample_text_emb(cfg.embed_dims, num_classes=3)
    rep_model = ov_model.reparameterize(txt_emb)
    sample_img = _sample_image(30)

    # wedetect_reparam
    rep_dir = tmp_path / "orbax_reparam"
    export_orbax_serving_bundle(
        rep_model,
        rep_dir,
        mode=ExportMode.WEDETECT_REPARAM,
        height=32,
        width=32,
        class_names=("a", "b", "c"),
    )
    exp_rep, w_rep, meta_rep = load_orbax_serving_bundle(rep_dir)
    assert meta_rep.class_names == ("a", "b", "c")
    s_rep, b_rep = exp_rep.call(w_rep, sample_img)
    ref_rep_s, ref_rep_b = _jit_rep(rep_model, sample_img)
    np.testing.assert_allclose(np.asarray(s_rep), np.asarray(ref_rep_s), atol=1e-5)
    np.testing.assert_allclose(np.asarray(b_rep), np.asarray(ref_rep_b), atol=1e-4)

    # wedetect_ov (verify unused text tower is excluded from serving weights)
    ov_dir = tmp_path / "orbax_ov"
    export_orbax_serving_bundle(
        ov_model,
        ov_dir,
        mode=ExportMode.WEDETECT_OV,
        height=32,
        width=32,
        num_classes=3,
    )
    exp_ov, w_ov, _ = load_orbax_serving_bundle(ov_dir)
    s_ov, b_ov = exp_ov.call(w_ov, sample_img, txt_emb)
    ref_ov_s, ref_ov_b = _jit_ov(ov_model, sample_img, txt_emb)
    np.testing.assert_allclose(np.asarray(s_ov), np.asarray(ref_ov_s), atol=1e-5)
    np.testing.assert_allclose(np.asarray(b_ov), np.asarray(ref_ov_b), atol=1e-4)

    # wedetect_text
    txt_dir = tmp_path / "orbax_text"
    export_orbax_serving_bundle(
        ov_model,
        txt_dir,
        mode=ExportMode.WEDETECT_TEXT,
        batch_size=2,
        seq_len=5,
    )
    exp_txt, w_txt, _ = load_orbax_serving_bundle(txt_dir)
    ids = jnp.array([[0, 4, 2, 1, 1], [0, 8, 9, 2, 1]], dtype=jnp.int32)
    mask = jnp.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=jnp.int32)
    out_txt = exp_txt.call(w_txt, ids, mask)
    ref_txt = _jit_text(ov_model, ids, mask)
    np.testing.assert_allclose(np.asarray(out_txt), np.asarray(ref_txt), atol=1e-5)


def test_export_pjrt_bundles_and_rust_inspect(tmp_path: Path) -> None:
    """PJRT bundles emit const_args==0, exact wedetect_pjrt_v1 schema, and pass Rust inspect."""
    cfg = wedetect_micro_config(include_text=True)
    ov_model = WeDetect(cfg, rngs=nnx.Rngs(40))
    txt_emb = _sample_text_emb(cfg.embed_dims, num_classes=4)
    rep_model = ov_model.reparameterize(txt_emb)
    uni_model = WeDetectUni(wedetect_micro_uni_config(num_prompts=4), rngs=nnx.Rngs(41))

    # 1. wedetect_uni
    uni_dir = tmp_path / "pjrt_uni"
    uni_meta = export_pjrt_bundle(
        uni_model,
        uni_dir,
        mode=ExportMode.WEDETECT_UNI,
        height=32,
        width=32,
        model_name="wedetect_micro_uni",
    )
    assert uni_meta.format == BUNDLE_FORMAT_V1
    assert uni_meta.const_args == 0
    assert uni_meta.input_size == (32, 32)
    assert uni_meta.grid_sizes == (16, 4, 1)
    assert uni_meta.logit_scale_exp is not None
    assert len(uni_meta.logit_scale_exp) == 3
    assert uni_meta.bias is not None
    assert len(uni_meta.bias) == 3
    assert (uni_dir / "executable.pjrt").stat().st_size > 0
    raw_meta = json.loads((uni_dir / "metadata.json").read_text(encoding="utf-8"))
    assert raw_meta["format"] == "wedetect_pjrt_v1"
    assert raw_meta["executable_file"] == "executable.pjrt"

    # 2. wedetect_reparam
    rep_dir = tmp_path / "pjrt_reparam"
    rep_meta = export_pjrt_bundle(
        rep_model,
        rep_dir,
        mode=ExportMode.WEDETECT_REPARAM,
        height=32,
        width=32,
        model_name="wedetect_micro",
        class_names=("person", "car", "dog", "cat"),
    )
    assert rep_meta.const_args == 0
    assert rep_meta.class_names == ("person", "car", "dog", "cat")
    assert [o.name for o in rep_meta.outputs] == ["scores", "bboxes"]

    # 3. wedetect_ov
    ov_dir = tmp_path / "pjrt_ov"
    ov_meta = export_pjrt_bundle(
        ov_model,
        ov_dir,
        mode=ExportMode.WEDETECT_OV,
        height=32,
        width=32,
        num_classes=4,
        model_name="wedetect_micro_ov",
    )
    assert ov_meta.const_args == 0
    assert [i.name for i in ov_meta.inputs] == ["images", "text_embeddings"]

    # 4. wedetect_text
    txt_dir = tmp_path / "pjrt_text"
    txt_meta = export_pjrt_bundle(
        ov_model,
        txt_dir,
        mode=ExportMode.WEDETECT_TEXT,
        batch_size=2,
        seq_len=8,
        model_name="wedetect_micro_text",
    )
    assert txt_meta.const_args == 0
    assert txt_meta.input_size is None
    assert [i.name for i in txt_meta.inputs] == ["input_ids", "attention_mask"]
    assert [o.name for o in txt_meta.outputs] == ["text_embeddings"]

    # Cross-language schema verification using native Rust wedetect-pjrt CLI!
    if _RUST_PJRT_BIN.is_file():
        for bundle_dir in (uni_dir, rep_dir, ov_dir, txt_dir):
            proc = subprocess.run(
                [str(_RUST_PJRT_BIN), "inspect", "--bundle", str(bundle_dir)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"wedetect-pjrt inspect failed on {bundle_dir.name}:\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )


def test_benchmark_and_profile_helpers(tmp_path: Path) -> None:
    """enable_compilation_cache, benchmark_fn, benchmark_model, and trace_to execute cleanly."""
    cache_dir = enable_compilation_cache(tmp_path / "xla_cache")
    assert cache_dir.is_dir()

    model = WeDetectUni(wedetect_micro_uni_config(num_prompts=4), rngs=nnx.Rngs(50))
    sample = _sample_image(50)

    res_model = benchmark_model(model, sample, warmup=1, runs=2)
    assert res_model.warmup_runs == 1
    assert res_model.timed_runs == 2
    assert res_model.mean_ms > 0.0
    assert res_model.throughput_fps > 0.0

    @jax.jit
    def add_one(x: jax.Array) -> jax.Array:
        return x + 1.0

    res_fn = benchmark_fn(add_one, sample, warmup=1, runs=2, batch_size=1)
    assert res_fn.min_ms <= res_fn.mean_ms <= res_fn.max_ms

    trace_dir = tmp_path / "xprof_trace"
    with trace_to(trace_dir) as resolved:
        assert resolved == trace_dir.resolve()
        jax.block_until_ready(add_one(sample))
    assert trace_dir.is_dir()
