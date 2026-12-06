"""Tests for opt-in GPU CUDA FFI kernels and strict export portability isolation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.inference import WeDetectUniPredictor
from wedetect_jax.kernels import (
    KernelBackend,
    active_kernel_backend,
    dwconv7x7_nhwc,
    force_portable_kernels,
    is_gpu_custom_dwconv_available,
    use_gpu_kernels,
    use_kernel_backend,
)
from wedetect_jax.models import (
    WeDetect,
    WeDetectUni,
    optimize_for_inference,
    wedetect_micro_config,
    wedetect_micro_uni_config,
)
from wedetect_jax.quantize import (
    ExportMode,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    load_stablehlo,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_kernel_backend_context_nesting_and_default_portable() -> None:
    """Default backend is PORTABLE; nested contexts and force_portable restore cleanly."""
    assert active_kernel_backend() is KernelBackend.PORTABLE

    with use_gpu_kernels():
        assert active_kernel_backend() is KernelBackend.GPU_CUSTOM
        with force_portable_kernels():
            assert active_kernel_backend() is KernelBackend.PORTABLE
        assert active_kernel_backend() is KernelBackend.GPU_CUSTOM

    assert active_kernel_backend() is KernelBackend.PORTABLE

    def _raise_inside_gpu_ctx() -> None:
        with use_kernel_backend("gpu_custom"):
            assert active_kernel_backend() is KernelBackend.GPU_CUSTOM
            msg = "boom"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        _raise_inside_gpu_ctx()
    assert active_kernel_backend() is KernelBackend.PORTABLE


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("shape", [(1, 16, 16, 32), (2, 13, 19, 36), (1, 40, 40, 64)])
def test_dwconv7x7_nhwc_forward_and_backward_parity(
    dtype: jnp.dtype,
    shape: tuple[int, int, int, int],
) -> None:
    """CUDA FFI 7x7 depthwise conv matches portable conv in forward and custom_vjp backward."""
    _, _, _, c = shape
    x = jax.random.normal(jax.random.key(0), shape, dtype=dtype) * 0.2
    w = jax.random.normal(jax.random.key(1), (7, 7, 1, c), dtype=dtype) * 0.1
    b = jax.random.normal(jax.random.key(2), (c,), dtype=dtype) * 0.1
    cotangent = jax.random.normal(jax.random.key(3), shape, dtype=dtype) * 0.2

    @jax.jit
    def fwd_portable(xi: jax.Array, wi: jax.Array, bi: jax.Array) -> jax.Array:
        return dwconv7x7_nhwc(xi, wi, bi, backend=KernelBackend.PORTABLE)

    @jax.jit
    def fwd_gpu(xi: jax.Array, wi: jax.Array, bi: jax.Array) -> jax.Array:
        return dwconv7x7_nhwc(xi, wi, bi, backend=KernelBackend.GPU_CUSTOM)

    with jax.default_matmul_precision("highest"):
        y_ref = fwd_portable(x, w, b)
        y_gpu = fwd_gpu(x, w, b)

    tol = 2e-2 if dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(y_gpu, dtype=np.float32),
        np.asarray(y_ref, dtype=np.float32),
        atol=tol,
        rtol=tol,
    )

    # Also verify bias=None and full custom_vjp gradients (dx, dw, db).
    def loss_portable(xi: jax.Array, wi: jax.Array, bi: jax.Array) -> jax.Array:
        y = dwconv7x7_nhwc(xi, wi, bi, backend=KernelBackend.PORTABLE)
        return jnp.sum(y.astype(jnp.float32) * cotangent.astype(jnp.float32))

    def loss_gpu(xi: jax.Array, wi: jax.Array, bi: jax.Array) -> jax.Array:
        y = dwconv7x7_nhwc(xi, wi, bi, backend=KernelBackend.GPU_CUSTOM)
        return jnp.sum(y.astype(jnp.float32) * cotangent.astype(jnp.float32))

    with jax.default_matmul_precision("highest"):
        gx_ref, gw_ref, gb_ref = jax.jit(jax.grad(loss_portable, argnums=(0, 1, 2)))(x, w, b)
        gx_gpu, gw_gpu, gb_gpu = jax.jit(jax.grad(loss_gpu, argnums=(0, 1, 2)))(x, w, b)

    grad_tol = 5e-2 if dtype == jnp.bfloat16 else 1e-3
    np.testing.assert_allclose(
        np.asarray(gx_gpu, dtype=np.float32),
        np.asarray(gx_ref, dtype=np.float32),
        atol=grad_tol,
        rtol=grad_tol,
    )
    np.testing.assert_allclose(
        np.asarray(gw_gpu, dtype=np.float32),
        np.asarray(gw_ref, dtype=np.float32),
        atol=grad_tol,
        rtol=grad_tol,
    )
    # When the CUDA FFI custom_vjp runs, db is accumulated in fp32 (exact analytical sum);
    # on CPU fallback, both paths run portable bf16 add VJP and match gb_ref bit-for-bit.
    gb_expected = (
        jnp.sum(cotangent.astype(jnp.float32), axis=(0, 1, 2)).astype(dtype)
        if is_gpu_custom_dwconv_available()
        else gb_ref
    )
    np.testing.assert_allclose(
        np.asarray(gb_gpu, dtype=np.float32),
        np.asarray(gb_expected, dtype=np.float32),
        atol=grad_tol,
        rtol=grad_tol,
    )

    # Verify bias=None path matches portable as well.
    with jax.default_matmul_precision("highest"):
        y_nb_ref = jax.jit(lambda xi, wi: dwconv7x7_nhwc(xi, wi, None, backend="portable"))(x, w)
        y_nb_gpu = jax.jit(lambda xi, wi: dwconv7x7_nhwc(xi, wi, None, backend="gpu_custom"))(x, w)
    np.testing.assert_allclose(
        np.asarray(y_nb_gpu, dtype=np.float32),
        np.asarray(y_nb_ref, dtype=np.float32),
        atol=tol,
        rtol=tol,
    )


def test_exports_are_strictly_portable_even_inside_use_gpu_kernels(tmp_path: Path) -> None:
    """StableHLO, Orbax, and PJRT exports MUST strip GPU FFI kernels even if opted in."""
    cfg = wedetect_micro_config(include_text=False)
    det = WeDetect(cfg, rngs=nnx.Rngs(10))
    txt = jax.random.normal(jax.random.key(11), (4, cfg.embed_dims), dtype=jnp.float32)
    rep = det.reparameterize(txt)
    sample = jax.random.uniform(jax.random.key(12), (1, 32, 32, 3), dtype=jnp.float32)

    with use_gpu_kernels():
        assert active_kernel_backend() is KernelBackend.GPU_CUSTOM

        # 1. Multi-platform StableHLO export must succeed and contain ZERO FFI custom calls.
        shlo_path = tmp_path / "rep.stablehlo"
        exp = export_stablehlo(
            rep,
            mode=ExportMode.WEDETECT_REPARAM,
            height=32,
            width=32,
            platforms=("cpu", "cuda", "tpu"),
            output_path=shlo_path,
        )
        mlir_text = exp.mlir_module()
        assert "wedetect_dwconv7x7" not in mlir_text
        loaded = load_stablehlo(shlo_path)
        s_exp, b_exp = loaded.call(sample)
        assert jnp.all(jnp.isfinite(s_exp))
        assert jnp.all(jnp.isfinite(b_exp))

        # 2. Stateless Orbax serving bundle (with optimize=True) must also contain ZERO FFI ops.
        orbax_dir = tmp_path / "orbax_opt"
        meta = export_orbax_serving_bundle(
            rep,
            orbax_dir,
            mode=ExportMode.WEDETECT_REPARAM,
            height=32,
            width=32,
            platforms=("cpu", "cuda", "tpu"),
            optimize=True,
        )
        assert meta.num_weight_tensors > 0
        orbax_exp = load_stablehlo(orbax_dir / meta.stablehlo_filename)
        assert "wedetect_dwconv7x7" not in orbax_exp.mlir_module()

        # 3. PJRT AOT bundle must succeed cleanly with const_args == 0.
        pjrt_meta = export_pjrt_bundle(
            rep,
            tmp_path / "pjrt_rep",
            mode=ExportMode.WEDETECT_REPARAM,
            height=32,
            width=32,
        )
        assert pjrt_meta.const_args == 0

    # Verify GPU custom kernel actually lowered to our FFI target when CUDA+nvcc is present.
    if is_gpu_custom_dwconv_available():
        uni = optimize_for_inference(
            WeDetectUni(wedetect_micro_uni_config(num_prompts=4), rngs=nnx.Rngs(15)),
            fuse_rep_head=False,
        )
        gd, st = nnx.split(uni)

        @jax.jit
        def run_gpu(xi: jax.Array) -> jax.Array:
            with use_gpu_kernels():
                return nnx.merge(gd, st)(xi, train=False).scores

        hlo_gpu = run_gpu.lower(jax.ShapeDtypeStruct((1, 32, 32, 3), jnp.float32)).as_text()
        assert "wedetect_dwconv7x7_nhwc_f32" in hlo_gpu


def test_uni_predictor_gpu_custom_matches_portable() -> None:
    """WeDetectUniPredictor with opt-in GPU_CUSTOM matches PORTABLE end-to-end."""
    uni = WeDetectUni(
        wedetect_micro_uni_config(num_prompts=4, dtype=jnp.dtype(jnp.bfloat16)),
        rngs=nnx.Rngs(20),
    )
    img = np.random.default_rng(21).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    pred_port = WeDetectUniPredictor(
        uni, input_size=(32, 32), score_thr=0.0, kernel_backend=KernelBackend.PORTABLE
    )
    pred_gpu = WeDetectUniPredictor(
        uni, input_size=(32, 32), score_thr=0.0, kernel_backend=KernelBackend.GPU_CUSTOM
    )
    r_port = pred_port.extract_proposals(img)
    r_gpu = pred_gpu.extract_proposals(img)
    assert r_port.boxes.shape == r_gpu.boxes.shape
    np.testing.assert_allclose(r_gpu.scores, r_port.scores, atol=2e-2)
    np.testing.assert_allclose(r_gpu.boxes, r_port.boxes, atol=0.5)
