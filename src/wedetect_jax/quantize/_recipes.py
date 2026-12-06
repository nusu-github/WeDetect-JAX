"""Non-intrusive Qwix PTQ, ODML QAT, and QT recipes for WeDetect Flax NNX models."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import qwix
from flax import nnx

from wedetect_jax.models._config import WeDetectOutput, WeDetectUniOutput
from wedetect_jax.models._detector import WeDetect
from wedetect_jax.models._uni import WeDetectUni

if TYPE_CHECKING:
    from collections.abc import Sequence

# Modules that use ``lax.conv_transpose`` (not intercepted by Qwix PtqProvider; passing a
# quantized ``WithAux`` kernel to ``lax.conv_transpose`` fails on ``rhs.swapaxes``).
_CONV_TRANSPOSE_EXCLUDE_MODULES: tuple[str, ...] = (
    r"(?:^|.*/)upsample(?:_transpose)?(?:/.*|$)",
    r"(?:^|.*/)(?:first_scale_conv[12]|second_scale_conv)(?:/.*|$)",
)

# Depthwise convolutions (ConvNeXt 7x7 ``dwconv``, ``feature_group_count == C``) lack native
# cuDNN FP8 forward kernels on Hopper/Blackwell GPUs (XLA autotuner fails with NOT_FOUND).
# Keeping depthwise convs in BF16/FP32 while quantizing dense pwconv/3x3/1x1 layers fixes GPU
# lowering and preserves spatial feature accuracy.
_GPU_FP8_DEPTHWISE_EXCLUDE_MODULES: tuple[str, ...] = (r"(?:^|.*/)dwconv(?:/.*|$)",)

# Minimum input spatial resolution (H and W) for native cuDNN FP8 convolution lowering on
# WeDetect models: at stride-32 C5, inputs smaller than 96x96 yield 1x1 or 2x2 feature maps
# where XLA canonicalizes 3x3 convolutions into ``rhs_reversal=1x1`` ops that cuDNN FP8
# ``convForwardGraph`` rejects. Inputs >= 96x96 (e.g. 128/640/1280) lower natively to FP8.
_GPU_FP8_MIN_SPATIAL_SIZE: int = 96

# First-match exclusion patterns keeping quantization-sensitive WeDetect layers in full precision:
# - RGB 3-channel ConvNeXt input stem (downsample_layers/0) avoids cuDNN/XLA channel-padding traps
#   and preserves low-level image fidelity.
# - ConvTranspose upsampling blocks (upsample / upsample_transpose) are excluded from PtqProvider.
# - Contrastive heads (cls_contrasts), temperature scalar (logit_scale), and final 1x1 DFL/embed
#   projection convolutions (reg_preds/*/conv2, cls_preds/*/conv2) preserve box localization and
#   cosine/BN retrieval calibration.
WEDETECT_SAFE_EXCLUDE_MODULES: tuple[str, ...] = (
    r"(?:^|.*/)downsample_layers/0(?:/.*|$)",
    *_CONV_TRANSPOSE_EXCLUDE_MODULES,
    r"(?:^|.*/)cls_contrasts(?:/.*|$)",
    r"(?:^|.*/)logit_scale(?:/.*|$)",
    r"(?:^|.*/)(?:reg_preds|cls_preds)/[^/]+/conv2(?:/.*|$)",
    r"(?:^|.*/)out_proj(?:/.*|$)",
)


class QuantScheme(StrEnum):
    """Supported weight and activation quantization formats."""

    INT8 = "int8"
    FP8 = "fp8"
    W8A8 = "w8a8"
    W4A8 = "w4a8"


class QuantExecution(StrEnum):
    """Execution mode for quantized kernels.

    - ``AUTO``: Use hardware-native integer/FP8 kernels when supported by the target backend,
      falling back to simulated fake-quantization where XLA/cuDNN lacks native lowering.
    - ``INTEGER``: Require native quantized kernels via ``qwix.PtqProvider``; raises
      :class:`UnsupportedQuantizationError` if the active backend cannot lower the scheme.
    - ``SIMULATED``: Force simulated fake-quantization via ``qwix.OdmlQatProvider`` /
      ``qwix.QtProvider``.
    """

    AUTO = "auto"
    INTEGER = "integer"
    SIMULATED = "simulated"


class UnsupportedQuantizationError(RuntimeError):
    """Raised when a quantization scheme and execution mode are unsupported on the active device."""


@dataclass(frozen=True, slots=True)
class QuantRecipe:
    """Immutable Qwix quantization recipe specifying scheme, execution mode, and exclusions.

    Attributes:
        scheme: Quantization format (``"int8"``, ``"fp8"``, ``"w8a8"``, or ``"w4a8"``).
        execution: Native vs simulated kernel execution strategy.
        module_path: Full-match regular expression selecting candidate NNX module paths.
        weight_calibration_method: Qwix weight range calibration method (e.g. ``"absmax"``).
        act_calibration_method: Qwix activation calibration method, or ``None`` for weight-only.
        exclude_modules: Tuple of full-match regular expressions identifying submodules to keep
            in full floating point via Qwix first-match no-op rules.
    """

    scheme: QuantScheme = QuantScheme.W8A8
    execution: QuantExecution = QuantExecution.AUTO
    module_path: str = ".*"
    weight_calibration_method: str = "absmax"
    act_calibration_method: str | None = "absmax"
    exclude_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            re.compile(self.module_path)
        except re.error as exc:
            msg = f"Invalid module_path regex {self.module_path!r}: {exc}"
            raise ValueError(msg) from exc
        for pattern in self.exclude_modules:
            try:
                re.compile(pattern)
            except re.error as exc:
                msg = f"Invalid exclude_modules regex {pattern!r}: {exc}"
                raise ValueError(msg) from exc

    @classmethod
    def int8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> QuantRecipe:
        """Weight-only INT8 quantization recipe with floating-point activations."""
        return cls(
            scheme=QuantScheme.INT8,
            execution=execution,
            act_calibration_method=None,
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w8a8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> QuantRecipe:
        """INT8 weights and INT8 activations (W8A8) recipe."""
        return cls(
            scheme=QuantScheme.W8A8,
            execution=execution,
            act_calibration_method="absmax",
            exclude_modules=exclude_modules,
        )

    @classmethod
    def fp8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> QuantRecipe:
        """FP8 (E4M3FN) weights and activations recipe."""
        return cls(
            scheme=QuantScheme.FP8,
            execution=execution,
            act_calibration_method="absmax",
            exclude_modules=exclude_modules,
        )

    @classmethod
    def w4a8(
        cls,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
        exclude_modules: tuple[str, ...] = (),
    ) -> QuantRecipe:
        """INT4 weights with INT8 activations (W4A8) recipe."""
        return cls(
            scheme=QuantScheme.W4A8,
            execution=execution,
            act_calibration_method="absmax",
            exclude_modules=exclude_modules,
        )

    @classmethod
    def wedetect_safe(
        cls,
        scheme: QuantScheme = QuantScheme.W8A8,
        *,
        execution: QuantExecution = QuantExecution.AUTO,
    ) -> QuantRecipe:
        """WeDetect-safe recipe keeping stem, contrastive heads, and final 1x1 heads in FP.

        Excludes ``downsample_layers/0``, ``upsample``/``upsample_transpose``,
        ``cls_contrasts``, ``logit_scale``, ``reg_preds/*/conv2``, ``cls_preds/*/conv2``,
        and ``out_proj`` while quantizing the backbone, neck, and hidden head layers.
        """
        act_cal = None if scheme is QuantScheme.INT8 else "absmax"
        return cls(
            scheme=scheme,
            execution=execution,
            act_calibration_method=act_cal,
            exclude_modules=WEDETECT_SAFE_EXCLUDE_MODULES,
        )


@dataclass(frozen=True, slots=True)
class QuantizationEvalReport:
    """Quality comparison between a full-precision WeDetect model and its quantized variant.

    Attributes:
        num_samples: Total number of evaluated images across all batches.
        score_mae: Mean absolute error on predicted probabilities/scores.
        score_max_abs_diff: Maximum absolute difference on predicted probabilities/scores.
        bbox_mae: Mean absolute error on decoded bounding boxes (in pixels).
        bbox_max_abs_diff: Maximum absolute difference on decoded bounding boxes.
        embed_cosine_similarity: Mean cosine similarity on region embeddings (when available).
    """

    num_samples: int
    score_mae: float
    score_max_abs_diff: float
    bbox_mae: float
    bbox_max_abs_diff: float
    embed_cosine_similarity: float | None = None


def _detect_platform(sample_input: jax.Array) -> str:
    device = getattr(sample_input, "device", None)
    platform = getattr(device, "platform", None)
    if isinstance(platform, str):
        return platform.lower()
    return jax.devices()[0].platform.lower()


def _with_quant_exclusions(
    main_rule: qwix.QuantizationRule,
    exclude_modules: tuple[str, ...],
    *,
    include_conv_transpose_guard: bool = False,
    include_gpu_fp8_depthwise_guard: bool = False,
) -> list[qwix.QuantizationRule]:
    """Prepend no-op ``QuantizationRule`` entries ahead of ``main_rule`` (first-match lookup)."""
    patterns = list(exclude_modules)
    if include_conv_transpose_guard:
        for guard in _CONV_TRANSPOSE_EXCLUDE_MODULES:
            if guard not in patterns:
                patterns.append(guard)
    if include_gpu_fp8_depthwise_guard:
        for guard in _GPU_FP8_DEPTHWISE_EXCLUDE_MODULES:
            if guard not in patterns:
                patterns.append(guard)
    return [*(qwix.QuantizationRule(module_path=p) for p in patterns), main_rule]


def _with_qt_exclusions(
    main_rule: qwix.QtRule,
    exclude_modules: tuple[str, ...],
    *,
    include_gpu_fp8_depthwise_guard: bool = False,
) -> list[qwix.QtRule]:
    """Prepend no-op ``QtRule`` entries ahead of ``main_rule`` (first-match lookup)."""
    patterns = list(exclude_modules)
    if include_gpu_fp8_depthwise_guard:
        for guard in _GPU_FP8_DEPTHWISE_EXCLUDE_MODULES:
            if guard not in patterns:
                patterns.append(guard)
    return [*(qwix.QtRule(module_path=p) for p in patterns), main_rule]


def _build_ptq_provider(
    recipe: QuantRecipe,
    platform: str,
    *,
    sample_input_hw: tuple[int, int] | None = None,
) -> qwix.QuantizationProvider:
    if recipe.scheme is QuantScheme.FP8:
        is_gpu = platform in {"gpu", "cuda"}
        small_spatial_gpu = (
            is_gpu
            and sample_input_hw is not None
            and min(sample_input_hw) < _GPU_FP8_MIN_SPATIAL_SIZE
        )
        if small_spatial_gpu and recipe.execution is QuantExecution.INTEGER:
            msg = (
                f"FP8 with execution='integer' on GPU requires input spatial size >= "
                f"{_GPU_FP8_MIN_SPATIAL_SIZE} (got {sample_input_hw}) so stride-32 C5 "
                "convolutions avoid XLA's rhs_reversal=1x1 canonicalization unsupported by "
                "cuDNN FP8 convForwardGraph. Use execution='auto' or larger inputs."
            )
            raise UnsupportedQuantizationError(msg)
        # When GPU input spatial size < 96, restrict FP8 to ``dot_general`` (ConvNeXt pwconv
        # GEMMs & linear layers) to avoid unsupported cuDNN FP8 ``rhs_reversal=1x1`` convs.
        fp8_op_names: tuple[str, ...] = ("dot_general",) if small_spatial_gpu else ()
        if recipe.execution is QuantExecution.SIMULATED:
            return qwix.QtProvider(
                _with_qt_exclusions(
                    qwix.QtRule(
                        module_path=recipe.module_path,
                        op_names=fp8_op_names,
                        weight_qtype=jnp.float8_e4m3fn,
                        act_qtype=jnp.float8_e4m3fn,
                        weight_calibration_method=recipe.weight_calibration_method,
                        act_calibration_method=recipe.act_calibration_method,
                    ),
                    recipe.exclude_modules,
                    include_gpu_fp8_depthwise_guard=is_gpu,
                )
            )
        return qwix.PtqProvider(
            _with_quant_exclusions(
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    op_names=fp8_op_names,
                    weight_qtype=jnp.float8_e4m3fn,
                    act_qtype=jnp.float8_e4m3fn,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                ),
                recipe.exclude_modules,
                include_conv_transpose_guard=True,
                include_gpu_fp8_depthwise_guard=is_gpu,
            )
        )

    if recipe.scheme is QuantScheme.INT8:
        if recipe.execution is QuantExecution.INTEGER:
            msg = (
                "INT8 weight-only quantization with execution='integer' is unsupported for "
                "convolutional models in Qwix PtqProvider (conv_general_dilated requires matching "
                "weight_qtype and act_qtype). Use execution='auto' or execution='simulated'."
            )
            raise UnsupportedQuantizationError(msg)
        return qwix.QtProvider(
            _with_qt_exclusions(
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                ),
                recipe.exclude_modules,
            )
        )

    if recipe.scheme is QuantScheme.W4A8:
        if recipe.execution is QuantExecution.INTEGER:
            msg = (
                "W4A8 quantization with execution='integer' is unsupported for convolutional "
                "models in Qwix PtqProvider (conv_general_dilated requires matching operand "
                "dtypes). Use execution='auto' or execution='simulated'."
            )
            raise UnsupportedQuantizationError(msg)
        # OdmlQatProvider fake-quantizes mixed INT4 weights + INT8 activations across both
        # convolutions and linear layers (strict=False permits parameter-derived retrieval
        # constants in WeDetectUniOutput).
        return qwix.OdmlQatProvider(
            _with_quant_exclusions(
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int4,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                ),
                recipe.exclude_modules,
                include_conv_transpose_guard=True,
            ),
            strict=False,
        )

    # QuantScheme.W8A8
    int8_rules = _with_quant_exclusions(
        qwix.QuantizationRule(
            module_path=recipe.module_path,
            weight_qtype=jnp.int8,
            act_qtype=jnp.int8,
            weight_calibration_method=recipe.weight_calibration_method,
            act_calibration_method=recipe.act_calibration_method,
        ),
        recipe.exclude_modules,
        include_conv_transpose_guard=True,
    )
    if recipe.execution is QuantExecution.SIMULATED:
        return qwix.OdmlQatProvider(int8_rules, strict=False)

    if platform in {"gpu", "cuda"}:
        if recipe.execution is QuantExecution.INTEGER:
            msg = (
                "W8A8 with execution='integer' cannot be lowered to cuDNN integer convolutions "
                "on GPU when input channels are not multiples of 4. Use execution='auto' or "
                "execution='simulated' on GPU, or run integer PTQ on CPU."
            )
            raise UnsupportedQuantizationError(msg)
        return qwix.OdmlQatProvider(int8_rules, strict=False)

    return qwix.PtqProvider(int8_rules)


def _build_qat_provider(
    recipe: QuantRecipe,
    platform: str = "cpu",
    *,
    sample_input_hw: tuple[int, int] | None = None,
) -> qwix.QuantizationProvider:
    if recipe.scheme is QuantScheme.W8A8:
        return qwix.OdmlQatProvider(
            _with_quant_exclusions(
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                ),
                recipe.exclude_modules,
                include_conv_transpose_guard=True,
            ),
            strict=False,
        )
    if recipe.scheme is QuantScheme.INT8:
        return qwix.QtProvider(
            _with_qt_exclusions(
                qwix.QtRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                ),
                recipe.exclude_modules,
            )
        )
    if recipe.scheme is QuantScheme.W4A8:
        return qwix.OdmlQatProvider(
            _with_quant_exclusions(
                qwix.QuantizationRule(
                    module_path=recipe.module_path,
                    weight_qtype=jnp.int4,
                    act_qtype=jnp.int8,
                    weight_calibration_method=recipe.weight_calibration_method,
                    act_calibration_method=recipe.act_calibration_method,
                ),
                recipe.exclude_modules,
                include_conv_transpose_guard=True,
            ),
            strict=False,
        )
    is_gpu = platform in {"gpu", "cuda"}
    small_spatial_gpu = (
        is_gpu and sample_input_hw is not None and min(sample_input_hw) < _GPU_FP8_MIN_SPATIAL_SIZE
    )
    return qwix.QtProvider(
        _with_qt_exclusions(
            qwix.QtRule(
                module_path=recipe.module_path,
                op_names=("dot_general",) if small_spatial_gpu else (),
                weight_qtype=jnp.float8_e4m3fn,
                act_qtype=jnp.float8_e4m3fn,
                weight_calibration_method=recipe.weight_calibration_method,
                act_calibration_method=recipe.act_calibration_method,
            ),
            recipe.exclude_modules,
            include_gpu_fp8_depthwise_guard=is_gpu,
        )
    )


def _forward_model(
    model: nnx.Module,
    images: jax.Array,
    text_embeddings: jax.Array | None = None,
) -> Any:
    if isinstance(model, WeDetect):
        return model.forward_vision(images, text_embeddings, train=False)
    if isinstance(model, WeDetectUni):
        return model(images, train=False)
    if text_embeddings is not None:
        return cast("Any", model)(images, text_embeddings)
    return cast("Any", model)(images)


def _init_qwix_nnx_model[M: nnx.Module](
    cloned: M,
    provider: qwix.QuantizationProvider,
    trace_args: tuple[Any, ...],
) -> M:
    """Wrap and initialize a Qwix NNX model using a single JIT pass instead of eager ops.

    Qwix's default ``quantize_nnx_model`` runs the initialization pass eagerly, which
    triggers 100+ separate single-op XLA GPU compilations on WeDetect models. Skipping
    eager init and executing one ``@nnx.jit`` pass matches Qwix's exact state contract
    (``disable_quant_stats_update=True`` during init, then ``False``) while compiling once.
    """
    q_model = cast(
        "M",
        qwix.quantize_model(cloned, provider, *trace_args, skip_nnx_init=True),
    )
    q_model.set_attributes(disable_quant_stats_update=True)

    @nnx.jit
    def _jit_init(m: nnx.Module, *args: Any) -> Any:
        return cast("Any", m)(*args)

    jax.block_until_ready(_jit_init(q_model, *trace_args))
    q_model.set_attributes(disable_quant_stats_update=False)
    return q_model


def quantize_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe,
    sample_input: jax.Array,
    *,
    sample_text_embeddings: jax.Array | None = None,
    calibration_inputs: Sequence[jax.Array] = (),
) -> M:
    """Apply non-intrusive post-training quantization to a WeDetect NNX model via Qwix.

    The source ``model`` is cloned prior to quantization so its state remains unmodified.
    When ``calibration_inputs`` is provided, calibration forward passes run across all
    batches and ``quant_stats`` updates are frozen afterward for deterministic inference.

    Args:
        model: Source Flax NNX module (e.g. :class:`WeDetect` or :class:`WeDetectUni`).
        recipe: Frozen :class:`QuantRecipe` selecting scheme, backend execution, and exclusions.
        sample_input: Representative input image tensor ``(B, H, W, 3)`` for tracing.
        sample_text_embeddings: Optional class embeddings ``(K, D)`` required when tracing
            an open-vocabulary (non-reparameterized) :class:`WeDetect` model.
        calibration_inputs: Optional sequence of representative image batches for activation
            range calibration.

    Returns:
        New quantized NNX module ready for inference.

    Raises:
        UnsupportedQuantizationError: If ``recipe.execution`` requests native kernels
            unavailable on the active accelerator.
    """
    platform = _detect_platform(sample_input)
    sample_hw = (sample_input.shape[1], sample_input.shape[2]) if sample_input.ndim == 4 else None
    provider = _build_ptq_provider(recipe, platform, sample_input_hw=sample_hw)
    cloned = nnx.clone(model)
    trace_args: tuple[Any, ...] = (
        (sample_input, sample_text_embeddings)
        if sample_text_embeddings is not None
        else (sample_input,)
    )
    q_model = _init_qwix_nnx_model(cloned, provider, trace_args)

    if calibration_inputs:
        if sample_text_embeddings is not None:

            @nnx.jit
            def _calibrate_ov(m: nnx.Module, x: jax.Array, txt: jax.Array) -> Any:
                return _forward_model(m, x, txt)

            for cal_x in calibration_inputs:
                jax.block_until_ready(_calibrate_ov(q_model, cal_x, sample_text_embeddings))
        else:

            @nnx.jit
            def _calibrate(m: nnx.Module, x: jax.Array) -> Any:
                return _forward_model(m, x, None)

            for cal_x in calibration_inputs:
                jax.block_until_ready(_calibrate(q_model, cal_x))
        q_model.set_attributes(disable_quant_stats_update=True)

    return q_model


def qat_model[M: nnx.Module](
    model: M,
    recipe: QuantRecipe,
    sample_input: jax.Array,
    *,
    sample_text_embeddings: jax.Array | None = None,
) -> M:
    """Wrap an NNX model for Quantization-Aware Training (QAT) with straight-through gradients.

    The input ``model`` is cloned prior to wrapping so its parameters and state remain unmodified.

    Args:
        model: Source Flax NNX module.
        recipe: Frozen :class:`QuantRecipe` selecting quantization format and exclusions.
        sample_input: Representative input image tensor ``(B, H, W, 3)``.
        sample_text_embeddings: Optional class embeddings ``(K, D)`` for open-vocab models.

    Returns:
        New QAT-enabled NNX module suitable for gradient-based fine-tuning.
    """
    platform = _detect_platform(sample_input)
    sample_hw = (sample_input.shape[1], sample_input.shape[2]) if sample_input.ndim == 4 else None
    provider = _build_qat_provider(recipe, platform, sample_input_hw=sample_hw)
    cloned = nnx.clone(model)
    trace_args: tuple[Any, ...] = (
        (sample_input, sample_text_embeddings)
        if sample_text_embeddings is not None
        else (sample_input,)
    )
    return _init_qwix_nnx_model(cloned, provider, trace_args)


def evaluate_quantization_quality(
    fp_model: nnx.Module,
    q_model: nnx.Module,
    eval_inputs: Sequence[jax.Array],
    *,
    text_embeddings: jax.Array | None = None,
) -> QuantizationEvalReport:
    """Compare full-precision and quantized model outputs across evaluation batches.

    Measures score MAE / max abs diff, bounding-box MAE / max abs diff, and (when region
    embeddings are emitted, e.g. :class:`WeDetectUni`) mean cosine similarity of embeddings.

    Args:
        fp_model: Reference full-precision Flax NNX model.
        q_model: Quantized Flax NNX model.
        eval_inputs: Non-empty sequence of NHWC input batches ``(B, H, W, 3)``.
        text_embeddings: Optional class embeddings ``(K, D)`` for open-vocab :class:`WeDetect`.

    Returns:
        :class:`QuantizationEvalReport`.

    Raises:
        ValueError: If ``eval_inputs`` is empty or output shapes mismatch.
    """
    if not eval_inputs:
        msg = "eval_inputs must contain at least one input array."
        raise ValueError(msg)

    def _make_eval_fn(m: nnx.Module) -> Any:
        # Clone module wrapper (shares underlying array buffers) and freeze Qwix QuantStat
        # updates so uncalibrated OdmlQatProvider models remain pure inside ``@jax.jit``.
        eval_mod = nnx.clone(m)
        eval_mod.set_attributes(disable_quant_stats_update=True, raise_if_not_found=False)
        graphdef, state = nnx.split(eval_mod)

        @jax.jit
        def _eval_step(
            x: jax.Array,
            txt: jax.Array | None,
        ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
            merged = nnx.merge(graphdef, state)
            out = _forward_model(merged, x, txt)
            if isinstance(out, (WeDetectOutput, WeDetectUniOutput)):
                return (
                    out.scores.astype(jnp.float32),
                    out.bboxes.astype(jnp.float32),
                    out.cls_embeds.astype(jnp.float32) if out.cls_embeds is not None else None,
                )
            arr = jnp.asarray(out, dtype=jnp.float32)
            return arr, jnp.zeros((arr.shape[0], 1, 4), dtype=jnp.float32), None

        return _eval_step

    fp_eval_step = _make_eval_fn(fp_model)
    q_eval_step = _make_eval_fn(q_model)

    total_samples = 0
    score_abs_sum = 0.0
    score_elems = 0
    score_max = 0.0
    bbox_abs_sum = 0.0
    bbox_elems = 0
    bbox_max = 0.0
    cos_sum = 0.0
    cos_count = 0

    for x in eval_inputs:
        fp_scores_j, fp_boxes_j, fp_emb_j = fp_eval_step(x, text_embeddings)
        q_scores_j, q_boxes_j, q_emb_j = q_eval_step(x, text_embeddings)

        fp_scores = np.asarray(fp_scores_j, dtype=np.float32)
        q_scores = np.asarray(q_scores_j, dtype=np.float32)
        fp_boxes = np.asarray(fp_boxes_j, dtype=np.float32)
        q_boxes = np.asarray(q_boxes_j, dtype=np.float32)

        if fp_scores.shape != q_scores.shape or fp_boxes.shape != q_boxes.shape:
            msg = (
                f"Output shape mismatch between fp_model ({fp_scores.shape}, {fp_boxes.shape}) "
                f"and q_model ({q_scores.shape}, {q_boxes.shape})."
            )
            raise ValueError(msg)

        s_diff = np.abs(fp_scores - q_scores)
        b_diff = np.abs(fp_boxes - q_boxes)
        score_abs_sum += float(np.sum(s_diff, dtype=np.float64))
        score_elems += s_diff.size
        score_max = max(score_max, float(np.max(s_diff)) if s_diff.size > 0 else 0.0)

        bbox_abs_sum += float(np.sum(b_diff, dtype=np.float64))
        bbox_elems += b_diff.size
        bbox_max = max(bbox_max, float(np.max(b_diff)) if b_diff.size > 0 else 0.0)

        if fp_emb_j is not None and q_emb_j is not None:
            fp_emb = np.asarray(fp_emb_j, dtype=np.float32)
            q_emb = np.asarray(q_emb_j, dtype=np.float32)
            fp_norm = np.linalg.norm(fp_emb, axis=-1, keepdims=True)
            q_norm = np.linalg.norm(q_emb, axis=-1, keepdims=True)
            cos = np.sum(
                (fp_emb / np.maximum(fp_norm, 1e-12)) * (q_emb / np.maximum(q_norm, 1e-12)),
                axis=-1,
            )
            cos_sum += float(np.sum(cos, dtype=np.float64))
            cos_count += cos.size

        total_samples += x.shape[0] if x.ndim > 0 else 1

    return QuantizationEvalReport(
        num_samples=total_samples,
        score_mae=score_abs_sum / float(score_elems) if score_elems > 0 else 0.0,
        score_max_abs_diff=score_max,
        bbox_mae=bbox_abs_sum / float(bbox_elems) if bbox_elems > 0 else 0.0,
        bbox_max_abs_diff=bbox_max,
        embed_cosine_similarity=cos_sum / float(cos_count) if cos_count > 0 else None,
    )


__all__ = [
    "WEDETECT_SAFE_EXCLUDE_MODULES",
    "QuantExecution",
    "QuantRecipe",
    "QuantScheme",
    "QuantizationEvalReport",
    "UnsupportedQuantizationError",
    "evaluate_quantization_quality",
    "qat_model",
    "quantize_model",
]
