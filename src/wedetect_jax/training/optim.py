"""Optimizers, LR schedules, parameter group routing, LoRA, and QAT helpers for WeDetect & Ref.

Faithfully implements:
  1. ``YOLOWv5OptimizerConstructor``: AdamW ``lr=2e-5``, batch-size-scaled ``weight_decay``
     (base 64), ``text_model`` ``0.01x`` LR, ``logit_scale`` ``0.0`` WD, ``clip_by_global_norm(10.0)``,
     multiplicative dual-``LinearLR`` (1000-step warmup x full-run linear decay to ``0.001``),
     and all 4 WeDetect modes (OV Full, OV Mask-Refine, Closed-Set, WeDetect-Uni 3 freeze tiers).
  2. ``WeDetect-Ref`` Stage 1 / Stage 2 / Stage 3 SFT optimizers: Stage 1 (RoI/FPN/Projectors
     ``lr=1e-3``), Stage 2 (LLM + Grounding ``lr=1e-5``, freeze visual), Stage 3 (``out_proj``
     ``10x`` ``lr=1e-4`` + LLM/Grounding ``lr=1e-5``, ``clip_by_global_norm(5.0)``,
     ``optax.MultiSteps`` gradient accumulation, optional ``nnx.LoRALinear``, and Qwix ODML QAT).
"""

from typing import Any, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
import qwix

from wedetect_jax.models.qwen3_vl_ref import WeDetectRefModel
from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower

WeDetectTrainMode = Literal[
    "ov_full",
    "ov_mask_refine",
    "closed_set",
    "uni_prompt",
    "uni_prompt_head",
    "uni_prompt_head_neck",
]

_REF_GROUNDING_PREFIXES: tuple[str, ...] = (
    "second_scale_conv",
    "first_scale_conv1",
    "first_scale_norm",
    "first_scale_conv2",
    "merge",
    "image_pos_projector",
    "object_vision_projector",
    "object_pos_projector",
)


class WeDetectTrainPair(nnx.Module):
    """Unified NNX container holding vision/proposal tower and optional XLM-RoBERTa text tower."""

    def __init__(
        self,
        vision: WeDetectVisionTower | WeDetectProposalTower,
        text: XLMRobertaTextTower | None = None,
    ):
        self.vision = vision
        self.text = text


def scale_wedetect_weight_decay(
    weight_decay: float,
    global_batch_size: int,
    base_total_batch_size: int = 64,
) -> float:
    """Scale ``weight_decay`` identically to ``YOLOWv5OptimizerConstructor.__call__``."""
    gbs = max(global_batch_size, 1)
    accumulate = max(round(base_total_batch_size / gbs), 1)
    scale_factor = (gbs * accumulate) / float(base_total_batch_size)
    return float(weight_decay * scale_factor)


def make_wedetect_dual_linear_schedule(
    base_lr: float,
    total_steps: int,
    warmup_steps: int = 1000,
    start_factor: float = 0.001,
    end_factor: float = 0.001,
) -> optax.Schedule:
    """Multiplicative dual ``LinearLR`` schedule (1000-step warmup x full-run linear decay)."""
    tot = max(total_steps, 1)
    warm = max(warmup_steps, 0)

    def _schedule(step: Any) -> jax.Array:
        s = jnp.asarray(step, dtype=jnp.float32)
        if warm > 0:
            warm_progress = jnp.minimum(s / float(warm), 1.0)
            warm_mult = start_factor + (1.0 - start_factor) * warm_progress
            warm_mult = jnp.where(s < float(warm), warm_mult, 1.0)
        else:
            warm_mult = jnp.asarray(1.0, dtype=jnp.float32)
        decay_progress = jnp.minimum(s / float(tot), 1.0)
        decay_mult = 1.0 + (end_factor - 1.0) * decay_progress
        return jnp.asarray(base_lr, dtype=jnp.float32) * warm_mult * decay_mult

    return _schedule


def get_wedetect_freeze_flags(mode: WeDetectTrainMode) -> dict[str, bool]:
    """Return ``forward_train`` BatchNorm & gradient freeze flags for a WeDetect training mode."""
    if mode in ("ov_full", "ov_mask_refine", "closed_set"):
        return {
            "freeze_backbone": False,
            "freeze_neck": False,
            "freeze_head": False,
            "freeze_prompt": False,
        }
    if mode == "uni_prompt":
        return {
            "freeze_backbone": True,
            "freeze_neck": True,
            "freeze_head": True,
            "freeze_prompt": False,
        }
    if mode == "uni_prompt_head":
        return {
            "freeze_backbone": True,
            "freeze_neck": True,
            "freeze_head": False,
            "freeze_prompt": False,
        }
    if mode == "uni_prompt_head_neck":
        return {
            "freeze_backbone": True,
            "freeze_neck": False,
            "freeze_head": False,
            "freeze_prompt": False,
        }
    raise ValueError(f"Unknown WeDetectTrainMode: {mode!r}")


def _classify_wedetect_param(
    path: tuple[Any, ...],
    freeze_flags: dict[str, bool],
    freeze_text: bool,
) -> str:
    strs = tuple(str(p) for p in path)
    key = ".".join(strs)

    if strs[0] == "text":
        if freeze_text:
            return "frozen"
        return "text_decay"

    # strs[0] == "vision"
    sub = strs[1] if len(strs) > 1 else ""
    if sub == "backbone" and freeze_flags["freeze_backbone"]:
        return "frozen"
    if sub == "neck" and freeze_flags["freeze_neck"]:
        return "frozen"
    if sub == "bbox_head" and freeze_flags["freeze_head"]:
        return "frozen"
    if sub in ("embeddings", "adapter", "mlp_adapter") and freeze_flags["freeze_prompt"]:
        return "frozen"

    if "logit_scale" in key:
        return "vision_no_decay"
    return "vision_decay"


def _resolve_safe_adamw_kwargs(
    trainable_leaves: list[Any],
    default_eps: float = 1e-8,
) -> dict[str, Any]:
    """Return ``mu_dtype=float32`` and non-subnormal ``eps`` when any trainable leaf is ``float16``.

    In Optax 0.2.9, ``scale_by_adam`` allocates second-moment state ``nu`` in the parameter dtype
    and rejects subnormal ``eps`` values (``1e-8 < float16 tiny = 6.104e-5``) at trace time.
    """
    has_fp16 = any(jnp.asarray(leaf).dtype == jnp.float16 for leaf in trainable_leaves)
    safe_eps = max(float(default_eps), 1e-4) if has_fp16 else float(default_eps)
    return {"eps": safe_eps, "mu_dtype": jnp.float32}


def build_wedetect_optimizer(
    train_pair: WeDetectTrainPair,
    *,
    mode: WeDetectTrainMode = "ov_full",
    base_lr: float = 2e-5,
    weight_decay: float = 0.05,
    global_batch_size: int = 32,
    base_total_batch_size: int = 64,
    total_steps: int = 10000,
    warmup_steps: int = 1000,
    max_grad_norm: float = 10.0,
    text_lr_mult: float = 0.01,
    freeze_text: bool = False,
) -> tuple[nnx.Optimizer, dict[str, bool], optax.Schedule]:
    """Construct ``nnx.Optimizer`` matching ``YOLOWv5OptimizerConstructor`` for any WeDetect mode."""
    freeze_flags = get_wedetect_freeze_flags(mode)
    scaled_wd = scale_wedetect_weight_decay(weight_decay, global_batch_size, base_total_batch_size)
    lr_sched = make_wedetect_dual_linear_schedule(
        base_lr=base_lr, total_steps=total_steps, warmup_steps=warmup_steps
    )

    def text_sched(s: Any) -> Any:
        return lr_sched(s) * float(text_lr_mult)

    def _build_wd_mask(params_state: Any) -> Any:
        flat_mask = [
            (path, "logit_scale" not in ".".join(str(p) for p in path))
            for path, _ in nnx.to_flat_state(params_state)
        ]
        return nnx.from_flat_state(flat_mask)

    flat_params = list(nnx.to_flat_state(nnx.state(train_pair, nnx.Param)))
    param_labels = [
        _classify_wedetect_param(path, freeze_flags, freeze_text) for path, _ in flat_params
    ]
    trainable_leaves = [
        leaf for (_, leaf), lbl in zip(flat_params, param_labels, strict=True) if lbl != "frozen"
    ]
    adamw_kw = _resolve_safe_adamw_kwargs(trainable_leaves, default_eps=1e-8)
    has_frozen = "frozen" in param_labels
    has_text = "text_decay" in param_labels

    vision_adamw = optax.adamw(
        learning_rate=lr_sched,
        b1=0.9,
        b2=0.999,
        weight_decay=scaled_wd,
        mask=_build_wd_mask,
        **adamw_kw,
    )

    # Avoid unnecessary multi_transform layers so XLA fuses a single optimizer update loop on TPU.
    if not has_frozen and not has_text:
        tx = optax.chain(optax.clip_by_global_norm(max_grad_norm), vision_adamw)
    else:
        transforms: dict[Any, Any] = {"vision": vision_adamw}
        if has_text:
            transforms["text"] = optax.adamw(
                learning_rate=text_sched,
                b1=0.9,
                b2=0.999,
                weight_decay=scaled_wd,
                **adamw_kw,
            )
        if has_frozen:
            transforms["frozen"] = optax.set_to_zero()

        def _group_label(path: tuple[Any, ...]) -> str:
            lbl = _classify_wedetect_param(path, freeze_flags, freeze_text)
            if lbl in ("vision_decay", "vision_no_decay"):
                return "vision"
            if lbl == "text_decay":
                return "text"
            return "frozen"

        def _map_labels(params_state: Any) -> Any:
            return nnx.from_flat_state(
                [(path, _group_label(path)) for path, _ in nnx.to_flat_state(params_state)]
            )

        steps: list[optax.GradientTransformation] = []
        if has_frozen:

            def _map_frozen_mask(params_state: Any) -> Any:
                return nnx.from_flat_state(
                    [
                        (path, "frozen" if _group_label(path) == "frozen" else "trainable")
                        for path, _ in nnx.to_flat_state(params_state)
                    ]
                )

            steps.append(
                optax.multi_transform(
                    {"frozen": optax.set_to_zero(), "trainable": optax.identity()}, _map_frozen_mask
                )
            )
        steps.append(optax.clip_by_global_norm(max_grad_norm))
        steps.append(optax.multi_transform(transforms, _map_labels))
        tx = optax.chain(*steps)

    optimizer = nnx.Optimizer(train_pair, tx, wrt=nnx.Param)
    return optimizer, freeze_flags, lr_sched


# --------------------------------------------------------------------------- #
#  WeDetect-Ref Stage 1, Stage 2, Stage 3 Optimizer, LoRA, & ODML QAT         #
# --------------------------------------------------------------------------- #
def apply_ref_lora(
    model: WeDetectRefModel,
    *,
    lora_rank: int = 16,
    rngs: nnx.Rngs | None = None,
) -> int:
    """Wrap ``WeDetectRefModel`` LLM decoder linear layers in ``nnx.LoRALinear`` adapters."""
    lora_rngs = nnx.Rngs(0) if rngs is None else rngs
    replaced = 0
    target_attrs = (
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "down_proj",
    )
    for layer in model.layers:
        for attr in target_attrs:
            lin = getattr(layer, attr, None)
            if isinstance(lin, nnx.Linear):
                in_f, out_f = lin.kernel[...].shape
                w_dtype = lin.kernel[...].dtype
                lora_mod = nnx.LoRALinear(
                    in_f,
                    out_f,
                    use_bias=lin.bias is not None,
                    dtype=w_dtype,
                    param_dtype=w_dtype,
                    lora_rank=lora_rank,
                    lora_dtype=w_dtype,
                    lora_param_dtype=jnp.float32,
                    rngs=lora_rngs,
                )
                lora_mod.kernel[...] = lin.kernel[...]
                if lin.bias is not None and lora_mod.bias is not None:
                    lora_mod.bias[...] = lin.bias[...]
                setattr(layer, attr, lora_mod)
                replaced += 1
    return replaced


def make_ref_warmup_linear_schedule(
    base_lr: float,
    total_steps: int,
    warmup_ratio: float = 0.05,
) -> optax.Schedule:
    """HuggingFace Trainer default ``linear`` schedule with ``warmup_ratio``."""
    tot = max(total_steps, 1)
    warm = max(round(tot * warmup_ratio), 1) if warmup_ratio > 0.0 and tot > 1 else 0
    if warm == 0:
        return optax.linear_schedule(init_value=base_lr, end_value=0.0, transition_steps=tot)
    return optax.join_schedules(
        schedules=[
            optax.linear_schedule(init_value=0.0, end_value=base_lr, transition_steps=warm),
            optax.linear_schedule(
                init_value=base_lr, end_value=0.0, transition_steps=max(tot - warm, 1)
            ),
        ],
        boundaries=[warm],
    )


def _classify_ref_param(
    path: tuple[Any, ...],
    leaf: Any,
    *,
    stage: Literal[1, 2, 3],
    freeze_vision: bool,
    lora_only: bool,
) -> str:
    strs = tuple(str(p) for p in path)
    top = strs[0] if strs else ""
    key = ".".join(strs)
    arr = jnp.asarray(leaf)
    is_no_decay = (
        arr.ndim <= 1
        or key.endswith((".bias", "norm.weight", "norm.scale", "layernorm.weight"))
        or "norm" in strs
    )

    if stage == 1:
        # Stage 1: train ONLY multi-scale FPN upsamplers & RoI/pos projectors (freeze ViT & LLM)
        if top in _REF_GROUNDING_PREFIXES:
            return "main_no_decay" if is_no_decay else "main_decay"
        return "frozen"

    if top == "visual":
        if freeze_vision:
            return "frozen"
        return "vis_no_decay" if is_no_decay else "vis_decay"

    if stage == 2:
        if top == "out_proj":
            return "frozen"
        if lora_only and top == "layers":
            if any(s in ("lora_a", "lora_b") for s in strs):
                return "main_no_decay"
            return "frozen"
        return "main_no_decay" if is_no_decay else "main_decay"

    # Stage 3: Referring SFT (out_proj gets 10x LR, optional LoRA or full LLM + Grounding)
    if top == "out_proj":
        return "head_no_decay" if is_no_decay else "head_decay"
    if top == "lm_head":
        return "frozen"
    if lora_only and top == "layers":
        if any(s in ("lora_a", "lora_b") for s in strs):
            return "main_no_decay"
        return "frozen"
    return "main_no_decay" if is_no_decay else "main_decay"


def build_ref_optimizer(
    model: WeDetectRefModel,
    *,
    stage: Literal[1, 2, 3] = 3,
    base_lr: float | None = None,
    weight_decay: float = 0.0,
    total_steps: int = 10000,
    warmup_ratio: float = 0.05,
    max_grad_norm: float = 5.0,
    grad_accum_steps: int = 1,
    freeze_vision: bool = True,
    use_lora: bool = False,
    lora_rank: int = 16,
    rngs: nnx.Rngs | None = None,
) -> tuple[nnx.Optimizer, optax.Schedule]:
    """Construct ``nnx.Optimizer`` for ``WeDetect-Ref`` Stage 1, Stage 2, or Stage 3 SFT."""
    if use_lora and stage in (2, 3):
        apply_ref_lora(model, lora_rank=lora_rank, rngs=rngs)

    resolved_lr = (1e-3 if stage == 1 else 1e-5) if base_lr is None else float(base_lr)
    opt_steps = max(total_steps // max(grad_accum_steps, 1), 1)
    lr_sched = make_ref_warmup_linear_schedule(
        base_lr=resolved_lr, total_steps=opt_steps, warmup_ratio=warmup_ratio
    )

    def head_sched(s: Any) -> Any:
        return lr_sched(s) * 10.0

    def vis_sched(s: Any) -> Any:
        return lr_sched(s) * 0.1

    wrt_filter = (nnx.Param, nnx.LoRAParam) if use_lora else nnx.Param
    flat_ref_params = list(nnx.to_flat_state(nnx.state(model, wrt_filter)))
    trainable_ref_leaves = [
        leaf
        for path, leaf in flat_ref_params
        if _classify_ref_param(
            path,
            leaf,
            stage=stage,
            freeze_vision=freeze_vision,
            lora_only=use_lora,
        )
        != "frozen"
    ]
    adamw_kw = _resolve_safe_adamw_kwargs(trainable_ref_leaves, default_eps=1e-8)

    transforms: dict[Any, Any] = {
        "main_decay": optax.adamw(learning_rate=lr_sched, weight_decay=weight_decay, **adamw_kw),
        "main_no_decay": optax.adamw(learning_rate=lr_sched, weight_decay=0.0, **adamw_kw),
        "head_decay": optax.adamw(learning_rate=head_sched, weight_decay=weight_decay, **adamw_kw),
        "head_no_decay": optax.adamw(learning_rate=head_sched, weight_decay=0.0, **adamw_kw),
        "vis_decay": optax.adamw(learning_rate=vis_sched, weight_decay=weight_decay, **adamw_kw),
        "vis_no_decay": optax.adamw(learning_rate=vis_sched, weight_decay=0.0, **adamw_kw),
        "frozen": optax.set_to_zero(),
    }

    def _map_labels(params_state: Any) -> Any:
        flat_labels = [
            (
                path,
                _classify_ref_param(
                    path,
                    leaf,
                    stage=stage,
                    freeze_vision=freeze_vision,
                    lora_only=use_lora,
                ),
            )
            for path, leaf in nnx.to_flat_state(params_state)
        ]
        return nnx.from_flat_state(flat_labels)

    def _map_frozen_mask(params_state: Any) -> Any:
        flat_labels = [
            (
                path,
                "frozen"
                if _classify_ref_param(
                    path,
                    leaf,
                    stage=stage,
                    freeze_vision=freeze_vision,
                    lora_only=use_lora,
                )
                == "frozen"
                else "trainable",
            )
            for path, leaf in nnx.to_flat_state(params_state)
        ]
        return nnx.from_flat_state(flat_labels)

    tx: Any = optax.chain(
        optax.multi_transform(
            {"frozen": optax.set_to_zero(), "trainable": optax.identity()}, _map_frozen_mask
        ),
        optax.clip_by_global_norm(max_grad_norm),
        optax.multi_transform(transforms, _map_labels),
    )
    if grad_accum_steps > 1:
        tx = optax.MultiSteps(tx, every_k_schedule=grad_accum_steps)

    optimizer = nnx.Optimizer(model, tx, wrt=wrt_filter)
    return optimizer, lr_sched


def prepare_odml_qat_model(
    module: nnx.Module,
    sample_args: tuple[Any, ...],
    *,
    module_path_regex: str = ".*",
    act_bits: int = 8,
) -> nnx.Module:
    """Wrap an NNX detector in Qwix ``OdmlQatProvider`` fake-quantization for Edge LiteRT QAT."""
    act_qtype = "int8" if act_bits == 8 else "int16"
    rules = [
        qwix.QuantizationRule(
            module_path=module_path_regex,
            weight_qtype="int8",
            act_qtype=act_qtype,
            act_static_scale=True,
        )
    ]
    provider = qwix.OdmlQatProvider(rules)
    return qwix.quantize_model(module, provider, *sample_args)
