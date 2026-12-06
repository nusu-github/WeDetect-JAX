"""Typed training configuration dataclasses, LR schedule configs, and YAML I/O."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from wedetect_jax.losses import DetectionLossConfig, TaskAlignedAssignerConfig
from wedetect_jax.types import Precision


class TrainingMode(StrEnum):
    """Supported WeDetect-JAX training and fine-tuning regimes."""

    OPEN_VOCAB = "open_vocab"
    CLOSED_SET = "closed_set"
    UNI_PROMPT = "uni_prompt"
    REF_STAGE3 = "ref_stage3"
    REF_GROUNDING = "ref_grounding"


class LRScheduleType(StrEnum):
    """Supported learning-rate decay schedule families."""

    LINEAR = "linear"
    COSINE = "cosine"
    CONSTANT = "constant"


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    """Learning-rate warmup and decay schedule configuration.

    Matches upstream WeDetect ``LinearLR`` warmup (``0.001 -> 1.0`` over 1000 iters)
    followed by linear or cosine decay down to ``min_lr_ratio`` (``0.001``).

    Attributes:
        schedule: Decay curve after warmup (``LINEAR``, ``COSINE``, or ``CONSTANT``).
        warmup_steps: Number of linear warmup optimizer updates.
        warmup_start_factor: Initial LR multiplier at step 0 in ``[0, 1]``.
        min_lr_ratio: Final decayed LR multiplier relative to peak LR in ``[0, 1]``.
        total_steps: Optional override for schedule length; defaults to
            ``TrainingConfig.num_steps``.
    """

    schedule: LRScheduleType = LRScheduleType.LINEAR
    warmup_steps: int = 1000
    warmup_start_factor: float = 0.001
    min_lr_ratio: float = 0.001
    total_steps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, LRScheduleType):
            object.__setattr__(self, "schedule", LRScheduleType(self.schedule))
        if self.warmup_steps < 0:
            msg = f"warmup_steps must be non-negative, got {self.warmup_steps}."
            raise ValueError(msg)
        if not (0.0 <= self.warmup_start_factor <= 1.0):
            msg = f"warmup_start_factor must be in [0, 1], got {self.warmup_start_factor}."
            raise ValueError(msg)
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            msg = f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}."
            raise ValueError(msg)
        if self.total_steps is not None and self.total_steps <= 0:
            msg = f"total_steps must be positive or None, got {self.total_steps}."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    """AdamW optimizer, gradient clipping, LR multipliers, and parameter freezing rules.

    Defaults match upstream WeDetect / WeDetect-Ref fine-tuning recipes:
    ``AdamW(weight_decay=0.05)``, global gradient norm clipping at ``10.0``,
    ``0.01x`` LR for XLM-RoBERTa ``text_model``, ``0.1x`` LR for WeDetect-Ref ``visual``,
    ``10.0x`` LR for WeDetect-Ref ``out_proj``, and zero weight decay on ``logit_scale``,
    biases, norms, and other ``<= 1D`` parameters.

    Attributes:
        lr: Base peak learning rate.
        weight_decay: Decoupled AdamW weight decay for eligible weight matrices.
        b1: Adam first-moment decay factor.
        b2: Adam second-moment decay factor.
        eps: Adam numerical stability denominator.
        grad_clip_norm: Global gradient L2 clip threshold; ``None`` disables clipping.
        text_lr_mult: LR multiplier for ``WeDetect.text_model`` parameters (``0.01``).
        vision_lr_mult: LR multiplier for ``WeDetectRef`` ``visual`` ViT parameters (``0.1``).
        out_proj_lr_mult: LR multiplier for ``WeDetectRef.out_proj`` parameters (``10.0``).
        freeze_vision: Freeze ``visual`` (WeDetect-Ref) or the full vision tower
            (``image_model``, ``neck``, ``bbox_head`` on WeDetect / WeDetect-Uni, leaving
            ``WeDetectUni.embeddings`` trainable for prompt tuning).
        freeze_text: Freeze ``text_model`` (WeDetect) or ``language_model`` (WeDetect-Ref).
        freeze_backbone: Freeze ``image_model`` (ConvNeXt on WeDetect / WeDetect-Uni) or
            ``visual`` (WeDetect-Ref).
        exclude_weight_decay_1d: Exclude ``logit_scale``, biases, norm scales, and ``<= 1D``
            parameters from decoupled weight decay.
        grad_accum_steps: Micro-batch gradient accumulation steps via ``optax.MultiSteps``
            (``1`` updates every step).
    """

    lr: float = 2e-5
    weight_decay: float = 0.05
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    grad_clip_norm: float | None = 10.0
    text_lr_mult: float = 0.01
    vision_lr_mult: float = 0.1
    out_proj_lr_mult: float = 10.0
    freeze_vision: bool = False
    freeze_text: bool = False
    freeze_backbone: bool = False
    exclude_weight_decay_1d: bool = True
    grad_accum_steps: int = 1

    def __post_init__(self) -> None:
        if self.lr <= 0.0:
            msg = f"lr must be positive, got {self.lr}."
            raise ValueError(msg)
        if self.weight_decay < 0.0:
            msg = f"weight_decay must be non-negative, got {self.weight_decay}."
            raise ValueError(msg)
        if not (0.0 <= self.b1 < 1.0):
            msg = f"b1 must be in [0, 1), got {self.b1}."
            raise ValueError(msg)
        if not (0.0 <= self.b2 < 1.0):
            msg = f"b2 must be in [0, 1), got {self.b2}."
            raise ValueError(msg)
        if self.eps <= 0.0:
            msg = f"eps must be positive, got {self.eps}."
            raise ValueError(msg)
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            msg = f"grad_clip_norm must be positive or None, got {self.grad_clip_norm}."
            raise ValueError(msg)
        if self.text_lr_mult < 0.0:
            msg = f"text_lr_mult must be non-negative, got {self.text_lr_mult}."
            raise ValueError(msg)
        if self.vision_lr_mult < 0.0:
            msg = f"vision_lr_mult must be non-negative, got {self.vision_lr_mult}."
            raise ValueError(msg)
        if self.out_proj_lr_mult < 0.0:
            msg = f"out_proj_lr_mult must be non-negative, got {self.out_proj_lr_mult}."
            raise ValueError(msg)
        if self.grad_accum_steps < 1:
            msg = f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    """Orbax v1 composite checkpointing configuration.

    Attributes:
        directory: Target directory (local path or cloud URI) for Orbax v1 checkpoints.
        save_interval_steps: Periodic checkpoint cadence in optimization steps.
        max_to_keep: Maximum number of checkpoints retained by ``LatestN``.
        enable_async: Save checkpoints asynchronously on background threads when ``True``.
        resume: Automatically restore from the latest checkpoint in ``directory`` when present.
        use_ocdbt: Use Orbax OCDBT array storage format (can be disabled for tiny test runs).
    """

    directory: str | Path = "checkpoints"
    save_interval_steps: int = 500
    max_to_keep: int = 3
    enable_async: bool = True
    resume: bool = True
    use_ocdbt: bool = True

    def __post_init__(self) -> None:
        if self.save_interval_steps <= 0:
            msg = f"save_interval_steps must be positive, got {self.save_interval_steps}."
            raise ValueError(msg)
        if self.max_to_keep <= 0:
            msg = f"max_to_keep must be positive, got {self.max_to_keep}."
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Top-level frozen configuration for WeDetect, WeDetect-Uni, and WeDetect-Ref training.

    Attributes:
        mode: Training mode (``"open_vocab"``, ``"closed_set"``, ``"uni_prompt"``,
            ``"ref_stage3"``, or ``"ref_grounding"``).
        optimizer: Frozen :class:`OptimizerConfig`.
        scheduler: Frozen :class:`SchedulerConfig`.
        checkpoint: Frozen :class:`CheckpointConfig`.
        loss: Frozen :class:`DetectionLossConfig` for detection / proposal modes.
        num_steps: Total number of optimization steps.
        eval_interval_steps: Periodic evaluation cadence (``0`` disables periodic eval).
        eval_max_batches: Optional maximum number of validation batches per eval pass.
        log_interval_steps: Logging cadence in steps.
        seed: Global deterministic seed for initialization and loop PRNG key.
        ema_enabled: Whether to maintain a shadow :class:`EMAState`.
        ema_decay: Target EMA decay rate in ``[0, 1)``.
        ema_warmup_steps: Optional EMA warmup step count (``0`` disables ramp).
        focal_alpha: Positive-class focal balance factor for ``ref_stage3`` (``0.25``).
        focal_gamma: Focusing exponent for ``ref_stage3`` (``2.0``).
        ignore_index: Ignored label token ID for ``ref_grounding`` (``-100``).
        shift_lm_labels: Shift next-token targets for causal LM loss in ``ref_grounding``.
        precision: Compute precision enum.
        pretrained_weights: Optional path to initial weights before training.
    """

    mode: TrainingMode = TrainingMode.OPEN_VOCAB
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    loss: DetectionLossConfig = field(default_factory=DetectionLossConfig)
    num_steps: int = 1000
    eval_interval_steps: int = 200
    eval_max_batches: int | None = None
    log_interval_steps: int = 50
    seed: int = 42
    ema_enabled: bool = True
    ema_decay: float = 0.999
    ema_warmup_steps: int = 0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    ignore_index: int = -100
    shift_lm_labels: bool = True
    precision: Precision = Precision.FLOAT32
    pretrained_weights: str | Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, TrainingMode):
            object.__setattr__(self, "mode", TrainingMode(self.mode))
        if not isinstance(self.precision, Precision):
            object.__setattr__(self, "precision", Precision(self.precision))
        if self.num_steps <= 0:
            msg = f"num_steps must be positive, got {self.num_steps}."
            raise ValueError(msg)
        if self.eval_interval_steps < 0:
            msg = f"eval_interval_steps must be non-negative, got {self.eval_interval_steps}."
            raise ValueError(msg)
        if self.eval_max_batches is not None and self.eval_max_batches <= 0:
            msg = f"eval_max_batches must be positive or None, got {self.eval_max_batches}."
            raise ValueError(msg)
        if self.log_interval_steps <= 0:
            msg = f"log_interval_steps must be positive, got {self.log_interval_steps}."
            raise ValueError(msg)
        if not (0.0 <= self.ema_decay < 1.0):
            msg = f"ema_decay must be in [0, 1), got {self.ema_decay}."
            raise ValueError(msg)
        if self.ema_warmup_steps < 0:
            msg = f"ema_warmup_steps must be non-negative, got {self.ema_warmup_steps}."
            raise ValueError(msg)
        if self.focal_gamma < 0.0:
            msg = f"focal_gamma must be non-negative, got {self.focal_gamma}."
            raise ValueError(msg)


def _serialize_yaml_value(value: Any) -> Any:
    """Recursively convert enums, Paths, and tuples into plain YAML-safe primitives."""
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _serialize_yaml_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_yaml_value(v) for v in value]
    return value


def save_training_config(config: TrainingConfig, yaml_path: str | Path) -> Path:
    """Atomically serialize a :class:`TrainingConfig` to a YAML file.

    Uses a same-directory temporary file with ``os.fsync`` and ``os.replace`` so
    partially written configuration files are never visible on disk.

    Args:
        config: Frozen :class:`TrainingConfig` to serialize.
        yaml_path: Target YAML file path.

    Returns:
        Resolved output :class:`pathlib.Path`.
    """
    target = Path(yaml_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _serialize_yaml_value(asdict(config))
    rendered = yaml.safe_dump(payload, sort_keys=False)

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_train_cfg_", suffix=".yaml")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _parse_loss_config(raw: dict[str, Any]) -> DetectionLossConfig:
    kwargs = dict(raw)
    if "assigner" in kwargs and isinstance(kwargs["assigner"], dict):
        kwargs["assigner"] = TaskAlignedAssignerConfig(**kwargs["assigner"])
    return DetectionLossConfig(**kwargs)


def load_training_config(yaml_path: str | Path) -> TrainingConfig:
    """Load and validate a :class:`TrainingConfig` from a YAML file.

    Args:
        yaml_path: Path to a YAML training configuration file.

    Returns:
        Validated frozen :class:`TrainingConfig`.

    Raises:
        FileNotFoundError: If ``yaml_path`` does not exist.
        ValueError: If the YAML root is not a mapping or contains invalid field values.
    """
    path = Path(yaml_path)
    if not path.is_file():
        msg = f"Training config file not found: {path}"
        raise FileNotFoundError(msg)

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        msg = f"Expected YAML root mapping in '{path}', got {type(raw).__name__}."
        raise ValueError(msg)

    kwargs: dict[str, Any] = dict(raw)
    if "mode" in kwargs and kwargs["mode"] is not None:
        kwargs["mode"] = TrainingMode(kwargs["mode"])
    if "precision" in kwargs and kwargs["precision"] is not None:
        kwargs["precision"] = Precision(kwargs["precision"])
    if "optimizer" in kwargs and isinstance(kwargs["optimizer"], dict):
        kwargs["optimizer"] = OptimizerConfig(**kwargs["optimizer"])
    if "scheduler" in kwargs and isinstance(kwargs["scheduler"], dict):
        kwargs["scheduler"] = SchedulerConfig(**kwargs["scheduler"])
    if "checkpoint" in kwargs and isinstance(kwargs["checkpoint"], dict):
        kwargs["checkpoint"] = CheckpointConfig(**kwargs["checkpoint"])
    if "loss" in kwargs and isinstance(kwargs["loss"], dict):
        kwargs["loss"] = _parse_loss_config(kwargs["loss"])
    return TrainingConfig(**kwargs)
