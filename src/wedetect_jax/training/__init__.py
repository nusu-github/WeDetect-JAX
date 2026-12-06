"""Training infrastructure, Explicit Sharding, Orbax v1 checkpointing, and trainers.

Canonical import path: ``wedetect_jax.training``.
"""

from wedetect_jax.data import GrainIteratorCheckpointable
from wedetect_jax.training._checkpoint import TrainingCheckpointer, TrainState
from wedetect_jax.training._config import (
    CheckpointConfig,
    LRScheduleType,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    TrainingMode,
    load_training_config,
    save_training_config,
)
from wedetect_jax.training._ema import (
    EMAState,
    apply_ema,
    effective_ema_decay,
    ema_model,
    init_ema,
    update_ema,
)
from wedetect_jax.training._sharding import (
    DataParallelMesh,
    create_data_parallel_sharding,
    data_sharding,
    is_explicit_mesh,
    replicate_module,
    replicated_sharding,
    shard_batch,
)
from wedetect_jax.training._steps import (
    RefTrainStepMetrics,
    TrainStepMetrics,
    build_lr_schedule,
    build_optimizer,
    inspect_param_groups,
    make_wedetect_eval_step,
    make_wedetect_ref_grounding_train_step,
    make_wedetect_ref_train_step,
    make_wedetect_train_step,
    make_wedetect_uni_train_step,
    wedetect_eval_step,
    wedetect_ref_grounding_train_step,
    wedetect_ref_train_step,
    wedetect_train_step,
    wedetect_uni_train_step,
)
from wedetect_jax.training._trainer import (
    TrainResult,
    WeDetectRefTrainer,
    WeDetectTrainer,
    WeDetectUniTrainer,
)

__all__ = [
    "CheckpointConfig",
    "DataParallelMesh",
    "EMAState",
    "GrainIteratorCheckpointable",
    "LRScheduleType",
    "OptimizerConfig",
    "RefTrainStepMetrics",
    "SchedulerConfig",
    "TrainResult",
    "TrainState",
    "TrainStepMetrics",
    "TrainingCheckpointer",
    "TrainingConfig",
    "TrainingMode",
    "WeDetectRefTrainer",
    "WeDetectTrainer",
    "WeDetectUniTrainer",
    "apply_ema",
    "build_lr_schedule",
    "build_optimizer",
    "create_data_parallel_sharding",
    "data_sharding",
    "effective_ema_decay",
    "ema_model",
    "init_ema",
    "inspect_param_groups",
    "is_explicit_mesh",
    "load_training_config",
    "make_wedetect_eval_step",
    "make_wedetect_ref_grounding_train_step",
    "make_wedetect_ref_train_step",
    "make_wedetect_train_step",
    "make_wedetect_uni_train_step",
    "replicate_module",
    "replicated_sharding",
    "save_training_config",
    "shard_batch",
    "update_ema",
    "wedetect_eval_step",
    "wedetect_ref_grounding_train_step",
    "wedetect_ref_train_step",
    "wedetect_train_step",
    "wedetect_uni_train_step",
]
