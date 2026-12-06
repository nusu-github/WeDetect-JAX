"""Checkpointable Grain dataset builders for WeDetect detection and WeDetect-Ref referring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import grain
import jax

from wedetect_jax.data._sources import CocoDetectionDataSource, ReferringDataSource
from wedetect_jax.data._transforms import (
    DetectionAugmentConfig,
    DetectionPipelineTransform,
    ReferringPipelineTransform,
    ReferringTransformConfig,
)

if TYPE_CHECKING:
    import numpy as np
    from etils import epath


def _validate_common_dataset_args(
    *,
    batch_size: int,
    num_epochs: int | None,
    num_threads: int,
    prefetch_buffer_size: int,
    worker_count: int,
    per_worker_buffer_size: int,
    shard_index: int | None,
    shard_count: int | None,
) -> None:
    if batch_size <= 0:
        msg = f"batch_size must be positive, got {batch_size}."
        raise ValueError(msg)
    if num_epochs is not None and num_epochs <= 0:
        msg = f"num_epochs must be positive or None, got {num_epochs}."
        raise ValueError(msg)
    if num_threads < 0:
        msg = f"num_threads must be non-negative, got {num_threads}."
        raise ValueError(msg)
    if prefetch_buffer_size < 0:
        msg = f"prefetch_buffer_size must be non-negative, got {prefetch_buffer_size}."
        raise ValueError(msg)
    if worker_count < 0:
        msg = f"worker_count must be non-negative, got {worker_count}."
        raise ValueError(msg)
    if per_worker_buffer_size <= 0:
        msg = f"per_worker_buffer_size must be positive, got {per_worker_buffer_size}."
        raise ValueError(msg)
    if (shard_index is None) != (shard_count is None):
        msg = "shard_index and shard_count must either both be set or both be None."
        raise ValueError(msg)
    if shard_index is not None and shard_count is not None:
        if shard_count < 1:
            msg = f"shard_count must be >= 1, got {shard_count}."
            raise ValueError(msg)
        if not (0 <= shard_index < shard_count):
            msg = (
                f"shard_index must satisfy 0 <= shard_index < shard_count ({shard_count}), "
                f"got {shard_index}."
            )
            raise ValueError(msg)


def _resolve_shard_spec(
    *,
    shard_by_process: bool,
    shard_index: int | None,
    shard_count: int | None,
) -> tuple[int, int]:
    """Return ``(shard_index, shard_count)`` for multi-host or explicit dataset sharding."""
    if shard_index is not None and shard_count is not None:
        return shard_index, shard_count
    if shard_by_process and jax.process_count() > 1:
        return jax.process_index(), jax.process_count()
    return 0, 1


@dataclass(frozen=True, slots=True)
class DetectionDatasetConfig:
    """Configuration for building a deterministic, checkpointable Grain detection pipeline.

    Attributes:
        image_dir: Directory (or cloud URI) containing RGB images (ignored if ``source`` is passed).
        ann_file: Path to COCO JSON annotation file (ignored if ``source`` is passed).
        batch_size: Per-process batch size.
        seed: Deterministic RNG seed for shuffling and augmentations.
        shuffle: Whether to deterministically shuffle samples per epoch.
        num_epochs: Number of epochs (``None`` repeats indefinitely).
        drop_remainder: Whether to drop the trailing partial batch.
        augment: Frozen :class:`DetectionAugmentConfig`.
        num_threads: Background reader threads passed to ``grain.ReadOptions``.
        prefetch_buffer_size: In-process read buffer size passed to ``grain.ReadOptions``.
        shard_by_process: Shard disjointly across JAX processes when ``jax.process_count() > 1``.
        worker_count: Number of Grain multiprocessing prefetch workers (``0`` disables).
        per_worker_buffer_size: Prefetch depth per worker when ``worker_count > 0``.
        shard_index: Optional explicit shard index overriding ``jax.process_index()``.
        shard_count: Optional explicit shard count overriding ``jax.process_count()``.
    """

    image_dir: epath.PathLike | None = None
    ann_file: epath.PathLike | None = None
    batch_size: int = 4
    seed: int = 0
    shuffle: bool = True
    num_epochs: int | None = None
    drop_remainder: bool = True
    augment: DetectionAugmentConfig = field(default_factory=DetectionAugmentConfig)
    num_threads: int = 4
    prefetch_buffer_size: int = 8
    shard_by_process: bool = True
    worker_count: int = 0
    per_worker_buffer_size: int = 2
    shard_index: int | None = None
    shard_count: int | None = None

    def __post_init__(self) -> None:
        _validate_common_dataset_args(
            batch_size=self.batch_size,
            num_epochs=self.num_epochs,
            num_threads=self.num_threads,
            prefetch_buffer_size=self.prefetch_buffer_size,
            worker_count=self.worker_count,
            per_worker_buffer_size=self.per_worker_buffer_size,
            shard_index=self.shard_index,
            shard_count=self.shard_count,
        )


@dataclass(frozen=True, slots=True)
class ReferringDatasetConfig:
    """Configuration for building a deterministic, checkpointable Grain referring pipeline."""

    ann_file: epath.PathLike | None = None
    image_dir: epath.PathLike | None = None
    proposals_file: epath.PathLike | None = None
    batch_size: int = 4
    seed: int = 0
    shuffle: bool = True
    num_epochs: int | None = None
    drop_remainder: bool = True
    transform: ReferringTransformConfig = field(default_factory=ReferringTransformConfig)
    num_threads: int = 4
    prefetch_buffer_size: int = 8
    shard_by_process: bool = True
    worker_count: int = 0
    per_worker_buffer_size: int = 2
    shard_index: int | None = None
    shard_count: int | None = None

    def __post_init__(self) -> None:
        _validate_common_dataset_args(
            batch_size=self.batch_size,
            num_epochs=self.num_epochs,
            num_threads=self.num_threads,
            prefetch_buffer_size=self.prefetch_buffer_size,
            worker_count=self.worker_count,
            per_worker_buffer_size=self.per_worker_buffer_size,
            shard_index=self.shard_index,
            shard_count=self.shard_count,
        )


def _assemble_iter_dataset(
    source: grain.sources.RandomAccessDataSource[dict[str, Any]],
    transform: grain.transforms.RandomMap,
    *,
    seed: int,
    shuffle: bool,
    num_epochs: int | None,
    batch_size: int,
    drop_remainder: bool,
    num_threads: int,
    prefetch_buffer_size: int,
    shard_by_process: bool,
    shard_index: int | None,
    shard_count: int | None,
    worker_count: int,
    per_worker_buffer_size: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    ds: grain.MapDataset[Any] = grain.MapDataset.source(source).seed(seed=seed)
    if shuffle:
        ds = ds.shuffle()

    resolved_idx, resolved_cnt = _resolve_shard_spec(
        shard_by_process=shard_by_process,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    if resolved_cnt > 1:
        ds = ds.slice(slice(resolved_idx, None, resolved_cnt))

    if num_epochs is None or num_epochs > 1:
        ds = ds.repeat(num_epochs=num_epochs)

    ds = ds.random_map(transform)
    ds = ds.batch(batch_size=batch_size, drop_remainder=drop_remainder)
    read_options = grain.ReadOptions(
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    iter_ds: grain.IterDataset[dict[str, np.ndarray]] = ds.to_iter_dataset(
        read_options=read_options
    )
    if worker_count > 0:
        iter_ds = iter_ds.mp_prefetch(
            grain.MultiprocessingOptions(
                num_workers=worker_count,
                per_worker_buffer_size=per_worker_buffer_size,
            )
        )
    return iter_ds


def build_detection_iter_dataset(
    config: DetectionDatasetConfig,
    *,
    source: grain.sources.RandomAccessDataSource[dict[str, Any]] | None = None,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    """Build a deterministic, Orbax-checkpointable Grain ``IterDataset`` for WeDetect detection."""
    if source is None:
        if config.image_dir is None or config.ann_file is None:
            msg = "Either source or both config.image_dir and config.ann_file must be provided."
            raise ValueError(msg)
        data_source: grain.sources.RandomAccessDataSource[dict[str, Any]] = CocoDetectionDataSource(
            config.image_dir, config.ann_file
        )
    else:
        data_source = source

    return _assemble_iter_dataset(
        data_source,
        DetectionPipelineTransform(config.augment),
        seed=config.seed,
        shuffle=config.shuffle,
        num_epochs=config.num_epochs,
        batch_size=config.batch_size,
        drop_remainder=config.drop_remainder,
        num_threads=config.num_threads,
        prefetch_buffer_size=config.prefetch_buffer_size,
        shard_by_process=config.shard_by_process,
        shard_index=config.shard_index,
        shard_count=config.shard_count,
        worker_count=config.worker_count,
        per_worker_buffer_size=config.per_worker_buffer_size,
    )


def build_detection_dataset(
    config: DetectionDatasetConfig,
    *,
    source: grain.sources.RandomAccessDataSource[dict[str, Any]] | None = None,
) -> grain.DatasetIterator[dict[str, np.ndarray]]:
    """Build a checkpointable Grain ``DatasetIterator`` yielding static-shape detection batches.

    Pipeline structure:
    ``RandomAccessDataSource`` -> ``MapDataset.source`` -> ``seed`` -> optional ``shuffle`` ->
    optional per-process ``slice`` -> optional ``repeat`` -> ``random_map`` -> ``batch`` ->
    ``to_iter_dataset`` -> optional ``mp_prefetch`` -> ``iter(...)``.
    """
    return iter(build_detection_iter_dataset(config, source=source))


def build_referring_iter_dataset(
    config: ReferringDatasetConfig,
    *,
    source: grain.sources.RandomAccessDataSource[dict[str, Any]] | None = None,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    """Build a deterministic, Orbax-checkpointable Grain ``IterDataset`` for WeDetect-Ref."""
    if source is None:
        if config.ann_file is None:
            msg = "Either source or config.ann_file must be provided."
            raise ValueError(msg)
        data_source: grain.sources.RandomAccessDataSource[dict[str, Any]] = ReferringDataSource(
            config.ann_file,
            image_dir=config.image_dir,
            proposals_file=config.proposals_file,
        )
    else:
        data_source = source

    return _assemble_iter_dataset(
        data_source,
        ReferringPipelineTransform(config.transform),
        seed=config.seed,
        shuffle=config.shuffle,
        num_epochs=config.num_epochs,
        batch_size=config.batch_size,
        drop_remainder=config.drop_remainder,
        num_threads=config.num_threads,
        prefetch_buffer_size=config.prefetch_buffer_size,
        shard_by_process=config.shard_by_process,
        shard_index=config.shard_index,
        shard_count=config.shard_count,
        worker_count=config.worker_count,
        per_worker_buffer_size=config.per_worker_buffer_size,
    )


def build_referring_dataset(
    config: ReferringDatasetConfig,
    *,
    source: grain.sources.RandomAccessDataSource[dict[str, Any]] | None = None,
) -> grain.DatasetIterator[dict[str, np.ndarray]]:
    """Build a checkpointable Grain ``DatasetIterator`` yielding static-shape referring batches."""
    return iter(build_referring_iter_dataset(config, source=source))
