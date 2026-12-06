"""Grain data sources, deterministic transforms, dataset builders, and Orbax v1 iterator adapter.

Canonical import path: ``wedetect_jax.data``.
"""

from wedetect_jax.data._checkpoint import GrainIteratorCheckpointable
from wedetect_jax.data._datasets import (
    DetectionDatasetConfig,
    ReferringDatasetConfig,
    build_detection_dataset,
    build_detection_iter_dataset,
    build_referring_dataset,
    build_referring_iter_dataset,
)
from wedetect_jax.data._sources import (
    CocoDetectionDataSource,
    ReferringDataSource,
    SyntheticDetectionDataSource,
    SyntheticReferringDataSource,
)
from wedetect_jax.data._transforms import (
    WEDETECT_PAD_VALUE,
    DetectionAugmentConfig,
    DetectionPipelineTransform,
    LetterboxConfig,
    LetterboxTransform,
    MixUpTransform,
    MosaicTransform,
    MultiGranularityLabelSampler,
    RandomAffineTransform,
    RandomHorizontalFlip,
    RandomHSVAug,
    ReferringPipelineTransform,
    ReferringTransformConfig,
    letterbox_image_and_boxes,
    mixup_transform,
    mosaic_transform,
    random_affine_transform,
    random_horizontal_flip,
    random_hsv_aug,
    sample_multi_granularity_labels,
)

__all__ = [
    "WEDETECT_PAD_VALUE",
    "CocoDetectionDataSource",
    "DetectionAugmentConfig",
    "DetectionDatasetConfig",
    "DetectionPipelineTransform",
    "GrainIteratorCheckpointable",
    "LetterboxConfig",
    "LetterboxTransform",
    "MixUpTransform",
    "MosaicTransform",
    "MultiGranularityLabelSampler",
    "RandomAffineTransform",
    "RandomHSVAug",
    "RandomHorizontalFlip",
    "ReferringDataSource",
    "ReferringDatasetConfig",
    "ReferringPipelineTransform",
    "ReferringTransformConfig",
    "SyntheticDetectionDataSource",
    "SyntheticReferringDataSource",
    "build_detection_dataset",
    "build_detection_iter_dataset",
    "build_referring_dataset",
    "build_referring_iter_dataset",
    "letterbox_image_and_boxes",
    "mixup_transform",
    "mosaic_transform",
    "random_affine_transform",
    "random_horizontal_flip",
    "random_hsv_aug",
    "sample_multi_granularity_labels",
]
