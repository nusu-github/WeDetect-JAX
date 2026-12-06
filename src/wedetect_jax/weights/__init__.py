"""Weight I/O, PyTorch/safetensors converters, and HuggingFace Hub downloader.

Canonical import path: ``wedetect_jax.weights``.
"""

from wedetect_jax.weights._converters import (
    load_wedetect_pytorch_weights,
    load_wedetect_uni_pytorch_weights,
)
from wedetect_jax.weights._hub import (
    PRETRAINED_MODELS,
    PretrainedModelSpec,
    default_cache_dir,
    download_hf_file,
    download_hf_snapshot,
    download_pretrained,
)
from wedetect_jax.weights._pytorch_io import (
    WeightLoadReport,
    flatten_nnx_state_dict,
    load_nnx_safetensors,
    load_safetensors_state_dict,
    load_torch_state_dict,
    save_nnx_safetensors,
)
from wedetect_jax.weights._ref_converters import load_wedetect_ref_weights

__all__ = [
    "PRETRAINED_MODELS",
    "PretrainedModelSpec",
    "WeightLoadReport",
    "default_cache_dir",
    "download_hf_file",
    "download_hf_snapshot",
    "download_pretrained",
    "flatten_nnx_state_dict",
    "load_nnx_safetensors",
    "load_safetensors_state_dict",
    "load_torch_state_dict",
    "load_wedetect_pytorch_weights",
    "load_wedetect_ref_weights",
    "load_wedetect_uni_pytorch_weights",
    "save_nnx_safetensors",
]
