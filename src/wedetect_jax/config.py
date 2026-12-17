"""Typed configuration dataclasses for WeDetect, WeDetect-Uni, XLM-RoBERTa, and WeDetect-Ref."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class XLMRobertaConfig:
    """Configuration for the XLM-RoBERTa text tower."""

    vocab_size: int = 250002
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    pad_token_id: int = 1
    layer_norm_eps: float = 1e-5
    embed_dims: int = 768

    @classmethod
    def base(cls) -> "XLMRobertaConfig":
        return cls()

    @classmethod
    def large(cls) -> "XLMRobertaConfig":
        return cls(
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            embed_dims=768,
        )


@dataclass(frozen=True)
class WeDetectConfig:
    """Configuration for WeDetect / WeDetect-Uni vision tower variants."""

    variant: str
    depths: Tuple[int, int, int, int]
    dims: Tuple[int, int, int, int]
    neck_scale_factor: float
    neck_num_repeats: Tuple[int, int, int, int]
    head_in_channels: Tuple[int, int, int]
    embed_dims: int = 768
    reg_max: int = 16
    strides: Tuple[int, int, int] = (8, 16, 32)
    img_size: int = 640
    num_prompts: int = 256
    language_variant: str = "base"

    @classmethod
    def from_variant(cls, variant: str) -> "WeDetectConfig":
        if variant == "tiny":
            return cls(
                variant="tiny",
                depths=(3, 3, 9, 3),
                dims=(96, 192, 384, 768),
                neck_scale_factor=0.75,
                neck_num_repeats=(6, 6, 6, 6),
                head_in_channels=(96, 192, 384),
                img_size=640,
                language_variant="base",
            )
        if variant == "base":
            return cls(
                variant="base",
                depths=(3, 3, 27, 3),
                dims=(128, 256, 512, 1024),
                neck_scale_factor=1.0,
                neck_num_repeats=(12, 12, 12, 12),
                head_in_channels=(128, 256, 512),
                img_size=640,
                language_variant="base",
            )
        if variant == "large":
            return cls(
                variant="large",
                depths=(3, 3, 27, 3),
                dims=(192, 384, 768, 1536),
                neck_scale_factor=1.5,
                neck_num_repeats=(12, 12, 12, 12),
                head_in_channels=(192, 384, 768),
                img_size=1280,
                language_variant="large",
            )
        raise ValueError(f"Unknown WeDetect variant: {variant!r}")


@dataclass(frozen=True)
class Qwen3VLVisionConfig:
    """Vision encoder specification for Qwen3-VL inside WeDetect-Ref."""

    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2048
    deepstack_visual_indexes: Tuple[int, ...] = (5, 11, 17)
    layer_norm_eps: float = 1e-6


@dataclass(frozen=True)
class Qwen3VLTextConfig:
    """Text decoder specification for Qwen3-VL inside WeDetect-Ref."""

    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: Tuple[int, int, int] = (24, 20, 20)
    mrope_interleaved: bool = True
    tie_word_embeddings: bool = True


@dataclass(frozen=True)
class Qwen3VLRefConfig:
    """Combined specification for WeDetect-Ref (2B / 4B)."""

    variant: str
    vision: Qwen3VLVisionConfig
    text: Qwen3VLTextConfig
    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    object_token_id: int = 151669
    roi_output_size: int = 7

    @classmethod
    def from_variant(cls, variant: str) -> "Qwen3VLRefConfig":
        if variant == "2b":
            return cls(
                variant="2b",
                vision=Qwen3VLVisionConfig(out_hidden_size=2048),
                text=Qwen3VLTextConfig(
                    hidden_size=2048,
                    intermediate_size=6144,
                    num_hidden_layers=28,
                    num_attention_heads=16,
                    num_key_value_heads=8,
                ),
            )
        if variant == "4b":
            return cls(
                variant="4b",
                vision=Qwen3VLVisionConfig(out_hidden_size=2560),
                text=Qwen3VLTextConfig(
                    hidden_size=2560,
                    intermediate_size=9728,
                    num_hidden_layers=36,
                    num_attention_heads=32,
                    num_key_value_heads=8,
                ),
            )
        raise ValueError(f"Unknown WeDetect-Ref variant: {variant!r}")
