"""Convert HuggingFace WeDetect-Ref (Qwen3-VL 2B / 4B) Safetensors to JAX NNX Safetensors."""

import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from safetensors import safe_open

from wedetect_jax.config import Qwen3VLRefConfig
from wedetect_jax.models.qwen3_vl_ref import AttnImpl, WeDetectRefModel


def _load_sharded_hf_safetensors(model_dir: Path) -> dict[str, np.ndarray]:
    """Load sharded HuggingFace safetensors preserving bfloat16 (via ml_dtypes)."""
    idx_file = model_dir / "model.safetensors.index.json"
    tensors: dict[str, np.ndarray] = {}
    if idx_file.exists():
        with open(idx_file, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = [p.name for p in sorted(model_dir.glob("*.safetensors"))]

    for sf in shard_files:
        with safe_open(str(model_dir / sf), framework="flax", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118 - safe_open is not directly iterable
                tensors[k] = np.asarray(f.get_tensor(k))
    return tensors


def _lin(w: np.ndarray) -> np.ndarray:
    """PyTorch Linear (O, I) -> Flax Linear (I, O)."""
    return np.ascontiguousarray(w.T)


def _ct2d(w: np.ndarray) -> np.ndarray:
    """PyTorch ConvTranspose2d (I, O, kH, kW) -> Flax ConvTranspose (kH, kW, O, I)."""
    return np.ascontiguousarray(np.transpose(w, (2, 3, 1, 0)))


def _to_jax_dict_from_hf(hf: dict[str, np.ndarray], cfg: Qwen3VLRefConfig) -> dict[str, np.ndarray]:
    """Directly map HuggingFace WeDetect-Ref weight keys to Flax NNX flat-state keys.

    Mapping directly in NumPy avoids instantiating extra GPU memory during conversion
    and preserves native ``bfloat16`` storage (~4.5 GB for 2B, ~8.8 GB for 4B).
    """
    out: dict[str, np.ndarray] = {}

    # 1. Vision encoder
    # patch_embed.proj.weight: (D, 3, 2, 16, 16) -> (1536, D)
    pe_w = hf["model.visual.patch_embed.proj.weight"]
    out["visual.patch_embed.kernel"] = np.ascontiguousarray(pe_w.reshape(pe_w.shape[0], -1).T)
    out["visual.patch_embed.bias"] = np.ascontiguousarray(hf["model.visual.patch_embed.proj.bias"])
    out["visual.pos_embed.embedding"] = np.ascontiguousarray(hf["model.visual.pos_embed.weight"])

    for i in range(cfg.vision.depth):
        hp = f"model.visual.blocks.{i}"
        jp = f"visual.blocks.{i}"
        out[f"{jp}.norm1.scale"] = np.ascontiguousarray(hf[f"{hp}.norm1.weight"])
        out[f"{jp}.norm1.bias"] = np.ascontiguousarray(hf[f"{hp}.norm1.bias"])
        out[f"{jp}.norm2.scale"] = np.ascontiguousarray(hf[f"{hp}.norm2.weight"])
        out[f"{jp}.norm2.bias"] = np.ascontiguousarray(hf[f"{hp}.norm2.bias"])
        out[f"{jp}.qkv.kernel"] = _lin(hf[f"{hp}.attn.qkv.weight"])
        out[f"{jp}.qkv.bias"] = np.ascontiguousarray(hf[f"{hp}.attn.qkv.bias"])
        out[f"{jp}.proj.kernel"] = _lin(hf[f"{hp}.attn.proj.weight"])
        out[f"{jp}.proj.bias"] = np.ascontiguousarray(hf[f"{hp}.attn.proj.bias"])
        out[f"{jp}.mlp_fc1.kernel"] = _lin(hf[f"{hp}.mlp.linear_fc1.weight"])
        out[f"{jp}.mlp_fc1.bias"] = np.ascontiguousarray(hf[f"{hp}.mlp.linear_fc1.bias"])
        out[f"{jp}.mlp_fc2.kernel"] = _lin(hf[f"{hp}.mlp.linear_fc2.weight"])
        out[f"{jp}.mlp_fc2.bias"] = np.ascontiguousarray(hf[f"{hp}.mlp.linear_fc2.bias"])

    # Main vision merger + deepstack mergers
    def _map_merger(hp: str, jp: str):
        out[f"{jp}.norm.scale"] = np.ascontiguousarray(hf[f"{hp}.norm.weight"])
        out[f"{jp}.norm.bias"] = np.ascontiguousarray(hf[f"{hp}.norm.bias"])
        out[f"{jp}.fc1.kernel"] = _lin(hf[f"{hp}.linear_fc1.weight"])
        out[f"{jp}.fc1.bias"] = np.ascontiguousarray(hf[f"{hp}.linear_fc1.bias"])
        out[f"{jp}.fc2.kernel"] = _lin(hf[f"{hp}.linear_fc2.weight"])
        out[f"{jp}.fc2.bias"] = np.ascontiguousarray(hf[f"{hp}.linear_fc2.bias"])

    _map_merger("model.visual.merger", "visual.merger")
    for idx in range(len(cfg.vision.deepstack_visual_indexes)):
        _map_merger(
            f"model.visual.deepstack_merger_list.{idx}",
            f"visual.deepstack_mergers.{idx}",
        )

    # 2. Language decoder
    out["embed_tokens.embedding"] = np.ascontiguousarray(
        hf["model.language_model.embed_tokens.weight"]
    )
    out["norm.weight"] = np.ascontiguousarray(hf["model.language_model.norm.weight"])

    for i in range(cfg.text.num_hidden_layers):
        hp = f"model.language_model.layers.{i}"
        jp = f"layers.{i}"
        out[f"{jp}.input_layernorm.weight"] = np.ascontiguousarray(
            hf[f"{hp}.input_layernorm.weight"]
        )
        out[f"{jp}.post_attention_layernorm.weight"] = np.ascontiguousarray(
            hf[f"{hp}.post_attention_layernorm.weight"]
        )
        out[f"{jp}.q_proj.kernel"] = _lin(hf[f"{hp}.self_attn.q_proj.weight"])
        out[f"{jp}.k_proj.kernel"] = _lin(hf[f"{hp}.self_attn.k_proj.weight"])
        out[f"{jp}.v_proj.kernel"] = _lin(hf[f"{hp}.self_attn.v_proj.weight"])
        out[f"{jp}.o_proj.kernel"] = _lin(hf[f"{hp}.self_attn.o_proj.weight"])
        out[f"{jp}.q_norm.weight"] = np.ascontiguousarray(hf[f"{hp}.self_attn.q_norm.weight"])
        out[f"{jp}.k_norm.weight"] = np.ascontiguousarray(hf[f"{hp}.self_attn.k_norm.weight"])
        out[f"{jp}.gate_proj.kernel"] = _lin(hf[f"{hp}.mlp.gate_proj.weight"])
        out[f"{jp}.up_proj.kernel"] = _lin(hf[f"{hp}.mlp.up_proj.weight"])
        out[f"{jp}.down_proj.kernel"] = _lin(hf[f"{hp}.mlp.down_proj.weight"])

    # 3. Grounding multi-scale upsamplers + RoI fusion + projectors + classifier head
    out["second_scale_conv.kernel"] = _ct2d(hf["model.second_scale_conv.weight"])
    out["second_scale_conv.bias"] = np.ascontiguousarray(hf["model.second_scale_conv.bias"])
    out["first_scale_conv1.kernel"] = _ct2d(hf["model.first_scale_conv1.weight"])
    out["first_scale_conv1.bias"] = np.ascontiguousarray(hf["model.first_scale_conv1.bias"])
    out["first_scale_norm.scale"] = np.ascontiguousarray(hf["model.first_scale_norm.weight"])
    out["first_scale_norm.bias"] = np.ascontiguousarray(hf["model.first_scale_norm.bias"])
    out["first_scale_conv2.kernel"] = _ct2d(hf["model.first_scale_conv2.weight"])
    out["first_scale_conv2.bias"] = np.ascontiguousarray(hf["model.first_scale_conv2.bias"])

    out["merge.kernel"] = _lin(hf["model.merge.weight"])
    out["merge.bias"] = np.ascontiguousarray(hf["model.merge.bias"])

    for name in ("image_pos_projector", "object_vision_projector", "object_pos_projector"):
        out[f"{name}.fc1.kernel"] = _lin(hf[f"model.{name}.0.weight"])
        out[f"{name}.fc1.bias"] = np.ascontiguousarray(hf[f"model.{name}.0.bias"])
        out[f"{name}.fc2.kernel"] = _lin(hf[f"model.{name}.2.weight"])
        out[f"{name}.fc2.bias"] = np.ascontiguousarray(hf[f"model.{name}.2.bias"])

    out["out_proj.kernel"] = _lin(hf["out_proj.weight"])
    out["out_proj.bias"] = np.ascontiguousarray(hf["out_proj.bias"])

    return out


def convert_ref_checkpoint(hf_dir: str | Path, out_path: str | Path, variant: str) -> Path:
    """Convert HF WeDetect-Ref-2B or 4B directory into a single JAX bfloat16 safetensors file."""
    cfg = Qwen3VLRefConfig.from_variant(variant)
    hf = _load_sharded_hf_safetensors(Path(hf_dir))
    jax_weights = _to_jax_dict_from_hf(hf, cfg)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # safetensors.flax natively supports ml_dtypes.bfloat16!
    from safetensors.flax import save_file as save_flax_file

    save_flax_file(
        {k: jnp.asarray(v, dtype=jnp.bfloat16) for k, v in jax_weights.items()},
        str(out),
    )
    return out


def load_ref_safetensors(
    variant: str,
    safetensors_path: str | Path,
    dtype: DTypeLike = jnp.bfloat16,
    attn_impl: AttnImpl = "cudnn",
    fused_proj: bool = False,
    prune_last_layer: bool = True,
    roi_sampling_ratio: int = 2,
) -> WeDetectRefModel:
    """Instantiate ``WeDetectRefModel`` abstractly and populate directly from JAX safetensors.

    When ``fused_proj=True``, automatically concatenates unfused ``q_proj/k_proj/v_proj``
    -> ``qkv_proj`` and ``gate_proj/up_proj`` -> ``gate_up_proj`` if the checkpoint is unfused,
    or loads fused keys directly if present.
    """
    cfg = Qwen3VLRefConfig.from_variant(variant)
    # Use nnx.eval_shape to avoid allocating random weights before loading (saves ~9GB peak!).
    abs_model = nnx.eval_shape(
        lambda: WeDetectRefModel(
            cfg,
            dtype=dtype,
            param_dtype=dtype,
            attn_impl=attn_impl,
            roi_sampling_ratio=roi_sampling_ratio,
            fused_proj=fused_proj,
            prune_last_layer=prune_last_layer,
            rngs=nnx.Rngs(0),
        )
    )
    graphdef, abs_state = nnx.split(abs_model)
    flat_abs = list(nnx.to_flat_state(abs_state))

    loaded_items = []
    with safe_open(str(safetensors_path), framework="flax", device="cpu") as f:
        avail_keys = set(f.keys())
        for path, leaf in flat_abs:
            key = ".".join(str(p) for p in path)
            if key in avail_keys:
                val = jax.device_put(f.get_tensor(key))
            elif fused_proj and key.endswith(".qkv_proj.kernel"):
                pref = key[: -len(".qkv_proj.kernel")]
                q = f.get_tensor(f"{pref}.q_proj.kernel")
                k = f.get_tensor(f"{pref}.k_proj.kernel")
                v = f.get_tensor(f"{pref}.v_proj.kernel")
                val = jax.device_put(jnp.concatenate([q, k, v], axis=-1))
            elif fused_proj and key.endswith(".gate_up_proj.kernel"):
                pref = key[: -len(".gate_up_proj.kernel")]
                g = f.get_tensor(f"{pref}.gate_proj.kernel")
                u = f.get_tensor(f"{pref}.up_proj.kernel")
                val = jax.device_put(jnp.concatenate([g, u], axis=-1))
            else:
                raise KeyError(f"Missing key {key!r} in {safetensors_path}")

            if val.dtype != dtype:
                val = val.astype(dtype)
            assert val.shape == leaf.shape, f"Shape mismatch for {key}: {val.shape} vs {leaf.shape}"
            loaded_items.append((path, val))

    state = nnx.from_flat_state(loaded_items)
    return nnx.merge(graphdef, state)
