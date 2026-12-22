"""Convert and load WeDetect-Ref (Qwen3-VL 2B / 4B) checkpoints across all 4 Safetensors schemas.

Supports direct zero-overhead loading of:
  1. Unfused BF16/FP16/FP32 (``layers.*.q_proj.kernel``)
  2. Fused QKV + GateUp FP16/BF16/FP32 (``layers.*.qkv_proj.kernel``)
  3. INT8 W8A8 / W8A16 ``QuantizedLinear`` (``*.w_q`` + ``*.w_scale``)
  4. Qwix / NNX FP8 ``FP8Linear`` (``*.kernel.array.qvalue`` + ``*.kernel.array.scale``)
"""

import json
import struct
from dataclasses import replace
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax.typing import DTypeLike
from safetensors import safe_open

from wedetect_jax.config import Qwen3VLRefConfig
from wedetect_jax.models.qwen3_vl_ref import AttnImpl, WeDetectRefModel
from wedetect_jax.runtime.quantize_int8 import (
    FP8Linear,
    Int4Linear,
    MXFP8Linear,
    NVFP4Linear,
    QuantizedEmbed,
    QuantizedLinear,
)

_SAFETENSORS_DTYPE_MAP: dict[str, jnp.dtype] = {
    "BF16": jnp.dtype(jnp.bfloat16),
    "F16": jnp.dtype(jnp.float16),
    "F32": jnp.dtype(jnp.float32),
}

_NP_VIEW_DTYPE_MAP: dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F8_E4M3": np.dtype(ml_dtypes.float8_e4m3fn),
    "F8_E5M2": np.dtype(ml_dtypes.float8_e5m2),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}


class _MmapSafetensors:
    """Zero-copy mmap Safetensors reader supporting ``BF16`` and ``F8_E4M3`` via ``ml_dtypes``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as fp:
            hdr_bytes = fp.read(8)
            if len(hdr_bytes) != 8:
                raise ValueError(f"Truncated safetensors header in {self.path}")
            (hdr_len,) = struct.unpack("<Q", hdr_bytes)
            raw_hdr = json.loads(fp.read(hdr_len))
        self.data_start = 8 + hdr_len
        self.tensors_meta: dict[str, dict[str, list[int] | str]] = {
            k: v for k, v in raw_hdr.items() if k != "__metadata__"
        }
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def keys(self) -> set[str]:
        return set(self.tensors_meta.keys())

    def get_dtype_str(self, key: str) -> str:
        return str(self.tensors_meta[key]["dtype"])

    def get_tensor(self, key: str) -> jax.Array:
        info = self.tensors_meta[key]
        dt_str = str(info["dtype"])
        if dt_str not in _NP_VIEW_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for key {key!r}")
        offsets = info["data_offsets"]
        assert isinstance(offsets, list)
        shape = info["shape"]
        assert isinstance(shape, list)
        b0, b1 = offsets[0], offsets[1]
        view = self._mm[self.data_start + b0 : self.data_start + b1].view(
            _NP_VIEW_DTYPE_MAP[dt_str]
        )
        return jnp.asarray(view.reshape(tuple(shape)))

    def close(self) -> None:
        mm_obj = getattr(self._mm, "_mmap", None)
        if mm_obj is not None:
            mm_obj.close()

    def __enter__(self) -> "_MmapSafetensors":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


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
            for k in f.keys():  # noqa: SIM118
                tensors[k] = np.asarray(f.get_tensor(k))
    return tensors


def _lin(w: np.ndarray) -> np.ndarray:
    """PyTorch Linear (O, I) -> Flax Linear (I, O)."""
    return np.ascontiguousarray(w.T)


def _ct2d(w: np.ndarray) -> np.ndarray:
    """PyTorch ConvTranspose2d (I, O, kH, kW) -> Flax ConvTranspose (kH, kW, O, I)."""
    return np.ascontiguousarray(np.transpose(w, (2, 3, 1, 0)))


def _to_jax_dict_from_hf(hf: dict[str, np.ndarray], cfg: Qwen3VLRefConfig) -> dict[str, np.ndarray]:
    """Directly map HuggingFace WeDetect-Ref weight keys to Flax NNX flat-state keys."""
    out: dict[str, np.ndarray] = {}

    # 1. Vision encoder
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

    def _map_merger(hp: str, jp: str) -> None:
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

    # 2. Language decoder (+ optional untied lm_head)
    emb_w = hf["model.language_model.embed_tokens.weight"]
    out["embed_tokens.embedding"] = np.ascontiguousarray(emb_w)
    out["norm.weight"] = np.ascontiguousarray(hf["model.language_model.norm.weight"])
    if "lm_head.weight" in hf and (
        not cfg.text.tie_word_embeddings or not np.array_equal(hf["lm_head.weight"], emb_w)
    ):
        out["lm_head.kernel"] = _lin(hf["lm_head.weight"])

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
    from wedetect_jax.weights.convert_wedetect import save_jax_safetensors

    cfg = Qwen3VLRefConfig.from_variant(variant)
    hf = _load_sharded_hf_safetensors(Path(hf_dir))
    jax_weights = _to_jax_dict_from_hf(hf, cfg)
    return save_jax_safetensors(
        {k: jnp.asarray(v, dtype=jnp.bfloat16) for k, v in jax_weights.items()},
        out_path,
    )


def _install_quantized_placeholders(
    module: nnx.Module,
    int8_prefixes: set[str],
    fp8_prefixes: dict[str, jnp.dtype],
    int4_prefixes: dict[str, tuple[int, jnp.dtype]],
    mxfp8_prefixes: set[str],
    nvfp4_prefixes: set[str],
    embed_quant_map: dict[str, tuple[int, jnp.dtype]],
    out_dtype: jnp.dtype,
    int8_mode: str,
) -> None:
    """Replace abstract ``nnx.Linear`` / ``nnx.Embed`` submodules matching quantized keys."""
    if not (
        int8_prefixes
        or fp8_prefixes
        or int4_prefixes
        or mxfp8_prefixes
        or nvfp4_prefixes
        or embed_quant_map
    ):
        return

    def _make_replacement(child: nnx.Module, cpath: str) -> nnx.Module | None:
        if isinstance(child, nnx.Embed) and cpath in embed_quant_map:
            bits, sc_dt = embed_quant_map[cpath]
            v_dim, d_dim = child.embedding[...].shape
            if bits == 8:
                return QuantizedEmbed(
                    w_q=jnp.zeros((v_dim, d_dim), dtype=jnp.int8),
                    w_scale=jnp.ones((v_dim, 1), dtype=sc_dt),
                    bits=8,
                    out_dtype=out_dtype,
                )
            return QuantizedEmbed(
                w_q=jnp.zeros((v_dim, d_dim // 2), dtype=jnp.uint8),
                w_scale=jnp.ones((v_dim, 1), dtype=sc_dt),
                bits=4,
                out_dtype=out_dtype,
            )
        if not isinstance(child, nnx.Linear):
            return None
        in_f, out_f = child.kernel[...].shape
        b = jnp.zeros((out_f,), dtype=out_dtype) if child.bias is not None else None
        if cpath in int8_prefixes:
            return QuantizedLinear(
                w_q=jnp.zeros((in_f, out_f), dtype=jnp.int8),
                w_scale=jnp.ones((1, out_f), dtype=jnp.float32),
                bias=b,
                mode=int8_mode,
                out_dtype=out_dtype,
            )
        if cpath in fp8_prefixes:
            return FP8Linear(
                qvalue=jnp.zeros((in_f, out_f), dtype=jnp.float8_e4m3fn),
                scale=jnp.ones((1, out_f), dtype=fp8_prefixes[cpath]),
                bias=b,
                out_dtype=out_dtype,
            )
        if cpath in int4_prefixes:
            num_groups, sc_dt = int4_prefixes[cpath]
            return Int4Linear(
                w_q4_u8=jnp.zeros((in_f, out_f // 2), dtype=jnp.uint8),
                w_scale=jnp.ones((num_groups, 1, out_f), dtype=sc_dt),
                bias=b,
                out_dtype=out_dtype,
            )
        if cpath in mxfp8_prefixes:
            return MXFP8Linear(
                w_mxfp8=jnp.zeros((out_f, in_f), dtype=jnp.float8_e4m3fn),
                w_e8m0_u8=jnp.zeros((out_f, in_f // 32), dtype=jnp.uint8),
                bias=b,
                out_dtype=out_dtype,
            )
        if cpath in nvfp4_prefixes:
            return NVFP4Linear(
                w_fp4_u8=jnp.zeros((out_f, in_f // 2), dtype=jnp.uint8),
                w_block_scale=jnp.ones((out_f, in_f // 16), dtype=jnp.float8_e4m3fn),
                w_global_scale=jnp.ones((), dtype=jnp.float32),
                bias=b,
                out_dtype=out_dtype,
            )
        return None

    def _walk(obj: nnx.Module | nnx.List, prefix: str) -> None:
        if isinstance(obj, nnx.List):
            for idx in range(len(obj)):
                child = obj[idx]
                cpath = f"{prefix}.{idx}" if prefix else str(idx)
                rep = _make_replacement(child, cpath) if isinstance(child, nnx.Module) else None
                if rep is not None:
                    obj[idx] = rep
                elif isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child, cpath)
            return

        if isinstance(obj, nnx.Module):
            for attr, child in list(vars(obj).items()):
                if attr.startswith("_"):
                    continue
                cpath = f"{prefix}.{attr}" if prefix else attr
                rep = _make_replacement(child, cpath) if isinstance(child, nnx.Module) else None
                if rep is not None:
                    setattr(obj, attr, rep)
                elif isinstance(child, (nnx.Module, nnx.List)):
                    _walk(child, cpath)

    _walk(module, "")


def load_ref_safetensors(
    variant: str | Qwen3VLRefConfig,
    safetensors_path: str | Path,
    dtype: DTypeLike | None = None,
    attn_impl: AttnImpl = "cudnn",
    fused_proj: bool | None = None,
    prune_last_layer: bool = True,
    roi_sampling_ratio: int = 4,
    use_scan: bool = False,
    int8_mode: str = "w8a8",
    *,
    param_dtype: DTypeLike | None = None,
) -> WeDetectRefModel:
    """Instantiate ``WeDetectRefModel`` and auto-load any of the 4 Safetensors formats.

    Auto-detects:
      - Unfused vs fused QKV / Gate+Up projections (and fuses or splits on the fly if
        ``fused_proj`` is explicitly specified for float checkpoints).
      - ``QuantizedLinear`` INT8 (``*.w_q`` / ``*.w_scale``) and ``FP8Linear`` FP8
        (``*.kernel.array.qvalue`` / ``*.kernel.array.scale``) weights.
      - Untied ``lm_head.kernel`` if present in the checkpoint.
    """
    cfg = (
        variant if isinstance(variant, Qwen3VLRefConfig) else Qwen3VLRefConfig.from_variant(variant)
    )

    with _MmapSafetensors(safetensors_path) as f:
        avail_keys = f.keys()

        if "lm_head.kernel" in avail_keys and cfg.text.tie_word_embeddings:
            cfg = replace(cfg, text=replace(cfg.text, tie_word_embeddings=False))

        ckpt_is_fused = any(".qkv_proj." in k for k in avail_keys)
        embed_quant_map: dict[str, tuple[int, jnp.dtype]] = {}
        int8_prefixes: set[str] = set()
        fp8_prefixes: dict[str, jnp.dtype] = {}
        int4_prefixes: dict[str, tuple[int, jnp.dtype]] = {}
        mxfp8_prefixes: set[str] = set()
        nvfp4_prefixes: set[str] = set()

        for k in avail_keys:
            if k.endswith(".w_q"):
                pref = k[: -len(".w_q")]
                if pref == "embed_tokens":
                    sc_dt = _SAFETENSORS_DTYPE_MAP.get(
                        f.get_dtype_str(f"{pref}.w_scale"), jnp.dtype(jnp.bfloat16)
                    )
                    embed_quant_map[pref] = (8, sc_dt)
                else:
                    int8_prefixes.add(pref)
            elif k.endswith(".w_q4_u8"):
                pref = k[: -len(".w_q4_u8")]
                sc_key = f"{pref}.w_scale"
                sc_dt = _SAFETENSORS_DTYPE_MAP.get(f.get_dtype_str(sc_key), jnp.dtype(jnp.float16))
                if pref == "embed_tokens":
                    embed_quant_map[pref] = (4, sc_dt)
                else:
                    sc_shape = f.tensors_meta[sc_key]["shape"]
                    assert isinstance(sc_shape, list)
                    int4_prefixes[pref] = (sc_shape[0], sc_dt)
            elif k.endswith(".w_mxfp8"):
                mxfp8_prefixes.add(k[: -len(".w_mxfp8")])
            elif k.endswith(".w_fp4_u8"):
                nvfp4_prefixes.add(k[: -len(".w_fp4_u8")])
            elif k.endswith(".kernel.array.qvalue"):
                pref = k[: -len(".kernel.array.qvalue")]
                sc_key = f"{pref}.kernel.array.scale"
                sc_st_dt = f.get_dtype_str(sc_key)
                fp8_prefixes[pref] = _SAFETENSORS_DTYPE_MAP.get(sc_st_dt, jnp.dtype(jnp.bfloat16))

        is_quantized = bool(
            int8_prefixes or fp8_prefixes or int4_prefixes or mxfp8_prefixes or nvfp4_prefixes
        )
        if fused_proj is None or (is_quantized and fused_proj != ckpt_is_fused):
            resolved_fused = ckpt_is_fused
        else:
            resolved_fused = fused_proj

        if dtype is None:
            st_dt = f.get_dtype_str("norm.weight")
            resolved_dtype = _SAFETENSORS_DTYPE_MAP.get(st_dt, jnp.dtype(jnp.bfloat16))
        else:
            resolved_dtype = jnp.dtype(dtype)
        resolved_param_dtype = resolved_dtype if param_dtype is None else jnp.dtype(param_dtype)

        def _build_abstract() -> WeDetectRefModel:
            m = WeDetectRefModel(
                cfg,
                dtype=resolved_dtype,
                param_dtype=resolved_param_dtype,
                attn_impl=attn_impl,
                roi_sampling_ratio=roi_sampling_ratio,
                fused_proj=resolved_fused,
                prune_last_layer=prune_last_layer,
                use_scan=use_scan,
                rngs=nnx.Rngs(0),
            )
            _install_quantized_placeholders(
                m,
                int8_prefixes=int8_prefixes,
                fp8_prefixes=fp8_prefixes,
                int4_prefixes=int4_prefixes,
                mxfp8_prefixes=mxfp8_prefixes,
                nvfp4_prefixes=nvfp4_prefixes,
                embed_quant_map=embed_quant_map,
                out_dtype=resolved_dtype,
                int8_mode=int8_mode,
            )
            return m

        abs_model = nnx.eval_shape(_build_abstract)
        graphdef, abs_state = nnx.split(abs_model)
        flat_abs = list(nnx.to_flat_state(abs_state))

        q_dim = cfg.text.num_attention_heads * cfg.text.head_dim
        kv_dim = cfg.text.num_key_value_heads * cfg.text.head_dim
        inter_dim = cfg.text.intermediate_size

        loaded_items = []
        for path, leaf in flat_abs:
            key = ".".join(str(p) for p in path)
            if key in avail_keys:
                val = jax.device_put(f.get_tensor(key))
            elif resolved_fused and key.endswith(".qkv_proj.kernel"):
                pref = key[: -len(".qkv_proj.kernel")]
                q = f.get_tensor(f"{pref}.q_proj.kernel")
                k = f.get_tensor(f"{pref}.k_proj.kernel")
                v = f.get_tensor(f"{pref}.v_proj.kernel")
                val = jax.device_put(jnp.concatenate([q, k, v], axis=-1))
            elif resolved_fused and key.endswith(".gate_up_proj.kernel"):
                pref = key[: -len(".gate_up_proj.kernel")]
                g = f.get_tensor(f"{pref}.gate_proj.kernel")
                u = f.get_tensor(f"{pref}.up_proj.kernel")
                val = jax.device_put(jnp.concatenate([g, u], axis=-1))
            elif not resolved_fused and key.endswith(
                (".q_proj.kernel", ".k_proj.kernel", ".v_proj.kernel")
            ):
                pref, proj_name, _ = key.rsplit(".", 2)
                qkv = f.get_tensor(f"{pref}.qkv_proj.kernel")
                if proj_name == "q_proj":
                    sl = qkv[..., :q_dim]
                elif proj_name == "k_proj":
                    sl = qkv[..., q_dim : q_dim + kv_dim]
                else:
                    sl = qkv[..., q_dim + kv_dim :]
                val = jax.device_put(sl)
            elif not resolved_fused and key.endswith((".gate_proj.kernel", ".up_proj.kernel")):
                pref, proj_name, _ = key.rsplit(".", 2)
                gu = f.get_tensor(f"{pref}.gate_up_proj.kernel")
                sl = gu[..., :inter_dim] if proj_name == "gate_proj" else gu[..., inter_dim:]
                val = jax.device_put(sl)
            else:
                raise KeyError(f"Missing key {key!r} in {safetensors_path}")

            if (
                jnp.issubdtype(leaf.dtype, jnp.floating)
                and leaf.dtype != jnp.float8_e4m3fn
                and val.dtype != leaf.dtype
            ):
                val = val.astype(leaf.dtype)
            if val.shape != leaf.shape:
                raise ValueError(f"Shape mismatch for {key}: {val.shape} vs {leaf.shape}")
            loaded_items.append((path, val))

    state = nnx.from_flat_state(loaded_items)
    return nnx.merge(graphdef, state)
