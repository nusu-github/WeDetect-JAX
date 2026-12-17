"""Convert WeDetect / WeDetect-Uni PyTorch checkpoints (.pth) to JAX NHWC Safetensors.

Zero mmcv/mmdet/mmengine runtime dependency: stubs OpenMMLab metadata objects during
unpickling, extracts raw tensors, transposes Conv/Linear/ConvTranspose weights to native
Flax NNX NHWC layout, and saves canonical ``.safetensors`` files.
"""

from pathlib import Path
import io
import pickle
from typing import Any, Dict, Optional, Tuple

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file, save_file

from wedetect_jax.config import WeDetectConfig, XLMRobertaConfig
from wedetect_jax.models.neck import BepC3, BiFusion, BottleRep, ConvBNAct, RepBlock
from wedetect_jax.models.wedetect import WeDetectProposalTower, WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower


# --------------------------------------------------------------------------- #
#  mmengine-free .pth loader                                                  #
# --------------------------------------------------------------------------- #
class _DummyMetaCls(type):
    def __getattr__(cls, name: str):
        return lambda *a, **kw: _DummyMeta()


class _DummyMeta(metaclass=_DummyMetaCls):
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __getattr__(self, name: str):
        return _DummyMeta()

    def __call__(self, *args, **kwargs):
        return _DummyMeta()


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith(("mmengine", "mmdet", "mmcv")):
            return _DummyMeta
        return super().find_class(module, name)


class _SafePickleModule:
    Unpickler = _SafeUnpickler
    load = staticmethod(lambda f, **kw: _SafeUnpickler(f).load())
    loads = staticmethod(lambda b, **kw: _SafeUnpickler(io.BytesIO(b)).load())


def load_pth_state_dict(pth_path: str | Path) -> Dict[str, np.ndarray]:
    """Load PyTorch ``.pth`` checkpoint state_dict as CPU float32 NumPy arrays."""
    import torch

    ckpt = torch.load(
        str(pth_path),
        map_location="cpu",
        weights_only=False,
        pickle_module=_SafePickleModule,
    )
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    out: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if hasattr(v, "detach"):
            arr = v.detach().cpu().numpy()
            if arr.dtype == np.float16 or str(v.dtype) == "torch.bfloat16":
                arr = v.detach().float().cpu().numpy()
            out[k] = arr
    return out


# --------------------------------------------------------------------------- #
#  PyTorch -> Flax NNX tensor helpers                                         #
# --------------------------------------------------------------------------- #
def _pt_conv2d(w: np.ndarray) -> np.ndarray:
    """PyTorch Conv2d (O, I, kH, kW) -> Flax Conv (kH, kW, I, O)."""
    return np.ascontiguousarray(np.transpose(w, (2, 3, 1, 0)))


def _pt_conv_transpose2d(w: np.ndarray) -> np.ndarray:
    """PyTorch ConvTranspose2d (I, O, kH, kW) -> Flax ConvTranspose (kH, kW, O, I)."""
    return np.ascontiguousarray(np.transpose(w, (2, 3, 1, 0)))


def _pt_linear(w: np.ndarray) -> np.ndarray:
    """PyTorch Linear (O, I) -> Flax Linear (I, O)."""
    return np.ascontiguousarray(w.T)


def _assign_conv_bn(
    mod: ConvBNAct, sd: Dict[str, np.ndarray], prefix: str, style: str = "block"
) -> None:
    if style == "block":
        c_pref = f"{prefix}.block.conv"
        b_pref = f"{prefix}.block.bn"
    else:
        c_pref = f"{prefix}.conv"
        b_pref = f"{prefix}.bn"

    mod.conv.kernel[...] = jnp.asarray(_pt_conv2d(sd[f"{c_pref}.weight"]))
    if mod.conv.bias is not None and f"{c_pref}.bias" in sd:
        mod.conv.bias[...] = jnp.asarray(sd[f"{c_pref}.bias"])
    mod.bn.scale[...] = jnp.asarray(sd[f"{b_pref}.weight"])
    mod.bn.bias[...] = jnp.asarray(sd[f"{b_pref}.bias"])
    mod.bn.mean[...] = jnp.asarray(sd[f"{b_pref}.running_mean"])
    mod.bn.var[...] = jnp.asarray(sd[f"{b_pref}.running_var"])


def _assign_bottle_rep(mod: BottleRep, sd: Dict[str, np.ndarray], prefix: str) -> None:
    _assign_conv_bn(mod.conv1, sd, f"{prefix}.conv1", style="block")
    _assign_conv_bn(mod.conv2, sd, f"{prefix}.conv2", style="block")
    if mod.use_alpha:
        mod.alpha[...] = jnp.asarray(sd[f"{prefix}.alpha"].reshape((1,)))


def _assign_rep_block(mod: RepBlock, sd: Dict[str, np.ndarray], prefix: str) -> None:
    _assign_bottle_rep(mod.conv1, sd, f"{prefix}.conv1")
    for idx, blk in enumerate(mod.blocks):
        _assign_bottle_rep(blk, sd, f"{prefix}.block.{idx}")


def _assign_bepc3(mod: BepC3, sd: Dict[str, np.ndarray], prefix: str) -> None:
    _assign_conv_bn(mod.cv1, sd, f"{prefix}.cv1", style="block")
    _assign_conv_bn(mod.cv2, sd, f"{prefix}.cv2", style="block")
    _assign_conv_bn(mod.cv3, sd, f"{prefix}.cv3", style="block")
    _assign_rep_block(mod.m, sd, f"{prefix}.m")


def _assign_bifusion(mod: BiFusion, sd: Dict[str, np.ndarray], prefix: str) -> None:
    _assign_conv_bn(mod.cv1, sd, f"{prefix}.cv1", style="block")
    _assign_conv_bn(mod.cv2, sd, f"{prefix}.cv2", style="block")
    _assign_conv_bn(mod.cv3, sd, f"{prefix}.cv3", style="block")
    _assign_conv_bn(mod.downsample, sd, f"{prefix}.downsample", style="block")
    mod.upsample.kernel[...] = jnp.asarray(
        _pt_conv_transpose2d(sd[f"{prefix}.upsample.upsample_transpose.weight"])
    )
    mod.upsample.bias[...] = jnp.asarray(
        sd[f"{prefix}.upsample.upsample_transpose.bias"]
    )


def populate_vision_from_pth(
    model: WeDetectVisionTower | WeDetectProposalTower,
    sd: Dict[str, np.ndarray],
) -> None:
    """Populate a Flax NNX WeDetect vision or proposal tower from a raw mmdet state_dict."""
    # --- 1. ConvNeXt Backbone ---
    bp = "backbone.image_model.model"
    model.backbone.stem_conv.kernel[...] = jnp.asarray(
        _pt_conv2d(sd[f"{bp}.downsample_layers.0.0.weight"])
    )
    model.backbone.stem_conv.bias[...] = jnp.asarray(
        sd[f"{bp}.downsample_layers.0.0.bias"]
    )
    model.backbone.stem_norm.scale[...] = jnp.asarray(
        sd[f"{bp}.downsample_layers.0.1.weight"]
    )
    model.backbone.stem_norm.bias[...] = jnp.asarray(
        sd[f"{bp}.downsample_layers.0.1.bias"]
    )

    for i in range(3):
        model.backbone.downsample_norms[i].scale[...] = jnp.asarray(
            sd[f"{bp}.downsample_layers.{i + 1}.0.weight"]
        )
        model.backbone.downsample_norms[i].bias[...] = jnp.asarray(
            sd[f"{bp}.downsample_layers.{i + 1}.0.bias"]
        )
        model.backbone.downsample_convs[i].kernel[...] = jnp.asarray(
            _pt_conv2d(sd[f"{bp}.downsample_layers.{i + 1}.1.weight"])
        )
        model.backbone.downsample_convs[i].bias[...] = jnp.asarray(
            sd[f"{bp}.downsample_layers.{i + 1}.1.bias"]
        )

    for s_idx, stage in enumerate(model.backbone.stages):
        for b_idx, blk in enumerate(stage):
            p = f"{bp}.stages.{s_idx}.{b_idx}"
            blk.dwconv.kernel[...] = jnp.asarray(_pt_conv2d(sd[f"{p}.dwconv.weight"]))
            blk.dwconv.bias[...] = jnp.asarray(sd[f"{p}.dwconv.bias"])
            blk.norm.scale[...] = jnp.asarray(sd[f"{p}.norm.weight"])
            blk.norm.bias[...] = jnp.asarray(sd[f"{p}.norm.bias"])
            blk.pwconv1.kernel[...] = jnp.asarray(_pt_linear(sd[f"{p}.pwconv1.weight"]))
            blk.pwconv1.bias[...] = jnp.asarray(sd[f"{p}.pwconv1.bias"])
            blk.pwconv2.kernel[...] = jnp.asarray(_pt_linear(sd[f"{p}.pwconv2.weight"]))
            blk.pwconv2.bias[...] = jnp.asarray(sd[f"{p}.pwconv2.bias"])
            blk.gamma[...] = jnp.asarray(sd[f"{p}.gamma"])

    # --- 2. CSPRepBiFPANNeck ---
    nk = model.neck
    _assign_conv_bn(nk.reduce_layer0, sd, "neck.reduce_layer0", style="block")
    _assign_bifusion(nk.Bifusion0, sd, "neck.Bifusion0")
    _assign_bepc3(nk.Rep_p4, sd, "neck.Rep_p4")

    _assign_conv_bn(nk.reduce_layer1, sd, "neck.reduce_layer1", style="block")
    _assign_bifusion(nk.Bifusion1, sd, "neck.Bifusion1")
    _assign_bepc3(nk.Rep_p3, sd, "neck.Rep_p3")

    _assign_conv_bn(nk.downsample2, sd, "neck.downsample2", style="block")
    _assign_bepc3(nk.Rep_n3, sd, "neck.Rep_n3")

    _assign_conv_bn(nk.downsample1, sd, "neck.downsample1", style="block")
    _assign_bepc3(nk.Rep_n4, sd, "neck.Rep_n4")

    # --- 3. YOLOWorldHead ---
    hp = "bbox_head.head_module"
    head = model.bbox_head
    for lvl in range(head.num_levels):
        for branch_name, branches in (("cls_preds", head.cls_preds), ("reg_preds", head.reg_preds)):
            br = branches[lvl]
            _assign_conv_bn(br.conv0, sd, f"{hp}.{branch_name}.{lvl}.0", style="head")
            _assign_conv_bn(br.conv1, sd, f"{hp}.{branch_name}.{lvl}.1", style="head")
            br.proj.kernel[...] = jnp.asarray(
                _pt_conv2d(sd[f"{hp}.{branch_name}.{lvl}.2.weight"])
            )
            br.proj.bias[...] = jnp.asarray(sd[f"{hp}.{branch_name}.{lvl}.2.bias"])

        cp = f"{hp}.cls_contrasts.{lvl}"
        ch = head.cls_contrasts[lvl]
        ch.norm.scale[...] = jnp.asarray(sd[f"{cp}.norm.weight"])
        ch.norm.bias[...] = jnp.asarray(sd[f"{cp}.norm.bias"])
        ch.norm.mean[...] = jnp.asarray(sd[f"{cp}.norm.running_mean"])
        ch.norm.var[...] = jnp.asarray(sd[f"{cp}.norm.running_var"])
        ch.bias[...] = jnp.asarray(sd[f"{cp}.bias"].reshape(()))
        ch.logit_scale[...] = jnp.asarray(sd[f"{cp}.logit_scale"].reshape(()))

    # --- 4. Proposal embeddings (WeDetect-Uni) ---
    if isinstance(model, WeDetectProposalTower):
        model.embeddings[...] = jnp.asarray(sd["embeddings"])


def populate_text_from_pth(
    model: XLMRobertaTextTower, sd: Dict[str, np.ndarray]
) -> None:
    """Populate a Flax NNX XLM-RoBERTa text tower from a raw WeDetect state_dict."""
    tp = "backbone.text_model.model"
    emb = model.embeddings
    emb.word_embeddings.embedding[...] = jnp.asarray(
        sd[f"{tp}.embeddings.word_embeddings.weight"]
    )
    emb.position_embeddings.embedding[...] = jnp.asarray(
        sd[f"{tp}.embeddings.position_embeddings.weight"]
    )
    emb.token_type_embeddings.embedding[...] = jnp.asarray(
        sd[f"{tp}.embeddings.token_type_embeddings.weight"]
    )
    emb.layer_norm.scale[...] = jnp.asarray(sd[f"{tp}.embeddings.LayerNorm.weight"])
    emb.layer_norm.bias[...] = jnp.asarray(sd[f"{tp}.embeddings.LayerNorm.bias"])

    for idx, layer in enumerate(model.layers):
        lp = f"{tp}.encoder.layer.{idx}"
        layer.query.kernel[...] = jnp.asarray(
            _pt_linear(sd[f"{lp}.attention.self.query.weight"])
        )
        layer.query.bias[...] = jnp.asarray(sd[f"{lp}.attention.self.query.bias"])
        layer.key.kernel[...] = jnp.asarray(
            _pt_linear(sd[f"{lp}.attention.self.key.weight"])
        )
        layer.key.bias[...] = jnp.asarray(sd[f"{lp}.attention.self.key.bias"])
        layer.value.kernel[...] = jnp.asarray(
            _pt_linear(sd[f"{lp}.attention.self.value.weight"])
        )
        layer.value.bias[...] = jnp.asarray(sd[f"{lp}.attention.self.value.bias"])
        layer.attn_out.kernel[...] = jnp.asarray(
            _pt_linear(sd[f"{lp}.attention.output.dense.weight"])
        )
        layer.attn_out.bias[...] = jnp.asarray(sd[f"{lp}.attention.output.dense.bias"])
        layer.attn_ln.scale[...] = jnp.asarray(
            sd[f"{lp}.attention.output.LayerNorm.weight"]
        )
        layer.attn_ln.bias[...] = jnp.asarray(
            sd[f"{lp}.attention.output.LayerNorm.bias"]
        )

        layer.intermediate.kernel[...] = jnp.asarray(
            _pt_linear(sd[f"{lp}.intermediate.dense.weight"])
        )
        layer.intermediate.bias[...] = jnp.asarray(sd[f"{lp}.intermediate.dense.bias"])
        layer.output_dense.kernel[...] = jnp.asarray(
            _pt_linear(sd[f"{lp}.output.dense.weight"])
        )
        layer.output_dense.bias[...] = jnp.asarray(sd[f"{lp}.output.dense.bias"])
        layer.output_ln.scale[...] = jnp.asarray(sd[f"{lp}.output.LayerNorm.weight"])
        layer.output_ln.bias[...] = jnp.asarray(sd[f"{lp}.output.LayerNorm.bias"])

    model.head.kernel[...] = jnp.asarray(
        _pt_linear(sd["backbone.text_model.head.weight"])
    )
    model.head.bias[...] = jnp.asarray(sd["backbone.text_model.head.bias"])


# --------------------------------------------------------------------------- #
#  Flax NNX State <-> flat Safetensors serialization                          #
# --------------------------------------------------------------------------- #
def _flatten_nnx_state(module: nnx.Module) -> Dict[str, np.ndarray]:
    state = nnx.state(module)
    flat: Dict[str, np.ndarray] = {}
    for path, leaf in nnx.to_flat_state(state):
        key = ".".join(str(p) for p in path)
        arr = np.asarray(leaf)
        flat[key] = np.ascontiguousarray(arr)
    return flat


def _load_flat_into_nnx(
    module: nnx.Module, flat: Dict[str, np.ndarray], dtype: Optional[jnp.dtype] = None
) -> None:
    state = nnx.state(module)
    flat_items = list(nnx.to_flat_state(state))
    updated = []
    for path, leaf in flat_items:
        key = ".".join(str(p) for p in path)
        if key not in flat:
            raise KeyError(f"Missing key {key!r} in safetensors file.")
        val = jnp.asarray(flat[key])
        if dtype is not None and jnp.issubdtype(val.dtype, jnp.floating):
            val = val.astype(dtype)
        updated.append((path, val))
    nnx.update(module, nnx.from_flat_state(updated))


def save_nnx_safetensors(module: nnx.Module, out_path: str | Path) -> Path:
    """Save an NNX module's complete parameter + batch-stat state to ``.safetensors``."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(_flatten_nnx_state(module), str(out))
    return out


def load_vision_safetensors(
    variant: str,
    safetensors_path: str | Path,
    dtype: jnp.dtype = jnp.float32,
) -> WeDetectVisionTower:
    """Instantiate a ``WeDetectVisionTower`` and load JAX Safetensors weights."""
    cfg = WeDetectConfig.from_variant(variant)
    model = WeDetectVisionTower(cfg, dtype=dtype, param_dtype=dtype, rngs=nnx.Rngs(0))
    _load_flat_into_nnx(model, load_file(str(safetensors_path)), dtype=dtype)
    return model


def load_text_safetensors(
    lang_variant: str,
    safetensors_path: str | Path,
    dtype: jnp.dtype = jnp.float32,
) -> XLMRobertaTextTower:
    """Instantiate an ``XLMRobertaTextTower`` and load JAX Safetensors weights."""
    cfg = XLMRobertaConfig.large() if lang_variant == "large" else XLMRobertaConfig.base()
    model = XLMRobertaTextTower(cfg, dtype=dtype, param_dtype=dtype, rngs=nnx.Rngs(0))
    _load_flat_into_nnx(model, load_file(str(safetensors_path)), dtype=dtype)
    return model


def load_proposal_safetensors(
    variant: str,
    safetensors_path: str | Path,
    dtype: jnp.dtype = jnp.float32,
) -> WeDetectProposalTower:
    """Instantiate a ``WeDetectProposalTower`` (Uni/Anything) and load JAX Safetensors."""
    cfg = WeDetectConfig.from_variant(variant)
    model = WeDetectProposalTower(cfg, dtype=dtype, param_dtype=dtype, rngs=nnx.Rngs(0))
    _load_flat_into_nnx(model, load_file(str(safetensors_path)), dtype=dtype)
    return model


def convert_wedetect_checkpoint(
    pth_path: str | Path,
    out_dir: str | Path,
    variant: str,
    is_uni: bool = False,
) -> Tuple[Path, Optional[Path]]:
    """Convert one WeDetect / WeDetect-Uni ``.pth`` file into JAX ``.safetensors`` file(s).

    Returns:
        ``(vision_or_uni_path, text_path_or_none)``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = load_pth_state_dict(pth_path)
    cfg = WeDetectConfig.from_variant(variant)

    if is_uni:
        model = WeDetectProposalTower(cfg, rngs=nnx.Rngs(0))
        populate_vision_from_pth(model, sd)
        uni_path = save_nnx_safetensors(model, out_dir / f"wedetect_{variant}_uni_jax.safetensors")
        return uni_path, None

    vis_model = WeDetectVisionTower(cfg, rngs=nnx.Rngs(0))
    populate_vision_from_pth(vis_model, sd)
    vis_path = save_nnx_safetensors(vis_model, out_dir / f"wedetect_{variant}_vision_jax.safetensors")

    txt_cfg = (
        XLMRobertaConfig.large()
        if cfg.language_variant == "large"
        else XLMRobertaConfig.base()
    )
    txt_model = XLMRobertaTextTower(txt_cfg, rngs=nnx.Rngs(0))
    populate_text_from_pth(txt_model, sd)
    txt_path = save_nnx_safetensors(txt_model, out_dir / f"wedetect_{variant}_text_jax.safetensors")
    return vis_path, txt_path
