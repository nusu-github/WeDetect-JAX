"""Convert WeDetect / WeDetect-Uni PyTorch checkpoints (.pth) to JAX NHWC Safetensors.

Zero mmcv/mmdet/mmengine runtime dependency: stubs OpenMMLab metadata objects during
unpickling, extracts raw tensors, transposes Conv/Linear/ConvTranspose weights to native
Flax NNX NHWC layout, and saves canonical ``.safetensors`` files.
"""

import io
import pickle
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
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


def load_pth_state_dict(pth_path: str | Path) -> dict[str, np.ndarray]:
    """Load PyTorch ``.pth`` checkpoint state_dict as CPU float32 NumPy arrays."""
    import torch

    ckpt = torch.load(
        str(pth_path),
        map_location="cpu",
        weights_only=False,
        pickle_module=_SafePickleModule,
    )
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    out: dict[str, np.ndarray] = {}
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


def _set_param(param: Any, arr: np.ndarray) -> None:
    assert param is not None, "Expected non-None Flax NNX parameter/batch-stat"
    param[...] = jnp.asarray(arr)


def _assign_conv_bn(
    mod: ConvBNAct, sd: dict[str, np.ndarray], prefix: str, style: str = "block"
) -> None:
    if style == "block":
        c_pref = f"{prefix}.block.conv"
        b_pref = f"{prefix}.block.bn"
    else:
        c_pref = f"{prefix}.conv"
        b_pref = f"{prefix}.bn"

    _set_param(mod.conv.kernel, _pt_conv2d(sd[f"{c_pref}.weight"]))
    if mod.conv.bias is not None and f"{c_pref}.bias" in sd:
        _set_param(mod.conv.bias, sd[f"{c_pref}.bias"])
    assert mod.bn is not None, (
        "populate_vision_from_pth requires unfused ConvBNAct (fused_bn=False)"
    )
    _set_param(mod.bn.scale, sd[f"{b_pref}.weight"])
    _set_param(mod.bn.bias, sd[f"{b_pref}.bias"])
    _set_param(mod.bn.mean, sd[f"{b_pref}.running_mean"])
    _set_param(mod.bn.var, sd[f"{b_pref}.running_var"])


def _assign_bottle_rep(mod: BottleRep, sd: dict[str, np.ndarray], prefix: str) -> None:
    _assign_conv_bn(mod.conv1, sd, f"{prefix}.conv1", style="block")
    _assign_conv_bn(mod.conv2, sd, f"{prefix}.conv2", style="block")
    if mod.use_alpha:
        _set_param(mod.alpha, sd[f"{prefix}.alpha"].reshape((1,)))


def _assign_rep_block(mod: RepBlock, sd: dict[str, np.ndarray], prefix: str) -> None:
    _assign_bottle_rep(mod.conv1, sd, f"{prefix}.conv1")
    for idx, blk in enumerate(mod.blocks):
        _assign_bottle_rep(blk, sd, f"{prefix}.block.{idx}")


def _assign_bepc3(mod: BepC3, sd: dict[str, np.ndarray], prefix: str) -> None:
    _assign_conv_bn(mod.cv1, sd, f"{prefix}.cv1", style="block")
    _assign_conv_bn(mod.cv2, sd, f"{prefix}.cv2", style="block")
    _assign_conv_bn(mod.cv3, sd, f"{prefix}.cv3", style="block")
    _assign_rep_block(mod.m, sd, f"{prefix}.m")


def _assign_bifusion(mod: BiFusion, sd: dict[str, np.ndarray], prefix: str) -> None:
    _assign_conv_bn(mod.cv1, sd, f"{prefix}.cv1", style="block")
    _assign_conv_bn(mod.cv2, sd, f"{prefix}.cv2", style="block")
    _assign_conv_bn(mod.cv3, sd, f"{prefix}.cv3", style="block")
    _assign_conv_bn(mod.downsample, sd, f"{prefix}.downsample", style="block")
    _set_param(
        mod.upsample.kernel,
        _pt_conv_transpose2d(sd[f"{prefix}.upsample.upsample_transpose.weight"]),
    )
    _set_param(mod.upsample.bias, sd[f"{prefix}.upsample.upsample_transpose.bias"])


def populate_vision_from_pth(
    model: WeDetectVisionTower | WeDetectProposalTower,
    sd: dict[str, np.ndarray],
) -> None:
    """Populate a Flax NNX WeDetect vision or proposal tower from a raw mmdet state_dict."""
    # --- 1. ConvNeXt Backbone ---
    bp = "backbone.image_model.model"
    _set_param(
        model.backbone.stem_conv.kernel, _pt_conv2d(sd[f"{bp}.downsample_layers.0.0.weight"])
    )
    _set_param(model.backbone.stem_conv.bias, sd[f"{bp}.downsample_layers.0.0.bias"])
    _set_param(model.backbone.stem_norm.scale, sd[f"{bp}.downsample_layers.0.1.weight"])
    _set_param(model.backbone.stem_norm.bias, sd[f"{bp}.downsample_layers.0.1.bias"])

    for i in range(3):
        _set_param(
            model.backbone.downsample_norms[i].scale,
            sd[f"{bp}.downsample_layers.{i + 1}.0.weight"],
        )
        _set_param(
            model.backbone.downsample_norms[i].bias,
            sd[f"{bp}.downsample_layers.{i + 1}.0.bias"],
        )
        _set_param(
            model.backbone.downsample_convs[i].kernel,
            _pt_conv2d(sd[f"{bp}.downsample_layers.{i + 1}.1.weight"]),
        )
        _set_param(
            model.backbone.downsample_convs[i].bias,
            sd[f"{bp}.downsample_layers.{i + 1}.1.bias"],
        )

    for s_idx, stage in enumerate(model.backbone.stages):
        for b_idx, blk in enumerate(stage):
            p = f"{bp}.stages.{s_idx}.{b_idx}"
            _set_param(blk.dwconv.kernel, _pt_conv2d(sd[f"{p}.dwconv.weight"]))
            _set_param(blk.dwconv.bias, sd[f"{p}.dwconv.bias"])
            _set_param(blk.norm.scale, sd[f"{p}.norm.weight"])
            _set_param(blk.norm.bias, sd[f"{p}.norm.bias"])
            _set_param(blk.pwconv1.kernel, _pt_linear(sd[f"{p}.pwconv1.weight"]))
            _set_param(blk.pwconv1.bias, sd[f"{p}.pwconv1.bias"])
            _set_param(blk.pwconv2.kernel, _pt_linear(sd[f"{p}.pwconv2.weight"]))
            _set_param(blk.pwconv2.bias, sd[f"{p}.pwconv2.bias"])
            _set_param(blk.gamma, sd[f"{p}.gamma"])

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
            _set_param(br.proj.kernel, _pt_conv2d(sd[f"{hp}.{branch_name}.{lvl}.2.weight"]))
            _set_param(br.proj.bias, sd[f"{hp}.{branch_name}.{lvl}.2.bias"])

        cp = f"{hp}.cls_contrasts.{lvl}"
        ch = head.cls_contrasts[lvl]
        assert ch.norm is not None, "populate_vision_from_pth requires unfused BNContrastiveHead"
        _set_param(ch.norm.scale, sd[f"{cp}.norm.weight"])
        _set_param(ch.norm.bias, sd[f"{cp}.norm.bias"])
        _set_param(ch.norm.mean, sd[f"{cp}.norm.running_mean"])
        _set_param(ch.norm.var, sd[f"{cp}.norm.running_var"])
        _set_param(ch.bias, sd[f"{cp}.bias"].reshape(()))
        _set_param(ch.logit_scale, sd[f"{cp}.logit_scale"].reshape(()))

    # --- 4. Proposal embeddings (WeDetect-Uni) ---
    if isinstance(model, WeDetectProposalTower):
        _set_param(model.embeddings, sd["embeddings"])


def populate_text_from_pth(model: XLMRobertaTextTower, sd: dict[str, np.ndarray]) -> None:
    """Populate a Flax NNX XLM-RoBERTa text tower from a raw WeDetect state_dict."""
    tp = "backbone.text_model.model"
    emb = model.embeddings
    _set_param(emb.word_embeddings.embedding, sd[f"{tp}.embeddings.word_embeddings.weight"])
    _set_param(emb.position_embeddings.embedding, sd[f"{tp}.embeddings.position_embeddings.weight"])
    _set_param(
        emb.token_type_embeddings.embedding,
        sd[f"{tp}.embeddings.token_type_embeddings.weight"],
    )
    _set_param(emb.layer_norm.scale, sd[f"{tp}.embeddings.LayerNorm.weight"])
    _set_param(emb.layer_norm.bias, sd[f"{tp}.embeddings.LayerNorm.bias"])

    for idx, layer in enumerate(model.layers):
        lp = f"{tp}.encoder.layer.{idx}"
        _set_param(layer.query.kernel, _pt_linear(sd[f"{lp}.attention.self.query.weight"]))
        _set_param(layer.query.bias, sd[f"{lp}.attention.self.query.bias"])
        _set_param(layer.key.kernel, _pt_linear(sd[f"{lp}.attention.self.key.weight"]))
        _set_param(layer.key.bias, sd[f"{lp}.attention.self.key.bias"])
        _set_param(layer.value.kernel, _pt_linear(sd[f"{lp}.attention.self.value.weight"]))
        _set_param(layer.value.bias, sd[f"{lp}.attention.self.value.bias"])
        _set_param(layer.attn_out.kernel, _pt_linear(sd[f"{lp}.attention.output.dense.weight"]))
        _set_param(layer.attn_out.bias, sd[f"{lp}.attention.output.dense.bias"])
        _set_param(layer.attn_ln.scale, sd[f"{lp}.attention.output.LayerNorm.weight"])
        _set_param(layer.attn_ln.bias, sd[f"{lp}.attention.output.LayerNorm.bias"])

        _set_param(layer.intermediate.kernel, _pt_linear(sd[f"{lp}.intermediate.dense.weight"]))
        _set_param(layer.intermediate.bias, sd[f"{lp}.intermediate.dense.bias"])
        _set_param(layer.output_dense.kernel, _pt_linear(sd[f"{lp}.output.dense.weight"]))
        _set_param(layer.output_dense.bias, sd[f"{lp}.output.dense.bias"])
        _set_param(layer.output_ln.scale, sd[f"{lp}.output.LayerNorm.weight"])
        _set_param(layer.output_ln.bias, sd[f"{lp}.output.LayerNorm.bias"])

    _set_param(model.head.kernel, _pt_linear(sd["backbone.text_model.head.weight"]))
    _set_param(model.head.bias, sd["backbone.text_model.head.bias"])


# --------------------------------------------------------------------------- #
#  Flax NNX State <-> flat Safetensors serialization                          #
# --------------------------------------------------------------------------- #
def _flatten_nnx_state(module: nnx.Module) -> dict[str, np.ndarray]:
    state = nnx.state(module)
    flat: dict[str, np.ndarray] = {}
    for path, leaf in nnx.to_flat_state(state):
        key = ".".join(str(p) for p in path)
        arr = np.asarray(leaf)
        flat[key] = np.ascontiguousarray(arr)
    return flat


def _load_flat_into_nnx(
    module: nnx.Module, flat: dict[str, np.ndarray], dtype: DTypeLike | None = None
) -> None:
    state = nnx.state(module)
    flat_items = list(nnx.to_flat_state(state))
    updated = []
    for path, _leaf in flat_items:
        key = ".".join(str(p) for p in path)
        if key not in flat:
            raise KeyError(f"Missing key {key!r} in safetensors file.")
        val = jnp.asarray(flat[key])
        if dtype is not None and jnp.issubdtype(val.dtype, jnp.floating):
            val = val.astype(dtype)
        updated.append((path, val))
    nnx.update(module, nnx.from_flat_state(updated))


def fold_vision_weights_dict(flat: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fold BatchNorm (neck + head + contrastive) and ConvNeXt LayerScale gamma in FP64.

    Produces an exact inference-equivalent weight dict for ``WeDetectVisionTower(..., fused=True)``
    or ``WeDetectProposalTower(..., fused=True)``:
      1. Eliminates ~50 separate BatchNorm ops in CSPRepBiFPANNeck and YOLOWorldHead.
      2. Eliminates 3 contrastive BatchNorms by folding into ``cls_preds.{lvl}.proj``.
      3. Eliminates 18-36 ConvNeXt ``gamma`` multiplies by folding into ``pwconv2``.
      4. Computes ``scale / sqrt(var + eps)`` in FP64 before casting to FP16/BF16,
         preventing low-precision BN variance precision collapse.
    """
    # If already folded (no *.bn.var keys and no *.gamma keys), return a shallow copy.
    if not any(k.endswith((".bn.var", ".gamma")) for k in flat):
        return dict(flat)

    out: dict[str, np.ndarray] = dict(flat)

    # 1. Fold ConvBNAct: <prefix>.conv.{kernel[,bias]} + <prefix>.bn.{scale,bias,mean,var}
    bn_prefixes = sorted(k[: -len(".bn.var")] for k in flat if k.endswith(".bn.var"))
    for pref in bn_prefixes:
        eps = 1e-3 if pref.startswith("bbox_head.") else 1e-5
        w = out[f"{pref}.conv.kernel"].astype(np.float64)  # (kH, kW, I, O)
        b_key = f"{pref}.conv.bias"
        b = (
            out[b_key].astype(np.float64)
            if b_key in out
            else np.zeros((w.shape[-1],), dtype=np.float64)
        )
        scale = out.pop(f"{pref}.bn.scale").astype(np.float64)
        bias = out.pop(f"{pref}.bn.bias").astype(np.float64)
        mean = out.pop(f"{pref}.bn.mean").astype(np.float64)
        var = out.pop(f"{pref}.bn.var").astype(np.float64)

        inv_std = scale / np.sqrt(var + eps)
        out[f"{pref}.conv.kernel"] = np.ascontiguousarray(
            (w * inv_std[None, None, None, :]).astype(np.float32)
        )
        out[f"{pref}.conv.bias"] = np.ascontiguousarray(
            ((b - mean) * inv_std + bias).astype(np.float32)
        )

    # 2. Fold BNContrastiveHead.norm into cls_preds.{lvl}.proj (1x1 Conv with bias)
    contrast_lvls = sorted(
        k.split(".")[2]
        for k in list(out.keys())
        if k.startswith("bbox_head.cls_contrasts.") and k.endswith(".norm.var")
    )
    for lvl in contrast_lvls:
        cp = f"bbox_head.cls_contrasts.{lvl}.norm"
        pp = f"bbox_head.cls_preds.{lvl}.proj"
        w = out[f"{pp}.kernel"].astype(np.float64)
        b = out[f"{pp}.bias"].astype(np.float64)
        scale = out.pop(f"{cp}.scale").astype(np.float64)
        bias = out.pop(f"{cp}.bias").astype(np.float64)
        mean = out.pop(f"{cp}.mean").astype(np.float64)
        var = out.pop(f"{cp}.var").astype(np.float64)

        inv_std = scale / np.sqrt(var + 1e-3)
        out[f"{pp}.kernel"] = np.ascontiguousarray(
            (w * inv_std[None, None, None, :]).astype(np.float32)
        )
        out[f"{pp}.bias"] = np.ascontiguousarray(((b - mean) * inv_std + bias).astype(np.float32))

    # 3. Fold ConvNeXtBlock.gamma into pwconv2.{kernel,bias}
    gamma_keys = sorted(k for k in list(out.keys()) if k.endswith(".gamma"))
    for gk in gamma_keys:
        pref = gk[: -len(".gamma")]
        gamma = out.pop(gk).astype(np.float64)  # (C,)
        w = out[f"{pref}.pwconv2.kernel"].astype(np.float64)  # (4C, C)
        b = out[f"{pref}.pwconv2.bias"].astype(np.float64)  # (C,)
        out[f"{pref}.pwconv2.kernel"] = np.ascontiguousarray(
            (w * gamma[None, :]).astype(np.float32)
        )
        out[f"{pref}.pwconv2.bias"] = np.ascontiguousarray((b * gamma).astype(np.float32))

    return out


def save_nnx_safetensors(module: nnx.Module, out_path: str | Path) -> Path:
    """Save an NNX module's complete parameter + batch-stat state to ``.safetensors``."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(_flatten_nnx_state(module), str(out))
    return out


def load_vision_safetensors(
    variant: str,
    safetensors_path: str | Path,
    dtype: DTypeLike = jnp.float32,
    fused: bool = False,
) -> WeDetectVisionTower:
    """Instantiate a ``WeDetectVisionTower`` and load JAX Safetensors weights.

    When ``fused=True``, folds all BatchNorm layers and ConvNeXt LayerScale ``gamma``
    in FP64 before casting to ``dtype`` (optimal for Turing FP16, Blackwell BF16, and LiteRT).
    """
    cfg = WeDetectConfig.from_variant(variant)
    model = WeDetectVisionTower(cfg, dtype=dtype, param_dtype=dtype, fused=fused, rngs=nnx.Rngs(0))
    flat = load_file(str(safetensors_path))
    if fused:
        flat = fold_vision_weights_dict(flat)
    _load_flat_into_nnx(model, flat, dtype=dtype)
    return model


def load_text_safetensors(
    lang_variant: str,
    safetensors_path: str | Path,
    dtype: DTypeLike = jnp.float32,
) -> XLMRobertaTextTower:
    """Instantiate an ``XLMRobertaTextTower`` and load JAX Safetensors weights."""
    cfg = XLMRobertaConfig.large() if lang_variant == "large" else XLMRobertaConfig.base()
    model = XLMRobertaTextTower(cfg, dtype=dtype, param_dtype=dtype, rngs=nnx.Rngs(0))
    _load_flat_into_nnx(model, load_file(str(safetensors_path)), dtype=dtype)
    return model


def load_proposal_safetensors(
    variant: str,
    safetensors_path: str | Path,
    dtype: DTypeLike = jnp.float32,
    fused: bool = False,
) -> WeDetectProposalTower:
    """Instantiate a ``WeDetectProposalTower`` (Uni/Anything) and load JAX Safetensors."""
    cfg = WeDetectConfig.from_variant(variant)
    model = WeDetectProposalTower(
        cfg, dtype=dtype, param_dtype=dtype, fused=fused, rngs=nnx.Rngs(0)
    )
    flat = load_file(str(safetensors_path))
    if fused:
        flat = fold_vision_weights_dict(flat)
    _load_flat_into_nnx(model, flat, dtype=dtype)
    return model


def convert_wedetect_checkpoint(
    pth_path: str | Path,
    out_dir: str | Path,
    variant: str,
    is_uni: bool = False,
) -> tuple[Path, Path | None]:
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
    vis_path = save_nnx_safetensors(
        vis_model, out_dir / f"wedetect_{variant}_vision_jax.safetensors"
    )

    txt_cfg = (
        XLMRobertaConfig.large() if cfg.language_variant == "large" else XLMRobertaConfig.base()
    )
    txt_model = XLMRobertaTextTower(txt_cfg, rngs=nnx.Rngs(0))
    populate_text_from_pth(txt_model, sd)
    txt_path = save_nnx_safetensors(txt_model, out_dir / f"wedetect_{variant}_text_jax.safetensors")
    return vis_path, txt_path
