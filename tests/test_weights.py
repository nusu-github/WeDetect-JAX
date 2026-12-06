"""Tests for zero-torch PyTorch I/O, safetensors (single/sharded), converters, and Hub download."""

from __future__ import annotations

import functools
import http.server
import io
import json
import os
import pickle
import socketserver
import threading
import zipfile
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from safetensors.flax import save_file as save_flax_safetensors
from safetensors.numpy import save_file as save_np_safetensors

from wedetect_jax.models import (
    NeckConfig,
    WeDetect,
    WeDetectUni,
    build_wedetect,
    build_wedetect_uni,
    wedetect_micro_config,
)
from wedetect_jax.ref import WeDetectRef, WeDetectRefGrounding, wedetect_ref_micro_config
from wedetect_jax.weights import (
    PRETRAINED_MODELS,
    PretrainedModelSpec,
    WeightLoadReport,
    default_cache_dir,
    download_hf_file,
    download_hf_snapshot,
    download_pretrained,
    flatten_nnx_state_dict,
    load_nnx_safetensors,
    load_safetensors_state_dict,
    load_torch_state_dict,
    load_wedetect_pytorch_weights,
    load_wedetect_ref_weights,
    load_wedetect_uni_pytorch_weights,
    save_nnx_safetensors,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_synthetic_pytorch_zip(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    *,
    wrap_state_dict: bool = False,
) -> None:
    """Write a PyTorch-compatible ZIP checkpoint (data.pkl + data/<id>) without importing torch."""
    storage_entries: list[tuple[str, bytes]] = []
    stream = io.BytesIO()
    stream.write(b"\x80\x02")  # PROTO 2

    if wrap_state_dict:
        # Top-level dict: {"meta": {"epoch": 12}, "state_dict": OrderedDict(...)}
        stream.write(b"}(")
        stream.write(pickle.dumps("meta", protocol=2)[2:-1])
        stream.write(pickle.dumps({"epoch": 12, "tool": "mmdet"}, protocol=2)[2:-1])
        stream.write(pickle.dumps("state_dict", protocol=2)[2:-1])

    stream.write(b"ccollections\nOrderedDict\n)R(")

    for idx, (name, (arr, storage_name)) in enumerate(tensors.items()):
        key_id = str(idx)
        c_arr = arr if arr.ndim == 0 else np.ascontiguousarray(arr)
        raw_bytes = c_arr.tobytes()
        storage_entries.append((key_id, raw_bytes))
        numel = c_arr.size
        shape = c_arr.shape
        strides = tuple(s // c_arr.itemsize for s in c_arr.strides)

        stream.write(pickle.dumps(name, protocol=2)[2:-1])
        stream.write(b"ctorch._utils\n_rebuild_tensor_v2\n(")
        stream.write(b"(")
        stream.write(pickle.dumps("storage", protocol=2)[2:-1])
        stream.write(f"ctorch\n{storage_name}\n".encode("ascii"))
        stream.write(pickle.dumps(key_id, protocol=2)[2:-1])
        stream.write(pickle.dumps("cpu", protocol=2)[2:-1])
        stream.write(pickle.dumps(numel, protocol=2)[2:-1])
        stream.write(b"tQ")  # TUPLE + BINPERSID
        stream.write(pickle.dumps(0, protocol=2)[2:-1])
        stream.write(pickle.dumps(shape, protocol=2)[2:-1])
        stream.write(pickle.dumps(strides, protocol=2)[2:-1])
        stream.write(b"\x89")  # NEWFALSE
        stream.write(b"ccollections\nOrderedDict\n)R")
        stream.write(b"tR")  # TUPLE + REDUCE

    stream.write(b"u")  # SETITEMS on OrderedDict
    if wrap_state_dict:
        stream.write(b"u")  # SETITEMS on top-level dict
    stream.write(b".")  # STOP

    with zipfile.ZipFile(path, mode="w") as zf:
        zf.writestr("archive/data.pkl", stream.getvalue())
        for key_id, raw_bytes in storage_entries:
            zf.writestr(f"archive/data/{key_id}", raw_bytes)


def _invert_wedetect_to_pytorch_state_dict(
    model: WeDetect | WeDetectUni,
    *,
    layout: str = "mmdet",
    add_prefix: str = "",
    include_pooler: bool = True,
    inject_unused: bool = True,
) -> dict[str, np.ndarray]:
    """Invert a Flax NNX WeDetect / WeDetectUni state dict to exact upstream PyTorch keys."""
    flat = flatten_nnx_state_dict(model)
    pt: dict[str, np.ndarray] = {}

    for nnx_key, var in flat.items():
        if not include_pooler and nnx_key.startswith("text_model.model.pooler."):
            continue

        arr = np.asarray(var[...])
        key = nnx_key

        # Convert leaf naming & undo axis transposes first on NNX path.
        if "." in key:
            prefix, leaf = key.rsplit(".", 1)
            if leaf == "kernel":
                if arr.ndim == 4:
                    # Reverse (2, 3, 1, 0): both Conv2d (HWIO->OIHW) and
                    # ConvTranspose2d(transpose_kernel=True) (HWOI->IOHW) invert via (3, 2, 0, 1).
                    arr = np.transpose(arr, (3, 2, 0, 1))
                elif arr.ndim == 2:
                    arr = np.transpose(arr, (1, 0))
                pt_leaf = "weight"
            elif leaf in {"scale", "embedding"}:
                pt_leaf = "weight"
            elif leaf == "mean":
                pt_leaf = "running_mean"
                if inject_unused:
                    pt_track = _rewrite_wedetect_prefix(
                        f"{prefix}.num_batches_tracked", layout=layout
                    )
                    pt[f"{add_prefix}{pt_track}"] = np.array(17, dtype=np.int64)
            elif leaf == "var":
                pt_leaf = "running_var"
            else:
                pt_leaf = leaf
            pt_key = f"{prefix}.{pt_leaf}"
        else:
            pt_key = key

        pt_key = _rewrite_wedetect_prefix(pt_key, layout=layout)
        pt[f"{add_prefix}{pt_key}"] = arr if arr.ndim == 0 else np.ascontiguousarray(arr)

    if inject_unused:
        c4 = model.config.backbone.dims[-1]
        if layout == "mmdet":
            pt[f"{add_prefix}backbone.image_model.model.norm.weight"] = np.ones(
                (c4,), dtype=np.float32
            )
            pt[f"{add_prefix}backbone.image_model.model.norm.bias"] = np.zeros(
                (c4,), dtype=np.float32
            )
            pt[f"{add_prefix}backbone.image_model.model.head.weight"] = np.zeros(
                (1000, c4), dtype=np.float32
            )
            pt[f"{add_prefix}backbone.image_model.model.head.bias"] = np.zeros(
                (1000,), dtype=np.float32
            )
            pt[f"{add_prefix}bbox_head.head_module.proj"] = np.arange(16, dtype=np.float32)
            if isinstance(model, WeDetect) and model.text_model is not None:
                pt[f"{add_prefix}backbone.text_model.model.embeddings.position_ids"] = np.arange(
                    model.config.text.max_position_embeddings if model.config.text else 64,
                    dtype=np.int64,
                )[None, :]
        else:
            pt[f"{add_prefix}image_model.norm.weight"] = np.ones((c4,), dtype=np.float32)
            pt[f"{add_prefix}image_model.head.bias"] = np.zeros((1000,), dtype=np.float32)

    return pt


def _rewrite_wedetect_prefix(key: str, *, layout: str) -> str:
    """Rewrite a dotted NNX module path (with PyTorch leaf names) into upstream layout."""
    # Vision backbone
    if key.startswith("image_model."):
        rest = key[len("image_model.") :]
        # downsample_layers.{i}.layers.{k}. -> downsample_layers.{i}.{k}.
        for i in range(4):
            rest = rest.replace(f"downsample_layers.{i}.layers.", f"downsample_layers.{i}.")
        if layout == "mmdet":
            return f"backbone.image_model.model.{rest}"
        if layout == "uni_standalone":
            return f"backbone.{rest}"
        return f"image_model.{rest}"

    # Text backbone
    if key.startswith("text_model."):
        rest = key[len("text_model.") :]
        rest = rest.replace(".layer_norm.", ".LayerNorm.")
        rest = rest.replace(".attention.self_attn.", ".attention.self.")
        rest = rest.replace("model.encoder.layers.", "model.encoder.layer.")
        if layout == "mmdet":
            return f"backbone.text_model.{rest}"
        return f"text_model.{rest}"

    # Neck
    if key.startswith("neck."):
        out = key
        out = out.replace("neck.bifusion0.", "neck.Bifusion0.")
        out = out.replace("neck.bifusion1.", "neck.Bifusion1.")
        out = out.replace("neck.rep_p4.", "neck.Rep_p4.")
        out = out.replace("neck.rep_p3.", "neck.Rep_p3.")
        out = out.replace("neck.rep_n3.", "neck.Rep_n3.")
        out = out.replace("neck.rep_n4.", "neck.Rep_n4.")
        out = out.replace(".conv.", ".block.conv.").replace(".bn.", ".block.bn.")
        return out

    # Detection head
    if key.startswith("bbox_head."):
        rest = key[len("bbox_head.") :]
        if layout == "mmdet":
            rest = rest.replace(".conv0.conv.", ".0.conv.").replace(".conv0.bn.", ".0.bn.")
            rest = rest.replace(".conv1.conv.", ".1.conv.").replace(".conv1.bn.", ".1.bn.")
            rest = rest.replace(".conv2.", ".2.")
            return f"bbox_head.head_module.{rest}"
        # Standalone deploy/test_coco_pytorch.py or wedetect_anything/models.py Sequential layout
        rest = rest.replace(".conv0.conv.", ".0.").replace(".conv0.bn.", ".1.")
        rest = rest.replace(".conv1.conv.", ".3.").replace(".conv1.bn.", ".4.")
        rest = rest.replace(".conv2.", ".6.")
        prefix = "bbox_head." if layout == "uni_standalone" else "head_module."
        return f"{prefix}{rest}"

    return key


def _invert_ref_to_hf_state_dict(
    model: WeDetectRef | WeDetectRefGrounding,
    *,
    include_lm_head: bool = True,
    include_extra_other_head: bool = True,
) -> dict[str, np.ndarray]:
    """Invert a Flax NNX WeDetectRef / WeDetectRefGrounding state dict to exact HF keys."""
    flat = flatten_nnx_state_dict(model)
    hf: dict[str, np.ndarray] = {}

    for nnx_key, var in flat.items():
        if not include_lm_head and nnx_key.startswith("lm_head."):
            continue

        arr = np.asarray(var[...])
        prefix, leaf = nnx_key.rsplit(".", 1)
        if leaf == "kernel":
            if arr.ndim == 5:
                # Reverse (2, 3, 4, 1, 0): DHWIO -> OIDHW
                arr = np.transpose(arr, (4, 3, 0, 1, 2))
            elif arr.ndim == 4:
                # Reverse (2, 3, 1, 0): HWOI -> IOHW (ConvTranspose2d)
                arr = np.transpose(arr, (3, 2, 0, 1))
            elif arr.ndim == 2:
                arr = np.transpose(arr, (1, 0))
            hf_leaf = "weight"
        elif leaf in {"scale", "embedding"}:
            hf_leaf = "weight"
        else:
            hf_leaf = leaf

        hf_prefix = prefix
        for proj in ("image_pos_projector", "object_vision_projector", "object_pos_projector"):
            hf_prefix = hf_prefix.replace(f"model.{proj}.fc1", f"model.{proj}.0")
            hf_prefix = hf_prefix.replace(f"model.{proj}.fc2", f"model.{proj}.2")

        hf[f"{hf_prefix}.{hf_leaf}"] = np.ascontiguousarray(arr)

    if include_extra_other_head:
        if isinstance(model, WeDetectRef):
            # Official fushh7/WeDetect-Ref checkpoints include lm_head.weight alongside out_proj.
            v = model.config.text_config.vocab_size
            d = model.config.text_config.hidden_size
            hf["lm_head.weight"] = np.zeros((v, d), dtype=np.float32)
        else:
            d = model.config.text_config.hidden_size
            hf["out_proj.weight"] = np.zeros((1, d), dtype=np.float32)
            hf["out_proj.bias"] = np.zeros((1,), dtype=np.float32)
        hf["model.language_model.rotary_emb.inv_freq"] = np.ones((8,), dtype=np.float32)

    return hf


def _build_ref_inputs(
    model: WeDetectRef | WeDetectRefGrounding,
) -> dict[str, Any]:
    cfg = model.config
    grid_h, grid_w = 4, 4
    num_patches = grid_h * grid_w
    num_vis_tokens = num_patches // cfg.vision_config.spatial_merge_unit
    patch_dim = (
        cfg.vision_config.in_channels
        * cfg.vision_config.temporal_patch_size
        * cfg.vision_config.patch_size
        * cfg.vision_config.patch_size
    )
    pixel_values = jax.random.normal(jax.random.key(11), (num_patches, patch_dim))
    input_ids = jnp.array(
        [
            [
                1,
                2,
                *([cfg.image_token_id] * num_vis_tokens),
                3,
                4,
                cfg.object_token_id,
                cfg.object_token_id,
            ]
        ],
        dtype=jnp.int32,
    )
    bboxes = jnp.array([[[4.0, 4.0, 40.0, 48.0], [16.0, 12.0, 60.0, 60.0]]], dtype=jnp.float32)
    ori_shapes = jnp.array([[64.0, 64.0]], dtype=jnp.float32)
    return {
        "input_ids": input_ids,
        "pixel_values": pixel_values,
        "image_grid_thw": (1, grid_h, grid_w),
        "bboxes": bboxes,
        "ori_shapes": ori_shapes,
    }


@pytest.mark.parametrize("wrap_state_dict", [False, True])
def test_restricted_torch_zip_loader_storages_and_security(
    tmp_path: Path,
    wrap_state_dict: bool,
) -> None:
    w_f32 = np.arange(12, dtype=np.float32).reshape(3, 4)
    w_f64 = np.array([0.125, -3.5], dtype=np.float64)
    w_f16 = np.array([-1.5, 0.25, 2.0, 4.5], dtype=np.float16).reshape(2, 2)
    bf16_src = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    bf16_u16 = (bf16_src.view(np.uint32) >> np.uint32(16)).astype(np.uint16).reshape(2, 2)
    w_i32 = np.array([-7, 0, 9], dtype=np.int32)
    w_i64 = np.array(42, dtype=np.int64)  # 0-d scalar tensor
    w_bool = np.array([True, False, True], dtype=np.bool_)

    ckpt_path = tmp_path / f"model_wrapped_{wrap_state_dict}.pth"
    _write_synthetic_pytorch_zip(
        ckpt_path,
        {
            "conv.weight": (w_f32, "FloatStorage"),
            "double.weight": (w_f64, "DoubleStorage"),
            "half.weight": (w_f16, "HalfStorage"),
            "bf.weight": (bf16_u16, "BFloat16Storage"),
            "int.buf": (w_i32, "IntStorage"),
            "bn.num_batches_tracked": (w_i64, "LongStorage"),
            "mask.flag": (w_bool, "BoolStorage"),
        },
        wrap_state_dict=wrap_state_dict,
    )

    loaded = load_torch_state_dict(ckpt_path)
    np.testing.assert_array_equal(loaded["conv.weight"], w_f32)
    np.testing.assert_array_equal(loaded["double.weight"], w_f64)
    np.testing.assert_array_equal(loaded["half.weight"], w_f16)
    np.testing.assert_allclose(loaded["bf.weight"], bf16_src.reshape(2, 2), atol=1e-6)
    np.testing.assert_array_equal(loaded["int.buf"], w_i32)
    np.testing.assert_array_equal(loaded["bn.num_batches_tracked"], w_i64)
    assert loaded["bn.num_batches_tracked"].shape == ()
    np.testing.assert_array_equal(loaded["mask.flag"], w_bool)

    # Disallowed global security check (os.system must be blocked).
    evil_path = tmp_path / "evil.pth"

    class _Exploit:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (os.system, ("echo pwned",))

    with zipfile.ZipFile(evil_path, mode="w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"x": _Exploit()}, protocol=2))

    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        load_torch_state_dict(evil_path)

    # Benign MMEngine message_hub metadata (HistoryBuffer + getattr on stub + _codecs.encode).
    mmengine_path = tmp_path / "mmengine_meta.pth"
    w_arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    stream = io.BytesIO()
    stream.write(b"\x80\x02}(")
    stream.write(pickle.dumps("message_hub", protocol=2)[2:-1])
    stream.write(b"}(")
    stream.write(pickle.dumps("buf", protocol=2)[2:-1])
    # HistoryBuffer() + getattr(HistoryBuffer, 'min') + _codecs.encode('abc', 'latin1')
    stream.write(b"cmmengine.logging.history_buffer\nHistoryBuffer\n)R")
    stream.write(pickle.dumps("fn", protocol=2)[2:-1])
    stream.write(b"c__builtin__\ngetattr\n(cmmengine.logging.history_buffer\nHistoryBuffer\n")
    stream.write(pickle.dumps("min", protocol=2)[2:-1])
    stream.write(b"tR")
    stream.write(pickle.dumps("raw", protocol=2)[2:-1])
    stream.write(b"c_codecs\nencode\n(")
    stream.write(pickle.dumps("abc", protocol=2)[2:-1])
    stream.write(pickle.dumps("latin1", protocol=2)[2:-1])
    stream.write(b"tRu")
    stream.write(pickle.dumps("state_dict", protocol=2)[2:-1])
    stream.write(b"ccollections\nOrderedDict\n)R(")
    stream.write(pickle.dumps("w", protocol=2)[2:-1])
    stream.write(b"ctorch._utils\n_rebuild_tensor_v2\n((")
    stream.write(pickle.dumps("storage", protocol=2)[2:-1])
    stream.write(b"ctorch\nFloatStorage\n")
    stream.write(pickle.dumps("0", protocol=2)[2:-1])
    stream.write(pickle.dumps("cpu", protocol=2)[2:-1])
    stream.write(pickle.dumps(3, protocol=2)[2:-1])
    stream.write(b"tQ")
    stream.write(pickle.dumps(0, protocol=2)[2:-1])
    stream.write(pickle.dumps((3,), protocol=2)[2:-1])
    stream.write(pickle.dumps((1,), protocol=2)[2:-1])
    stream.write(b"\x89ccollections\nOrderedDict\n)RtRuu.")
    with zipfile.ZipFile(mmengine_path, mode="w") as zf:
        zf.writestr("archive/data.pkl", stream.getvalue())
        zf.writestr("archive/data/0", w_arr.tobytes())
    mm_loaded = load_torch_state_dict(mmengine_path)
    np.testing.assert_array_equal(mm_loaded["w"], w_arr)

    # Disallowed getattr on non-stub object (e.g. builtins.dict) must be rejected.
    bad_getattr_path = tmp_path / "bad_getattr.pth"
    bad_stream = io.BytesIO()
    bad_stream.write(b"\x80\x02c__builtin__\ngetattr\n(cbuiltins\ndict\n")
    bad_stream.write(pickle.dumps("__class__", protocol=2)[2:-1])
    bad_stream.write(b"tR.")
    with zipfile.ZipFile(bad_getattr_path, mode="w") as zf:
        zf.writestr("archive/data.pkl", bad_stream.getvalue())
    with pytest.raises(pickle.UnpicklingError, match="Disallowed getattr"):
        load_torch_state_dict(bad_getattr_path)

    # Disallowed _codecs.encode encoding must be rejected.
    bad_codec_path = tmp_path / "bad_codec.pth"
    codec_stream = io.BytesIO()
    codec_stream.write(b"\x80\x02c_codecs\nencode\n(")
    codec_stream.write(pickle.dumps("abc", protocol=2)[2:-1])
    codec_stream.write(pickle.dumps("rot_13", protocol=2)[2:-1])
    codec_stream.write(b"tR.")
    with zipfile.ZipFile(bad_codec_path, mode="w") as zf:
        zf.writestr("archive/data.pkl", codec_stream.getvalue())
    with pytest.raises(pickle.UnpicklingError, match=r"Disallowed _codecs\.encode"):
        load_torch_state_dict(bad_codec_path)


def test_nnx_safetensors_roundtrip_all_models_and_bf16(tmp_path: Path) -> None:
    # 1. WeDetect round-trip (vision + text).
    det_src = build_wedetect("micro", rngs=nnx.Rngs(1))
    det_dst = build_wedetect("micro", rngs=nnx.Rngs(99))
    img = jax.random.uniform(jax.random.key(0), (1, 64, 64, 3))
    toks = jnp.array([[0, 5, 12, 2], [0, 8, 1, 1]], dtype=jnp.int32)

    txt_src = det_src.encode_text(toks)
    out_src = det_src(img, txt_src)
    assert not np.allclose(np.asarray(det_dst.encode_text(toks)), np.asarray(txt_src))

    det_path = save_nnx_safetensors(
        det_src, tmp_path / "wedetect.safetensors", metadata={"model": "wedetect_micro"}
    )
    report = load_nnx_safetensors(det_dst, det_path, strict=True)
    assert isinstance(report, WeightLoadReport)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.loaded_count == len(flatten_nnx_state_dict(det_dst))
    txt_dst = det_dst.encode_text(toks)
    out_dst = det_dst(img, txt_dst)
    np.testing.assert_array_equal(np.asarray(txt_dst), np.asarray(txt_src))
    np.testing.assert_array_equal(np.asarray(out_dst.scores), np.asarray(out_src.scores))
    np.testing.assert_array_equal(np.asarray(out_dst.bboxes), np.asarray(out_src.bboxes))

    # 2. WeDetectUni round-trip.
    uni_src = build_wedetect_uni("micro", rngs=nnx.Rngs(2))
    uni_dst = build_wedetect_uni("micro", rngs=nnx.Rngs(88))
    uni_out_src = uni_src(img)
    uni_path = save_nnx_safetensors(uni_src, tmp_path / "wedetect_uni.safetensors")
    uni_report = load_nnx_safetensors(uni_dst, uni_path, strict=True)
    assert uni_report.missing_keys == ()
    assert uni_report.unexpected_keys == ()
    uni_out_dst = uni_dst(img)
    np.testing.assert_array_equal(np.asarray(uni_out_dst.scores), np.asarray(uni_out_src.scores))
    np.testing.assert_array_equal(np.asarray(uni_out_dst.bboxes), np.asarray(uni_out_src.bboxes))
    np.testing.assert_array_equal(
        np.asarray(uni_out_dst.cls_embeds), np.asarray(uni_out_src.cls_embeds)
    )

    # 3. WeDetectRef round-trip (including bfloat16 parameter storage).
    ref_cfg = wedetect_ref_micro_config(dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    ref_src = WeDetectRef(ref_cfg, rngs=nnx.Rngs(3))
    ref_dst = WeDetectRef(ref_cfg, rngs=nnx.Rngs(77))
    ref_inputs = _build_ref_inputs(ref_src)
    ref_out_src = ref_src(**ref_inputs)

    ref_path = save_nnx_safetensors(ref_src, tmp_path / "wedetect_ref_bf16.safetensors")
    ref_report = load_nnx_safetensors(ref_dst, ref_path, strict=True)
    assert ref_report.missing_keys == ()
    assert ref_report.unexpected_keys == ()
    ref_out_dst = ref_dst(**ref_inputs)
    np.testing.assert_array_equal(
        np.asarray(ref_out_dst.logits.astype(jnp.float32)),
        np.asarray(ref_out_src.logits.astype(jnp.float32)),
    )

    # 4. Strict error checks on unexpected key & non-mutating failure.
    raw = load_safetensors_state_dict(det_path)
    raw["extra.bogus"] = np.zeros((1,), dtype=np.float32)
    bad_path = tmp_path / "extra.safetensors"
    save_np_safetensors(raw, str(bad_path))
    with pytest.raises(ValueError, match="unexpected"):
        load_nnx_safetensors(det_dst, bad_path, strict=True)


def test_sharded_safetensors_loader_and_bf16_fallback(tmp_path: Path) -> None:
    shard_dir = tmp_path / "sharded_hf"
    shard_dir.mkdir()

    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b_bf16 = jnp.array([[1.0, -0.5], [2.25, 0.0]], dtype=jnp.bfloat16)
    c = np.array([10, 20, 30], dtype=np.int32)

    shard1 = shard_dir / "model-00001-of-00002.safetensors"
    shard2 = shard_dir / "model-00002-of-00002.safetensors"
    save_np_safetensors({"layer.a": a}, str(shard1))
    save_flax_safetensors({"layer.b": b_bf16, "layer.c": jnp.asarray(c)}, str(shard2))

    index_path = shard_dir / "model.safetensors.index.json"
    index_payload = {
        "metadata": {"total_size": 100},
        "weight_map": {
            "layer.a": shard1.name,
            "layer.b": shard2.name,
            "layer.c": shard2.name,
        },
    }
    index_path.write_text(json.dumps(index_payload), encoding="utf-8")

    # Both index file path and directory path must load identically.
    for target in (index_path, shard_dir):
        loaded = load_safetensors_state_dict(target)
        assert set(loaded.keys()) == {"layer.a", "layer.b", "layer.c"}
        np.testing.assert_array_equal(loaded["layer.a"], a)
        np.testing.assert_allclose(loaded["layer.b"], np.asarray(b_bf16.astype(jnp.float32)))
        np.testing.assert_array_equal(loaded["layer.c"], c)

    # Path traversal in weight_map must be rejected.
    bad_index = shard_dir / "evil.safetensors.index.json"
    bad_index.write_text(
        json.dumps({"weight_map": {"x": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes"):
        load_safetensors_state_dict(bad_index)


@pytest.mark.parametrize("layout", ["mmdet", "standalone"])
def test_load_wedetect_pytorch_weights_both_layouts_and_multiblock_neck(
    tmp_path: Path,
    layout: str,
) -> None:
    # Use num_repeats=(4, 4, 4, 4) so RepBlock.block[0] (m.block.0.*) is exercised alongside
    # ConvBNAct's `.block.conv.` / `.block.bn.` unwrapping.
    base_cfg = wedetect_micro_config()
    cfg = replace(
        base_cfg,
        neck=NeckConfig(
            scale_factor=base_cfg.neck.scale_factor,
            num_repeats=(4, 4, 4, 4),
        ),
    )
    src = WeDetect(cfg, rngs=nnx.Rngs(4))
    dst = WeDetect(cfg, rngs=nnx.Rngs(44))

    pt_state = _invert_wedetect_to_pytorch_state_dict(
        src,
        layout=layout,
        add_prefix="module._orig_mod." if layout == "mmdet" else "",
        include_pooler=True,
        inject_unused=True,
    )

    if layout == "mmdet":
        # Also test loading directly from a wrapped PyTorch ZIP .pth file on disk.
        ckpt_path = tmp_path / "wedetect_mmdet.pth"
        storage_map = {
            k: (v, "LongStorage" if v.dtype == np.int64 else "FloatStorage")
            for k, v in pt_state.items()
        }
        _write_synthetic_pytorch_zip(ckpt_path, storage_map, wrap_state_dict=True)
        report = load_wedetect_pytorch_weights(dst, ckpt_path, strict=True)
    else:
        report = load_wedetect_pytorch_weights(dst, pt_state, strict=True)

    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.loaded_count == len(flatten_nnx_state_dict(dst))
    assert len(report.skipped_keys) > 0

    img = jax.random.uniform(jax.random.key(5), (1, 64, 64, 3))
    toks = jnp.array([[0, 3, 9, 2], [0, 7, 1, 1]], dtype=jnp.int32)
    txt_src = src.encode_text(toks)
    txt_dst = dst.encode_text(toks)
    out_src = src(img, txt_src, return_embeds=True)
    out_dst = dst(img, txt_dst, return_embeds=True)

    np.testing.assert_allclose(np.asarray(txt_dst), np.asarray(txt_src), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_dst.scores), np.asarray(out_src.scores), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_dst.bboxes), np.asarray(out_src.bboxes), atol=1e-6)
    assert out_src.cls_embeds is not None
    assert out_dst.cls_embeds is not None
    np.testing.assert_allclose(
        np.asarray(out_dst.cls_embeds), np.asarray(out_src.cls_embeds), atol=1e-6
    )


def test_load_wedetect_optional_pooler_and_vision_only_and_strict_errors() -> None:
    src = build_wedetect("micro", rngs=nnx.Rngs(10))
    dst = build_wedetect("micro", rngs=nnx.Rngs(20))

    # Checkpoint omitting optional XLM-RoBERTa pooler must still pass strict=True.
    pt_no_pooler = _invert_wedetect_to_pytorch_state_dict(src, layout="mmdet", include_pooler=False)
    report = load_wedetect_pytorch_weights(dst, pt_no_pooler, strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert any("pooler" in k for k in report.skipped_keys)

    # Vision-only WeDetect (include_text=False) safely skips text_model weights.
    vision_only = build_wedetect("micro", include_text=False, rngs=nnx.Rngs(30))
    pt_full = _invert_wedetect_to_pytorch_state_dict(src, layout="mmdet")
    vo_report = load_wedetect_pytorch_weights(vision_only, pt_full, strict=True)
    assert vo_report.missing_keys == ()
    assert vo_report.unexpected_keys == ()
    assert any("text_model" in k for k in vo_report.skipped_keys)

    # Shape mismatch must fail even with strict=False.
    bad_shape = dict(pt_full)
    bad_shape["neck.reduce_layer0.block.conv.weight"] = np.zeros((1, 1, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_wedetect_pytorch_weights(dst, bad_shape, strict=False)

    # Unexpected key must fail with strict=True.
    bad_extra = dict(pt_full)
    bad_extra["unknown.layer.weight"] = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="unexpected"):
        load_wedetect_pytorch_weights(dst, bad_extra, strict=True)


@pytest.mark.parametrize("layout", ["mmdet", "uni_standalone"])
def test_load_wedetect_uni_pytorch_weights_both_layouts(layout: str) -> None:
    src = build_wedetect_uni("micro", rngs=nnx.Rngs(7))
    dst = build_wedetect_uni("micro", rngs=nnx.Rngs(70))

    pt_state = _invert_wedetect_to_pytorch_state_dict(src, layout=layout, inject_unused=True)
    report = load_wedetect_uni_pytorch_weights(dst, pt_state, strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.loaded_count == len(flatten_nnx_state_dict(dst))

    img = jax.random.uniform(jax.random.key(8), (1, 64, 64, 3))
    out_src = src(img)
    out_dst = dst(img)
    np.testing.assert_allclose(np.asarray(out_dst.scores), np.asarray(out_src.scores), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_dst.bboxes), np.asarray(out_src.bboxes), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(out_dst.cls_embeds), np.asarray(out_src.cls_embeds), atol=1e-6
    )


def test_load_wedetect_ref_and_grounding_weights_including_sharded_and_tied_lm_head(
    tmp_path: Path,
) -> None:
    cfg = wedetect_ref_micro_config()

    # 1. WeDetectRef loaded from a 2-shard HuggingFace safetensors directory.
    ref_src = WeDetectRef(cfg, rngs=nnx.Rngs(12))
    ref_dst = WeDetectRef(cfg, rngs=nnx.Rngs(21))
    hf_state = _invert_ref_to_hf_state_dict(ref_src, include_extra_other_head=True)

    keys = sorted(hf_state.keys())
    mid = len(keys) // 2
    shard_dir = tmp_path / "wedetect_ref_shards"
    shard_dir.mkdir()
    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_np_safetensors({k: hf_state[k] for k in keys[:mid]}, str(shard_dir / s1_name))
    save_np_safetensors({k: hf_state[k] for k in keys[mid:]}, str(shard_dir / s2_name))
    weight_map = {k: (s1_name if i < mid else s2_name) for i, k in enumerate(keys)}
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    report = load_wedetect_ref_weights(ref_dst, shard_dir, strict=True)
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.loaded_count == len(flatten_nnx_state_dict(ref_dst))
    assert "lm_head.weight" in report.skipped_keys

    ref_inputs = _build_ref_inputs(ref_src)
    out_src = ref_src(**ref_inputs)
    out_dst = ref_dst(**ref_inputs)
    np.testing.assert_allclose(np.asarray(out_dst.logits), np.asarray(out_src.logits), atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_dst.probs), np.asarray(out_src.probs), atol=1e-5)

    # 2. WeDetectRefGrounding with explicit lm_head.weight.
    g_src = WeDetectRefGrounding(cfg, rngs=nnx.Rngs(13))
    g_dst = WeDetectRefGrounding(cfg, rngs=nnx.Rngs(31))
    g_hf = _invert_ref_to_hf_state_dict(g_src, include_lm_head=True, include_extra_other_head=True)
    g_report = load_wedetect_ref_weights(g_dst, g_hf, strict=True)
    assert g_report.missing_keys == ()
    assert g_report.unexpected_keys == ()
    assert "out_proj.weight" in g_report.skipped_keys
    g_out_src = g_src(**ref_inputs)
    g_out_dst = g_dst(**ref_inputs)
    np.testing.assert_allclose(
        np.asarray(g_out_dst.logits), np.asarray(g_out_src.logits), atol=1e-5
    )

    # 3. WeDetectRefGrounding with tied embeddings (lm_head.weight omitted in checkpoint).
    g_tied = WeDetectRefGrounding(cfg, rngs=nnx.Rngs(41))
    g_hf_tied = _invert_ref_to_hf_state_dict(
        g_src, include_lm_head=False, include_extra_other_head=False
    )
    assert "lm_head.weight" not in g_hf_tied
    tied_report = load_wedetect_ref_weights(g_tied, g_hf_tied, strict=True)
    assert tied_report.missing_keys == ()
    assert tied_report.unexpected_keys == ()
    expected_lm_kernel = np.transpose(g_hf_tied["model.language_model.embed_tokens.weight"], (1, 0))
    np.testing.assert_allclose(
        np.asarray(g_tied.lm_head.kernel[...]), expected_lm_kernel, atol=1e-6
    )

    # 4. Strict unexpected key check.
    bad_ref = dict(hf_state)
    bad_ref["model.bogus.weight"] = np.zeros((2,), dtype=np.float32)
    with pytest.raises(ValueError, match="unexpected"):
        load_wedetect_ref_weights(ref_dst, bad_ref, strict=True)


def test_pretrained_registry_and_mocked_atomic_hub_downloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_entries = {
        "wedetect_tiny",
        "wedetect_base",
        "wedetect_large",
        "wedetect_base_uni",
        "wedetect_large_uni",
        "wedetect_ref_2b",
        "wedetect_ref_4b",
    }
    assert expected_entries == set(PRETRAINED_MODELS.keys())
    for name, spec in PRETRAINED_MODELS.items():
        assert isinstance(spec, PretrainedModelSpec)
        assert spec.name == name
        assert "/" in spec.repo_id

    # Verify WEDETECT_JAX_CACHE_DIR env override.
    env_cache = tmp_path / "env_cache"
    monkeypatch.setenv("WEDETECT_JAX_CACHE_DIR", str(env_cache))
    assert default_cache_dir() == env_cache

    # Build a local mock HuggingFace Hub serving both a .pth file and a sharded Ref snapshot.
    serve_root = tmp_path / "hub_server"

    uni_dir = serve_root / "fushh7" / "WeDetect" / "resolve" / "main"
    uni_dir.mkdir(parents=True)
    _write_synthetic_pytorch_zip(
        uni_dir / "wedetect_base_uni.pth",
        {"embeddings": (np.ones((4, 8), dtype=np.float32), "FloatStorage")},
        wrap_state_dict=False,
    )

    ref_dir = serve_root / "fushh7" / "WeDetect-Ref-2B" / "resolve" / "main"
    ref_dir.mkdir(parents=True)
    save_np_safetensors(
        {"a": np.array([1.0, 2.0], dtype=np.float32)},
        str(ref_dir / "model-00001-of-00002.safetensors"),
    )
    save_np_safetensors(
        {"b": np.array([3.0, 4.0], dtype=np.float32)},
        str(ref_dir / "model-00002-of-00002.safetensors"),
    )
    (ref_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (ref_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")

    seen_auth_headers: list[str | None] = []

    class _AuthRecordingHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_auth_headers.append(self.headers.get("Authorization"))
            super().do_GET()

        def log_message(self, format: str, *args: Any) -> None:
            return

    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    handler = functools.partial(_AuthRecordingHandler, directory=str(serve_root))

    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            cache_dir = tmp_path / "cache"

            # 1. Single-file pretrained download.
            pth_path = download_pretrained(
                "wedetect_base_uni",
                cache_dir=cache_dir,
                base_url=base_url,
            )
            assert pth_path.is_file()
            loaded_uni = load_torch_state_dict(pth_path)
            np.testing.assert_array_equal(loaded_uni["embeddings"], np.ones((4, 8), np.float32))
            assert not any(p.name.startswith(".download_") for p in pth_path.parent.iterdir())

            # 2. Sharded HF snapshot pretrained download.
            snap_dir = download_pretrained(
                "wedetect_ref_2b",
                cache_dir=cache_dir,
                base_url=base_url,
            )
            assert snap_dir.is_dir()
            assert (snap_dir / "config.json").is_file()
            loaded_ref = load_safetensors_state_dict(snap_dir)
            np.testing.assert_array_equal(loaded_ref["a"], np.array([1.0, 2.0], np.float32))
            np.testing.assert_array_equal(loaded_ref["b"], np.array([3.0, 4.0], np.float32))

            # 3. Direct download_hf_file & download_hf_snapshot with explicit filenames.
            explicit_snap = download_hf_snapshot(
                "fushh7/WeDetect-Ref-2B",
                filenames=["config.json"],
                cache_dir=tmp_path / "explicit_cache",
                base_url=base_url,
            )
            assert (explicit_snap / "config.json").is_file()
            single_cfg = download_hf_file(
                "fushh7/WeDetect-Ref-2B",
                "config.json",
                cache_dir=tmp_path / "single_cache",
                base_url=base_url,
            )
            assert single_cfg.is_file()
        finally:
            httpd.shutdown()
            thread.join(timeout=5.0)

    assert any(h == "Bearer hf_test_secret_token" for h in seen_auth_headers)

    # Cached hit works even with server offline.
    cached_pth = download_pretrained(
        "wedetect_base_uni",
        cache_dir=tmp_path / "cache",
        base_url="http://127.0.0.1:1",
    )
    assert cached_pth == pth_path

    with pytest.raises(ValueError, match="Unknown pretrained model"):
        download_pretrained("does_not_exist", cache_dir=tmp_path / "cache")
