"""Deployment parity & J-FFI-BOUNDARY tests for C++ Direct PJRT runner, tokenizers, and LiteRT."""

import json
import struct
import subprocess
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from tokenizers import Tokenizer

from wedetect_jax.config import WeDetectConfig, XLMRobertaConfig
from wedetect_jax.export.export_litert import (
    benchmark_litert_model,
    export_text_tower_to_litert,
    export_vision_with_nms_to_litert,
)
from wedetect_jax.models.wedetect import WeDetectVisionTower
from wedetect_jax.models.xlm_roberta import XLMRobertaTextTower

ROOT = Path(__file__).resolve().parents[1]
RUNNER_BIN = ROOT / "cpp_pjrt/wedetect_pjrt_runner"


def test_cpp_tokenizers_exact_parity_vs_rust() -> None:
    """Verify C++ Qwen3VLTokenizer (BPE) and XLMRobertaTokenizer (Unigram) match Rust tokenizers."""
    assert RUNNER_BIN.is_file(), f"Missing compiled C++ runner at {RUNNER_BIN}"
    q_dir = ROOT / "assets/tokenizers/qwen3-vl"
    x_dir = ROOT / "assets/tokenizers/xlm-roberta-base"
    q_tok: Any = Tokenizer.from_file(str(q_dir / "tokenizer.json"))
    if hasattr(q_tok, "compile") and not hasattr(q_tok, "encode"):
        q_tok = q_tok.compile()
    x_tok: Any = Tokenizer.from_file(str(x_dir / "tokenizer.json"))
    if hasattr(x_tok, "no_padding"):
        x_tok.no_padding()
        x_tok.no_truncation()
    else:
        x_tok.padding = None
        x_tok.truncation = None
        x_tok = x_tok.compile()

    samples = [
        '<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>Please detect the "bedside lamp, 2 pillows, and 椅子" in the image<|im_end|>\n<|im_start|>assistant\n<object><object><|im_end|>\n',
        "They're looking at 3 traffic lights!\nSecond line.",
        "鞋",
        "床头灯",
        "枕头",
        "potted plant",
        "person riding motorcycle",
    ]
    for text in samples:
        out = json.loads(
            subprocess.check_output(
                [
                    str(RUNNER_BIN),
                    "--pipeline",
                    "test-tokenizers",
                    "--qwen-dir",
                    str(q_dir),
                    "--xlmr-dir",
                    str(x_dir),
                    "--text",
                    text,
                ],
                text=True,
            )
        )
        assert out["qwen_ids"] == q_tok.encode(text, add_special_tokens=False).ids
        if "<|im_start|>" not in text:
            assert out["xlmr_ids"] == x_tok.encode(text, add_special_tokens=True).ids


def _build_raw_safetensors(header_obj: dict[str, Any], payload: bytes) -> bytes:
    hdr_bytes = json.dumps(header_obj).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload


def test_cpp_pjrt_corrupt_safetensors_header_rejected_without_crash(tmp_path: Path) -> None:
    """Verify J-FFI-BOUNDARY: C++ --check-artifacts rejects forged headers, inverted offsets, and overflows."""
    from wedetect_jax.weights import save_jax_safetensors

    assert RUNNER_BIN.is_file(), f"Missing compiled C++ runner at {RUNNER_BIN}"

    # 1. Forged 1 GiB header length on a 16-byte file
    bad_hdr = tmp_path / "corrupt_hdr_len.safetensors"
    bad_hdr.write_bytes(struct.pack("<Q", 1 << 30) + b"12345678")
    proc_hdr = subprocess.run(
        [str(RUNNER_BIN), "--check-artifacts", "--weights", str(bad_hdr)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_hdr.returncode == 2
    assert "Invalid safetensors header_len" in proc_hdr.stderr

    # 2. Inverted data_offsets (end < begin)
    bad_off = tmp_path / "corrupt_offsets.safetensors"
    bad_off.write_bytes(
        _build_raw_safetensors(
            {"w": {"dtype": "F32", "shape": [4], "data_offsets": [16, 4]}},
            b"\x00" * 32,
        )
    )
    proc_off = subprocess.run(
        [str(RUNNER_BIN), "--check-artifacts", "--weights", str(bad_off)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_off.returncode == 2
    assert "Corrupt safetensors offsets (end < begin)" in proc_off.stderr

    # 3. 64-bit tensor shape multiplication overflow
    bad_ovf = tmp_path / "corrupt_overflow.safetensors"
    bad_ovf.write_bytes(
        _build_raw_safetensors(
            {"w": {"dtype": "F32", "shape": [1 << 32, 1 << 32], "data_offsets": [0, 16]}},
            b"\x00" * 16,
        )
    )
    proc_ovf = subprocess.run(
        [str(RUNNER_BIN), "--check-artifacts", "--weights", str(bad_ovf)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ovf.returncode == 2
    assert "Integer overflow" in proc_ovf.stderr

    # 4. Valid safetensors + manifest + input .bin succeeds (returncode 0), while shape mismatch fails (2)
    save_jax_safetensors({"w": jnp.ones((2, 3), dtype=jnp.float32)}, tmp_path / "valid.safetensors")
    in_bin = tmp_path / "in_x.bin"
    in_bin.write_bytes(np.ones((1, 4), dtype=np.float32).tobytes())
    good_manifest = tmp_path / "good_manifest.txt"
    good_manifest.write_text(
        "SAFETENSORS valid.safetensors\n"
        "WEIGHT w F32 2x3\n"
        "INPUT x F32 1x4 in_x.bin\n"
        "OUTPUT y F32 1x2 out_y.bin\n",
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [
            str(RUNNER_BIN),
            "--check-artifacts",
            "--manifest",
            str(good_manifest),
            "--check-inputs",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    ok_meta = json.loads(proc_ok.stdout)
    assert ok_meta == {"status": "ok", "weights": 1, "inputs": 1, "outputs": 1}

    bad_manifest = tmp_path / "bad_manifest.txt"
    bad_manifest.write_text(
        "SAFETENSORS valid.safetensors\nWEIGHT w F32 2x4\n",
        encoding="utf-8",
    )
    proc_mismatch = subprocess.run(
        [str(RUNNER_BIN), "--check-artifacts", "--manifest", str(bad_manifest)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mismatch.returncode == 2
    assert "Safetensors shape mismatch" in proc_mismatch.stderr


def test_cpp_host_helpers_exact_parity_vs_python() -> None:
    """Verify C++ smart_resize, letterbox, rescale_bboxes, patchify, vision grid, M-RoPE, and NMS match Python."""
    from PIL import Image

    from wedetect_jax.models.qwen3_vl_preprocess import (
        compute_mrope_position_ids,
        patchify_image_np,
        precompute_vision_grid_arrays,
        smart_resize,
    )
    from wedetect_jax.postprocess import host_batched_nms, letterbox_pil, rescale_bboxes

    assert RUNNER_BIN.is_file(), f"Missing compiled C++ runner at {RUNNER_BIN}"
    cpp = json.loads(
        subprocess.check_output(
            [str(RUNNER_BIN), "--pipeline", "test-host-helpers"],
            text=True,
        )
    )

    # 1. smart_resize
    assert cpp["smart_resize"] == [
        list(smart_resize(333, 500)),
        list(smart_resize(120, 180)),
        list(smart_resize(2400, 3600)),
    ]

    # 2. Odd-padding letterbox & rescale_bboxes (18x30 -> 32x32)
    ys, xs, cs = np.meshgrid(
        np.arange(18, dtype=np.int32),
        np.arange(30, dtype=np.int32),
        np.arange(3, dtype=np.int32),
        indexing="ij",
    )
    lb_rgb = ((ys * 7 + xs * 13 + cs * 53) & 0xFF).astype(np.uint8)
    py_nhwc, py_ratio, (py_left, py_top), py_ori = letterbox_pil(
        Image.fromarray(lb_rgb, mode="RGB"), (32, 32)
    )
    assert np.isclose(cpp["letterbox"]["ratio"], py_ratio, atol=1e-6)
    assert cpp["letterbox"]["pad_left"] == py_left
    assert cpp["letterbox"]["pad_top"] == py_top
    cpp_nhwc = np.asarray(cpp["letterbox"]["nhwc"], dtype=np.float32).reshape(1, 32, 32, 3)
    np.testing.assert_allclose(cpp_nhwc, py_nhwc, atol=1.5 / 255.0)

    raw_boxes = np.array([[2.0, 7.0, 28.0, 24.0], [0.0, 0.0, 32.0, 32.0]], dtype=np.float32)
    py_rescaled = rescale_bboxes(raw_boxes, py_ratio, (py_left, py_top), py_ori)
    cpp_rescaled = np.asarray(cpp["rescaled_bboxes"], dtype=np.float32).reshape(2, 4)
    np.testing.assert_allclose(cpp_rescaled, py_rescaled, atol=1e-5)

    # 3. patchify_image_np (32x64 -> 8x1536)
    yp, xp, cp = np.meshgrid(
        np.arange(32, dtype=np.int32),
        np.arange(64, dtype=np.int32),
        np.arange(3, dtype=np.int32),
        indexing="ij",
    )
    patch_rgb = ((yp * 11 + xp * 17 + cp * 31) & 0xFF).astype(np.uint8)
    py_patches, _ = patchify_image_np(patch_rgb)
    cpp_patches = np.asarray(cpp["patches"], dtype=np.float32).reshape(py_patches.shape)
    np.testing.assert_allclose(cpp_patches, py_patches, atol=1e-6)

    # 4. precompute_vision_grid_arrays & compute_mrope_position_ids
    py_vg = precompute_vision_grid_arrays(4, 6)
    np.testing.assert_array_equal(
        np.asarray(cpp["vision_grid"]["interp_indices"], dtype=np.int32).reshape(-1, 4),
        py_vg["interp_indices"],
    )
    np.testing.assert_array_equal(
        np.asarray(cpp["vision_grid"]["vision_pos_ids"], dtype=np.int32).reshape(-1, 2),
        py_vg["vision_pos_ids"],
    )
    np.testing.assert_allclose(
        np.asarray(cpp["vision_grid"]["interp_weights"], dtype=np.float32).reshape(-1, 4),
        py_vg["interp_weights"],
        atol=1e-6,
    )

    mrope_ids = np.array(
        [[101, 102, 151655, 151655, 151655, 151655, 151655, 151655, 201, 202, 151643, 151643]],
        dtype=np.int32,
    )
    mrope_mask = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=np.int32)
    py_mrope, _ = compute_mrope_position_ids(
        mrope_ids, attention_mask=mrope_mask, image_grid_thw=[(1, 4, 6)]
    )
    cpp_mrope = np.asarray(cpp["mrope_pos"], dtype=np.int32).reshape(3, 1, 12)
    np.testing.assert_array_equal(cpp_mrope, py_mrope)

    # 5. host_batched_nms
    nms_boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 48.0, 48.0],
            [10.0, 10.0, 50.0, 50.0],
            [100.0, 100.0, 140.0, 140.0],
            [102.0, 102.0, 138.0, 138.0],
            [200.0, 200.0, 220.0, 220.0],
        ],
        dtype=np.float32,
    )
    nms_scores = np.array(
        [
            [0.92, 0.10],
            [0.85, 0.05],
            [0.15, 0.88],
            [0.02, 0.76],
            [0.01, 0.60],
            [0.03, 0.04],
        ],
        dtype=np.float32,
    )
    py_nms = host_batched_nms(
        nms_boxes, nms_scores, score_thr=0.1, iou_thr=0.5, pre_nms_topk=100, max_dets=10
    )
    np.testing.assert_array_equal(
        np.asarray(cpp["nms"]["labels"], dtype=np.int32), py_nms["labels"]
    )
    np.testing.assert_allclose(
        np.asarray(cpp["nms"]["scores"], dtype=np.float32), py_nms["scores"], atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(cpp["nms"]["bboxes"], dtype=np.float32).reshape(-1, 4),
        py_nms["bboxes"],
        atol=1e-6,
    )


def test_litert_4bit_text_and_e2e_nms_vision_export(tmp_path: Path) -> None:
    """Verify pure-builtin LiteRT 4-bit GATHER text export and scatter-free in-graph NMS vision export."""
    tcfg = XLMRobertaConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        embed_dims=32,
    )
    txt_model = XLMRobertaTextTower(tcfg, rngs=nnx.Rngs(0))
    ids = np.array([[0, 12, 45, 2, 1, 1, 1, 1], [0, 88, 19, 33, 2, 1, 1, 1]], dtype=np.int32)
    mask = (ids != 1).astype(np.int32)
    jax_feats = np.asarray(
        jax.jit(lambda i, m: txt_model(i, m, l2_normalize=True))(
            jnp.asarray(ids), jnp.asarray(mask)
        )
    )

    g4_tflite = tmp_path / "tiny_text_g4.tflite"
    export_text_tower_to_litert(
        txt_model, g4_tflite, num_prompts=2, seq_len=8, embed_bits=4, quantize_fc=True
    )
    _, outs_g4 = benchmark_litert_model(
        g4_tflite, {"input_ids": ids, "attention_mask": mask}, warmup=1, iters=2, num_threads=2
    )
    cos = float(np.min(np.sum(jax_feats * outs_g4[0], axis=-1)))
    assert cos > 0.98, f"4-bit GATHER LiteRT cosine similarity too low: {cos}"

    # End-to-end Vision + in-graph static_padded_nms (unroll_loop=True)
    base_cfg = WeDetectConfig.from_variant("tiny")
    vcfg = WeDetectConfig(
        variant="tiny",
        depths=(1, 1, 1, 1),
        dims=base_cfg.dims,
        neck_scale_factor=base_cfg.neck_scale_factor,
        neck_num_repeats=(1, 1, 1, 1),
        head_in_channels=base_cfg.head_in_channels,
        embed_dims=768,
        img_size=128,
    )
    vis = WeDetectVisionTower(vcfg, fused=True, rngs=nnx.Rngs(1))
    e2e_tflite = tmp_path / "tiny_vis_e2e_nms.tflite"
    export_vision_with_nms_to_litert(
        vis, e2e_tflite, num_classes=2, score_thr=0.1, pre_nms_topk=128, max_dets=10
    )
    im = np.full((1, 128, 128, 3), 0.5, dtype=np.float32)
    tf = np.ones((1, 2, 768), dtype=np.float32) / np.sqrt(768.0)
    _, outs_e2e = benchmark_litert_model(
        e2e_tflite, {"image": im, "txt_feats": tf}, warmup=1, iters=2, num_threads=2
    )
    shapes = sorted(o.shape for o in outs_e2e)
    assert shapes == [(10,), (10,), (10,), (10, 4)]
    # Verify export_vision_with_nms_to_litert restores approx_gelu=False on caller's module
    assert vis.backbone.stages[0][0].approx_gelu is False
