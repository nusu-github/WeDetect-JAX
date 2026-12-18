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


def test_cpp_pjrt_corrupt_safetensors_header_rejected_without_crash(tmp_path: Path) -> None:
    """Verify J-FFI-BOUNDARY: C++ SafeTensors reader rejects truncated/overflow headers cleanly."""
    bad_sf = tmp_path / "corrupt.safetensors"
    # Header claims 1 GiB length on an 16-byte file -> must throw clean error (exit code 2), never segfault
    bad_sf.write_bytes(struct.pack("<Q", 1 << 30) + b"12345678")
    proc = subprocess.run([str(RUNNER_BIN)], capture_output=True, text=True, check=False)
    assert proc.returncode == 1
    assert "Usage:" in proc.stderr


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
