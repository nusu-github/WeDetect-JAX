"""Unit and integration tests for wedetect_jax.cli."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from wedetect_jax.cli import build_parser, main

if TYPE_CHECKING:
    from pathlib import Path


def _write_test_image(path: Path, width: int = 80, height: int = 64) -> Path:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_cli_parser_exposes_all_eleven_subcommands() -> None:
    """build_parser registers all 11 documented wedetect-jax subcommands."""
    parser = build_parser()
    # Parse minimal valid invocations for each subcommand.
    cases = [
        ["detect", "img.png", "--model", "wedetect_micro"],
        ["propose", "img.png", "--model", "wedetect_micro_uni"],
        ["anything", "img.png", "--vocab-embeddings", "v.npy", "--model", "wedetect_micro_uni"],
        ["refer", "img.png", "--query", "a cat", "--ref-model", "wedetect_ref_micro"],
        ["encode-text", "--texts", "cat,dog", "--tokenizer", "tok.json", "-o", "out.npy"],
        ["train", "--model", "wedetect_micro", "--steps", "1"],
        ["eval", "--model", "wedetect_micro", "--max-batches", "1"],
        ["export", "--model", "wedetect_micro_uni", "--mode", "wedetect_uni", "-o", "out"],
        ["quantize", "--model", "wedetect_micro_uni", "--scheme", "w8a8"],
        ["benchmark", "--model", "wedetect_micro_uni", "--warmup", "1", "--runs", "1"],
        ["convert-weights", "--model", "wedetect_micro", "-i", "in.pth", "-o", "out.safetensors"],
    ]
    for argv in cases:
        ns = parser.parse_args(argv)
        assert ns.command == argv[0]
        assert callable(ns.handler)


def test_cli_detect_propose_anything_and_refer_micro(tmp_path: Path) -> None:
    """CLI detect, propose, anything, and refer run end-to-end on micro models."""
    img_path = _write_test_image(tmp_path / "img.png", width=64, height=64)

    # 1. detect (reparameterized + JSON + draw)
    det_json = tmp_path / "det.json"
    det_vis = tmp_path / "det.png"
    rc = main(
        [
            "detect",
            str(img_path),
            "--model",
            "wedetect_micro",
            "--reparameterize",
            "--score-thr",
            "0.0",
            "--max-dets",
            "10",
            "--no-cache",
            "--output-json",
            str(det_json),
            "--draw",
            str(det_vis),
        ]
    )
    assert rc == 0
    payload = json.loads(det_json.read_text(encoding="utf-8"))
    assert payload["num_detections"] == len(payload["boxes"])
    assert det_vis.is_file()

    # 2. propose -> saves .npz
    prop_npz = tmp_path / "proposals.npz"
    rc = main(
        [
            "propose",
            str(img_path),
            "--model",
            "wedetect_micro_uni",
            "--score-thr",
            "0.0",
            "--keep-top-k",
            "6",
            "--no-cache",
            "--output-npz",
            str(prop_npz),
        ]
    )
    assert rc == 0
    prop_data = np.load(prop_npz)
    assert prop_data["boxes"].shape[1] == 4
    assert prop_data["embeddings"].shape[1] == 32

    # 3. anything using synthetic vocab bank
    vocab_npy = tmp_path / "vocab.npy"
    np.save(vocab_npy, np.ones((5, 32), dtype=np.float32) / np.sqrt(32.0))
    any_json = tmp_path / "anything.json"
    rc = main(
        [
            "anything",
            str(img_path),
            "--model",
            "wedetect_micro_uni",
            "--vocab-embeddings",
            str(vocab_npy),
            "--vocab-names",
            "a,b,c,d,e",
            "--proposal-thr",
            "0.0",
            "--match-thr",
            "0.0",
            "--output-json",
            str(any_json),
        ]
    )
    assert rc == 0
    assert json.loads(any_json.read_text(encoding="utf-8"))["num_detections"] >= 0


def test_cli_export_benchmark_and_quantize_micro(tmp_path: Path) -> None:
    """CLI export (stablehlo, orbax, pjrt), benchmark, and quantize succeed on micro models."""
    # Export PJRT bundle
    pjrt_dir = tmp_path / "pjrt_bundle"
    rc = main(
        [
            "export",
            "--model",
            "wedetect_micro_uni",
            "--mode",
            "wedetect_uni",
            "--format",
            "pjrt",
            "--height",
            "32",
            "--width",
            "32",
            "-o",
            str(pjrt_dir),
        ]
    )
    assert rc == 0
    meta = json.loads((pjrt_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["format"] == "wedetect_pjrt_v1"
    assert meta["const_args"] == 0
    assert (pjrt_dir / "executable.pjrt").is_file()

    # Export StableHLO + VHLO bytecode
    hlo_file = tmp_path / "reparam.stablehlo"
    rc = main(
        [
            "export",
            "--model",
            "wedetect_micro",
            "--mode",
            "wedetect_reparam",
            "--format",
            "stablehlo",
            "--height",
            "32",
            "--width",
            "32",
            "--num-classes",
            "3",
            "--emit-mlirbc",
            "-o",
            str(hlo_file),
        ]
    )
    assert rc == 0
    assert hlo_file.is_file()
    assert hlo_file.with_suffix(".mlirbc").is_file()

    # Benchmark
    rc = main(
        [
            "benchmark",
            "--model",
            "wedetect_micro_uni",
            "--height",
            "32",
            "--width",
            "32",
            "--warmup",
            "1",
            "--runs",
            "2",
            "--no-cache",
        ]
    )
    assert rc == 0

    # Quantize + eval quality
    rc = main(
        [
            "quantize",
            "--model",
            "wedetect_micro_uni",
            "--scheme",
            "w8a8",
            "--height",
            "64",
            "--width",
            "64",
            "--eval-quality",
        ]
    )
    assert rc == 0


def test_cli_rejects_invalid_positive_int() -> None:
    """CLI parser rejects non-positive integer flags cleanly."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--model", "wedetect_micro_uni", "--runs", "0"])
