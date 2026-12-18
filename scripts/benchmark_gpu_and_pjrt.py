#!/usr/bin/env python3
"""Multi-generation NVIDIA GPU (Turing SM 7.5+ -> Blackwell SM 12.0) benchmarking
and zero-Python Direct PJRT C++ (portable StableHLO VHLO + AOT + end-to-end pipelines) export.

Zero `torch`, `transformers`, or upstream `WeDetect` Python dependencies:
  - Uses self-contained `tokenize_xlmr_prompts` and `prepare_ref_inputs` (static-bucketed).
  - Exports relocatable `manifest.txt` + portable `.vhlo` + local Blackwell `*_sm120.pjrt`
    (eliminating the old misleading `*_turing_*.pjrt` naming while supporting automatic
    `--aot-cache` compilation on Turing SM 7.5+ GPUs).
  - Verifies all 3 zero-Python C++ end-to-end pipelines (`wedetect`, `anything`, `ref`)
    directly on `assets/demo.jpeg`.
"""

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from safetensors.flax import save_file as save_flax_file

from wedetect_jax.export.export_pjrt import (
    export_nnx_module_for_pjrt,
    run_pjrt_cpp_binary,
    run_pjrt_cpp_pipeline,
)
from wedetect_jax.models.convnext import set_convnext_mlp_tiling
from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.postprocess import extract_uni_proposals, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime.gpu_infer import (
    benchmark_jax_fn,
    enable_xla_persistent_cache,
)
from wedetect_jax.runtime.quantize_int8 import (
    CONVNEXT_PWCONV_QUANT_REGEX,
    FULL_REF_QUANT_REGEX,
    quantize_embed,
    quantize_linears_fp8,
    quantize_linears_int4,
    quantize_linears_int8,
    quantize_linears_mxfp8,
    quantize_linears_nvfp4,
)
from wedetect_jax.weights.convert_ref import load_ref_safetensors
from wedetect_jax.weights.convert_wedetect import (
    load_proposal_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_WD = ROOT / "checkpoints_jax/wedetect"
CKPT_REF = ROOT / "checkpoints_jax/ref"
EXPORT_DIR = ROOT / "exports/pjrt"
RUNNER_BIN = ROOT / "cpp_pjrt/wedetect_pjrt_runner"


def _discover_cuda_pjrt_plugin() -> Path:
    """Locate xla_cuda_plugin.so from WEDETECT_PJRT_PLUGIN or the active Python env."""
    env_path = os.environ.get("WEDETECT_PJRT_PLUGIN")
    if env_path:
        return Path(env_path)
    spec = importlib.util.find_spec("jax_plugins")
    if spec and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            matches = sorted(Path(base).glob("**/xla_cuda_plugin.so"))
            if matches:
                return matches[0]
    return Path("xla_cuda_plugin.so")


PLUGIN_SO = _discover_cuda_pjrt_plugin()


def _parse_pjrt_line(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def _verify_pjrt_outputs(exp_info: dict[str, Any]) -> float:
    max_diff = 0.0
    for pjrt_p, golden_arr in zip(exp_info["pjrt_out_paths"], exp_info["jax_outputs"], strict=True):
        got = np.frombuffer(pjrt_p.read_bytes(), dtype=golden_arr.dtype).reshape(golden_arr.shape)
        diff = float(np.max(np.abs(got.astype(np.float32) - golden_arr.astype(np.float32))))
        max_diff = max(max_diff, diff)
    return max_diff


def _save_module_safetensors(module: nnx.Module, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flat = {
        ".".join(str(p) for p in path): jnp.asarray(leaf)
        for path, leaf in nnx.to_flat_state(nnx.state(module))
    }
    save_flax_file(flat, str(out_path))
    return out_path


def _clean_legacy_pjrt_exports() -> None:
    """Remove misleading legacy `*_turing_*` directories and unscoped `*.pjrt` binaries."""
    if not EXPORT_DIR.exists():
        return
    for d in list(EXPORT_DIR.iterdir()):
        if d.is_dir() and "_turing_" in d.name:
            shutil.rmtree(d, ignore_errors=True)
        elif d.is_dir():
            for f in d.glob("*.pjrt"):
                if not f.name.endswith("_sm120.pjrt"):
                    f.unlink(missing_ok=True)


def _export_and_run_pjrt(
    module: nnx.Module,
    call_fn: Any,
    sf_path: Path,
    sample_inputs: list[tuple[str, Any]],
    output_names: list[str],
    model_name: str,
    allow_cudnn_fmha: bool,
    allow_block_scaled_dot: bool = False,
    metadata: dict[str, Any] | None = None,
    warmup: int = 3,
    iters: int = 20,
) -> dict[str, Any]:
    exp_dir = EXPORT_DIR / model_name
    exp_info = export_nnx_module_for_pjrt(
        module,
        call_fn,
        safetensors_path=sf_path,
        sample_inputs=sample_inputs,
        output_names=output_names,
        out_dir=exp_dir,
        model_name=model_name,
        allow_cudnn_fmha=allow_cudnn_fmha,
        allow_block_scaled_dot=allow_block_scaled_dot,
        metadata=metadata,
    )
    aot_file = exp_dir / f"{model_name}_sm120.pjrt"
    out_vhlo = run_pjrt_cpp_binary(
        RUNNER_BIN,
        PLUGIN_SO,
        exp_info["manifest"],
        vhlo_path=exp_info["vhlo"],
        save_aot_path=aot_file,
        warmup=warmup,
        iters=iters,
    )
    out_aot = run_pjrt_cpp_binary(
        RUNNER_BIN,
        PLUGIN_SO,
        exp_info["manifest"],
        aot_path=aot_file,
        warmup=warmup,
        iters=iters,
    )
    pjrt_diff = _verify_pjrt_outputs(exp_info)
    return {
        "manifest": exp_info["manifest"],
        "vhlo_path": exp_info["vhlo"],
        "aot_path": aot_file,
        "vhlo": _parse_pjrt_line(out_vhlo.splitlines()[-1]),
        "aot_sm120": {
            **_parse_pjrt_line(out_aot.splitlines()[-1]),
            "max_diff_vs_jax": pjrt_diff,
            "aot_mb": round(aot_file.stat().st_size / 1e6, 2),
            "vhlo_mb": round(exp_info["vhlo"].stat().st_size / 1e6, 2),
            "weights_mb": round(sf_path.stat().st_size / 1e6, 1),
            "vhlo_turing_sm75_portable": (not allow_cudnn_fmha) and (not allow_block_scaled_dot),
        },
    }


def main() -> None:
    enable_xla_persistent_cache(ROOT / ".jax_cache")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    _clean_legacy_pjrt_exports()

    demo_path = ROOT / "assets/demo.jpeg"
    img_pil = Image.open(demo_path).convert("RGB")
    prompts = ["鞋", "床", "人", "椅子", "桌子", "画", "灯", "枕头"]

    results: dict[str, Any] = {
        "gpu": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "models": {},
        "cpp_e2e_pipelines": {},
    }

    # ------------------------------------------------------------------ #
    # 0. Export Base Text Tower (XLM-RoBERTa FP16) for C++ --pipeline wedetect
    # ------------------------------------------------------------------ #
    ids_base, mask_base = tokenize_xlmr_prompts(prompts, "base", fixed_length=16)
    base_txt_fp16 = load_text_safetensors(
        "base", CKPT_WD / "wedetect_base_text_jax.safetensors", dtype=jnp.float16
    )
    base_txt_sf = _save_module_safetensors(
        base_txt_fp16, CKPT_WD / "wedetect_base_text_jax_fp16.safetensors"
    )
    pjrt_base_txt = _export_and_run_pjrt(
        base_txt_fp16,
        lambda m, ids, msk: m(ids, msk, l2_normalize=True)[None, :, :],
        sf_path=base_txt_sf,
        sample_inputs=[
            ("input_ids", jnp.asarray(ids_base, dtype=jnp.int32)),
            ("attention_mask", jnp.asarray(mask_base, dtype=jnp.int32)),
        ],
        output_names=["txt_feats"],
        model_name="wedetect_base_text_fp16",
        allow_cudnn_fmha=False,
        warmup=5,
        iters=30,
    )
    results["models"]["wedetect_base_text"] = {"pjrt_cpp_fp16": pjrt_base_txt["aot_sm120"]}
    del base_txt_fp16

    # ------------------------------------------------------------------ #
    # 1. WeDetect Vision Towers (Tiny / Base / Large): Fused FP16 (Turing+)
    # ------------------------------------------------------------------ #
    base_vis_export: dict[str, Any] = {}
    for variant in ["tiny", "base", "large"]:
        img_size = 1280 if variant == "large" else 640
        lang_var = "large" if variant == "large" else "base"
        img_nhwc, _, _, _ = letterbox_pil(img_pil, (img_size, img_size))

        ids_v, mask_v = tokenize_xlmr_prompts(prompts, lang_var, fixed_length=16)
        txt_model = load_text_safetensors(
            lang_var, CKPT_WD / f"wedetect_{variant}_text_jax.safetensors", dtype=jnp.float16
        )
        txt_feats_3d = jax.jit(lambda i, m, tm=txt_model: tm(i, m, l2_normalize=True))(
            jnp.asarray(ids_v, dtype=jnp.int32),
            jnp.asarray(mask_v, dtype=jnp.int32),
        )[None, :, :]
        del txt_model

        vis_f32 = load_vision_safetensors(
            variant,
            CKPT_WD / f"wedetect_{variant}_vision_jax.safetensors",
            dtype=jnp.float32,
            fused=True,
        )
        m_f32, out_f32 = benchmark_jax_fn(
            lambda im, t, m=vis_f32: m(im, t, normalize_text=False),
            (jnp.asarray(img_nhwc, dtype=jnp.float32), txt_feats_3d.astype(jnp.float32)),
            warmup=5,
            iters=30,
        )
        del vis_f32

        vis_fp16 = load_vision_safetensors(
            variant,
            CKPT_WD / f"wedetect_{variant}_vision_jax.safetensors",
            dtype=jnp.float16,
            fused=True,
        )
        im_fp16 = jnp.asarray(img_nhwc, dtype=jnp.float16)
        t_fp16 = txt_feats_3d.astype(jnp.float16)
        m_fp16, out_fp16 = benchmark_jax_fn(
            lambda im, t, m=vis_fp16: m(im, t, normalize_text=False),
            (im_fp16, t_fp16),
            warmup=5,
            iters=30,
        )
        fp16_score_diff = float(np.max(np.abs(np.asarray(out_f32[1]) - np.asarray(out_fp16[1]))))

        fp16_sf = _save_module_safetensors(
            vis_fp16, CKPT_WD / f"wedetect_{variant}_vision_jax_fused_fp16.safetensors"
        )
        pjrt_res = _export_and_run_pjrt(
            vis_fp16,
            lambda m, im, t: m(im, t, normalize_text=False),
            sf_path=fp16_sf,
            sample_inputs=[("image", im_fp16), ("txt_feats", t_fp16)],
            output_names=["bboxes", "scores"],
            model_name=f"wedetect_{variant}_fused_fp16",
            allow_cudnn_fmha=False,
            warmup=5,
            iters=30,
        )
        if variant == "base":
            base_vis_export = pjrt_res
        results["models"][f"wedetect_{variant}"] = {
            "img_size": img_size,
            "jax_fused_fp32": m_f32,
            "jax_fused_fp16": {**m_fp16, "score_max_diff_vs_fp32": fp16_score_diff},
            "pjrt_cpp_fused_fp16": pjrt_res["aot_sm120"],
        }
        aot = pjrt_res["aot_sm120"]
        print(
            f"[BENCH] WeDetect-{variant:5s} ({img_size:4d}px, Fused FP16) | "
            f"JAX={m_fp16['p50_ms']:.2f}ms ({m_fp16['fps']:.0f} FPS, diff={fp16_score_diff:.4f}) | "
            f"PJRT-C++={aot['p50_ms']:.2f}ms ({aot['FPS']:.0f} FPS, diff={aot['max_diff_vs_jax']:.1e})"
        )
        if variant == "large":
            quantize_linears_mxfp8(
                vis_fp16, include_regex=CONVNEXT_PWCONV_QUANT_REGEX, out_dtype=jnp.float16
            )
            set_convnext_mlp_tiling(vis_fp16, strips=4)
            m_vis_mx, out_vis_mx = benchmark_jax_fn(
                lambda im, t, m=vis_fp16: m(im, t, normalize_text=False),
                (im_fp16, t_fp16),
                warmup=5,
                iters=30,
            )
            mx_score_diff = float(
                np.max(np.abs(np.asarray(out_fp16[1]) - np.asarray(out_vis_mx[1])))
            )
            vis_mx_sf = _save_module_safetensors(
                vis_fp16, CKPT_WD / "wedetect_large_vision_jax_fused_mxfp8.safetensors"
            )
            pjrt_vis_mx = _export_and_run_pjrt(
                vis_fp16,
                lambda m, im, t: m(im, t, normalize_text=False),
                sf_path=vis_mx_sf,
                sample_inputs=[("image", im_fp16), ("txt_feats", t_fp16)],
                output_names=["bboxes", "scores"],
                model_name="wedetect_large_fused_mxfp8",
                allow_cudnn_fmha=False,
                allow_block_scaled_dot=True,
                warmup=5,
                iters=30,
            )
            results["models"]["wedetect_large"]["jax_fused_mxfp8_tiled4"] = {
                **m_vis_mx,
                "score_max_diff_vs_fp16": mx_score_diff,
            }
            results["models"]["wedetect_large"]["pjrt_cpp_fused_mxfp8"] = pjrt_vis_mx["aot_sm120"]
            print(
                f"[BENCH] WeDetect-large (1280px, MXFP8+4strip) | "
                f"JAX={m_vis_mx['p50_ms']:.2f}ms ({m_vis_mx['fps']:.0f} FPS, diff={mx_score_diff:.4f}) | "
                f"PJRT-C++={pjrt_vis_mx['aot_sm120']['p50_ms']:.2f}ms ({pjrt_vis_mx['aot_sm120']['weights_mb']:.1f}MB)"
            )
        del vis_fp16

    # ------------------------------------------------------------------ #
    # 2. WeDetect-Uni (Base-Uni / Large-Uni): Fused FP16 (Turing+)
    # ------------------------------------------------------------------ #
    proposals_for_ref: np.ndarray | None = None
    base_uni_export: dict[str, Any] = {}
    for variant in ["base", "large"]:
        img_size = 1280 if variant == "large" else 640
        img_nhwc, ratio, offset, ori_shape = letterbox_pil(img_pil, (img_size, img_size))
        uni_fp16 = load_proposal_safetensors(
            variant,
            CKPT_WD / f"wedetect_{variant}_uni_jax.safetensors",
            dtype=jnp.float16,
            fused=True,
        )
        im_fp16 = jnp.asarray(img_nhwc, dtype=jnp.float16)
        m_fp16, out_uni = benchmark_jax_fn(
            lambda im, m=uni_fp16: m(im), (im_fp16,), warmup=5, iters=30
        )

        lvl_scales, lvl_biases = uni_fp16.get_level_scale_bias()
        grid_sizes = [(img_size // s) ** 2 for s in uni_fp16.cfg.strides]
        uni_meta = {
            "grid_sizes": ",".join(str(g) for g in grid_sizes),
            "level_scales": ",".join(f"{s:.8f}" for s in lvl_scales),
            "level_biases": ",".join(f"{b:.8f}" for b in lvl_biases),
        }

        if variant == "base":
            nms_u = extract_uni_proposals(
                np.asarray(out_uni[0][0]),
                np.asarray(out_uni[1][0]),
                score_thr=0.0,
                iou_thr=0.7,
                num_proposals=100,
            )
            proposals_for_ref = rescale_bboxes(nms_u["bboxes"], ratio, offset, ori_shape)

        fp16_sf = _save_module_safetensors(
            uni_fp16, CKPT_WD / f"wedetect_{variant}_uni_jax_fused_fp16.safetensors"
        )
        pjrt_res = _export_and_run_pjrt(
            uni_fp16,
            lambda m, im: m(im),
            sf_path=fp16_sf,
            sample_inputs=[("image", im_fp16)],
            output_names=["scores", "bboxes", "embeds"],
            model_name=f"wedetect_{variant}_uni_fused_fp16",
            allow_cudnn_fmha=False,
            metadata=uni_meta,
            warmup=5,
            iters=30,
        )
        if variant == "base":
            base_uni_export = pjrt_res
        results["models"][f"wedetect_{variant}_uni"] = {
            "img_size": img_size,
            "jax_fused_fp16": m_fp16,
            "pjrt_cpp_fused_fp16": pjrt_res["aot_sm120"],
        }
        aot = pjrt_res["aot_sm120"]
        print(
            f"[BENCH] WeDetect-{variant:5s}-Uni ({img_size:4d}px, Fused FP16) | "
            f"JAX={m_fp16['p50_ms']:.2f}ms ({m_fp16['fps']:.0f} FPS) | "
            f"PJRT-C++={aot['p50_ms']:.2f}ms ({aot['FPS']:.0f} FPS, diff={aot['max_diff_vs_jax']:.1e})"
        )
        if variant == "large":
            quantize_linears_mxfp8(
                uni_fp16, include_regex=CONVNEXT_PWCONV_QUANT_REGEX, out_dtype=jnp.float16
            )
            set_convnext_mlp_tiling(uni_fp16, strips=4)
            m_uni_mx, _ = benchmark_jax_fn(
                lambda im, m=uni_fp16: m(im), (im_fp16,), warmup=5, iters=30
            )
            uni_mx_sf = _save_module_safetensors(
                uni_fp16, CKPT_WD / "wedetect_large_uni_jax_fused_mxfp8.safetensors"
            )
            pjrt_uni_mx = _export_and_run_pjrt(
                uni_fp16,
                lambda m, im: m(im),
                sf_path=uni_mx_sf,
                sample_inputs=[("image", im_fp16)],
                output_names=["scores", "bboxes", "embeds"],
                model_name="wedetect_large_uni_fused_mxfp8",
                allow_cudnn_fmha=False,
                allow_block_scaled_dot=True,
                metadata=uni_meta,
                warmup=5,
                iters=30,
            )
            results["models"]["wedetect_large_uni"]["jax_fused_mxfp8_tiled4"] = m_uni_mx
            results["models"]["wedetect_large_uni"]["pjrt_cpp_fused_mxfp8"] = pjrt_uni_mx[
                "aot_sm120"
            ]
            print(
                f"[BENCH] WeDetect-large-Uni (1280px, MXFP8+4strip) | "
                f"JAX={m_uni_mx['p50_ms']:.2f}ms ({m_uni_mx['fps']:.0f} FPS) | "
                f"PJRT-C++={pjrt_uni_mx['aot_sm120']['p50_ms']:.2f}ms ({pjrt_uni_mx['aot_sm120']['weights_mb']:.1f}MB)"
            )
        del uni_fp16

    # ------------------------------------------------------------------ #
    # 3. WeDetect-Ref (2B & 4B): Static-Bucketed Portable VHLO + Blackwell AOT
    # ------------------------------------------------------------------ #
    assert proposals_for_ref is not None
    query = "床头灯"
    seq_bucket = 1280
    prep = prepare_ref_inputs(
        demo_path,
        proposals_for_ref,
        query,
        pad_proposals_to=100,
        pad_seq_to=seq_bucket,
    )
    prep_s2048 = prepare_ref_inputs(
        demo_path,
        proposals_for_ref,
        query,
        pad_proposals_to=100,
        pad_seq_to=2048,
    )
    grid_hm = int(prep["grid_hm"])
    grid_wm = int(prep["grid_wm"])
    ref_meta = {"grid_hm": grid_hm, "grid_wm": grid_wm}

    def make_ref_inputs(pv_dtype: Any, p_dict: dict[str, Any] = prep) -> list[tuple[str, Any]]:
        return [
            ("input_ids", jnp.asarray(p_dict["input_ids"], dtype=jnp.int32)),
            ("pixel_values", jnp.asarray(p_dict["pixel_values"], dtype=pv_dtype)),
            ("interp_indices", jnp.asarray(p_dict["interp_indices"], dtype=jnp.int32)),
            ("interp_weights", jnp.asarray(p_dict["interp_weights"], dtype=jnp.float32)),
            ("vision_pos_ids", jnp.asarray(p_dict["vision_pos_ids"], dtype=jnp.int32)),
            ("text_pos_ids", jnp.asarray(p_dict["text_pos_ids"], dtype=jnp.int32)),
            ("bboxes", jnp.asarray(p_dict["bboxes"], dtype=jnp.float32)),
            ("ori_wh", jnp.asarray(p_dict["ori_wh"], dtype=jnp.float32)),
            ("image_token_indices", jnp.asarray(p_dict["image_token_indices"], dtype=jnp.int32)),
            ("object_token_indices", jnp.asarray(p_dict["object_token_indices"], dtype=jnp.int32)),
            ("attention_mask", jnp.asarray(p_dict["attention_mask"], dtype=jnp.bool_)),
            ("proposal_valid_mask", jnp.asarray(p_dict["proposal_valid_mask"], dtype=jnp.bool_)),
        ]

    def _ref_call_mod(m: Any, *a: Any, ghm: int = grid_hm, gwm: int = grid_wm) -> jax.Array:
        (
            in_ids,
            pv,
            i_idx,
            i_w,
            v_pos,
            t_pos,
            bxs,
            owh,
            img_idx,
            obj_idx,
            attn_m,
            prop_m,
        ) = a
        return m(
            in_ids,
            pv,
            i_idx,
            i_w,
            v_pos,
            t_pos,
            bxs,
            owh,
            img_idx,
            obj_idx,
            grid_hm=ghm,
            grid_wm=gwm,
            attention_mask=attn_m,
            proposal_valid_mask=prop_m,
        )

    inputs_f16 = make_ref_inputs(jnp.float16)
    inputs_bf16 = make_ref_inputs(jnp.bfloat16)
    inputs_bf16_s2048 = make_ref_inputs(jnp.bfloat16, prep_s2048)
    rt_f16 = tuple(a for _, a in inputs_f16)
    rt_bf16 = tuple(a for _, a in inputs_bf16)
    rt_bf16_s2048 = tuple(a for _, a in inputs_bf16_s2048)

    ref2b_fp8_export: dict[str, Any] = {}
    ref2b_nvfp4_export: dict[str, Any] = {}
    for var in ["2b", "4b"]:
        src_sf = CKPT_REF / f"wedetect_ref_{var}_jax_bf16.safetensors"

        ref_bf16 = load_ref_safetensors(
            var,
            src_sf,
            dtype=jnp.bfloat16,
            attn_impl="cudnn",
            fused_proj=True,
            prune_last_layer=True,
        )
        m_bf16, out_ref_bf16 = benchmark_jax_fn(
            lambda *a, m=ref_bf16: _ref_call_mod(m, *a),
            rt_bf16,
            warmup=3,
            iters=20,
        )
        m_bf16_s2048, _ = benchmark_jax_fn(
            lambda *a, m=ref_bf16: _ref_call_mod(m, *a),
            rt_bf16_s2048,
            warmup=3,
            iters=20,
        )
        ref_np = np.asarray(out_ref_bf16)
        ref_top1 = int(np.argmax(ref_np))

        # (A) SM 8.9+ / Blackwell Fast 2D FP8 (FULL regex + INT8 embed) + cuDNN FlashAttention
        quantize_linears_fp8(ref_bf16, FULL_REF_QUANT_REGEX, out_dtype=jnp.bfloat16)
        quantize_embed(ref_bf16, "embed_tokens", bits=8, out_dtype=jnp.bfloat16)
        m_fp8, out_fp8 = benchmark_jax_fn(
            lambda *a, m=ref_bf16: _ref_call_mod(m, *a),
            rt_bf16,
            warmup=3,
            iters=20,
        )
        m_fp8_s2048, _ = benchmark_jax_fn(
            lambda *a, m=ref_bf16: _ref_call_mod(m, *a),
            rt_bf16_s2048,
            warmup=3,
            iters=20,
        )
        o_fp8 = np.asarray(out_fp8)
        fp8_sf = _save_module_safetensors(
            ref_bf16, CKPT_REF / f"wedetect_ref_{var}_jax_fused_fp8.safetensors"
        )
        pjrt_fp8 = _export_and_run_pjrt(
            ref_bf16,
            _ref_call_mod,
            sf_path=fp8_sf,
            sample_inputs=inputs_bf16,
            output_names=["scores"],
            model_name=f"wedetect_ref_{var}_fused_fp8_cudnn",
            allow_cudnn_fmha=True,
            metadata=ref_meta,
            warmup=3,
            iters=20,
        )
        if var == "2b":
            ref2b_fp8_export = pjrt_fp8
        del ref_bf16

        # (B) Blackwell SM 10.0/12.0 Native MXFP8 (FULL regex + INT8 embed) + cuDNN
        ref_mxfp8 = load_ref_safetensors(
            var,
            src_sf,
            dtype=jnp.bfloat16,
            attn_impl="cudnn",
            fused_proj=True,
            prune_last_layer=True,
        )
        quantize_linears_mxfp8(ref_mxfp8, FULL_REF_QUANT_REGEX, out_dtype=jnp.bfloat16)
        quantize_embed(ref_mxfp8, "embed_tokens", bits=8, out_dtype=jnp.bfloat16)
        m_mxfp8, out_mxfp8 = benchmark_jax_fn(
            lambda *a, m=ref_mxfp8: _ref_call_mod(m, *a),
            rt_bf16,
            warmup=3,
            iters=20,
        )
        o_mxfp8 = np.asarray(out_mxfp8)
        mxfp8_sf = _save_module_safetensors(
            ref_mxfp8, CKPT_REF / f"wedetect_ref_{var}_jax_fused_mxfp8.safetensors"
        )
        pjrt_mxfp8 = _export_and_run_pjrt(
            ref_mxfp8,
            _ref_call_mod,
            sf_path=mxfp8_sf,
            sample_inputs=inputs_bf16,
            output_names=["scores"],
            model_name=f"wedetect_ref_{var}_fused_mxfp8_cudnn",
            allow_cudnn_fmha=True,
            allow_block_scaled_dot=True,
            metadata=ref_meta,
            warmup=3,
            iters=20,
        )
        del ref_mxfp8

        # (C) Blackwell SM 10.0/12.0 Native NVFP4 (FULL regex + INT4 embed) + cuDNN
        ref_nvfp4 = load_ref_safetensors(
            var,
            src_sf,
            dtype=jnp.bfloat16,
            attn_impl="cudnn",
            fused_proj=True,
            prune_last_layer=True,
        )
        quantize_linears_nvfp4(ref_nvfp4, FULL_REF_QUANT_REGEX, out_dtype=jnp.bfloat16)
        quantize_embed(ref_nvfp4, "embed_tokens", bits=4, out_dtype=jnp.bfloat16)
        m_nvfp4, out_nvfp4 = benchmark_jax_fn(
            lambda *a, m=ref_nvfp4: _ref_call_mod(m, *a),
            rt_bf16,
            warmup=3,
            iters=20,
        )
        m_nvfp4_s2048, _ = benchmark_jax_fn(
            lambda *a, m=ref_nvfp4: _ref_call_mod(m, *a),
            rt_bf16_s2048,
            warmup=3,
            iters=20,
        )
        o_nvfp4 = np.asarray(out_nvfp4)
        nvfp4_sf = _save_module_safetensors(
            ref_nvfp4, CKPT_REF / f"wedetect_ref_{var}_jax_fused_nvfp4.safetensors"
        )
        pjrt_nvfp4 = _export_and_run_pjrt(
            ref_nvfp4,
            _ref_call_mod,
            sf_path=nvfp4_sf,
            sample_inputs=inputs_bf16,
            output_names=["scores"],
            model_name=f"wedetect_ref_{var}_fused_nvfp4_cudnn",
            allow_cudnn_fmha=True,
            allow_block_scaled_dot=True,
            metadata=ref_meta,
            warmup=3,
            iters=20,
        )
        if var == "2b":
            ref2b_nvfp4_export = pjrt_nvfp4
        del ref_nvfp4

        # (D) Turing SM 7.5+ Portable W4A16 INT4 (FULL regex + INT4 embed, 1D Q-chunked ViT & LLM)
        ref_port_w4 = load_ref_safetensors(
            var,
            src_sf,
            dtype=jnp.float16,
            attn_impl="turing_chunked",
            fused_proj=True,
            prune_last_layer=True,
        )
        quantize_linears_int4(
            ref_port_w4, FULL_REF_QUANT_REGEX, group_size=128, out_dtype=jnp.float16
        )
        quantize_embed(ref_port_w4, "embed_tokens", bits=4, out_dtype=jnp.float16)
        m_tw4, out_tw4 = benchmark_jax_fn(
            lambda *a, m=ref_port_w4: _ref_call_mod(m, *a),
            rt_f16,
            warmup=3,
            iters=20,
        )
        o_tw4 = np.asarray(out_tw4)
        w4_sf = _save_module_safetensors(
            ref_port_w4, CKPT_REF / f"wedetect_ref_{var}_jax_fused_w4a16_fp16.safetensors"
        )
        pjrt_tw4 = _export_and_run_pjrt(
            ref_port_w4,
            _ref_call_mod,
            sf_path=w4_sf,
            sample_inputs=inputs_f16,
            output_names=["scores"],
            model_name=f"wedetect_ref_{var}_portable_w4a16",
            allow_cudnn_fmha=False,
            metadata=ref_meta,
            warmup=3,
            iters=20,
        )
        del ref_port_w4

        # (E) Turing SM 7.5+ Portable W8A8 INT8 (FULL regex + INT8 embed, 1D Q-chunked ViT & LLM)
        ref_port_w8 = load_ref_safetensors(
            var,
            src_sf,
            dtype=jnp.float16,
            attn_impl="turing_chunked",
            fused_proj=True,
            prune_last_layer=True,
        )
        quantize_linears_int8(ref_port_w8, FULL_REF_QUANT_REGEX, mode="w8a8", out_dtype=jnp.float16)
        quantize_embed(ref_port_w8, "embed_tokens", bits=8, out_dtype=jnp.float16)
        m_tw8, out_tw8 = benchmark_jax_fn(
            lambda *a, m=ref_port_w8: _ref_call_mod(m, *a),
            rt_f16,
            warmup=3,
            iters=20,
        )
        o_tw8 = np.asarray(out_tw8)
        w8_sf = _save_module_safetensors(
            ref_port_w8, CKPT_REF / f"wedetect_ref_{var}_jax_fused_w8a8_fp16.safetensors"
        )
        pjrt_tw8 = _export_and_run_pjrt(
            ref_port_w8,
            _ref_call_mod,
            sf_path=w8_sf,
            sample_inputs=inputs_f16,
            output_names=["scores"],
            model_name=f"wedetect_ref_{var}_portable_w8a8",
            allow_cudnn_fmha=False,
            metadata=ref_meta,
            warmup=3,
            iters=20,
        )
        del ref_port_w8

        # (F) SM 8.0+ W8A8 INT8 + cuDNN FlashAttention (reusing w8_sf!)
        ref_cudnn_w8 = load_ref_safetensors(
            var,
            w8_sf,
            dtype=jnp.float16,
            attn_impl="cudnn",
            fused_proj=True,
            prune_last_layer=True,
        )
        m_cw8, out_cw8 = benchmark_jax_fn(
            lambda *a, m=ref_cudnn_w8: _ref_call_mod(m, *a),
            rt_f16,
            warmup=3,
            iters=20,
        )
        o_cw8 = np.asarray(out_cw8)
        pjrt_cw8 = _export_and_run_pjrt(
            ref_cudnn_w8,
            _ref_call_mod,
            sf_path=w8_sf,
            sample_inputs=inputs_f16,
            output_names=["scores"],
            model_name=f"wedetect_ref_{var}_cudnn_w8a8",
            allow_cudnn_fmha=True,
            metadata=ref_meta,
            warmup=3,
            iters=20,
        )
        del ref_cudnn_w8

        def _acc(
            o: np.ndarray, target: np.ndarray = ref_np, top1: int = ref_top1
        ) -> dict[str, Any]:
            cos = float(np.dot(o, target) / (np.linalg.norm(o) * np.linalg.norm(target) + 1e-12))
            return {
                "max_diff_vs_bf16": float(np.max(np.abs(o - target))),
                "cos": cos,
                "top1_match": int(np.argmax(o)) == top1,
            }

        results["models"][f"wedetect_ref_{var}"] = {
            "proposal_bucket": 100,
            "seq_bucket": seq_bucket,
            "roi_sampling_ratio": 4,
            "grid_hm_wm": [grid_hm, grid_wm],
            "apple_to_apple_s2048_r4_jax": {
                "bf16_cudnn": m_bf16_s2048,
                "fp8_cudnn": m_fp8_s2048,
                "nvfp4_cudnn": m_nvfp4_s2048,
            },
            "jax_fused_bf16_cudnn": m_bf16,
            "portable_sm75_w4a16": {
                "jax": {**m_tw4, **_acc(o_tw4)},
                "pjrt_cpp_sm120_aot": pjrt_tw4["aot_sm120"],
            },
            "portable_sm75_w8a8": {
                "jax": {**m_tw8, **_acc(o_tw8)},
                "pjrt_cpp_sm120_aot": pjrt_tw8["aot_sm120"],
            },
            "sm80_cudnn_w8a8": {
                "jax": {**m_cw8, **_acc(o_cw8)},
                "pjrt_cpp_sm120_aot": pjrt_cw8["aot_sm120"],
            },
            "sm89_cudnn_fp8": {
                "jax": {**m_fp8, **_acc(o_fp8)},
                "pjrt_cpp_sm120_aot": pjrt_fp8["aot_sm120"],
            },
            "sm100_cudnn_mxfp8": {
                "jax": {**m_mxfp8, **_acc(o_mxfp8)},
                "pjrt_cpp_sm120_aot": pjrt_mxfp8["aot_sm120"],
            },
            "sm100_cudnn_nvfp4": {
                "jax": {**m_nvfp4, **_acc(o_nvfp4)},
                "pjrt_cpp_sm120_aot": pjrt_nvfp4["aot_sm120"],
            },
        }
        print(
            f"[BENCH] Ref-{var.upper()} (static bucket R=100, S={seq_bucket}) | "
            f"Portable-W4={pjrt_tw4['aot_sm120']['p50_ms']:.2f}ms ({pjrt_tw4['aot_sm120']['weights_mb']:.0f}MB) | "
            f"Portable-W8={pjrt_tw8['aot_sm120']['p50_ms']:.2f}ms | "
            f"FP8={pjrt_fp8['aot_sm120']['p50_ms']:.2f}ms | "
            f"MXFP8={pjrt_mxfp8['aot_sm120']['p50_ms']:.2f}ms | "
            f"NVFP4={pjrt_nvfp4['aot_sm120']['p50_ms']:.2f}ms ({pjrt_nvfp4['aot_sm120']['FPS']:.1f} FPS, {pjrt_nvfp4['aot_sm120']['weights_mb']:.0f}MB)"
        )

    # ------------------------------------------------------------------ #
    # 4. Verify All 3 Zero-Python C++ End-to-End Pipelines on demo.jpeg  #
    # ------------------------------------------------------------------ #
    cpp_wd_json = json.loads(
        run_pjrt_cpp_pipeline(
            RUNNER_BIN,
            PLUGIN_SO,
            "wedetect",
            [
                "--image",
                str(demo_path),
                "--prompts",
                ",".join(prompts),
                "--text-manifest",
                str(pjrt_base_txt["manifest"]),
                "--text-aot",
                str(pjrt_base_txt["aot_path"]),
                "--vision-manifest",
                str(base_vis_export["manifest"]),
                "--vision-aot",
                str(base_vis_export["aot_path"]),
                "--tokenizer-dir",
                str(ROOT / "assets/tokenizers/xlm-roberta-base"),
                "--score-thr",
                "0.3",
            ],
        ).splitlines()[-1]
    )
    cpp_any_json = json.loads(
        run_pjrt_cpp_pipeline(
            RUNNER_BIN,
            PLUGIN_SO,
            "anything",
            [
                "--image",
                str(demo_path),
                "--uni-manifest",
                str(base_uni_export["manifest"]),
                "--uni-aot",
                str(base_uni_export["aot_path"]),
                "--vocab-npy",
                str(ROOT / "assets/prompt_free.npy"),
                "--vocab-json",
                str(ROOT / "assets/texts/prompt_free_vocab.json"),
                "--score-thr",
                "0.1",
                "--match-thr",
                "0.4",
            ],
        ).splitlines()[-1]
    )
    cpp_ref_json = json.loads(
        run_pjrt_cpp_pipeline(
            RUNNER_BIN,
            PLUGIN_SO,
            "ref",
            [
                "--image",
                str(demo_path),
                "--query",
                "床头灯",
                "--uni-manifest",
                str(base_uni_export["manifest"]),
                "--uni-aot",
                str(base_uni_export["aot_path"]),
                "--ref-manifest",
                str(ref2b_fp8_export["manifest"]),
                "--ref-aot",
                str(ref2b_fp8_export["aot_path"]),
                "--tokenizer-dir",
                str(ROOT / "assets/tokenizers/qwen3-vl"),
                "--score-thr",
                "0.3",
            ],
        ).splitlines()[-1]
    )
    cpp_ref_nvfp4_json = json.loads(
        run_pjrt_cpp_pipeline(
            RUNNER_BIN,
            PLUGIN_SO,
            "ref",
            [
                "--image",
                str(demo_path),
                "--query",
                "床头灯",
                "--uni-manifest",
                str(base_uni_export["manifest"]),
                "--uni-aot",
                str(base_uni_export["aot_path"]),
                "--ref-manifest",
                str(ref2b_nvfp4_export["manifest"]),
                "--ref-aot",
                str(ref2b_nvfp4_export["aot_path"]),
                "--tokenizer-dir",
                str(ROOT / "assets/tokenizers/qwen3-vl"),
                "--score-thr",
                "0.3",
            ],
        ).splitlines()[-1]
    )

    def _bench_cpp_stream(
        pipeline: str, extra_args: list[str], payload_obj: dict[str, str]
    ) -> dict[str, Any]:
        env = os.environ.copy()
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        env.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
        stdin_txt = "".join(json.dumps(payload_obj, ensure_ascii=True) + "\n" for _ in range(20))
        proc = subprocess.run(
            [
                str(RUNNER_BIN),
                "--pipeline",
                pipeline,
                "--plugin",
                str(PLUGIN_SO),
                "--batch-jsonl",
                "-",
                "--batch-warmup",
                "3",
                *extra_args,
            ],
            input=stdin_txt,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        summary_lines = [ln for ln in proc.stderr.splitlines() if "[PJRT-C++ BATCH" in ln]
        return {
            "summary": summary_lines[-1] if summary_lines else "",
            "sample_output": json.loads(proc.stdout.strip().splitlines()[-1]),
        }

    stream_wd = _bench_cpp_stream(
        "wedetect",
        [
            "--text-manifest",
            str(pjrt_base_txt["manifest"]),
            "--text-aot",
            str(pjrt_base_txt["aot_path"]),
            "--vision-manifest",
            str(base_vis_export["manifest"]),
            "--vision-aot",
            str(base_vis_export["aot_path"]),
            "--tokenizer-dir",
            str(ROOT / "assets/tokenizers/xlm-roberta-base"),
            "--score-thr",
            "0.3",
        ],
        {"image": str(demo_path), "prompts": ",".join(prompts)},
    )
    stream_ref_nvfp4 = _bench_cpp_stream(
        "ref",
        [
            "--uni-manifest",
            str(base_uni_export["manifest"]),
            "--uni-aot",
            str(base_uni_export["aot_path"]),
            "--ref-manifest",
            str(ref2b_nvfp4_export["manifest"]),
            "--ref-aot",
            str(ref2b_nvfp4_export["aot_path"]),
            "--tokenizer-dir",
            str(ROOT / "assets/tokenizers/qwen3-vl"),
            "--score-thr",
            "0.3",
        ],
        {"image": str(demo_path), "query": "床头灯"},
    )

    results["cpp_e2e_pipelines"] = {
        "wedetect_base_ov": cpp_wd_json,
        "wedetect_base_anything": cpp_any_json,
        "wedetect_ref_2b_fp8_2stage": cpp_ref_json,
        "wedetect_ref_2b_nvfp4_2stage": cpp_ref_nvfp4_json,
    }
    results["cpp_e2e_streaming_20frames"] = {
        "wedetect_base_ov": stream_wd,
        "wedetect_ref_2b_nvfp4_2stage": stream_ref_nvfp4,
    }
    print(
        f"[C++ STREAM 20f] wedetect -> {stream_wd['summary']} | "
        f"ref_nvfp4 -> {stream_ref_nvfp4['summary']}"
    )
    print(
        f"[C++ E2E] wedetect={len(cpp_wd_json['detections'])} dets ({cpp_wd_json['e2e_ms']:.1f}ms) | "
        f"anything={len(cpp_any_json['detections'])} dets ({cpp_any_json['e2e_ms']:.1f}ms) | "
        f"ref_fp8={len(cpp_ref_json['detections'])} dets "
        f"(uni={cpp_ref_json['uni_gpu_ms']:.2f}ms + ref={cpp_ref_json['ref_gpu_ms']:.2f}ms) | "
        f"ref_nvfp4={len(cpp_ref_nvfp4_json['detections'])} dets "
        f"(uni={cpp_ref_nvfp4_json['uni_gpu_ms']:.2f}ms + ref={cpp_ref_nvfp4_json['ref_gpu_ms']:.2f}ms)"
    )

    out_json = EXPORT_DIR / "benchmarks_gpu_pjrt.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved GPU + Zero-Python C++ PJRT benchmarks -> {out_json}")


if __name__ == "__main__":
    main()
