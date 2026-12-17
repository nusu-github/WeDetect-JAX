"""End-to-end NVIDIA Blackwell GPU benchmarking + Direct PJRT C++ (VHLO & AOT) export/verification.

Benchmarks:
  - WeDetect (tiny, base, large) vision towers: PyTorch BF16 vs JAX FP32 vs JAX BF16 vs Qwix FP8 vs Direct PJRT C++ AOT
  - WeDetect-Uni (base, large): JAX FP32 vs JAX BF16 vs Direct PJRT C++ AOT
  - WeDetect-Ref (2B, 4B): PyTorch BF16 vs JAX BF16 vs Qwix FP8 vs Direct PJRT C++ (VHLO & AOT)
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from wedetect_jax.export.export_pjrt import export_nnx_module_for_pjrt, run_pjrt_cpp_binary
from wedetect_jax.models.qwen3_vl_ref import (
    compute_mrope_position_ids_single,
    precompute_vision_grid_arrays,
)
from wedetect_jax.postprocess import host_batched_nms, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime.gpu_infer import (
    apply_qwix_fp8_ptq,
    benchmark_jax_fn,
    enable_xla_persistent_cache,
)
from wedetect_jax.weights.convert_ref import load_ref_safetensors
from wedetect_jax.weights.convert_wedetect import (
    load_proposal_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path("/content/wedetect-jax")
CKPT_WD = ROOT / "checkpoints_jax/wedetect"
CKPT_REF = ROOT / "checkpoints_jax/ref"
EXPORT_DIR = ROOT / "exports/pjrt"
RUNNER_BIN = ROOT / "cpp_pjrt/wedetect_pjrt_runner"
PLUGIN_SO = Path("/usr/local/lib/python3.13/dist-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so")


def _parse_pjrt_line(line: str) -> dict:
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def _verify_pjrt_outputs(exp_info: dict) -> float:
    max_diff = 0.0
    for pjrt_p, golden_arr in zip(exp_info["pjrt_out_paths"], exp_info["jax_outputs"]):
        got = np.frombuffer(pjrt_p.read_bytes(), dtype=golden_arr.dtype).reshape(golden_arr.shape)
        diff = float(np.max(np.abs(got.astype(np.float32) - golden_arr.astype(np.float32))))
        max_diff = max(max_diff, diff)
    return max_diff


def main():
    enable_xla_persistent_cache(ROOT / ".jax_cache")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    img_pil = Image.open(ROOT / "assets/demo.jpeg").convert("RGB")
    prompts = ["鞋", "床", "人", "椅子", "桌子", "画", "灯", "枕头"]

    results = {"gpu": str(jax.devices()[0]), "jax_version": jax.__version__, "models": {}}

    # ------------------------------------------------------------------ #
    # 1. WeDetect Vision Towers (Tiny / Base / Large)
    # ------------------------------------------------------------------ #
    for variant in ["tiny", "base", "large"]:
        img_size = 1280 if variant == "large" else 640
        lang_var = "large" if variant == "large" else "base"
        img_nhwc, _, _, _ = letterbox_pil(img_pil, (img_size, img_size))

        tok = AutoTokenizer.from_pretrained(str(ROOT / f"assets/tokenizers/xlm-roberta-{lang_var}"))
        enc = tok(text=prompts, return_tensors="np", padding=True)
        txt_model = load_text_safetensors(lang_var, CKPT_WD / f"wedetect_{variant}_text_jax.safetensors")
        txt_feats = jax.jit(lambda ids, m: txt_model(ids, m, l2_normalize=True))(
            jnp.asarray(enc["input_ids"], dtype=jnp.int32),
            jnp.asarray(enc["attention_mask"], dtype=jnp.int32),
        )
        txt_feats_3d = txt_feats[None, :, :]  # (1, K, 768)
        del txt_model

        # FP32 (TF32 on Blackwell)
        vis_f32 = load_vision_safetensors(variant, CKPT_WD / f"wedetect_{variant}_vision_jax.safetensors", dtype=jnp.float32)
        m_f32, out_f32 = benchmark_jax_fn(
            lambda im, t: vis_f32(im, t, normalize_text=False),
            (jnp.asarray(img_nhwc, dtype=jnp.float32), txt_feats_3d.astype(jnp.float32)),
            warmup=5,
            iters=30,
        )
        del vis_f32

        # BF16 native Tensor Cores
        vis_bf16 = load_vision_safetensors(variant, CKPT_WD / f"wedetect_{variant}_vision_jax.safetensors", dtype=jnp.bfloat16)
        im_bf16 = jnp.asarray(img_nhwc, dtype=jnp.bfloat16)
        t_bf16 = txt_feats_3d.astype(jnp.bfloat16)
        m_bf16, out_bf16 = benchmark_jax_fn(
            lambda im, t: vis_bf16(im, t, normalize_text=False),
            (im_bf16, t_bf16),
            warmup=5,
            iters=30,
        )
        bf16_score_diff = float(np.max(np.abs(np.asarray(out_f32[1]) - np.asarray(out_bf16[1]))))

        # Export BF16 Vision Tower to StableHLO VHLO + AOT Direct PJRT C++
        bf16_sf = CKPT_WD / f"wedetect_{variant}_vision_jax_bf16.safetensors"
        from wedetect_jax.weights.convert_wedetect import _flatten_nnx_state
        from safetensors.flax import save_file as save_flax_file
        save_flax_file(
            {k: jnp.asarray(v, dtype=jnp.bfloat16) for k, v in _flatten_nnx_state(vis_bf16).items()},
            str(bf16_sf),
        )
        exp_info = export_nnx_module_for_pjrt(
            vis_bf16,
            lambda m, im, t: m(im, t, normalize_text=False),
            safetensors_path=bf16_sf,
            sample_inputs=[("image", im_bf16), ("txt_feats", t_bf16)],
            output_names=["bboxes", "scores"],
            out_dir=EXPORT_DIR / f"wedetect_{variant}_bf16",
            model_name=f"wedetect_{variant}_bf16",
        )
        aot_file = EXPORT_DIR / f"wedetect_{variant}_bf16" / f"wedetect_{variant}_bf16.pjrt"
        out_compile = run_pjrt_cpp_binary(
            RUNNER_BIN, PLUGIN_SO, exp_info["manifest"],
            vhlo_path=exp_info["vhlo"], save_aot_path=aot_file, warmup=5, iters=30,
        )
        out_aot = run_pjrt_cpp_binary(
            RUNNER_BIN, PLUGIN_SO, exp_info["manifest"],
            aot_path=aot_file, warmup=5, iters=30,
        )
        pjrt_diff = _verify_pjrt_outputs(exp_info)
        pjrt_stats = _parse_pjrt_line(out_aot.splitlines()[-1])

        # Qwix FP8 PTQ on ConvNeXt/Neck pointwise/dense ops
        try:
            vis_fp8 = apply_qwix_fp8_ptq(
                vis_bf16,
                (im_bf16, t_bf16),
                module_path_regex=".*(pwconv|conv|proj).*",
                weight_qtype="float8_e4m3fn",
                act_qtype="float8_e4m3fn",
            )
            m_fp8, out_fp8 = benchmark_jax_fn(
                lambda im, t: vis_fp8(im, t, normalize_text=False),
                (im_bf16, t_bf16),
                warmup=5,
                iters=30,
            )
            fp8_score_diff = float(np.max(np.abs(np.asarray(out_f32[1]) - np.asarray(out_fp8[1]))))
        except Exception as e:
            m_fp8 = {"error": str(e)}
            fp8_score_diff = -1.0

        results["models"][f"wedetect_{variant}"] = {
            "img_size": img_size,
            "jax_fp32_tf32": m_f32,
            "jax_bf16": {**m_bf16, "score_max_diff_vs_fp32": bf16_score_diff},
            "jax_qwix_fp8": {**m_fp8, "score_max_diff_vs_fp32": fp8_score_diff},
            "pjrt_cpp_bf16_aot": {**pjrt_stats, "max_diff_vs_jax": pjrt_diff, "aot_mb": aot_file.stat().st_size / 1e6},
        }
        print(
            f"[BENCH] WeDetect-{variant:5s} ({img_size}px) | "
            f"JAX-FP32={m_f32['p50_ms']:.2f}ms ({m_f32['fps']:.0f} FPS) | "
            f"JAX-BF16={m_bf16['p50_ms']:.2f}ms ({m_bf16['fps']:.0f} FPS) | "
            f"PJRT-C++-AOT={pjrt_stats.get('p50_ms', -1):.2f}ms ({pjrt_stats.get('FPS', -1):.0f} FPS, diff={pjrt_diff:.1e})"
        )
        del vis_bf16

    # ------------------------------------------------------------------ #
    # 2. WeDetect-Uni (Base-Uni / Large-Uni)
    # ------------------------------------------------------------------ #
    proposals_for_ref = None
    for variant in ["base", "large"]:
        img_size = 1280 if variant == "large" else 640
        img_nhwc, ratio, offset, ori_shape = letterbox_pil(img_pil, (img_size, img_size))
        uni_bf16 = load_proposal_safetensors(
            variant, CKPT_WD / f"wedetect_{variant}_uni_jax.safetensors", dtype=jnp.bfloat16
        )
        im_bf16 = jnp.asarray(img_nhwc, dtype=jnp.bfloat16)
        m_bf16, out_uni = benchmark_jax_fn(lambda im: uni_bf16(im), (im_bf16,), warmup=5, iters=30)

        if variant == "base":
            obj_u = np.asarray(out_uni[0][0]).max(axis=1, keepdims=True)
            nms_u = host_batched_nms(np.asarray(out_uni[1][0]), obj_u, score_thr=0.05, iou_thr=0.7, max_dets=100)
            proposals_for_ref = rescale_bboxes(nms_u["bboxes"], ratio, offset, ori_shape)

        bf16_sf = CKPT_WD / f"wedetect_{variant}_uni_jax_bf16.safetensors"
        from wedetect_jax.weights.convert_wedetect import _flatten_nnx_state
        from safetensors.flax import save_file as save_flax_file
        save_flax_file(
            {k: jnp.asarray(v, dtype=jnp.bfloat16) for k, v in _flatten_nnx_state(uni_bf16).items()},
            str(bf16_sf),
        )
        exp_info = export_nnx_module_for_pjrt(
            uni_bf16,
            lambda m, im: m(im),
            safetensors_path=bf16_sf,
            sample_inputs=[("image", im_bf16)],
            output_names=["scores", "bboxes", "embeds"],
            out_dir=EXPORT_DIR / f"wedetect_{variant}_uni_bf16",
            model_name=f"wedetect_{variant}_uni_bf16",
        )
        aot_file = EXPORT_DIR / f"wedetect_{variant}_uni_bf16" / f"wedetect_{variant}_uni_bf16.pjrt"
        run_pjrt_cpp_binary(
            RUNNER_BIN, PLUGIN_SO, exp_info["manifest"],
            vhlo_path=exp_info["vhlo"], save_aot_path=aot_file, warmup=5, iters=30,
        )
        out_aot = run_pjrt_cpp_binary(
            RUNNER_BIN, PLUGIN_SO, exp_info["manifest"],
            aot_path=aot_file, warmup=5, iters=30,
        )
        pjrt_diff = _verify_pjrt_outputs(exp_info)
        pjrt_stats = _parse_pjrt_line(out_aot.splitlines()[-1])
        results["models"][f"wedetect_{variant}_uni"] = {
            "img_size": img_size,
            "jax_bf16": m_bf16,
            "pjrt_cpp_bf16_aot": {**pjrt_stats, "max_diff_vs_jax": pjrt_diff, "aot_mb": aot_file.stat().st_size / 1e6},
        }
        print(
            f"[BENCH] WeDetect-{variant:5s}-Uni ({img_size}px) | "
            f"JAX-BF16={m_bf16['p50_ms']:.2f}ms ({m_bf16['fps']:.0f} FPS) | "
            f"PJRT-C++-AOT={pjrt_stats.get('p50_ms', -1):.2f}ms ({pjrt_stats.get('FPS', -1):.0f} FPS, diff={pjrt_diff:.1e})"
        )
        del uni_bf16

    # ------------------------------------------------------------------ #
    # 3. WeDetect-Ref (2B & 4B): Python-free Direct PJRT C++ GPU Focus!
    # ------------------------------------------------------------------ #
    sys.path.insert(0, "/root/.gemini/antigravity-cli/brain/58b44656-c0f1-4052-b7d4-6d92e3e0506c/scratch/WeDetect")
    from wedetect_ref.models.vision_process import process_vision_info

    query = "a photo of trees and a river"
    proposal_str = "<object>" * len(proposals_for_ref)
    messages = [
        {"role": "user", "content": [{"type": "image", "image": copy.deepcopy(img_pil)}, {"type": "text", "text": f'Please detect the "{query}" in the image'}]},
        {"role": "assistant", "content": [{"type": "text", "text": proposal_str}]},
    ]
    image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)

    for var, hf_dir in [("2b", ROOT / "checkpoints_src/WeDetect-Ref-2B"), ("4b", ROOT / "checkpoints_src/WeDetect-Ref-4B")]:
        proc = AutoProcessor.from_pretrained(str(hf_dir))
        obj_tok_id = proc.tokenizer.convert_tokens_to_ids("<object>")
        text = [proc.apply_chat_template(messages, tokenize=False)]
        mi = proc(text=text, images=image_inputs, videos=video_inputs, return_tensors="pt", padding=True, do_resize=False)

        T, H, W = mi["image_grid_thw"][0].tolist()
        grid_hm, grid_wm = H // 2, W // 2
        vg = precompute_vision_grid_arrays(H, W)
        inp_ids_np = mi["input_ids"].numpy().astype(np.int32)
        jx_pos_ids = compute_mrope_position_ids_single(inp_ids_np, H, W)
        img_tok_idx = np.nonzero(inp_ids_np[0] == 151655)[0].astype(np.int32)
        obj_tok_idx = np.nonzero(inp_ids_np[0] == obj_tok_id)[0].astype(np.int32)

        sample_inputs = [
            ("input_ids", jnp.asarray(inp_ids_np, dtype=jnp.int32)),
            ("pixel_values", jnp.asarray(mi["pixel_values"].numpy(), dtype=jnp.bfloat16)),
            ("interp_indices", jnp.asarray(vg["interp_indices"], dtype=jnp.int32)),
            ("interp_weights", jnp.asarray(vg["interp_weights"], dtype=jnp.float32)),
            ("vision_pos_ids", jnp.asarray(vg["vision_pos_ids"], dtype=jnp.int32)),
            ("text_pos_ids", jnp.asarray(jx_pos_ids, dtype=jnp.int32)),
            ("bboxes", jnp.asarray(proposals_for_ref, dtype=jnp.float32)),
            ("ori_wh", jnp.asarray([img_pil.size[0], img_pil.size[1]], dtype=jnp.float32)),
            ("image_token_indices", jnp.asarray(img_tok_idx, dtype=jnp.int32)),
            ("object_token_indices", jnp.asarray(obj_tok_idx, dtype=jnp.int32)),
        ]
        rt_arrays = tuple(a for _, a in sample_inputs)

        sf_path = CKPT_REF / f"wedetect_ref_{var}_jax_bf16.safetensors"
        ref_bf16 = load_ref_safetensors(var, sf_path, dtype=jnp.bfloat16)

        m_bf16, ref_out_bf16 = benchmark_jax_fn(
            lambda *args: ref_bf16(*args, grid_hm=grid_hm, grid_wm=grid_wm),
            rt_arrays,
            warmup=3,
            iters=20,
        )

        # Export WeDetect-Ref to portable StableHLO VHLO + AOT .pjrt + run zero-Python C++!
        exp_info = export_nnx_module_for_pjrt(
            ref_bf16,
            lambda m, *args: m(*args, grid_hm=grid_hm, grid_wm=grid_wm),
            safetensors_path=sf_path,
            sample_inputs=sample_inputs,
            output_names=["scores"],
            out_dir=EXPORT_DIR / f"wedetect_ref_{var}_bf16",
            model_name=f"wedetect_ref_{var}_bf16",
        )
        aot_file = EXPORT_DIR / f"wedetect_ref_{var}_bf16" / f"wedetect_ref_{var}_bf16.pjrt"
        out_vhlo = run_pjrt_cpp_binary(
            RUNNER_BIN, PLUGIN_SO, exp_info["manifest"],
            vhlo_path=exp_info["vhlo"], save_aot_path=aot_file, warmup=3, iters=20,
        )
        out_aot = run_pjrt_cpp_binary(
            RUNNER_BIN, PLUGIN_SO, exp_info["manifest"],
            aot_path=aot_file, warmup=3, iters=20,
        )
        pjrt_diff = _verify_pjrt_outputs(exp_info)
        pjrt_vhlo_stats = _parse_pjrt_line(out_vhlo.splitlines()[-1])
        pjrt_aot_stats = _parse_pjrt_line(out_aot.splitlines()[-1])

        # Qwix FP8 PTQ on Qwen3-VL Decoder MLP + Attention Linear layers (Blackwell FP8 Tensor Cores!)
        try:
            ref_fp8 = apply_qwix_fp8_ptq(
                ref_bf16,
                rt_arrays,
                module_path_regex=".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|mlp_fc1|mlp_fc2|qkv|proj).*",
                weight_qtype="float8_e4m3fn",
                act_qtype="float8_e4m3fn",
            )
            m_fp8, ref_out_fp8 = benchmark_jax_fn(
                lambda *args: ref_fp8(*args, grid_hm=grid_hm, grid_wm=grid_wm),
                rt_arrays,
                warmup=3,
                iters=20,
            )
            fp8_diff = float(np.max(np.abs(np.asarray(ref_out_bf16) - np.asarray(ref_out_fp8))))
            fp8_top1_match = bool(int(np.argmax(np.asarray(ref_out_bf16))) == int(np.argmax(np.asarray(ref_out_fp8))))
            del ref_fp8
        except Exception as e:
            m_fp8 = {"error": str(e)}
            fp8_diff = -1.0
            fp8_top1_match = False

        results["models"][f"wedetect_ref_{var}"] = {
            "num_proposals": len(proposals_for_ref),
            "seq_len": int(inp_ids_np.shape[1]),
            "grid_hm_wm": [grid_hm, grid_wm],
            "jax_bf16": m_bf16,
            "jax_qwix_fp8": {**m_fp8, "max_diff_vs_bf16": fp8_diff, "top1_match": fp8_top1_match},
            "pjrt_cpp_bf16_vhlo": pjrt_vhlo_stats,
            "pjrt_cpp_bf16_aot": {**pjrt_aot_stats, "max_diff_vs_jax": pjrt_diff, "aot_mb": aot_file.stat().st_size / 1e6},
        }
        print(
            f"[BENCH] WeDetect-Ref-{var.upper()} | "
            f"JAX-BF16={m_bf16['p50_ms']:.2f}ms ({m_bf16['fps']:.1f} FPS) | "
            f"Qwix-FP8={m_fp8.get('p50_ms', -1):.2f}ms (top1_match={fp8_top1_match}) | "
            f"PJRT-C++-AOT={pjrt_aot_stats.get('p50_ms', -1):.2f}ms ({pjrt_aot_stats.get('FPS', -1):.1f} FPS, load={pjrt_aot_stats.get('load_ms', -1):.0f}ms, diff={pjrt_diff:.1e})"
        )
        del ref_bf16

    out_json = EXPORT_DIR / "benchmarks_gpu_pjrt.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Saved GPU + Direct PJRT C++ benchmarks -> {out_json}")


if __name__ == "__main__":
    main()
