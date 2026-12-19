#!/usr/bin/env python3
"""Pure JAX 3-Tab Gradio Web UI for WeDetect-Anything, WeDetect, and WeDetect-Ref.

Port & expansion of ``wedetect_anything/app.py`` providing:
  1. **WeDetect-Anything (Prompt-Free 4,585-Class Detection)**
  2. **WeDetect (Open-Vocabulary Free-Text Detection in Chinese & English)**
  3. **WeDetect-Ref (Referring Expression Grounding & Generative ``<object>`` Region VLM)**
"""

import argparse
import gc
from pathlib import Path
from typing import Any

import gradio as gr
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.data.vocab import PROMPT_FREE_VOCAB_ZH, load_prompt_free_bank
from wedetect_jax.eval import CachedRefGrounder
from wedetect_jax.models.qwen3_vl_preprocess import prepare_ref_inputs
from wedetect_jax.models.qwen3_vl_ref import generate_text
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.postprocess import (
    extract_uni_proposals,
    host_batched_nms,
    letterbox_pil,
    proposal_nms_and_vocab_match,
    rescale_bboxes,
)
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.vis import plot_bounding_boxes
from wedetect_jax.weights import (
    load_proposal_safetensors,
    load_ref_safetensors,
    load_text_safetensors,
    load_vision_safetensors,
)

ROOT = Path(__file__).resolve().parents[1]


class WeDetectUnifiedEngine:
    """Lazy-cached pure JAX GPU inference engine backing all 3 Gradio tabs."""

    def __init__(self) -> None:
        enable_xla_persistent_cache(ROOT / ".jax_cache")
        self.prof = detect_gpu_profile()
        self._uni_cache: dict[str, tuple[Any, Any]] = {}
        self._ov_cache: dict[str, tuple[Any, Any, Any, Any]] = {}
        self._ref_cache: dict[str, tuple[Any, CachedRefGrounder]] = {}

    def _resolve_ref_ckpt(self, variant: str) -> Path:
        ref_dir = ROOT / "checkpoints_jax/ref"
        w4 = ref_dir / f"wedetect_ref_{variant}_jax_fused_w4a16_fp16.safetensors"
        fp8 = ref_dir / f"wedetect_ref_{variant}_jax_fused_fp8.safetensors"
        bf16 = ref_dir / f"wedetect_ref_{variant}_jax_bf16.safetensors"
        cands = (w4, bf16, fp8) if self.prof.compute_capability < (8, 9) else (fp8, bf16, w4)
        for p in cands:
            if p.is_file():
                return p
        return bf16

    def _get_uni(self, variant: str) -> tuple[Any, Any]:
        if variant not in self._uni_cache:
            if self._uni_cache:
                self._uni_cache.clear()
                gc.collect()
            m = load_proposal_safetensors(
                variant,
                ROOT / f"checkpoints_jax/wedetect/wedetect_{variant}_uni_jax.safetensors",
                dtype=self.prof.detector_dtype,
                fused=True,
            )
            self._uni_cache[variant] = (m, jax.jit(lambda x: m(x)))
        return self._uni_cache[variant]

    def _get_ov(self, variant: str) -> tuple[Any, Any, Any, Any]:
        if variant not in self._ov_cache:
            if self._ov_cache:
                self._ov_cache.clear()
                gc.collect()
            cfg = WeDetectConfig.from_variant(variant)
            tm = load_text_safetensors(
                cfg.language_variant,
                ROOT / f"checkpoints_jax/wedetect/wedetect_{variant}_text_jax.safetensors",
                dtype=jnp.float32,
            )
            vm = load_vision_safetensors(
                variant,
                ROOT / f"checkpoints_jax/wedetect/wedetect_{variant}_vision_jax.safetensors",
                dtype=self.prof.detector_dtype,
                fused=True,
            )
            t_jit = jax.jit(lambda i, m: tm(i, m, l2_normalize=True))
            v_jit = jax.jit(lambda x, t: vm(x, t, normalize_text=False))
            self._ov_cache[variant] = (vm, v_jit, tm, t_jit)
        return self._ov_cache[variant]

    def _get_ref(self, variant: str) -> tuple[Any, CachedRefGrounder]:
        if variant not in self._ref_cache:
            if self._ref_cache:
                self._ref_cache.clear()
                gc.collect()
            rm = load_ref_safetensors(
                variant,
                self._resolve_ref_ckpt(variant),
                dtype=self.prof.ref_dtype,
                attn_impl=self.prof.ref_attn_impl,  # type: ignore[arg-type]
                fused_proj=True,
                prune_last_layer=False,
            )
            self._ref_cache[variant] = (rm, CachedRefGrounder(rm))
        return self._ref_cache[variant]

    def run_anything(
        self,
        image: Image.Image | None,
        variant: str,
        topk: int,
        score_thr: float,
        iou_thr: float,
    ) -> tuple[Image.Image | None, str]:
        if image is None:
            return None, "Please upload an image."
        rgb = image.convert("RGB")
        uni, fwd = self._get_uni(variant)
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (uni.cfg.img_size, uni.cfg.img_size))
        sc, bx, emb = fwd(jnp.asarray(nhwc, dtype=self.prof.detector_dtype))
        scales_dev, biases_dev = uni.get_level_scale_bias_arrays()
        scales = tuple(float(v) for v in np.asarray(jax.device_get(scales_dev)).tolist())
        biases = tuple(float(v) for v in np.asarray(jax.device_get(biases_dev)).tolist())
        grid = (25600, 6400, 1600) if variant == "large" else (6400, 1600, 400)
        bank = load_prompt_free_bank(variant)
        res = proposal_nms_and_vocab_match(
            np.asarray(sc[0]),
            np.asarray(bx[0]),
            np.asarray(emb[0]),
            bank,
            grid_sizes=grid,
            level_scales=scales,  # type: ignore[arg-type]
            level_biases=biases,  # type: ignore[arg-type]
            iou_thr=float(iou_thr),
            max_proposals=int(topk),
            match_thr=float(score_thr),
        )
        boxes = rescale_bboxes(res["bboxes"], ratio, offset, ori)
        labels = [PROMPT_FREE_VOCAB_ZH[int(lbl)] for lbl in res["labels"]]
        vis = plot_bounding_boxes(rgb, boxes, labels=labels, scores=res["scores"])
        lines = [
            f"{lb}: {float(s):.3f} {np.round(b, 1).tolist()}"
            for lb, s, b in zip(labels, res["scores"], boxes, strict=True)
        ]
        return vis, "\n".join(lines) if lines else "No objects above threshold."

    def run_open_vocab(
        self,
        image: Image.Image | None,
        text_csv: str,
        variant: str,
        score_thr: float,
        iou_thr: float,
    ) -> tuple[Image.Image | None, str]:
        if image is None:
            return None, "Please upload an image."
        prompts = [p.strip() for p in text_csv.split(",") if p.strip()]
        if not prompts:
            return image, "Please enter at least one class prompt."
        rgb = image.convert("RGB")
        vm, v_jit, _, t_jit = self._get_ov(variant)
        ids, mask = tokenize_xlmr_prompts(prompts, lang_variant=vm.cfg.language_variant)
        t_feats = t_jit(jnp.asarray(ids), jnp.asarray(mask))[None, :, :]
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (vm.cfg.img_size, vm.cfg.img_size))
        bx, sc = v_jit(
            jnp.asarray(nhwc, dtype=self.prof.detector_dtype),
            t_feats.astype(self.prof.detector_dtype),
        )
        nms = host_batched_nms(
            np.asarray(bx[0]), np.asarray(sc[0]), iou_thr=float(iou_thr), score_thr=float(score_thr)
        )
        boxes = rescale_bboxes(nms["bboxes"], ratio, offset, ori)
        labels = [prompts[int(lbl)] for lbl in nms["labels"]]
        vis = plot_bounding_boxes(rgb, boxes, labels=labels, scores=nms["scores"])
        lines = [
            f"{lb}: {float(s):.3f} {np.round(b, 1).tolist()}"
            for lb, s, b in zip(labels, nms["scores"], boxes, strict=True)
        ]
        return vis, "\n".join(lines) if lines else "No detections above threshold."

    def run_ref(
        self,
        image: Image.Image | None,
        query: str,
        ref_variant: str,
        uni_variant: str,
        task_mode: str,
        score_thr: float,
        max_new_tokens: int,
    ) -> tuple[Image.Image | None, str]:
        if image is None:
            return None, "Please upload an image."
        rgb = image.convert("RGB")
        uni, u_fwd = self._get_uni(uni_variant)
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (uni.cfg.img_size, uni.cfg.img_size))
        u_sc, u_bx, _ = u_fwd(jnp.asarray(nhwc, dtype=self.prof.detector_dtype))
        props = extract_uni_proposals(
            scores=np.asarray(u_sc[0]), bboxes=np.asarray(u_bx[0]), score_thr=0.0, max_dets=100
        )
        proposals = rescale_bboxes(props["bboxes"], ratio, offset, ori)

        ref_model, grounder = self._get_ref(ref_variant)
        if task_mode == "Generative Region VLM (<object>)":
            n_obj = query.count("<object>")
            if n_obj > proposals.shape[0]:
                return (
                    rgb,
                    f"Query contains {n_obj} <object> tokens, but only {proposals.shape[0]} proposals were found.",
                )
            g_boxes = proposals[:n_obj] if n_obj > 0 else np.zeros((0, 4), dtype=np.float32)
            prep = prepare_ref_inputs(
                image=rgb, proposals_xyxy=g_boxes, query=query, mode="generative"
            )
            reply, _ = generate_text(ref_model, prep, max_new_tokens=int(max_new_tokens))
            vis = (
                plot_bounding_boxes(
                    rgb, g_boxes, labels=[f"<object #{i}>" for i in range(g_boxes.shape[0])]
                )
                if g_boxes.shape[0] > 0
                else rgb
            )
            return vis, reply

        if proposals.shape[0] == 0:
            return rgb, "No proposals found."
        clean_query = query.replace("<object>", "object").strip() or "object"
        scores = grounder.score_queries_on_image(rgb, proposals, [clean_query])[0]
        keep = scores >= float(score_thr)
        if not np.any(keep):
            best = int(np.argmax(scores))
            p_boxes = proposals[best : best + 1]
            p_scores = scores[best : best + 1]
        else:
            p_boxes = proposals[keep]
            p_scores = scores[keep]
        vis = plot_bounding_boxes(
            rgb, p_boxes, labels=[clean_query] * p_boxes.shape[0], scores=p_scores
        )
        lines = [
            f"{clean_query}: {float(s):.3f} {np.round(b, 1).tolist()}"
            for s, b in zip(p_scores, p_boxes, strict=True)
        ]
        return vis, "\n".join(lines)


def build_gradio_app(engine: WeDetectUnifiedEngine | None = None) -> gr.Blocks:
    eng = WeDetectUnifiedEngine() if engine is None else engine
    example_imgs = [
        str(p)
        for p in [
            ROOT / "assets/demo.jpeg",
            ROOT / "assets/examples/1.jpg",
            ROOT / "assets/examples/2.jpg",
            ROOT / "assets/examples/3.png",
        ]
        if p.is_file()
    ]

    with gr.Blocks(title="WeDetect Unified Pure-JAX Suite") as demo:
        gr.Markdown(
            "## WeDetect Pure-JAX 0.12 Suite (Anything / Open-Vocabulary / Ref & Generative VLM)"
        )

        with gr.Tabs():
            with gr.Tab("1. WeDetect-Anything (Prompt-Free)"):
                with gr.Row():
                    with gr.Column():
                        any_in = gr.Image(type="pil", label="Input Image")
                        any_var = gr.Radio(["base", "large"], value="large", label="Uni Variant")
                        any_topk = gr.Slider(10, 300, value=100, step=10, label="Top-K Proposals")
                        any_thr = gr.Slider(
                            0.05, 0.9, value=0.25, step=0.05, label="Score Threshold"
                        )
                        any_nms = gr.Slider(
                            0.1, 0.95, value=0.7, step=0.05, label="NMS IoU Threshold"
                        )
                        any_btn = gr.Button("Detect Anything", variant="primary")
                    with gr.Column():
                        any_out = gr.Image(type="pil", label="Detections")
                        any_txt = gr.Textbox(lines=10, label="Detected Objects")
                if example_imgs:
                    gr.Examples([[p] for p in example_imgs], inputs=[any_in])
                any_btn.click(
                    eng.run_anything,
                    inputs=[any_in, any_var, any_topk, any_thr, any_nms],
                    outputs=[any_out, any_txt],
                )

            with gr.Tab("2. WeDetect (Open-Vocabulary)"):
                with gr.Row():
                    with gr.Column():
                        ov_in = gr.Image(type="pil", label="Input Image")
                        ov_prompts = gr.Textbox(
                            value="床, 灯, 枕头, 画, 椅子, 桌子",
                            label="Comma-Separated Prompts (ZH / EN)",
                        )
                        ov_var = gr.Radio(["tiny", "base", "large"], value="base", label="Variant")
                        ov_thr = gr.Slider(
                            0.05, 0.9, value=0.25, step=0.05, label="Score Threshold"
                        )
                        ov_nms = gr.Slider(
                            0.1, 0.95, value=0.7, step=0.05, label="NMS IoU Threshold"
                        )
                        ov_btn = gr.Button("Run Open-Vocabulary Detection", variant="primary")
                    with gr.Column():
                        ov_out = gr.Image(type="pil", label="Detections")
                        ov_txt = gr.Textbox(lines=10, label="Detections")
                ov_btn.click(
                    eng.run_open_vocab,
                    inputs=[ov_in, ov_prompts, ov_var, ov_thr, ov_nms],
                    outputs=[ov_out, ov_txt],
                )

            with gr.Tab("3. WeDetect-Ref (Referring & Generative Region VLM)"):
                with gr.Row():
                    with gr.Column():
                        ref_in = gr.Image(type="pil", label="Input Image")
                        ref_mode = gr.Radio(
                            ["Referring Detection", "Generative Region VLM (<object>)"],
                            value="Referring Detection",
                            label="Mode",
                        )
                        ref_q = gr.Textbox(
                            value="the lamp beside the bed",
                            label="Referring Expression or <object> Prompt",
                        )
                        ref_var = gr.Radio(["2b", "4b"], value="2b", label="Ref Variant")
                        ref_uvar = gr.Radio(
                            ["base", "large"], value="large", label="Proposal Variant"
                        )
                        ref_thr = gr.Slider(
                            0.1, 0.95, value=0.5, step=0.05, label="Score Threshold"
                        )
                        ref_toks = gr.Slider(16, 256, value=96, step=16, label="Max New Tokens")
                        ref_btn = gr.Button("Run WeDetect-Ref", variant="primary")
                    with gr.Column():
                        ref_out = gr.Image(type="pil", label="Grounded Regions")
                        ref_txt = gr.Textbox(
                            lines=10, label="Grounding Scores / Generated Response"
                        )
                ref_btn.click(
                    eng.run_ref,
                    inputs=[ref_in, ref_q, ref_var, ref_uvar, ref_mode, ref_thr, ref_toks],
                    outputs=[ref_out, ref_txt],
                )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch WeDetect Unified Pure-JAX Gradio App.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    app = build_gradio_app()
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
