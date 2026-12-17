#!/usr/bin/env python3
"""Evaluate WeDetect-Ref across all 7 grounding benchmarks (COCO, RefCOCO, gRefCOCO, D3, HumanRef, ODinW13/35)."""

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from wedetect_jax.data.vocab import COCO_CLASSES_EN, COCO_ID_MAP
from wedetect_jax.eval import (
    ODINW13_NAMES,
    CachedRefGrounder,
    compute_grefcoco_metrics,
    compute_humanref_metrics,
    compute_refcoco_metrics,
    eval_recalls,
    evaluate_coco_style_grounding,
    resolve_nfd_image_path,
)
from wedetect_jax.postprocess import extract_uni_proposals, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.weights import load_proposal_safetensors, load_ref_safetensors

ROOT = Path(__file__).resolve().parents[1]


def _extract_proposals_with_uni(
    uni_variant: str,
    uni_ckpt: Path,
    image_paths: list[Path],
    dtype: Any,
    max_dets: int = 100,
) -> dict[str, list[list[float]]]:
    uni = load_proposal_safetensors(uni_variant, uni_ckpt, dtype=dtype, fused=True)
    img_size = uni.cfg.img_size
    fwd = jax.jit(lambda im: uni(im))
    out: dict[str, list[list[float]]] = {}
    for p in image_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (img_size, img_size))
        sc, bx, _ = fwd(jnp.asarray(nhwc, dtype=dtype))
        props = extract_uni_proposals(
            scores=np.asarray(sc[0]), bboxes=np.asarray(bx[0]), score_thr=0.0, max_dets=max_dets
        )
        rescaled = rescale_bboxes(props["bboxes"], ratio, offset, ori)
        out[p.name] = rescaled.tolist()
        out[str(p)] = rescaled.tolist()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="WeDetect-Ref 7-benchmark grounding evaluator.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["coco", "refcoco", "grefcoco", "d3", "humanref", "odinw13", "odinw35"],
    )
    parser.add_argument("--variant", choices=["2b", "4b"], default="2b")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--uni-variant", choices=["base", "large"], default="large")
    parser.add_argument("--uni-checkpoint", default="")
    parser.add_argument("--ann-file", required=True, help="Annotation JSON/JSONL or directory")
    parser.add_argument("--img-dir", required=True, help="Image root directory")
    parser.add_argument("--proposals-json", default="", help="Optional precomputed proposals JSON")
    parser.add_argument("--single-box", action="store_true")
    parser.add_argument("--nms", action="store_true")
    parser.add_argument("--score-thre", type=float, default=-1.0)
    parser.add_argument("--num-select", type=int, default=300)
    parser.add_argument("--num-images", type=int, default=0)
    parser.add_argument("--recall", action="store_true", help="Fast proposal recall check only")
    parser.add_argument("--visualize", default="", help="Optional visualization output directory")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()

    proposals_map: dict[str, Any] = {}
    if args.proposals_json and Path(args.proposals_json).is_file():
        with open(args.proposals_json, encoding="utf-8") as fp:
            proposals_map = json.load(fp)

    if args.recall:
        with open(args.ann_file, encoding="utf-8") as fp:
            data = json.load(fp)
        gts: list[np.ndarray] = []
        props: list[np.ndarray] = []
        by_img: dict[int, list[list[float]]] = {}
        for ann in data.get("annotations", []):
            x, y, w, h = (float(v) for v in ann["bbox"])
            by_img.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])
        for im in data.get("images", [])[: (args.num_images or None)]:
            iid = int(im["id"])
            fname = str(im["file_name"])
            gts.append(np.asarray(by_img.get(iid, []), dtype=np.float32).reshape(-1, 4))
            p_raw = proposals_map.get(str(iid), proposals_map.get(fname, []))
            props.append(np.asarray(p_raw, dtype=np.float32).reshape(-1, 4))
        print("Proposal Recall:", eval_recalls(gts, props, proposal_nums=(100,)))
        return

    ref_ckpt = (
        Path(args.checkpoint)
        if args.checkpoint
        else ROOT / f"checkpoints_jax/ref/wedetect_ref_{args.variant}_jax_bf16.safetensors"
    )
    ref_model = load_ref_safetensors(
        args.variant,
        ref_ckpt,
        dtype=prof.ref_dtype,
        attn_impl=prof.ref_attn_impl,  # type: ignore[arg-type]
        fused_proj=True,
    )
    grounder = CachedRefGrounder(ref_model)
    uni_ckpt = (
        Path(args.uni_checkpoint)
        if args.uni_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.uni_variant}_uni_jax.safetensors"
    )

    if args.dataset in ("coco", "d3"):
        if not proposals_map:
            with open(args.ann_file, encoding="utf-8") as fp:
                ims = json.load(fp).get("images", [])[: (args.num_images or None)]
            paths = [Path(args.img_dir) / str(im["file_name"]) for im in ims]
            proposals_map = _extract_proposals_with_uni(
                args.uni_variant, uni_ckpt, paths, prof.detector_dtype
            )
        metrics = evaluate_coco_style_grounding(
            grounder,
            args.ann_file,
            args.img_dir,
            proposals_map,
            class_names=COCO_CLASSES_EN if args.dataset == "coco" else None,
            category_id_map=COCO_ID_MAP if args.dataset == "coco" else None,
            single_box=args.single_box,
            apply_nms=args.nms,
            score_thre=args.score_thre,
            num_select=args.num_select,
            num_images=args.num_images,
            is_d3=(args.dataset == "d3"),
            visualize_dir=args.visualize or None,
        )
        print(f"[{args.dataset}] {metrics}")
        return

    if args.dataset == "refcoco":
        with open(args.ann_file, encoding="utf-8") as fp:
            items = json.load(fp)
        if args.num_images > 0:
            items = items[: args.num_images]
        if not proposals_map:
            uniq_paths = sorted({Path(args.img_dir) / str(it["image"]) for it in items})
            proposals_map = _extract_proposals_with_uni(
                args.uni_variant, uni_ckpt, uniq_paths, prof.detector_dtype
            )
        preds: list[dict[str, Any]] = []
        for it in items:
            im_rel = str(it["image"])
            im_path = Path(args.img_dir) / im_rel
            p_boxes = np.asarray(
                proposals_map.get(im_rel, proposals_map.get(im_path.name, [])), dtype=np.float32
            ).reshape(-1, 4)
            exprs = it.get("expressions", [it.get("sentence", it.get("query", ""))])
            q_scores = grounder.score_queries_on_image(im_path, p_boxes, [str(e) for e in exprs])
            gt_box = it.get("bbox", it.get("gt_bbox"))
            for sc in q_scores:
                preds.append({"gt_bbox": gt_box, "pred_bboxes": p_boxes, "pred_scores": sc})
        print(f"[refcoco] {compute_refcoco_metrics(preds)}")
        return

    if args.dataset == "grefcoco":
        with open(args.ann_file, encoding="utf-8") as fp:
            data = json.load(fp)
        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for a in data.get("annotations", []):
            anns_by_img.setdefault(int(a["image_id"]), []).append(a)
        ims = data.get("images", [])[: (args.num_images or None)]
        if not proposals_map:
            paths = [Path(args.img_dir) / str(im["file_name"]) for im in ims]
            proposals_map = _extract_proposals_with_uni(
                args.uni_variant, uni_ckpt, paths, prof.detector_dtype
            )
        thr = args.score_thre if args.score_thre > 0.0 else 0.7
        g_preds: list[dict[str, Any]] = []
        for im in ims:
            iid = int(im["id"])
            fname = str(im["file_name"])
            im_path = Path(args.img_dir) / fname
            p_boxes = np.asarray(
                proposals_map.get(str(iid), proposals_map.get(fname, [])), dtype=np.float32
            ).reshape(-1, 4)
            expr = str(im.get("caption", im.get("expression", "object")))
            sc = grounder.score_queries_on_image(im_path, p_boxes, [expr])[0]
            kept = p_boxes[sc >= thr] if p_boxes.shape[0] > 0 else p_boxes
            anns = anns_by_img.get(iid, [])
            no_target = any(int(a.get("category_id", 1)) == -1 for a in anns) or len(anns) == 0
            gt_b = [
                [
                    float(a["bbox"][0]),
                    float(a["bbox"][1]),
                    float(a["bbox"][0] + a["bbox"][2]),
                    float(a["bbox"][1] + a["bbox"][3]),
                ]
                for a in anns
                if int(a.get("category_id", 1)) != -1
            ]
            g_preds.append({"pred_bboxes": kept, "gt_bboxes": gt_b, "no_target": no_target})
        print(f"[grefcoco] {compute_grefcoco_metrics(g_preds)}")
        return

    if args.dataset == "humanref":
        lines = Path(args.ann_file).read_text(encoding="utf-8").strip().splitlines()
        gt_items = [json.loads(ln) for ln in lines if ln.strip()]
        if args.num_images > 0:
            gt_items = gt_items[: args.num_images]
        thr = args.score_thre if args.score_thre > 0.0 else 0.5
        pred_lookup: dict[Any, list[list[float]]] = {}
        for it in gt_items:
            fname = str(it.get("image_name", it.get("file_name", it.get("image", ""))))
            im_path = resolve_nfd_image_path(args.img_dir, fname)
            cand = np.asarray(
                proposals_map.get(fname, it.get("candidate_boxes", [])), dtype=np.float32
            ).reshape(-1, 4)
            if cand.shape[0] == 0 and im_path.is_file():
                cand_map = _extract_proposals_with_uni(
                    args.uni_variant, uni_ckpt, [im_path], prof.detector_dtype
                )
                cand = np.asarray(cand_map[str(im_path)], dtype=np.float32).reshape(-1, 4)
            q = str(it.get("question", it.get("expression", it.get("query", "person"))))
            sc = grounder.score_queries_on_image(im_path, cand, [q])[0]
            kept = cand[sc > thr].tolist() if cand.shape[0] > 0 else []
            pred_lookup[it["id"]] = kept
        print(f"[humanref] {compute_humanref_metrics(gt_items, pred_lookup)}")
        return

    # odinw13 / odinw35: ann_file can point to a JSON manifest {"subset_name": {"ann_path": ..., "img_path": ..., "classes_en": ...}}
    with open(args.ann_file, encoding="utf-8") as fp:
        manifest = json.load(fp)
    subsets = manifest.get("datasets", manifest)
    if args.dataset == "odinw13":
        subsets = {k: v for k, v in subsets.items() if k in ODINW13_NAMES}
    aps: list[float] = []
    for sub_name, sub_cfg in subsets.items():
        m = evaluate_coco_style_grounding(
            grounder,
            sub_cfg["ann_path"],
            sub_cfg["img_path"],
            proposals_map.get(sub_name, proposals_map),
            class_names=sub_cfg.get("classes_en"),
            single_box=args.single_box,
            apply_nms=args.nms,
            score_thre=args.score_thre,
            num_select=args.num_select,
            num_images=args.num_images,
        )
        print(f"  [{sub_name}] mAP={m['mAP']:.4f}")
        aps.append(m["mAP"])
    print(
        f"[{args.dataset}] Macro mAP across {len(aps)} datasets = {float(np.mean(aps)) if aps else 0.0:.4f}"
    )


if __name__ == "__main__":
    main()
