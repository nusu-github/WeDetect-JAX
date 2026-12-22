#!/usr/bin/env python3
"""Evaluate WeDetect-Ref across all 7 grounding benchmarks (COCO, RefCOCO, gRefCOCO, D3, HumanRef, ODinW13/35)."""

import argparse
import json
import time
from collections import defaultdict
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
    lookup_and_clip_proposals,
    parse_refcoco_record,
    resolve_nfd_image_path,
)
from wedetect_jax.postprocess import extract_uni_proposals, letterbox_pil, rescale_bboxes
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.weights import load_proposal_safetensors, load_ref_safetensors

ROOT = Path(__file__).resolve().parents[1]

REFCOCO_8_SPLITS: tuple[str, ...] = (
    "refcoco_validation",
    "refcoco_test",
    "refcoco_testB",
    "refcocoplus_validation",
    "refcocoplus_test",
    "refcocoplus_testB",
    "refcocog_validation",
    "refcocog_test",
)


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

    def _flush_uni_item(
        img_path: Path,
        sc_dev: jax.Array,
        bx_dev: jax.Array,
        ratio: float,
        offset: tuple[float, float],
        ori: tuple[int, int],
    ) -> None:
        sc_h, bx_h = jax.device_get((sc_dev[0], bx_dev[0]))
        props = extract_uni_proposals(
            scores=np.asarray(sc_h),
            bboxes=np.asarray(bx_h),
            score_thr=0.0,
            max_dets=max_dets,
        )
        rescaled = rescale_bboxes(props["bboxes"], ratio, offset, ori)
        boxes_list = rescaled.tolist()
        out[img_path.name] = boxes_list
        out[str(img_path)] = boxes_list

    pending: (
        tuple[Path, jax.Array, jax.Array, float, tuple[float, float], tuple[int, int]] | None
    ) = None
    for p in image_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        nhwc, ratio, offset, ori = letterbox_pil(rgb, (img_size, img_size))
        sc, bx, _ = fwd(jnp.asarray(nhwc, dtype=dtype))
        if pending is not None:
            _flush_uni_item(*pending)
        pending = (p, sc, bx, ratio, offset, ori)
    if pending is not None:
        _flush_uni_item(*pending)
    return out


def _evaluate_refcoco_multi_split(
    grounder: CachedRefGrounder,
    ann_target: Path,
    img_dir: Path,
    proposals_map: dict[str, Any],
    uni_variant: str,
    uni_ckpt: Path,
    detector_dtype: Any,
    num_images: int,
) -> dict[str, Any]:
    """Evaluate 1 or all 8 RefCOCO/+/g splits while sharing ViT+RoI caching across unique images."""
    if ann_target.is_dir():
        split_files: list[tuple[str, Path]] = []
        for sp in REFCOCO_8_SPLITS:
            cand = ann_target / f"{sp}.json"
            if cand.is_file():
                split_files.append((sp, cand))
        if not split_files:
            split_files = [
                (p.stem, p) for p in sorted(ann_target.glob("*.json")) if "proposal" not in p.name
            ]
    else:
        split_files = [(ann_target.stem, ann_target)]

    # Group all queries across all requested splits by unique image relative path
    by_img: dict[str, list[tuple[str, str, np.ndarray]]] = defaultdict(list)
    for sp_name, sp_path in split_files:
        raw_items = json.loads(sp_path.read_text(encoding="utf-8"))
        if num_images > 0:
            raw_items = raw_items[:num_images]
        for it in raw_items:
            im_rel, exprs, gt_b = parse_refcoco_record(it)
            for ex in exprs:
                by_img[im_rel].append((sp_name, ex, gt_b))

    uniq_rels = sorted(by_img.keys())
    if not proposals_map:
        uniq_paths = [
            (img_dir / rel) if (img_dir / rel).is_file() else (img_dir / Path(rel).name)
            for rel in uniq_rels
        ]
        proposals_map = _extract_proposals_with_uni(
            uni_variant, uni_ckpt, uniq_paths, detector_dtype
        )

    preds_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    t_start = time.perf_counter()
    t_steady = t_start
    steady_queries = 0
    total_queries = 0

    warmup_idx = min(150, max(2, len(uniq_rels) // 10))
    for img_idx, im_rel in enumerate(uniq_rels):
        im_path = img_dir / im_rel
        if not im_path.is_file():
            im_path = img_dir / Path(im_rel).name
        with Image.open(im_path) as pil_im:
            ori_wh = pil_im.size

        p_boxes = lookup_and_clip_proposals(
            proposals_map,
            [im_rel, f"data/coco2014/{im_rel}", im_path.name, str(im_path)],
            ori_wh=ori_wh,
            max_proposals=100,
        )
        entries = by_img[im_rel]
        queries = [e[1] for e in entries]
        q_scores = grounder.score_queries_on_image(im_path, p_boxes, queries)

        if img_idx == warmup_idx:
            t_steady = time.perf_counter()
            steady_queries = 0
        elif img_idx > warmup_idx:
            steady_queries += len(queries)
        total_queries += len(queries)
        if (img_idx + 1) % 1000 == 0:
            el = time.perf_counter() - t_start
            print(
                f"  [progress] {img_idx + 1}/{len(uniq_rels)} unique imgs "
                f"({total_queries} queries, elapsed={el:.1f}s)",
                flush=True,
            )

        w_f, h_f = float(ori_wh[0]), float(ori_wh[1])
        for (sp_name, _ex, gt_b), sc in zip(entries, q_scores, strict=True):
            gt_clipped = gt_b.copy()
            if gt_clipped.size > 0:
                gt_clipped[:, 0::2] = np.clip(gt_clipped[:, 0::2], 0.0, w_f)
                gt_clipped[:, 1::2] = np.clip(gt_clipped[:, 1::2], 0.0, h_f)
            preds_by_split[sp_name].append(
                {
                    "gt_bbox": gt_clipped[0] if gt_clipped.shape[0] > 0 else gt_clipped,
                    "pred_bboxes": p_boxes,
                    "pred_scores": sc,
                }
            )

    t_end = time.perf_counter()
    total_dt = max(t_end - t_start, 1e-6)
    steady_dt = max(t_end - t_steady, 1e-6) if len(uniq_rels) > 3 else total_dt
    qps = (steady_queries / steady_dt) if steady_queries > 0 else (total_queries / total_dt)

    split_metrics: dict[str, dict[str, float]] = {}
    p1_list: list[float] = []
    for sp_name, _ in split_files:
        m = compute_refcoco_metrics(preds_by_split[sp_name])
        split_metrics[sp_name] = m
        p1_list.append(m["P@1"])
        print(
            f"  [{sp_name:<22}] P@1={m['P@1'] * 100:6.2f}%  "
            f"P@5={m['P@5'] * 100:6.2f}%  P@10={m['P@10'] * 100:6.2f}%  (N={int(m['count'])})"
        )

    avg_p1 = float(np.mean(p1_list)) if p1_list else 0.0
    summary = {
        "splits": split_metrics,
        "avg_P@1": avg_p1,
        "unique_images": len(uniq_rels),
        "total_queries": total_queries,
        "queries_per_sec": round(qps, 2),
        "total_seconds": round(total_dt, 2),
    }
    print(
        f"[refcoco summary] Avg P@1={avg_p1 * 100:.2f}% | "
        f"{total_queries} queries on {len(uniq_rels)} unique imgs in {total_dt:.1f}s ({qps:.1f} queries/s)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="WeDetect-Ref 7-benchmark grounding evaluator.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["coco", "refcoco", "grefcoco", "d3", "humanref", "odinw13", "odinw35"],
    )
    parser.add_argument("--variant", choices=["2b", "4b"], default="2b")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--uni-variant", choices=["base", "large"], default="base")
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
    parser.add_argument(
        "--save-metrics", default="", help="Optional JSON path to save evaluation summary"
    )
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()

    proposals_map: dict[str, Any] = {}
    if args.proposals_json and Path(args.proposals_json).is_file():
        with open(args.proposals_json, encoding="utf-8") as fp:
            proposals_map = json.load(fp)

    if args.recall:
        ann_p = Path(args.ann_file)
        if not ann_p.is_file():
            raise ValueError(f"--recall requires a JSON file for --ann-file, got {ann_p}")
        if not proposals_map:
            raise ValueError(
                "--recall requires --proposals-json pointing to a valid proposals JSON"
            )
        with open(ann_p, encoding="utf-8") as fp:
            data = json.load(fp)
        gts: list[np.ndarray] = []
        props: list[np.ndarray] = []
        if isinstance(data, list):
            for da in data[: (args.num_images or None)]:
                im_rel, _exprs, gt_b = parse_refcoco_record(da)
                gts.append(gt_b)
                props.append(
                    lookup_and_clip_proposals(
                        proposals_map, [im_rel, f"data/coco2014/{im_rel}", Path(im_rel).name]
                    )
                )
        else:
            by_img_gt: dict[int, list[list[float]]] = {}
            for ann in data.get("annotations", []):
                x, y, w, h = (float(v) for v in ann["bbox"])
                by_img_gt.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])
            for im in data.get("images", [])[: (args.num_images or None)]:
                iid = int(im["id"])
                fname = str(im["file_name"])
                gts.append(np.asarray(by_img_gt.get(iid, []), dtype=np.float32).reshape(-1, 4))
                props.append(lookup_and_clip_proposals(proposals_map, [str(iid), fname]))
        print("Proposal Recall:", eval_recalls(gts, props, proposal_nums=(100,)))
        return

    ref_dir = ROOT / "checkpoints_jax/ref"
    w4 = ref_dir / f"wedetect_ref_{args.variant}_jax_fused_w4a16_fp16.safetensors"
    fp8 = ref_dir / f"wedetect_ref_{args.variant}_jax_fused_fp8.safetensors"
    bf16 = ref_dir / f"wedetect_ref_{args.variant}_jax_bf16.safetensors"
    cands = (w4, bf16, fp8) if prof.compute_capability < (8, 9) else (fp8, bf16, w4)
    ref_ckpt = (
        Path(args.checkpoint) if args.checkpoint else next((p for p in cands if p.is_file()), bf16)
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

    def _maybe_save(res_obj: Any) -> None:
        if args.save_metrics:
            p = Path(args.save_metrics)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")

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
        _maybe_save(metrics)
        return

    if args.dataset == "refcoco":
        summary = _evaluate_refcoco_multi_split(
            grounder,
            Path(args.ann_file),
            Path(args.img_dir),
            proposals_map,
            args.uni_variant,
            uni_ckpt,
            prof.detector_dtype,
            args.num_images,
        )
        _maybe_save(summary)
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
            with Image.open(im_path) as pil_im:
                ori_wh = pil_im.size
            p_boxes = lookup_and_clip_proposals(
                proposals_map, [str(iid), fname, f"data/coco2014/train2014/{fname}"], ori_wh=ori_wh
            )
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
        res = compute_grefcoco_metrics(g_preds)
        print(f"[grefcoco] {res}")
        _maybe_save(res)
        return

    if args.dataset == "humanref":
        lines = Path(args.ann_file).read_text(encoding="utf-8").strip().splitlines()
        gt_items = [json.loads(ln) for ln in lines if ln.strip()]
        if args.num_images > 0:
            gt_items = gt_items[: args.num_images]
        thr = args.score_thre if args.score_thre > 0.0 else 0.5

        # Group items that share identical (image_path, candidate_boxes) so ViT+RoI runs once per image!
        by_img_cand: dict[tuple[str, bytes], list[dict[str, Any]]] = defaultdict(list)
        resolved_paths: dict[str, Path] = {}
        for it in gt_items:
            fname = str(it.get("image_name", it.get("file_name", it.get("image", ""))))
            if fname not in resolved_paths:
                resolved_paths[fname] = resolve_nfd_image_path(args.img_dir, fname)
            cand_raw = proposals_map.get(fname, it.get("candidate_boxes", []))
            cand_arr = np.asarray(cand_raw, dtype=np.float32).reshape(-1, 4)[:100]
            by_img_cand[(fname, cand_arr.tobytes())].append(it)

        missing_paths = [
            resolved_paths[fname]
            for (fname, cand_bytes), _ in by_img_cand.items()
            if len(cand_bytes) == 0 and resolved_paths[fname].is_file()
        ]
        extracted_fallback = (
            _extract_proposals_with_uni(
                args.uni_variant, uni_ckpt, missing_paths, prof.detector_dtype
            )
            if missing_paths
            else {}
        )

        t0 = time.perf_counter()
        raw_scored: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
        pred_lookup: dict[Any, list[list[float]]] = {}
        for g_idx, ((fname, cand_bytes), group_items) in enumerate(by_img_cand.items()):
            im_path = resolved_paths[fname]
            cand = np.frombuffer(cand_bytes, dtype=np.float32).reshape(-1, 4).copy()
            if cand.shape[0] == 0 and str(im_path) in extracted_fallback:
                cand = np.asarray(extracted_fallback[str(im_path)], dtype=np.float32).reshape(
                    -1, 4
                )[:100]
            with Image.open(im_path) as pil_im:
                w_f, h_f = float(pil_im.size[0]), float(pil_im.size[1])
            if cand.shape[0] > 0:
                cand[:, 0::2] = np.clip(cand[:, 0::2], 0.0, w_f)
                cand[:, 1::2] = np.clip(cand[:, 1::2], 0.0, h_f)
            queries = [
                str(
                    it.get(
                        "referring",
                        it.get("question", it.get("expression", it.get("query", "person"))),
                    )
                )
                for it in group_items
            ]
            q_scores = grounder.score_queries_on_image(im_path, cand, queries)
            for it, sc in zip(group_items, q_scores, strict=True):
                raw_scored[it["id"]] = (cand, sc)
                kept = cand[sc > thr].tolist() if cand.shape[0] > 0 else []
                pred_lookup[it["id"]] = kept
            if (g_idx + 1) % 1000 == 0:
                print(
                    f"  [humanref progress] {g_idx + 1}/{len(by_img_cand)} groups ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        dt = time.perf_counter() - t0
        res = compute_humanref_metrics(gt_items, pred_lookup)
        sweep: dict[str, Any] = {}
        for s_thr in (0.3, 0.5, 0.7):
            s_lookup = {
                iid: (c[s > s_thr].tolist() if c.shape[0] > 0 else [])
                for iid, (c, s) in raw_scored.items()
            }
            sm = compute_humanref_metrics(gt_items, s_lookup)
            sweep[f"{s_thr:.1f}"] = {
                "overall": sm["overall"],
                "rejection_acc": sm["rejection_acc"],
            }
        res["threshold_sweep"] = sweep
        res["total_seconds"] = round(dt, 2)
        res["queries_per_sec"] = round(len(gt_items) / max(dt, 1e-6), 2)
        print(
            f"[humanref @ thr={thr}] overall={res['overall']} rejection={res['rejection_acc']:.4f} ({dt:.1f}s)"
        )
        for tk, tv in sweep.items():
            ov = tv["overall"]
            print(
                f"  [thr={tk}] P@50={ov['precision_50'] * 100:.2f} R@50={ov['recall_50'] * 100:.2f} "
                f"DF1@50={ov['density_f1_50'] * 100:.2f} Rej={tv['rejection_acc'] * 100:.2f}"
            )
        _maybe_save(res)
        return

    with open(args.ann_file, encoding="utf-8") as fp:
        manifest = json.load(fp)
    subsets = manifest.get("datasets", manifest)
    if args.dataset == "odinw13":
        subsets = {k: v for k, v in subsets.items() if k in ODINW13_NAMES}
    aps: list[float] = []
    per_ds: dict[str, dict[str, float]] = {}
    dataset_keyed_props = bool(proposals_map) and all(
        isinstance(v, dict) for v in proposals_map.values()
    )
    for sub_name, sub_cfg in subsets.items():
        sub_props = proposals_map.get(sub_name, {}) if dataset_keyed_props else proposals_map
        if not sub_props:
            with open(sub_cfg["ann_path"], encoding="utf-8") as fp:
                ims = json.load(fp).get("images", [])[: (args.num_images or None)]
            paths = [Path(sub_cfg["img_path"]) / str(im["file_name"]) for im in ims]
            sub_props = _extract_proposals_with_uni(
                args.uni_variant, uni_ckpt, paths, prof.detector_dtype
            )
        m = evaluate_coco_style_grounding(
            grounder,
            sub_cfg["ann_path"],
            sub_cfg["img_path"],
            sub_props,
            class_names=sub_cfg.get("classes_en"),
            single_box=args.single_box,
            apply_nms=args.nms,
            score_thre=args.score_thre,
            num_select=args.num_select,
            num_images=args.num_images,
        )
        print(f"  [{sub_name}] mAP={m['mAP']:.4f}")
        per_ds[sub_name] = m
        aps.append(m["mAP"])
    macro_ap = float(np.mean(aps)) if aps else 0.0
    print(f"[{args.dataset}] Macro mAP across {len(aps)} datasets = {macro_ap:.4f}")
    _maybe_save({"macro_mAP": macro_ap, "per_dataset": per_ds})


if __name__ == "__main__":
    main()
