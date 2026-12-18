#!/usr/bin/env python3
"""Evaluate WeDetect zero-shot detection across ODinW-13 / ODinW-35 wild benchmarks."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.eval import ODINW13_NAMES, encode_custom_text_prompts, run_coco_val_eval
from wedetect_jax.runtime import detect_gpu_profile, enable_xla_persistent_cache
from wedetect_jax.weights import load_text_safetensors, load_vision_safetensors

ROOT = Path(__file__).resolve().parents[1]


ODINW13_CLASSES_ZH: dict[str, list[str]] = {
    "AerialMaritimeDrone_large": ["船", "汽车", "码头", "水上摩托艇", "升降架"],
    "Aquarium": ["鱼", "水母", "企鹅", "海鹦", "鲨鱼", "海星", "鳐鱼"],
    "CottontailRabbits": ["兔子"],
    "EgoHands_generic": ["手"],
    "NorthAmericaMushrooms": ["平菇", "鸡油菌"],
    "Packages": ["包裹"],
    "PascalVOC": [
        "飞机",
        "自行车",
        "鸟",
        "船",
        "瓶子",
        "公共汽车",
        "汽车",
        "猫",
        "椅子",
        "牛",
        "餐桌",
        "狗",
        "马",
        "摩托车",
        "人",
        "盆栽植物",
        "羊",
        "沙发",
        "火车",
        "电视显示器",
    ],
    "pistols": ["手枪"],
    "pothole": ["坑洼"],
    "Raccoon": ["浣熊"],
    "ShellfishOpenImages": ["螃蟹", "龙虾", "虾"],
    "thermalDogsAndPeople": ["狗", "人"],
    "VehiclesOpenImages": ["救护车", "公共汽车", "汽车", "摩托车", "卡车"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="ODinW-13 / ODinW-35 evaluator for WeDetect JAX.")
    parser.add_argument("--variant", choices=["tiny", "base", "large"], default="base")
    parser.add_argument("--manifest", required=True, help="Path to odinw13_manifest.json")
    parser.add_argument("--subset", choices=["odinw13", "odinw35"], default="odinw13")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument("--vision-checkpoint", default="")
    parser.add_argument("--text-checkpoint", default="")
    parser.add_argument("--score-thr", type=float, default=0.001)
    parser.add_argument("--iou-thr", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-metrics", default="")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    prof = detect_gpu_profile()
    dtype = prof.detector_dtype
    cfg = WeDetectConfig.from_variant(args.variant)

    vis_ckpt = (
        Path(args.vision_checkpoint)
        if args.vision_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_vision_jax.safetensors"
    )
    txt_ckpt = (
        Path(args.text_checkpoint)
        if args.text_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_text_jax.safetensors"
    )

    txt_model = load_text_safetensors(cfg.language_variant, txt_ckpt, dtype=jnp.float32)
    vis_model = load_vision_safetensors(args.variant, vis_ckpt, dtype=dtype, fused=True)
    bs = min(args.batch_size, 16) if args.variant == "large" else args.batch_size

    raw_manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    subsets = raw_manifest.get("datasets", raw_manifest)
    if args.subset == "odinw13":
        subsets = {k: v for k, v in subsets.items() if k in ODINW13_NAMES}

    per_dataset: dict[str, dict[str, float]] = {}
    aps: list[float] = []
    for sub_name, sub_cfg in subsets.items():
        ann_path = sub_cfg["ann_path"]
        img_path = sub_cfg["img_path"]
        ann_data = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        cats_sorted = sorted(ann_data.get("categories", []), key=lambda c: int(c["id"]))
        cat_id_list = [int(c["id"]) for c in cats_sorted]
        if args.lang == "zh" and sub_name in ODINW13_CLASSES_ZH:
            prompts = ODINW13_CLASSES_ZH[sub_name]
        else:
            prompts = list(sub_cfg.get("classes_en") or [str(c["name"]) for c in cats_sorted])
        txt_feats = encode_custom_text_prompts(txt_model, prompts)

        m, _ = run_coco_val_eval(
            vis_model,
            txt_feats,
            ann_path,
            img_path,
            dtype=dtype,
            score_thr=args.score_thr,
            iou_thr=args.iou_thr,
            batch_size=bs,
            category_id_map=cat_id_list,
            quiet=True,
        )
        per_dataset[sub_name] = m
        aps.append(m["mAP"])
        print(f"  [{sub_name:<26}] mAP={m['mAP'] * 100:5.2f}  AP50={m['mAP_50'] * 100:5.2f}")

    macro_ap = float(np.mean(aps)) if aps else 0.0
    print(
        f"[{args.subset} | WeDetect-{args.variant}] Macro mAP = {macro_ap * 100:.2f} ({macro_ap:.4f})"
    )
    if args.save_metrics:
        out = {
            "variant": args.variant,
            "subset": args.subset,
            "macro_mAP": macro_ap,
            "per_dataset": per_dataset,
        }
        p = Path(args.save_metrics)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
