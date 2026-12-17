"""Canonical COCO/LVIS/Prompt-Free vocabularies, ID maps, and asset path helpers."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

# 80 COCO categories (Chinese) matching data/texts/coco_zh_class_texts.json & test_coco_pytorch.py
COCO_CLASSES_ZH: tuple[str, ...] = (
    "人",
    "自行车",
    "汽车",
    "摩托车",
    "飞机",
    "公共汽车",
    "火车",
    "卡车",
    "船",
    "交通灯",
    "消防栓",
    "停车标志",
    "停车计费表",
    "长凳",
    "鸟",
    "猫",
    "狗",
    "马",
    "羊",
    "牛",
    "大象",
    "熊",
    "斑马",
    "长颈鹿",
    "背包",
    "雨伞",
    "手提包",
    "领带",
    "手提箱",
    "飞盘",
    "滑雪板",
    "滑雪板",
    "运动球",
    "风筝",
    "棒球棒",
    "棒球手套",
    "滑板",
    "冲浪板",
    "网球拍",
    "瓶子",
    "酒杯",
    "杯子",
    "叉子",
    "刀",
    "勺子",
    "碗",
    "香蕉",
    "苹果",
    "三明治",
    "橙子",
    "西兰花",
    "胡萝卜",
    "热狗",
    "披萨",
    "甜甜圈",
    "蛋糕",
    "椅子",
    "沙发",
    "盆栽植物",
    "床",
    "餐桌",
    "厕所",
    "电视显示器",
    "笔记本电脑",
    "鼠标",
    "遥控器",
    "键盘",
    "手机",
    "微波炉",
    "烤箱",
    "烤面包机",
    "水槽",
    "冰箱",
    "书",
    "时钟",
    "花瓶",
    "剪刀",
    "泰迪熊小熊",
    "吹风机",
    "牙刷",
)

COCO_CLASSES_EN: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

# Contiguous index 0..79 -> non-contiguous COCO category_id 1..90
COCO_ID_MAP: dict[int, int] = {
    0: 1,
    1: 2,
    2: 3,
    3: 4,
    4: 5,
    5: 6,
    6: 7,
    7: 8,
    8: 9,
    9: 10,
    10: 11,
    11: 13,
    12: 14,
    13: 15,
    14: 16,
    15: 17,
    16: 18,
    17: 19,
    18: 20,
    19: 21,
    20: 22,
    21: 23,
    22: 24,
    23: 25,
    24: 27,
    25: 28,
    26: 31,
    27: 32,
    28: 33,
    29: 34,
    30: 35,
    31: 36,
    32: 37,
    33: 38,
    34: 39,
    35: 40,
    36: 41,
    37: 42,
    38: 43,
    39: 44,
    40: 46,
    41: 47,
    42: 48,
    43: 49,
    44: 50,
    45: 51,
    46: 52,
    47: 53,
    48: 54,
    49: 55,
    50: 56,
    51: 57,
    52: 58,
    53: 59,
    54: 60,
    55: 61,
    56: 62,
    57: 63,
    58: 64,
    59: 65,
    60: 67,
    61: 70,
    62: 72,
    63: 73,
    64: 74,
    65: 75,
    66: 76,
    67: 77,
    68: 78,
    69: 79,
    70: 80,
    71: 81,
    72: 82,
    73: 84,
    74: 85,
    75: 86,
    76: 87,
    77: 88,
    78: 89,
    79: 90,
}

COCO_INVERSE_ID_MAP: dict[int, int] = {v: k for k, v in COCO_ID_MAP.items()}


def repo_root() -> Path:
    """Resolve the repository root dynamically (respecting optional WEDETECT_JAX_ROOT)."""
    env = os.environ.get("WEDETECT_JAX_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[3]


def assets_dir() -> Path:
    """Return path to ``assets/`` inside the repository."""
    return repo_root() / "assets"


def load_class_texts(path_or_name: str | Path) -> list[list[str]]:
    """Load a ``list[list[str]]`` category synonym file by path or builtin name.

    Builtin names: ``"coco_zh"``, ``"coco_en"``, ``"lvis_zh"``, ``"lvis_en"``.
    """
    builtins = {
        "coco_zh": assets_dir() / "texts/coco_zh_class_texts.json",
        "coco_en": assets_dir() / "texts/coco_class_texts.json",
        "lvis_zh": assets_dir() / "texts/lvis_v1_zh_class_texts.json",
        "lvis_en": assets_dir() / "texts/lvis_v1_class_texts.json",
    }
    p = builtins.get(str(path_or_name), Path(path_or_name))
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return [[str(s) for s in group] for group in data]


@lru_cache(maxsize=1)
def load_prompt_free_names() -> tuple[str, ...]:
    """Load the 4,585 Chinese open-world category names for WeDetect-Anything."""
    p = assets_dir() / "texts/prompt_free_vocab.json"
    with open(p, encoding="utf-8") as f:
        names = json.load(f)
    return tuple(str(x) for x in names)


PROMPT_FREE_VOCAB_ZH: tuple[str, ...] = load_prompt_free_names()


def load_prompt_free_bank(
    variant: str = "base", custom_path: str | Path | None = None
) -> np.ndarray:
    """Load the variant-matched L2-normalized ``(4585, 768)`` prompt-free text embedding bank.

    ``WeDetect-Base-Uni`` and ``WeDetect-Large-Uni`` live in mutually orthogonal 768-D spaces
    (trained with ``xlm-roberta-base`` vs ``xlm-roberta-large``), so ``variant="large"``
    automatically selects ``prompt_free_large.npy`` while ``variant="base"`` selects
    ``prompt_free.npy``.
    """
    if custom_path is not None:
        bank = np.load(Path(custom_path)).astype(np.float32)
    elif variant == "large":
        bank = np.load(assets_dir() / "prompt_free_large.npy").astype(np.float32)
    elif variant == "base":
        bank = np.load(assets_dir() / "prompt_free.npy").astype(np.float32)
    else:
        raise ValueError(
            f"WeDetect-Uni / WeDetect-Anything supports variant 'base' or 'large', got {variant!r} "
            "(upstream WeDetect does not release a 'tiny' Uni proposal model)."
        )
    norms = np.linalg.norm(bank, axis=-1, keepdims=True)
    return bank / np.maximum(norms, 1e-12)


@lru_cache(maxsize=1)
def load_lvis_retrieval_vocab() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(canonical_en_cat_names, zh_prompts)`` (1,203 entries) for LVIS object retrieval."""
    p = assets_dir() / "texts/lvis_v1_retrieval_canonical.json"
    with open(p, encoding="utf-8") as f:
        obj = json.load(f)
    return tuple(obj["en_cat_names"]), tuple(obj["zh_prompts"])


load_lvis_retrieval_canonical = load_lvis_retrieval_vocab
