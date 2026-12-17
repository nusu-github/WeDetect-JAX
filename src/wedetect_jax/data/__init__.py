"""Dataset vocabularies, category ID mappings, and self-contained asset path resolution."""

from wedetect_jax.data.vocab import (
    COCO_CLASSES_EN,
    COCO_CLASSES_ZH,
    COCO_ID_MAP,
    COCO_INVERSE_ID_MAP,
    assets_dir,
    load_class_texts,
    load_lvis_retrieval_vocab,
    load_prompt_free_bank,
    load_prompt_free_names,
    repo_root,
)

__all__ = [
    "COCO_CLASSES_EN",
    "COCO_CLASSES_ZH",
    "COCO_ID_MAP",
    "COCO_INVERSE_ID_MAP",
    "assets_dir",
    "load_class_texts",
    "load_lvis_retrieval_vocab",
    "load_prompt_free_bank",
    "load_prompt_free_names",
    "repo_root",
]
