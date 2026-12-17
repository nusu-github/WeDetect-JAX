"""Pure JAX + NumPy evaluation suites for WeDetect, WeDetect-Uni, Retrieval, and WeDetect-Ref."""

from wedetect_jax.eval.coco_eval import (
    COCO_STAT_NAMES,
    encode_coco_text_prompts,
    evaluate_coco_predictions,
    run_coco_val_eval,
    save_coco_detections_json,
    xyxy_to_xywh_list,
)
from wedetect_jax.eval.grounding_eval import (
    ODINW13_NAMES,
    CachedRefGrounder,
    calculate_density_f1,
    compute_d3_metrics,
    compute_grefcoco_metrics,
    compute_humanref_metrics,
    compute_refcoco_metrics,
    evaluate_coco_style_grounding,
    postprocess_multiquery_grounding,
    resolve_nfd_image_path,
)
from wedetect_jax.eval.recall_eval import (
    bbox_overlaps_np,
    eval_recalls,
    load_dataset_gt_boxes,
    run_proposal_recall_eval,
)
from wedetect_jax.eval.retrieval_eval import (
    encode_retrieval_texts,
    evaluate_retrieval_archive,
    evaluate_retrieval_per_class,
    extract_proposal_embeddings_single,
    extract_retrieval_embeddings,
    get_retrieval_vocab,
    load_gt_image_sets_by_category,
)

__all__ = [
    "COCO_STAT_NAMES",
    "ODINW13_NAMES",
    "CachedRefGrounder",
    "bbox_overlaps_np",
    "calculate_density_f1",
    "compute_d3_metrics",
    "compute_grefcoco_metrics",
    "compute_humanref_metrics",
    "compute_refcoco_metrics",
    "encode_coco_text_prompts",
    "encode_retrieval_texts",
    "eval_recalls",
    "evaluate_coco_predictions",
    "evaluate_coco_style_grounding",
    "evaluate_retrieval_archive",
    "evaluate_retrieval_per_class",
    "extract_proposal_embeddings_single",
    "extract_retrieval_embeddings",
    "get_retrieval_vocab",
    "load_dataset_gt_boxes",
    "load_gt_image_sets_by_category",
    "postprocess_multiquery_grounding",
    "resolve_nfd_image_path",
    "run_coco_val_eval",
    "run_proposal_recall_eval",
    "save_coco_detections_json",
    "xyxy_to_xywh_list",
]
