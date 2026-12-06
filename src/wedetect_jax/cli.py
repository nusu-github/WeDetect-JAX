"""Command-line interface for WeDetect-JAX inference, training, quantization, and export."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from wedetect_jax.backbones import XLMRobertaTokenizer
from wedetect_jax.inference import (
    WeDetectAnythingPredictor,
    WeDetectPredictor,
    WeDetectRefPredictor,
    WeDetectUniPredictor,
    draw_detections,
    letterbox_image,
)
from wedetect_jax.models import (
    WeDetect,
    WeDetectUni,
    wedetect_base_config,
    wedetect_base_uni_config,
    wedetect_large_config,
    wedetect_large_uni_config,
    wedetect_micro_config,
    wedetect_micro_uni_config,
    wedetect_tiny_config,
)
from wedetect_jax.quantize import (
    ExportMode,
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    benchmark_model,
    enable_compilation_cache,
    evaluate_quantization_quality,
    export_orbax_serving_bundle,
    export_pjrt_bundle,
    export_stablehlo,
    quantize_model,
    save_stablehlo,
    trace_to,
)
from wedetect_jax.ref import (
    WeDetectRef,
    wedetect_ref_2b_config,
    wedetect_ref_4b_config,
    wedetect_ref_micro_config,
)
from wedetect_jax.types import Precision

if TYPE_CHECKING:
    from collections.abc import Sequence

_DETECTOR_MODELS: tuple[str, ...] = (
    "wedetect_micro",
    "wedetect_tiny",
    "wedetect_base",
    "wedetect_large",
)
_UNI_MODELS: tuple[str, ...] = (
    "wedetect_micro_uni",
    "wedetect_base_uni",
    "wedetect_large_uni",
)
_REF_MODELS: tuple[str, ...] = (
    "wedetect_ref_micro",
    "wedetect_ref_2b",
    "wedetect_ref_4b",
)
_ALL_MODELS: tuple[str, ...] = (*_DETECTOR_MODELS, *_UNI_MODELS, *_REF_MODELS)
_PRECISION_CHOICES: tuple[str, ...] = tuple(p.value for p in Precision)
_SCHEME_CHOICES: tuple[str, ...] = tuple(s.value for s in QuantScheme)
_EXECUTION_CHOICES: tuple[str, ...] = tuple(e.value for e in QuantExecution)
_EXPORT_MODES: tuple[str, ...] = tuple(m.value for m in ExportMode)
_DEFAULT_PLATFORMS = "cpu,cuda,tpu"


def _parse_positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        msg = f"Expected a positive integer, got {value}."
        raise argparse.ArgumentTypeError(msg)
    return value


def _parse_class_names(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    candidate = Path(raw)
    if candidate.is_file():
        if candidate.suffix.lower() == ".json":
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                names: list[str] = []
                for item in loaded:
                    if isinstance(item, list) and item:
                        names.append(str(item[0]))
                    else:
                        names.append(str(item))
                return names
        return [
            line.strip()
            for line in candidate.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return [part.strip() for part in raw.split(",") if part.strip()]


def _build_wedetect(
    model_name: str,
    *,
    precision: Precision,
    weights: str | None,
    include_text: bool = True,
) -> WeDetect:
    dtype = precision.to_dtype()
    factories = {
        "wedetect_micro": wedetect_micro_config,
        "wedetect_tiny": wedetect_tiny_config,
        "wedetect_base": wedetect_base_config,
        "wedetect_large": wedetect_large_config,
    }
    if model_name not in factories:
        msg = f"Unknown WeDetect model {model_name!r}; choose from {_DETECTOR_MODELS}."
        raise ValueError(msg)
    cfg = factories[model_name](
        include_text=include_text,
        dtype=dtype,
        param_dtype=jnp.dtype(jnp.float32),
    )
    model = WeDetect(cfg, rngs=nnx.Rngs(0))
    if weights is not None:
        from wedetect_jax.weights import load_nnx_safetensors, load_wedetect_pytorch_weights

        wpath = Path(weights)
        if wpath.suffix.lower() == ".safetensors":
            load_nnx_safetensors(model, wpath, strict=include_text)
        else:
            load_wedetect_pytorch_weights(model, wpath, strict=include_text)
    elif model_name != "wedetect_micro":
        from wedetect_jax.weights import download_pretrained, load_wedetect_pytorch_weights

        downloaded = download_pretrained(model_name)
        load_wedetect_pytorch_weights(model, downloaded, strict=include_text)
    return model


def _build_wedetect_uni(
    model_name: str,
    *,
    precision: Precision,
    weights: str | None,
) -> WeDetectUni:
    dtype = precision.to_dtype()
    factories = {
        "wedetect_micro_uni": wedetect_micro_uni_config,
        "wedetect_base_uni": wedetect_base_uni_config,
        "wedetect_large_uni": wedetect_large_uni_config,
    }
    if model_name not in factories:
        msg = f"Unknown WeDetect-Uni model {model_name!r}; choose from {_UNI_MODELS}."
        raise ValueError(msg)
    cfg = factories[model_name](dtype=dtype, param_dtype=jnp.dtype(jnp.float32))
    model = WeDetectUni(cfg, rngs=nnx.Rngs(0))
    if weights is not None:
        from wedetect_jax.weights import load_nnx_safetensors, load_wedetect_uni_pytorch_weights

        wpath = Path(weights)
        if wpath.suffix.lower() == ".safetensors":
            load_nnx_safetensors(model, wpath, strict=True)
        else:
            load_wedetect_uni_pytorch_weights(model, wpath, strict=True)
    elif model_name != "wedetect_micro_uni":
        from wedetect_jax.weights import download_pretrained, load_wedetect_uni_pytorch_weights

        downloaded = download_pretrained(model_name)
        load_wedetect_uni_pytorch_weights(model, downloaded, strict=True)
    return model


def _build_wedetect_ref(
    model_name: str,
    *,
    precision: Precision,
    weights: str | None,
) -> WeDetectRef:
    dtype = precision.to_dtype()
    factories = {
        "wedetect_ref_micro": wedetect_ref_micro_config,
        "wedetect_ref_2b": wedetect_ref_2b_config,
        "wedetect_ref_4b": wedetect_ref_4b_config,
    }
    if model_name not in factories:
        msg = f"Unknown WeDetect-Ref model {model_name!r}; choose from {_REF_MODELS}."
        raise ValueError(msg)
    cfg = factories[model_name](dtype=dtype, param_dtype=dtype)
    model = WeDetectRef(cfg, rngs=nnx.Rngs(0))
    if weights is not None:
        from wedetect_jax.weights import load_nnx_safetensors, load_wedetect_ref_weights

        wpath = Path(weights)
        if wpath.is_file() and wpath.suffix.lower() == ".safetensors":
            try:
                load_nnx_safetensors(model, wpath, strict=True)
            except (KeyError, ValueError):
                load_wedetect_ref_weights(model, wpath, strict=True)
        else:
            load_wedetect_ref_weights(model, wpath, strict=True)
    elif model_name != "wedetect_ref_micro":
        from wedetect_jax.weights import download_pretrained, load_wedetect_ref_weights

        downloaded = download_pretrained(model_name)
        load_wedetect_ref_weights(model, downloaded, strict=True)
    return model


def _cmd_detect(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    use_embeddings = args.embeddings is not None
    include_text = not use_embeddings or args.texts is not None
    model = _build_wedetect(
        args.model,
        precision=precision,
        weights=args.weights,
        include_text=include_text,
    )
    tokenizer = (
        XLMRobertaTokenizer.from_pretrained(args.tokenizer) if args.tokenizer is not None else None
    )
    predictor = WeDetectPredictor(
        model,
        tokenizer=tokenizer,
        score_thr=args.score_thr,
        iou_thr=args.iou_thr,
        post_nms_topk=args.max_dets,
        enable_cache=not args.no_cache,
    )

    class_names = _parse_class_names(args.texts)
    text_emb: np.ndarray | None = np.load(args.embeddings) if use_embeddings else None
    if text_emb is None and class_names is None:
        # Synthetic fallback embeddings for smoke testing micro models without a tokenizer.
        if args.model != "wedetect_micro":
            msg = "Provide --texts (with --tokenizer) or --embeddings (.npy) for detection."
            raise ValueError(msg)
        text_emb = np.ones((4, model.config.embed_dims), dtype=np.float32)
        class_names = [f"class_{i}" for i in range(4)]

    if args.reparameterize:
        if text_emb is not None:
            predictor = predictor.reparameterize(text_emb, class_names=class_names)
        elif class_names is not None:
            predictor = predictor.reparameterize(class_names)
        result = predictor.predict(args.image)
    else:
        result = predictor.predict(
            args.image,
            texts=class_names if text_emb is None else None,
            text_embeddings=text_emb,
            class_names=class_names,
        )

    payload = {
        "image": str(args.image),
        "num_detections": int(result.boxes.shape[0]),
        "boxes": result.boxes.tolist(),
        "scores": result.scores.tolist(),
        "labels": result.labels.tolist(),
        "label_names": list(result.label_names),
    }
    if args.output_json is not None:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.draw is not None:
        drawn = draw_detections(
            args.image,
            result.boxes,
            result.scores,
            result.labels,
            class_names=result.class_names,
        )
        draw_path = Path(args.draw)
        draw_path.parent.mkdir(parents=True, exist_ok=True)
        drawn.save(draw_path)

    print(f"Detected {payload['num_detections']} object(s) in {args.image}")
    return 0


def _cmd_propose(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    model = _build_wedetect_uni(args.model, precision=precision, weights=args.weights)
    predictor = WeDetectUniPredictor(
        model,
        score_thr=args.score_thr,
        iou_thr=args.iou_thr,
        keep_top_k=args.keep_top_k,
        enable_cache=not args.no_cache,
    )
    proposals = predictor.extract_proposals(args.image)

    if args.output_npz is not None:
        out_npz = Path(args.output_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_npz,
            boxes=proposals.boxes,
            scores=proposals.scores,
            embeddings=proposals.embeddings,
            scales=proposals.scales,
            biases=proposals.biases,
            anchor_indices=proposals.anchor_indices,
        )
    if args.draw is not None:
        drawn = draw_detections(args.image, proposals.boxes, proposals.scores)
        draw_path = Path(args.draw)
        draw_path.parent.mkdir(parents=True, exist_ok=True)
        drawn.save(draw_path)

    print(f"Extracted {proposals.boxes.shape[0]} proposal(s) from {args.image}")
    return 0


def _cmd_anything(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    model = _build_wedetect_uni(args.model, precision=precision, weights=args.weights)
    vocab_emb = np.load(args.vocab_embeddings)
    vocab_names = _parse_class_names(args.vocab_names)
    predictor = WeDetectAnythingPredictor(
        model,
        vocab_emb,
        class_names=vocab_names,
        proposal_thr=args.proposal_thr,
        iou_thr=args.iou_thr,
        keep_top_k=args.keep_top_k,
        match_thr=args.match_thr,
    )
    result = predictor.predict(args.image)

    payload = {
        "image": str(args.image),
        "num_detections": int(result.boxes.shape[0]),
        "boxes": result.boxes.tolist(),
        "scores": result.scores.tolist(),
        "labels": result.labels.tolist(),
        "label_names": list(result.label_names),
    }
    if args.output_json is not None:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.draw is not None:
        drawn = draw_detections(
            args.image,
            result.boxes,
            result.scores,
            result.labels,
            class_names=result.class_names,
        )
        draw_path = Path(args.draw)
        draw_path.parent.mkdir(parents=True, exist_ok=True)
        drawn.save(draw_path)

    print(f"WeDetect-Anything found {payload['num_detections']} object(s) in {args.image}")
    return 0


def _cmd_refer(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    ref_model = _build_wedetect_ref(
        args.ref_model,
        precision=precision,
        weights=args.ref_weights,
    )
    tokenizer: Any = None
    if args.tokenizer is not None:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))

    if args.proposals_npz is not None:
        prop_data = np.load(args.proposals_npz)
        boxes = np.asarray(prop_data["boxes"], dtype=np.float32)
        prop_scores = (
            np.asarray(prop_data["scores"], dtype=np.float32) if "scores" in prop_data else None
        )
        predictor = WeDetectRefPredictor(ref_model, tokenizer=tokenizer)
        result = predictor.score_proposals(
            args.image,
            args.query,
            boxes,
            proposal_scores=prop_scores,
            score_thr=args.score_thr,
            top_k=args.top_k,
        )
    else:
        uni_model = _build_wedetect_uni(
            args.uni_model,
            precision=Precision.FLOAT32,
            weights=args.uni_weights,
        )
        uni_pred = WeDetectUniPredictor(uni_model)
        predictor = WeDetectRefPredictor(
            ref_model,
            proposal_predictor=uni_pred,
            tokenizer=tokenizer,
        )
        result = predictor.predict(
            args.image,
            args.query,
            proposal_thr=args.proposal_thr,
            max_proposals=args.max_proposals,
            score_thr=args.score_thr,
            top_k=args.top_k,
        )

    payload = {
        "image": str(args.image),
        "query": result.query,
        "num_matches": int(result.boxes.shape[0]),
        "boxes": result.boxes.tolist(),
        "scores": result.scores.tolist(),
    }
    if args.output_json is not None:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.draw is not None:
        drawn = draw_detections(
            args.image,
            result.boxes,
            result.scores,
            class_names=(args.query,),
        )
        draw_path = Path(args.draw)
        draw_path.parent.mkdir(parents=True, exist_ok=True)
        drawn.save(draw_path)

    print(f"WeDetect-Ref matched {payload['num_matches']} region(s) for {args.query!r}")
    return 0


def _cmd_encode_text(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    texts = _parse_class_names(args.texts)
    if not texts:
        msg = "Provide at least one class name via --texts."
        raise ValueError(msg)
    model = _build_wedetect(
        args.model, precision=precision, weights=args.weights, include_text=True
    )
    tokenizer = XLMRobertaTokenizer.from_pretrained(args.tokenizer)
    predictor = WeDetectPredictor(model, tokenizer=tokenizer)
    embeddings = np.asarray(predictor.encode_texts(texts), dtype=np.float32)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, embeddings)
    print(f"Encoded {len(texts)} text prompt(s) -> {out_path} shape={embeddings.shape}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from wedetect_jax.data import (
        CocoDetectionDataSource,
        DetectionAugmentConfig,
        DetectionDatasetConfig,
        SyntheticDetectionDataSource,
        build_detection_iter_dataset,
    )
    from wedetect_jax.training import (
        TrainingConfig,
        WeDetectTrainer,
        WeDetectUniTrainer,
        create_data_parallel_sharding,
        load_training_config,
    )

    train_cfg = (
        load_training_config(args.config)
        if args.config is not None
        else TrainingConfig(num_steps=2)
    )
    if args.steps is not None:
        train_cfg = replace(train_cfg, num_steps=args.steps)
    if args.checkpoint_dir is not None:
        train_cfg = replace(
            train_cfg,
            checkpoint=replace(train_cfg.checkpoint, directory=args.checkpoint_dir),
        )

    precision = train_cfg.precision
    sharding = create_data_parallel_sharding(explicit=not args.no_explicit_sharding)

    img_size = (64, 64) if "micro" in args.model else (640, 640)
    if args.coco_annotations is not None and args.coco_images is not None:
        source: Any = CocoDetectionDataSource(args.coco_images, args.coco_annotations)
    else:
        source = SyntheticDetectionDataSource(
            num_samples=max(4, args.batch_size * 2),
            image_size=img_size,
            num_classes=args.num_classes,
        )

    ds_cfg = DetectionDatasetConfig(
        batch_size=args.batch_size,
        num_epochs=None,
        seed=train_cfg.seed,
        augment=DetectionAugmentConfig(image_size=img_size),
    )
    train_iter = iter(build_detection_iter_dataset(ds_cfg, source=source))

    if args.model in _UNI_MODELS:
        uni_model = _build_wedetect_uni(args.model, precision=precision, weights=args.weights)
        uni_trainer = WeDetectUniTrainer(uni_model, train_cfg, sharding=sharding)
        res_uni = uni_trainer.train(train_iter, trace_dir=args.trace_dir)
        print(f"WeDetect-Uni training finished at step {res_uni.final_step}")
    else:
        det_model = _build_wedetect(
            args.model,
            precision=precision,
            weights=args.weights,
            include_text=False,
        )
        txt_emb = jax.random.normal(
            jax.random.key(train_cfg.seed),
            (args.num_classes, det_model.config.embed_dims),
            dtype=precision.to_dtype(),
        )
        trainer = WeDetectTrainer(det_model, train_cfg, sharding=sharding)
        res = trainer.train(train_iter, text_embeddings=txt_emb, trace_dir=args.trace_dir)
        print(f"WeDetect training finished at step {res.final_step}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from wedetect_jax.data import (
        CocoDetectionDataSource,
        DetectionAugmentConfig,
        DetectionDatasetConfig,
        SyntheticDetectionDataSource,
        build_detection_iter_dataset,
    )
    from wedetect_jax.training import TrainingConfig, WeDetectTrainer, create_data_parallel_sharding

    precision = Precision(args.precision)
    model = _build_wedetect(
        args.model,
        precision=precision,
        weights=args.weights,
        include_text=False,
    )
    img_size = model.config.img_size
    if args.coco_annotations is not None and args.coco_images is not None:
        source: Any = CocoDetectionDataSource(args.coco_images, args.coco_annotations)
    else:
        source = SyntheticDetectionDataSource(
            num_samples=max(2, args.batch_size * args.max_batches),
            image_size=img_size,
            num_classes=args.num_classes,
        )

    ds_cfg = DetectionDatasetConfig(
        batch_size=args.batch_size,
        num_epochs=1,
        shuffle=False,
        augment=DetectionAugmentConfig(image_size=img_size),
    )
    val_iter = build_detection_iter_dataset(ds_cfg, source=source)
    txt_emb = (
        jnp.asarray(np.load(args.embeddings), dtype=precision.to_dtype())
        if args.embeddings is not None
        else jax.random.normal(
            jax.random.key(0),
            (args.num_classes, model.config.embed_dims),
            dtype=precision.to_dtype(),
        )
    )
    trainer = WeDetectTrainer(
        model,
        TrainingConfig(precision=precision, ema_enabled=False),
        sharding=create_data_parallel_sharding(),
    )
    metrics = trainer.evaluate(val_iter, text_embeddings=txt_emb, max_batches=args.max_batches)
    print(f"Eval metrics: {json.dumps(metrics, indent=2)}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    dtype = precision.to_dtype()
    mode = ExportMode(args.mode)
    class_names = _parse_class_names(args.class_names)

    model: nnx.Module
    if mode is ExportMode.WEDETECT_UNI:
        model = _build_wedetect_uni(args.model, precision=precision, weights=args.weights)
    else:
        need_text = mode is ExportMode.WEDETECT_TEXT
        det = _build_wedetect(
            args.model,
            precision=precision,
            weights=args.weights,
            include_text=need_text,
        )
        if mode is ExportMode.WEDETECT_REPARAM:
            if args.embeddings is not None:
                emb = jnp.asarray(np.load(args.embeddings), dtype=jnp.float32)
            else:
                emb = jax.random.normal(
                    jax.random.key(0),
                    (args.num_classes, det.config.embed_dims),
                    dtype=jnp.float32,
                )
            model = det.reparameterize(emb)
        else:
            model = det

    platforms = tuple(p.strip() for p in args.platforms.split(",") if p.strip())

    if args.format == "stablehlo":
        opt = True if args.optimize is None else bool(args.optimize)
        exported = export_stablehlo(
            model,
            mode=mode,
            height=args.height,
            width=args.width,
            batch_size=args.batch_size,
            num_classes=args.num_classes,
            seq_len=args.seq_len,
            dtype=dtype,
            platforms=platforms,
            optimize=opt,
        )
        out_path = Path(args.output)
        mlir_path = out_path.with_suffix(".mlirbc") if args.emit_mlirbc else None
        dest = save_stablehlo(exported, out_path, mlirbc_path=mlir_path)
        print(f"Exported StableHLO ({mode.value}, {dest.stat().st_size} bytes) -> {dest}")
    elif args.format == "orbax":
        opt = False if args.optimize is None else bool(args.optimize)
        meta_orbax = export_orbax_serving_bundle(
            model,
            args.output,
            mode=mode,
            height=args.height,
            width=args.width,
            batch_size=args.batch_size,
            num_classes=args.num_classes,
            seq_len=args.seq_len,
            dtype=dtype,
            platforms=platforms,
            model_name=args.model,
            class_names=class_names,
            optimize=opt,
            emit_mlirbc=args.emit_mlirbc,
        )
        print(
            f"Exported Orbax bundle ({meta_orbax.mode.value}, "
            f"weights={meta_orbax.num_weight_tensors} tensors) -> {args.output}"
        )
    else:
        opt = True if args.optimize is None else bool(args.optimize)
        meta_pjrt = export_pjrt_bundle(
            model,
            args.output,
            mode=mode,
            height=args.height,
            width=args.width,
            batch_size=args.batch_size,
            num_classes=args.num_classes,
            seq_len=args.seq_len,
            dtype=dtype,
            model_name=args.model,
            class_names=class_names,
            optimize=opt,
            emit_mlirbc=args.emit_mlirbc,
        )
        print(
            f"Exported PJRT bundle ({meta_pjrt.mode.value}, const_args={meta_pjrt.const_args}, "
            f"stripped_header={meta_pjrt.stripped_ifrt_header_bytes}B) -> {args.output}"
        )
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    precision = Precision(args.precision)
    dtype = precision.to_dtype()
    scheme = QuantScheme(args.scheme)
    execution = QuantExecution(args.execution)
    recipe = (
        QuantRecipe.wedetect_safe(scheme=scheme, execution=execution)
        if args.exclude_sensitive
        else QuantRecipe(
            scheme=scheme,
            execution=execution,
            act_calibration_method=None if scheme is QuantScheme.INT8 else "absmax",
        )
    )

    sample_text: jax.Array | None = None
    model: nnx.Module
    if args.model in _UNI_MODELS:
        model = _build_wedetect_uni(args.model, precision=precision, weights=args.weights)
        default_h, default_w = model.config.img_size
    else:
        det = _build_wedetect(
            args.model,
            precision=precision,
            weights=args.weights,
            include_text=False,
        )
        default_h, default_w = det.config.img_size
        sample_text = jax.random.normal(
            jax.random.key(1),
            (args.num_classes, det.config.embed_dims),
            dtype=dtype,
        )
        model = det.reparameterize(sample_text) if args.reparameterize else det
        if args.reparameterize:
            sample_text = None

    h = default_h if args.height is None else args.height
    w = default_w if args.width is None else args.width

    cal_inputs: list[jax.Array] = []
    if args.calibration_dir is not None:
        cal_dir = Path(args.calibration_dir)
        img_paths = [cal_dir] if cal_dir.is_file() else sorted(cal_dir.iterdir())
        for path in img_paths[: args.calibration_samples]:
            if path.is_file():
                lb = letterbox_image(path, target_size=(h, w))
                cal_inputs.append(jnp.asarray(lb.image, dtype=dtype))
    if not cal_inputs:
        cal_inputs = [jax.random.uniform(jax.random.key(0), (1, h, w, 3), dtype=dtype)]

    q_model = quantize_model(
        model,
        recipe,
        cal_inputs[0],
        sample_text_embeddings=sample_text,
        calibration_inputs=cal_inputs,
    )
    print(
        f"Quantized {args.model} (scheme={scheme.value}, execution={execution.value}, "
        f"calibration_samples={len(cal_inputs)})"
    )
    if args.eval_quality:
        report = evaluate_quantization_quality(
            model,
            q_model,
            cal_inputs,
            text_embeddings=sample_text,
        )
        print(
            f"Quality ({report.num_samples} sample(s)): "
            f"score_mae={report.score_mae:.6f}, bbox_mae={report.bbox_mae:.6f}"
        )
    if args.benchmark:
        base_res = benchmark_model(
            model, cal_inputs[0], text_embeddings=sample_text, warmup=args.warmup, runs=args.runs
        )
        q_res = benchmark_model(
            q_model, cal_inputs[0], text_embeddings=sample_text, warmup=args.warmup, runs=args.runs
        )
        print(
            f"Baseline:  {base_res.mean_ms:.2f} ms ({base_res.throughput_fps:.2f} FPS)\n"
            f"Quantized: {q_res.mean_ms:.2f} ms ({q_res.throughput_fps:.2f} FPS)"
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if not args.no_cache:
        enable_compilation_cache()
    precision = Precision(args.precision)
    dtype = precision.to_dtype()

    txt_emb: jax.Array | None = None
    model: nnx.Module
    if args.model in _UNI_MODELS:
        model = _build_wedetect_uni(args.model, precision=precision, weights=args.weights)
        default_h, default_w = model.config.img_size
    else:
        det = _build_wedetect(
            args.model,
            precision=precision,
            weights=args.weights,
            include_text=False,
        )
        default_h, default_w = det.config.img_size
        txt_emb = jax.random.normal(
            jax.random.key(0),
            (args.num_classes, det.config.embed_dims),
            dtype=dtype,
        )
        if args.reparameterize:
            model = det.reparameterize(txt_emb)
            txt_emb = None
        else:
            model = det

    h = default_h if args.height is None else args.height
    w = default_w if args.width is None else args.width
    sample = jax.random.uniform(jax.random.key(0), (args.batch_size, h, w, 3), dtype=dtype)

    if args.optimize:
        from wedetect_jax.models import optimize_for_inference

        model = optimize_for_inference(model)

    from wedetect_jax.kernels import use_kernel_backend

    with use_kernel_backend(args.kernel_backend):
        if args.trace_dir is not None:
            with trace_to(args.trace_dir):
                res = benchmark_model(
                    model,
                    sample,
                    text_embeddings=txt_emb,
                    warmup=args.warmup,
                    runs=args.runs,
                )
        else:
            res = benchmark_model(
                model,
                sample,
                text_embeddings=txt_emb,
                warmup=args.warmup,
                runs=args.runs,
            )

    print(
        f"Benchmark {args.model} ({res.device}): mean={res.mean_ms:.2f} ms, "
        f"median={res.median_ms:.2f} ms, p95={res.p95_ms:.2f} ms, "
        f"throughput={res.throughput_fps:.2f} FPS"
    )
    return 0


def _cmd_convert_weights(args: argparse.Namespace) -> int:
    from wedetect_jax.weights import save_nnx_safetensors

    precision = Precision(args.precision)
    model: nnx.Module
    if args.model in _UNI_MODELS:
        model = _build_wedetect_uni(args.model, precision=precision, weights=args.input)
    elif args.model in _REF_MODELS:
        model = _build_wedetect_ref(args.model, precision=precision, weights=args.input)
    else:
        model = _build_wedetect(
            args.model,
            precision=precision,
            weights=args.input,
            include_text=True,
        )

    saved = save_nnx_safetensors(model, args.output)
    print(f"Converted {args.model} weights ({saved.stat().st_size} bytes) -> {saved}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``wedetect-jax`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="wedetect-jax",
        description="WeDetect-JAX open-vocabulary detection, proposal, REC, and export CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. detect
    det = subparsers.add_parser("detect", help="Run open-vocabulary or closed-set WeDetect.")
    det.add_argument("image", type=str, help="Input image file path.")
    det.add_argument("--model", default="wedetect_base", choices=_DETECTOR_MODELS)
    det.add_argument("--weights", default=None, type=str)
    det.add_argument("--tokenizer", default=None, type=str)
    det.add_argument("--texts", default=None, type=str, help="Comma-separated prompts or file.")
    det.add_argument("--embeddings", default=None, type=str, help="Precomputed .npy embeddings.")
    det.add_argument("--reparameterize", action="store_true")
    det.add_argument("--score-thr", default=0.05, type=float)
    det.add_argument("--iou-thr", default=0.7, type=float)
    det.add_argument("--max-dets", default=300, type=_parse_positive_int)
    det.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    det.add_argument("--output-json", default=None, type=str)
    det.add_argument("--draw", default=None, type=str)
    det.add_argument("--no-cache", action="store_true")
    det.set_defaults(handler=_cmd_detect)

    # 2. propose
    prop = subparsers.add_parser("propose", help="Extract class-agnostic proposals (WeDetect-Uni).")
    prop.add_argument("image", type=str, help="Input image file path.")
    prop.add_argument("--model", default="wedetect_base_uni", choices=_UNI_MODELS)
    prop.add_argument("--weights", default=None, type=str)
    prop.add_argument("--score-thr", default=0.1, type=float)
    prop.add_argument("--iou-thr", default=0.7, type=float)
    prop.add_argument("--keep-top-k", default=100, type=_parse_positive_int)
    prop.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    prop.add_argument("--output-npz", default=None, type=str)
    prop.add_argument("--draw", default=None, type=str)
    prop.add_argument("--no-cache", action="store_true")
    prop.set_defaults(handler=_cmd_propose)

    # 3. anything
    any_p = subparsers.add_parser("anything", help="Run prompt-free WeDetect-Anything detection.")
    any_p.add_argument("image", type=str, help="Input image file path.")
    any_p.add_argument("--vocab-embeddings", required=True, type=str, help="Path to .npy bank.")
    any_p.add_argument("--vocab-names", default=None, type=str, help="Optional class names file.")
    any_p.add_argument("--model", default="wedetect_base_uni", choices=_UNI_MODELS)
    any_p.add_argument("--weights", default=None, type=str)
    any_p.add_argument("--proposal-thr", default=0.1, type=float)
    any_p.add_argument("--iou-thr", default=0.7, type=float)
    any_p.add_argument("--keep-top-k", default=100, type=_parse_positive_int)
    any_p.add_argument("--match-thr", default=0.4, type=float)
    any_p.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    any_p.add_argument("--output-json", default=None, type=str)
    any_p.add_argument("--draw", default=None, type=str)
    any_p.set_defaults(handler=_cmd_anything)

    # 4. refer
    ref_p = subparsers.add_parser("refer", help="Run WeDetect-Ref referring comprehension.")
    ref_p.add_argument("image", type=str, help="Input image file path.")
    ref_p.add_argument("--query", required=True, type=str, help="Referring expression query.")
    ref_p.add_argument("--ref-model", default="wedetect_ref_2b", choices=_REF_MODELS)
    ref_p.add_argument("--ref-weights", default=None, type=str)
    ref_p.add_argument("--uni-model", default="wedetect_base_uni", choices=_UNI_MODELS)
    ref_p.add_argument("--uni-weights", default=None, type=str)
    ref_p.add_argument("--proposals-npz", default=None, type=str)
    ref_p.add_argument("--tokenizer", default=None, type=str)
    ref_p.add_argument("--proposal-thr", default=0.1, type=float)
    ref_p.add_argument("--max-proposals", default=100, type=_parse_positive_int)
    ref_p.add_argument("--score-thr", default=0.3, type=float)
    ref_p.add_argument("--top-k", default=None, type=_parse_positive_int)
    ref_p.add_argument("--precision", default=Precision.BFLOAT16.value, choices=_PRECISION_CHOICES)
    ref_p.add_argument("--output-json", default=None, type=str)
    ref_p.add_argument("--draw", default=None, type=str)
    ref_p.set_defaults(handler=_cmd_refer)

    # 5. encode-text
    enc = subparsers.add_parser("encode-text", help="Encode class prompts into .npy embeddings.")
    enc.add_argument("--texts", required=True, type=str, help="Comma-separated prompts or file.")
    enc.add_argument("--tokenizer", required=True, type=str, help="XLM-RoBERTa tokenizer path.")
    enc.add_argument("-o", "--output", required=True, type=str, help="Output .npy path.")
    enc.add_argument("--model", default="wedetect_base", choices=_DETECTOR_MODELS)
    enc.add_argument("--weights", default=None, type=str)
    enc.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    enc.set_defaults(handler=_cmd_encode_text)

    # 6. train
    trn = subparsers.add_parser("train", help="Launch WeDetect / WeDetect-Uni training.")
    trn.add_argument("--config", default=None, type=str, help="Optional YAML training config.")
    trn.add_argument("--model", default="wedetect_micro", choices=(*_DETECTOR_MODELS, *_UNI_MODELS))
    trn.add_argument("--weights", default=None, type=str)
    trn.add_argument("--coco-annotations", default=None, type=str)
    trn.add_argument("--coco-images", default=None, type=str)
    trn.add_argument("--batch-size", default=2, type=_parse_positive_int)
    trn.add_argument("--num-classes", default=8, type=_parse_positive_int)
    trn.add_argument("--steps", default=None, type=_parse_positive_int)
    trn.add_argument("--checkpoint-dir", default=None, type=str)
    trn.add_argument("--trace-dir", default=None, type=str)
    trn.add_argument("--no-explicit-sharding", action="store_true")
    trn.set_defaults(handler=_cmd_train)

    # 7. eval
    evl = subparsers.add_parser("eval", help="Evaluate WeDetect on COCO or synthetic validation.")
    evl.add_argument("--model", default="wedetect_micro", choices=_DETECTOR_MODELS)
    evl.add_argument("--weights", default=None, type=str)
    evl.add_argument("--embeddings", default=None, type=str)
    evl.add_argument("--coco-annotations", default=None, type=str)
    evl.add_argument("--coco-images", default=None, type=str)
    evl.add_argument("--batch-size", default=2, type=_parse_positive_int)
    evl.add_argument("--num-classes", default=8, type=_parse_positive_int)
    evl.add_argument("--max-batches", default=2, type=_parse_positive_int)
    evl.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    evl.set_defaults(handler=_cmd_eval)

    # 8. export
    exp = subparsers.add_parser(
        "export",
        help="Export WeDetect to StableHLO, Orbax serving bundle, or raw PJRT AOT bundle.",
    )
    exp.add_argument(
        "--model",
        default="wedetect_base",
        choices=(*_DETECTOR_MODELS, *_UNI_MODELS),
    )
    exp.add_argument("--weights", default=None, type=str)
    exp.add_argument("--mode", default=ExportMode.WEDETECT_REPARAM.value, choices=_EXPORT_MODES)
    exp.add_argument("--format", default="pjrt", choices=("stablehlo", "orbax", "pjrt"))
    exp.add_argument("-o", "--output", required=True, type=str)
    exp.add_argument("--height", default=None, type=_parse_positive_int)
    exp.add_argument("--width", default=None, type=_parse_positive_int)
    exp.add_argument("--batch-size", default=1, type=_parse_positive_int)
    exp.add_argument("--num-classes", default=80, type=_parse_positive_int)
    exp.add_argument("--seq-len", default=32, type=_parse_positive_int)
    exp.add_argument("--embeddings", default=None, type=str)
    exp.add_argument("--class-names", default=None, type=str)
    exp.add_argument("--platforms", default=_DEFAULT_PLATFORMS, type=str)
    exp.add_argument(
        "--optimize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Apply portable algebraic inference optimizations (default on for stablehlo/pjrt).",
    )
    exp.add_argument("--emit-mlirbc", action="store_true")
    exp.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    exp.set_defaults(handler=_cmd_export)

    # 9. quantize
    qtz = subparsers.add_parser("quantize", help="Quantize WeDetect via Qwix PTQ and evaluate.")
    qtz.add_argument(
        "--model",
        default="wedetect_base",
        choices=(*_DETECTOR_MODELS, *_UNI_MODELS),
    )
    qtz.add_argument("--weights", default=None, type=str)
    qtz.add_argument("--scheme", default=QuantScheme.W8A8.value, choices=_SCHEME_CHOICES)
    qtz.add_argument("--execution", default=QuantExecution.AUTO.value, choices=_EXECUTION_CHOICES)
    qtz.add_argument("--height", default=None, type=_parse_positive_int)
    qtz.add_argument("--width", default=None, type=_parse_positive_int)
    qtz.add_argument("--num-classes", default=8, type=_parse_positive_int)
    qtz.add_argument("--reparameterize", action="store_true")
    qtz.add_argument("--exclude-sensitive", action=argparse.BooleanOptionalAction, default=True)
    qtz.add_argument("--calibration-dir", default=None, type=str)
    qtz.add_argument("--calibration-samples", default=8, type=_parse_positive_int)
    qtz.add_argument("--eval-quality", action="store_true")
    qtz.add_argument("--benchmark", action="store_true")
    qtz.add_argument("--warmup", default=2, type=_parse_positive_int)
    qtz.add_argument("--runs", default=5, type=_parse_positive_int)
    qtz.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    qtz.set_defaults(handler=_cmd_quantize)

    # 10. benchmark
    bmk = subparsers.add_parser("benchmark", help="Benchmark JIT-compiled WeDetect latency/FPS.")
    bmk.add_argument(
        "--model",
        default="wedetect_base",
        choices=(*_DETECTOR_MODELS, *_UNI_MODELS),
    )
    bmk.add_argument("--weights", default=None, type=str)
    bmk.add_argument("--height", default=None, type=_parse_positive_int)
    bmk.add_argument("--width", default=None, type=_parse_positive_int)
    bmk.add_argument("--batch-size", default=1, type=_parse_positive_int)
    bmk.add_argument("--num-classes", default=8, type=_parse_positive_int)
    bmk.add_argument("--reparameterize", action="store_true")
    bmk.add_argument(
        "--optimize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply portable algebraic inference graph optimizations before benchmarking.",
    )
    bmk.add_argument(
        "--kernel-backend",
        default="portable",
        choices=("portable", "gpu_custom"),
        help="Kernel backend ('portable' standard XLA or opt-in 'gpu_custom' CUDA FFI).",
    )
    bmk.add_argument("--warmup", default=2, type=_parse_positive_int)
    bmk.add_argument("--runs", default=5, type=_parse_positive_int)
    bmk.add_argument("--trace-dir", default=None, type=str)
    bmk.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    bmk.add_argument("--no-cache", action="store_true")
    bmk.set_defaults(handler=_cmd_benchmark)

    # 11. convert-weights
    cnv = subparsers.add_parser(
        "convert-weights",
        help="Convert upstream PyTorch/HF checkpoints into native Flax NNX safetensors.",
    )
    cnv.add_argument("--model", required=True, choices=_ALL_MODELS)
    cnv.add_argument("-i", "--input", required=True, type=str, help="Source .pth or HF directory.")
    cnv.add_argument("-o", "--output", required=True, type=str, help="Destination .safetensors.")
    cnv.add_argument("--precision", default=Precision.FLOAT32.value, choices=_PRECISION_CHOICES)
    cnv.set_defaults(handler=_cmd_convert_weights)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``wedetect-jax`` command-line interface."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = args.handler
    return int(handler(args))


if __name__ == "__main__":
    sys.exit(main())
