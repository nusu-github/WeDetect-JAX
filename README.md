# WeDetect-JAX

Fast open-vocabulary object detection, universal proposal generation, historical object retrieval, prompt-free detection, and referring expression comprehension (**WeDetect**, **WeDetect-Uni**, **WeDetect-Anything**, and **WeDetect-Ref**) implemented natively on the **JAX AI Stack** (`JAX`, `Flax NNX`, `Optax`, `Orbax Checkpoint v1`, `Grain`, and `Qwix`) with a zero-Python Rust PJRT deployment runtime.

## Architecture & Stack

- **JAX + XLA (Shardy)**: Pure-array NHWC execution (`[B, H, W, C]`), JIT compilation, buffer donation, `AxisType.Explicit` SPMD data parallelism (`jax.make_mesh` + `jax.sharding.auto_axes`), typed PRNG keys (`jax.random.key`), and XProf tracing.
- **Flax NNX (`flax.nnx`)**: Explicit-state modules covering the entire WeDetect family:
  - **WeDetect (`Tiny` / `Base` / `Large`)**: Dual-tower `ConvNeXt` + `CSPRepBiFPANNeck` + decoupled `YOLOWorldHeadModule` (`BNContrastiveHead` / `ContrastiveHead` / fused `RepBNContrastiveHead`) paired with `XLMRobertaLanguageBackbone` (`xlm-roberta-base` / `xlm-roberta-large`) and pure-Python `XLMRobertaTokenizer`.
  - **WeDetect-Uni (`Base-Uni` / `Large-Uni`)**: Class-agnostic proposal generator and retrieval encoder with learnable objectness prompt bank (`[256, 768]`) and aligned BN-normalized `768`-d region embeddings.
  - **WeDetect-Anything**: Prompt-free detector matching `WeDetect-Uni` proposals against pre-encoded open-world vocabularies (e.g. `prompt_free.npy`, `[4585, 768]`).
  - **WeDetect-Ref (`2B` / `4B`)**: Full `Qwen3-VL` vision transformer (`DeepStack` multi-scale upsampling + pure-JAX `roi_align` + 2D/4D sinusoidal positional embeddings) and `Qwen3-VL` LLM (`3D M-RoPE`) with single-pass parallel proposal classification (`out_proj`) and autoregressive grounding (`WeDetectRefGrounding`).
- **Weights**: Zero-`torch` restricted `.pth` unpickler and `safetensors` loader supporting single-file and sharded HuggingFace checkpoints with NCHW-to-NHWC conversion, strict key validation (`WeightLoadReport`), and atomic Hub downloads.
- **Optax + Orbax v1 + Grain**: `BatchTaskAlignedAssigner` (CIoU/IoU), CIoU + DFL + BCE + sigmoid focal losses, AdamW with per-module LR multipliers (`0.01x` text, `0.1x` ViT, `10x` `out_proj`), `optax.MultiSteps` gradient accumulation, pure EMA, deterministic checkpointable Grain data pipelines (`CocoDetectionDataSource`, `ReferringDataSource`, Mosaic/MixUp/Affine/HSV/Letterbox), and atomic asynchronous Orbax v1 composite checkpointing (`GrainIteratorCheckpointable`).
- **Qwix & Python-Less Export**: Non-intrusive PTQ/QAT (`int8`, `fp8`, `w8a8`, `w4a8`) with sensitive-layer exclusions (`QuantRecipe.wedetect_safe`), multi-platform StableHLO FlatBuffers + VHLO bytecode (`--format stablehlo`), stateless StableHLO + Orbax v1 TensorStore serving bundles (`--format orbax`), and self-contained raw PJRT AOT bundles (`--format pjrt`, `const_args == 0`) consumed directly by `native/wedetect-pjrt-rs`.

## Package Layout

| Module / Path | Canonical Scope |
|---|---|
| `wedetect_jax.types` | Domain tensor type aliases (`ImageNHWC`, `BoxesXYXY`, `Scores`, `Embeddings`, `TokenIds`) and `Precision` enum |
| `wedetect_jax.backbones` | Flax NNX `ConvNeXt` (`tiny`/`base`/`large`/`micro`), `XLMRobertaModel`, `XLMRobertaLanguageBackbone`, and `XLMRobertaTokenizer` |
| `wedetect_jax.models` | `CSPRepBiFPANNeck`, `YOLOWorldHeadModule`, `BNContrastiveHead`/`RepBNContrastiveHead`, `WeDetect`, `WeDetectUni`, `WeDetectAnything`, and portable `optimize_for_inference` / `fold_batch_norm` |
| `wedetect_jax.kernels` | Opt-in NVIDIA CUDA FFI runtime kernels (`KernelBackend.GPU_CUSTOM`, `use_gpu_kernels`), strictly isolated from portable StableHLO/Orbax/PJRT exports |
| `wedetect_jax.ref` | `Qwen3VLVisionModel` (`DeepStack`), pure-JAX `roi_align`, `Qwen3VLTextModel` (3D M-RoPE), `WeDetectRef`, `WeDetectRefGrounding`, and `smart_resize` |
| `wedetect_jax.weights` | Zero-`torch` restricted `.pth` & `safetensors` I/O, NCHW-to-NHWC converters, `PRETRAINED_MODELS` registry, and atomic Hub downloader |
| `wedetect_jax.losses` | `batch_task_aligned_assign`, `ciou_loss`, `dfl_loss`, `wedetect_detection_loss`, `sigmoid_focal_loss`, and COCO AP / AR / retrieval / REC metrics |
| `wedetect_jax.data` | Grain `CocoDetectionDataSource` / `ReferringDataSource`, deterministic Mosaic/MixUp/Affine/HSV/Letterbox transforms, and `GrainIteratorCheckpointable` |
| `wedetect_jax.training` | Typed YAML configs, `DataParallelMesh` (`AxisType.Explicit`), pure EMA, Orbax v1 `TrainingCheckpointer`, donated JIT steps, and trainers |
| `wedetect_jax.inference` | Letterbox preprocessing, class-aware/proposal NMS, visualization, and `WeDetect{,Uni,Anything,Ref}Predictor` |
| `wedetect_jax.quantize` | Qwix PTQ/QAT recipes & quality evaluation, StableHLO/Orbax/PJRT export (`ExportMode`), compilation cache, benchmarking, and XProf `trace_to` |
| `wedetect_jax.cli` | `wedetect-jax` CLI entry point (11 subcommands for inference, training, evaluation, conversion, quantization, and export) |
| `native/wedetect-pjrt-rs` | Zero-Python Rust 2024 CLI (`wedetect-pjrt`) executing `wedetect_pjrt_v1` bundles directly via the OpenXLA PJRT C API |

## Supported Pretrained Models

All 7 official HuggingFace checkpoints are registered in `wedetect_jax.weights.PRETRAINED_MODELS` and load directly into Flax NNX without PyTorch:

| Registry Name | HuggingFace Repo | Checkpoint File(s) | Family / Backbone | Default Resolution |
|---|---|---|---|---|
| `wedetect_tiny` | `fushh7/WeDetect` | `wedetect_tiny.pth` | WeDetect (`ConvNeXt-Tiny` + `XLM-R-Base`) | `640x640` |
| `wedetect_base` | `fushh7/WeDetect` | `wedetect_base.pth` | WeDetect (`ConvNeXt-Base` + `XLM-R-Base`) | `640x640` |
| `wedetect_large` | `fushh7/WeDetect` | `wedetect_large.pth` | WeDetect (`ConvNeXt-Large` + `XLM-R-Large`) | `1280x1280` |
| `wedetect_base_uni` | `fushh7/WeDetect` | `wedetect_base_uni.pth` | WeDetect-Uni (`ConvNeXt-Base`, 256 prompts) | `640x640` |
| `wedetect_large_uni` | `fushh7/WeDetect` | `wedetect_large_uni.pth` | WeDetect-Uni (`ConvNeXt-Large`, 256 prompts) | `1280x1280` |
| `wedetect_ref_2b` | `fushh7/WeDetect-Ref-2B` | Sharded `safetensors` | WeDetect-Ref (`Qwen3-VL-2B` + DeepStack RoI) | Dynamic (`smart_resize`) |
| `wedetect_ref_4b` | `fushh7/WeDetect-Ref-4B` | Sharded `safetensors` | WeDetect-Ref (`Qwen3-VL-4B` + DeepStack RoI) | Dynamic (`smart_resize`) |

Downloaded checkpoints are cached atomically under `$WEDETECT_JAX_CACHE_DIR` (default `~/.cache/wedetect_jax`). Set `HF_TOKEN` if authenticating against HuggingFace Hub.

## Installation

Select the JAX hardware backend extra matching your accelerator (`cpu`, `cuda12`, `cuda13`, or `tpu`):

```bash
# CPU-only (CI, macOS, or non-GPU hosts)
uv sync --extra cpu --group dev

# NVIDIA GPU (CUDA 12)
uv sync --extra cuda12 --group dev

# NVIDIA GPU (CUDA 13)
uv sync --extra cuda13 --group dev

# Google Cloud TPU
uv sync --extra tpu --group dev

# Optional: include CPU PyTorch/torchvision/transformers/timm for upstream numerical parity tests
uv sync --extra cpu --group dev --group reference
```

On GPUs with limited VRAM, disable JAX upfront memory preallocation:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## Python Quickstart

### Open-Vocabulary & Reparameterized Fixed-Vocabulary Detection

```python
from wedetect_jax.inference import WeDetectPredictor, draw_detections
from wedetect_jax.types import Precision

predictor = WeDetectPredictor.from_pretrained(
    "wedetect_base",
    tokenizer_path="path/to/xlm-roberta-base",
    precision=Precision.FLOAT32,
)

# 1. Dynamic open-vocabulary detection (Chinese or English prompts)
ov_result = predictor.predict("photo.jpg", texts=["person", "car", "dog"])
draw_detections("photo.jpg", ov_result.boxes, ov_result.scores, ov_result.labels, class_names=ov_result.class_names).save("ov.png")

# 2. Reparameterize fixed vocabulary into 1x1 conv heads (zero text-tower overhead)
fixed_predictor = predictor.reparameterize(["person", "car", "dog"])
fast_result = fixed_predictor.predict("photo.jpg")
```

### WeDetect-Uni Proposals & Historical Object Retrieval

```python
import numpy as np

from wedetect_jax.inference import WeDetectUniPredictor
from wedetect_jax.types import Precision

uni = WeDetectUniPredictor.from_pretrained("wedetect_base_uni", precision=Precision.FLOAT32)
proposals = uni.extract_proposals("photo.jpg", score_thr=0.1, iou_thr=0.7, keep_top_k=100)

# Offline historical object retrieval against new text queries without re-running the vision tower
query_embeddings = np.load("query_embeddings.npy")  # [K, 768] L2-normalized float32
matched = WeDetectUniPredictor.score_historical_proposals(
    proposals, query_embeddings, class_names=["person", "bicycle"], match_thr=0.4
)
image_scores = WeDetectUniPredictor.compute_retrieval_scores(proposals, query_embeddings)
```

### WeDetect-Anything Prompt-Free Detection

```python
from wedetect_jax.inference import WeDetectAnythingPredictor

anything = WeDetectAnythingPredictor.from_pretrained(
    "prompt_free.npy",          # [4585, 768] L2-normalized vocabulary embeddings
    class_names=vocab_names,    # 4,585 category labels
    model_name="wedetect_base_uni",
    match_thr=0.4,
)
result = anything.predict("photo.jpg")
```

### WeDetect-Ref Referring Expression Comprehension

```python
from wedetect_jax.inference import WeDetectRefPredictor
from wedetect_jax.types import Precision

ref_predictor = WeDetectRefPredictor.from_pretrained(
    "wedetect_ref_2b",
    uni_model_name="wedetect_base_uni",
    precision=Precision.BFLOAT16,
)
result = ref_predictor.predict(
    "photo.jpg",
    query="the person standing on the left",
    score_thr=0.3,
    top_k=5,
)
```

### Training with Explicit Sharding, Grain & Orbax v1

```python
import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.data import (
    CocoDetectionDataSource,
    DetectionAugmentConfig,
    DetectionDatasetConfig,
    build_detection_iter_dataset,
)
from wedetect_jax.models import WeDetect, wedetect_base_config
from wedetect_jax.training import (
    CheckpointConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    WeDetectTrainer,
    create_data_parallel_sharding,
)
from wedetect_jax.types import Precision

model_cfg = wedetect_base_config(include_text=False, dtype=jnp.dtype(jnp.bfloat16))
model = WeDetect(model_cfg, rngs=nnx.Rngs(0))

source = CocoDetectionDataSource("coco/train2017", "coco/annotations/instances_train2017.json")
ds_cfg = DetectionDatasetConfig(
    batch_size=8,
    num_epochs=None,
    shard_by_process=True,
    augment=DetectionAugmentConfig(image_size=(640, 640)),
)
train_iter = iter(build_detection_iter_dataset(ds_cfg, source=source))

train_cfg = TrainingConfig(
    num_steps=1000,
    precision=Precision.BFLOAT16,
    optimizer=OptimizerConfig(lr=2e-5, weight_decay=0.05, grad_accum_steps=4),
    scheduler=SchedulerConfig(warmup_steps=100),
    checkpoint=CheckpointConfig(directory="runs/wedetect/ckpts", save_interval_steps=200),
)
sharding = create_data_parallel_sharding(explicit=True)
trainer = WeDetectTrainer(model, train_cfg, sharding=sharding)
result = trainer.train(train_iter, text_embeddings=class_embeddings, trace_dir="runs/wedetect/trace")
```

### Qwix Quantization with Sensitive-Layer Exclusions

```python
import jax
import jax.numpy as jnp
from flax import nnx

from wedetect_jax.models import WeDetectUni, wedetect_base_uni_config
from wedetect_jax.quantize import (
    QuantExecution,
    QuantRecipe,
    QuantScheme,
    evaluate_quantization_quality,
    quantize_model,
)
from wedetect_jax.weights import download_pretrained, load_wedetect_uni_pytorch_weights

model = WeDetectUni(wedetect_base_uni_config(), rngs=nnx.Rngs(0))
load_wedetect_uni_pytorch_weights(model, download_pretrained("wedetect_base_uni"))

sample = jax.random.uniform(jax.random.key(0), (1, 640, 640, 3), dtype=jnp.float32)
recipe = QuantRecipe.wedetect_safe(scheme=QuantScheme.W8A8, execution=QuantExecution.AUTO)
q_model = quantize_model(model, recipe, sample, calibration_inputs=[sample])
report = evaluate_quantization_quality(model, q_model, [sample])
print(f"score_mae={report.score_mae:.6f}, bbox_mae={report.bbox_mae:.6f}")
```

## Python-Less Inference & Native Rust PJRT Runtime

`wedetect-jax export` supports all four export modes (`wedetect_reparam`, `wedetect_ov`, `wedetect_uni`, `wedetect_text`) across three Python-less deployment formats:

1. **Multi-platform StableHLO (`--format stablehlo`)**: Closed-over FlatBuffers (`model.stablehlo`, weights embedded as HLO constants) plus optional raw VHLO bytecode (`--emit-mlirbc`) targeting `cpu,cuda,tpu`.
2. **Stateless StableHLO + Orbax v1 TensorStore (`--format orbax`)**: Separates the pure StableHLO graph (`model.stablehlo`) from Orbax v1 TensorStore weights (`weights/`) and `metadata.json`, enabling zero-re-export weight swapping via `extract_serving_state`.
3. **Self-contained Raw PJRT AOT Bundle (`--format pjrt`)**: AOT-compiled `executable.pjrt` with JAX's `pjrt_ifrt` envelope stripped (`const_args == 0`) and a `wedetect_pjrt_v1` `metadata.json` schema consumed directly by the native Rust runtime with zero Python or C++ dependencies.

```bash
# 1. Export StableHLO FlatBuffers + VHLO bytecode
uv run wedetect-jax export --model wedetect_base_uni --mode wedetect_uni --format stablehlo \
    -o artifacts/wedetect_uni.stablehlo --platforms cpu,cuda,tpu --emit-mlirbc

# 2. Export stateless StableHLO + Orbax v1 TensorStore serving bundle
uv run wedetect-jax export --model wedetect_base_uni --mode wedetect_uni --format orbax \
    -o artifacts/wedetect_uni_orbax --platforms cpu,cuda,tpu

# 3. Export self-contained raw PJRT AOT bundle (wedetect_pjrt_v1)
uv run wedetect-jax export --model wedetect_base --mode wedetect_reparam --format pjrt \
    --embeddings coco_embeddings.npy --class-names coco_classes.json -o artifacts/wedetect_reparam_pjrt

uv run wedetect-jax export --model wedetect_base_uni --mode wedetect_uni --format pjrt \
    -o artifacts/wedetect_uni_pjrt
```

Build and run the zero-Python Rust 2024 CLI (`native/wedetect-pjrt-rs`):

```bash
cd native/wedetect-pjrt-rs
cargo build --release

# Inspect bundle metadata (no PJRT plugin required)
./target/release/wedetect-pjrt inspect --bundle ../../artifacts/wedetect_uni_pjrt

# Closed-set or open-vocabulary WeDetect detection
./target/release/wedetect-pjrt detect --bundle ../../artifacts/wedetect_reparam_pjrt \
    --image photo.jpg --score-thr 0.25 --output det.png --json det.json

# WeDetect-Uni proposals (with optional .npy region embedding export)
./target/release/wedetect-pjrt propose --bundle ../../artifacts/wedetect_uni_pjrt \
    --image photo.jpg --keep-top-k 100 --embeddings-output embeds.npy --output props.png

# WeDetect-Anything prompt-free detection
./target/release/wedetect-pjrt anything --bundle ../../artifacts/wedetect_uni_pjrt \
    --image photo.jpg --vocab-embeddings prompt_free.npy --vocab-names prompt_free_names.json \
    --match-thr 0.4 --output anything.png

# Warmup + timed latency/FPS benchmark (mean / median / p95)
./target/release/wedetect-pjrt benchmark --bundle ../../artifacts/wedetect_uni_pjrt \
    --warmup 3 --iterations 20
```

See [native/wedetect-pjrt-rs/README.md](native/wedetect-pjrt-rs/README.md) for full `wedetect_pjrt_v1` schema details and PJRT plugin discovery (`--plugin`, `WEDETECT_PJRT_PLUGIN`).

## CLI Reference & Runnable Examples

### `wedetect-jax` Subcommands

| Subcommand | Description |
|---|---|
| `detect` | Run open-vocabulary (`--texts` / `--embeddings`) or fused `--reparameterize` WeDetect inference |
| `propose` | Extract class-agnostic proposals, embeddings, and level scale/bias via `WeDetect-Uni` (`--output-npz`) |
| `anything` | Run prompt-free `WeDetect-Anything` detection against a pre-encoded `--vocab-embeddings` `.npy` bank |
| `refer` | Run `WeDetect-Ref` referring expression comprehension (`--query`, optional `--proposals-npz`) |
| `encode-text` | Encode class prompts through `XLMRobertaLanguageBackbone` into L2-normalized `.npy` embeddings |
| `train` | Launch explicit-sharding Grain + Orbax v1 training for `WeDetect` or `WeDetect-Uni` (`--config`, `--trace-dir`) |
| `eval` | Evaluate `WeDetect` on COCO or synthetic validation batches |
| `export` | Export `wedetect_{reparam,ov,uni,text}` to `stablehlo`, `orbax`, or `pjrt` |
| `quantize` | Apply Qwix PTQ (`--scheme {int8,fp8,w8a8,w4a8}`), evaluate quality (`--eval-quality`), and benchmark |
| `benchmark` | Benchmark JIT-compiled latency/FPS with compilation caching and optional `--trace-dir` |
| `convert-weights` | Convert upstream `.pth` or sharded HuggingFace checkpoints to native Flax NNX `.safetensors` |

```bash
uv run wedetect-jax --help
uv run wedetect-jax detect photo.jpg --model wedetect_base --tokenizer path/to/xlm-roberta-base \
    --texts "person,car,dog" --draw out.png --output-json out.json
uv run wedetect-jax convert-weights --model wedetect_base -i wedetect_base.pth -o wedetect_base_nnx.safetensors
```

### Runnable Examples

- `examples/infer_wedetect.py` — Open-vocabulary and reparameterized `WeDetect` detection (`--model micro` runs offline).
- `examples/infer_uni_anything.py` — `WeDetect-Uni` proposals, offline historical object retrieval, and `WeDetect-Anything`.
- `examples/infer_wedetect_ref.py` — End-to-end `WeDetect-Uni` + `WeDetect-Ref` referring expression comprehension.
- `examples/train_wedetect.py` — Explicit-sharding (`AxisType.Explicit`) training loop with Grain and Orbax v1 checkpoints.
- `examples/quantize_and_export.py` — Qwix PTQ, quality evaluation, benchmarking, and all three export formats (`stablehlo`, `orbax`, `pjrt`).

## Performance Optimizations (Portable vs. Opt-In GPU Kernels)

WeDetect-JAX strictly separates **hardware-agnostic, export-safe optimizations** (applied uniformly across CPU, GPU, TPU, StableHLO, Orbax, and Rust PJRT bundles) from **opt-in GPU-specific runtime kernels**:

### 1. Portable / Export-Safe Optimizations (Default Everywhere)

- **Algebraic Inference Graph Fusion (`optimize_for_inference`)**: Clones and algebraically folds all `ConvBNAct` BatchNorms (84 layers in Base/Base-Uni), `BNContrastiveHead` BatchNorms into `cls_preds.*.conv2` (preserving exact 768-d region embeddings), `RepBNContrastiveHead` double `1x1` convolutions (`256 -> 768 -> K` + BN into a single `256 -> K` `1x1` conv, removing ~820K params and ~30% of StableHLO IR), `ConvNeXtBlock` LayerScale `gamma` into `pwconv2`, and `LayerNorm` affines into `pwconv1` / `VALID`-padded `2x2` downsampling convolutions. Enabled automatically in `WeDetectPredictor`, `WeDetectUniPredictor`, `export_stablehlo(..., optimize=True)`, and `export_pjrt_bundle(..., optimize=True)` (opt-in on `export_orbax_serving_bundle(..., optimize=True)` to preserve raw weight-swap compatibility by default).
- **Pure `@jax.jit` Hot Paths & Deferred Sync (`J-ASYNC-HOTPATH`)**: Predictors, `benchmark_model`, and all three trainers (`WeDetectTrainer`, `WeDetectUniTrainer`, `WeDetectRefTrainer`) split NNX state once and execute pure donated `@jax.jit` steps with deferred host metric sync, eliminating per-step `@nnx.jit` Python graph traversal overhead.
- **Portable On-Device Preprocessing & Static-Batch Predictors**: `uint8` H2D transfer with fused on-device `/ 255.0`, GPU-side score reductions & bucketed embedding gathers, opt-in portable `device_preprocess=True` (`letterbox_image_jax` / `letterbox_batch_jax` for fixed-resolution streams), and static-padded `predict_batch()` / `extract_proposals_batch()`.
- **`WeDetect-Ref` FlashAttention & Static Bucketing**: Native `jax.nn.dot_product_attention(..., implementation="cudnn")` on GPU BF16/FP16 (automatic XLA fallback elsewhere) plus proposal/sequence-length bucketing (`bucket_shapes=True`) eliminating per-image LLM recompiles.

### 2. Opt-In Hardware-Specific GPU Kernels (`wedetect_jax.kernels`)

ConvNeXt's 36 `7x7` depthwise convolutions account for ~38–48% of GPU kernel time in single-image inference. `wedetect_jax.kernels` provides an opt-in, on-demand-compiled CUDA FFI kernel (`KernelBackend.GPU_CUSTOM` via `jax.ffi` API v1 with `@jax.custom_vjp`) that is **never emitted into exports** (`export_stablehlo`, `export_orbax_serving_bundle`, and `export_pjrt_bundle` unconditionally enforce `force_portable_kernels()`):

```python
from wedetect_jax.inference import WeDetectUniPredictor
from wedetect_jax.kernels import KernelBackend, use_gpu_kernels

# Opt in per predictor (recommended for low-latency B=1 GPU inference; keep PORTABLE for training/exports)
uni = WeDetectUniPredictor.from_pretrained(
    "wedetect_base_uni",
    device_preprocess=True,
    kernel_backend=KernelBackend.GPU_CUSTOM,
)

# Or scope temporarily via context manager (exports inside this block still emit 100% portable StableHLO)
with use_gpu_kernels():
    out = model(images, train=False)
```

### GPU Benchmarks (NVIDIA RTX PRO 4500 Blackwell, 32 GB, CUDA 13.2, JAX 0.12.1, BF16)

| Workload | Baseline (`@nnx.jit`) | Portable (`PORTABLE`) | Opt-In `GPU_CUSTOM` | Speedup |
|---|---:|---:|---:|---:|
| `WeDetect-Base` (reparam `K=80`, `640`, `B=1`) | 56.12 ms (17.8 FPS) | **5.90 ms (168.8 FPS)** | **5.19 ms (192.3 FPS)** | **10.8x** |
| `WeDetect-Base` (reparam `K=80`, `640`, `B=8`) | 62.07 ms (128.9 FPS) | **31.79 ms (251.6 FPS)** | 31.54 ms (253.4 FPS) | **1.97x** |
| `WeDetect-Base-Uni` (`640`, `B=1`) | 55.69 ms (18.0 FPS) | **6.01 ms (165.7 FPS)** | **5.40 ms (184.2 FPS)** | **10.3x** |
| `WeDetect-Base-Uni` (`640`, `B=8`) | 62.31 ms (128.4 FPS) | **31.55 ms (253.7 FPS)** | 31.52 ms (253.8 FPS) | **1.98x** |
| `WeDetect-Large-Uni` (`1280`, `B=1`) | 67.17 ms (14.9 FPS) | **32.19 ms (31.1 FPS)** | **28.61 ms (34.9 FPS)** | **2.35x** |
| `WeDetect-Base` StableHLO `Exported.call` (`640`, `B=1`) | — | **4.61 ms (216.9 FPS)** | *(always portable)* | — |
| `WeDetectUniPredictor` E2E (`720x1280`→`640`, `B=1`, PIL) | 96.94 ms (10.3 FPS) | **14.64 ms (68.3 FPS)** | — | **6.6x** |
| `WeDetectUniPredictor` E2E (`720x1280`→`640`, `B=1`, `device_preprocess=True`) | 96.94 ms (10.3 FPS) | **6.74 ms (148.5 FPS)** | **5.98 ms (167.3 FPS)** | **16.2x** |
| `WeDetectUniPredictor` E2E (`720x1280`→`640`, `B=8`, `extract_proposals_batch`) | — | **41.40 ms/8 (193.2 FPS)** | — | **18.8x** |
| `WeDetect-Base` Training (`640`, `B=4`, `M=64` GT, EMA) | 185.24 ms (21.6 img/s) | **94.79 ms (42.2 img/s)** | *(use `PORTABLE`)* | **1.95x** |
| `WeDetect-Ref-2B` (`448x448`, `S=255`, `M=50`, FlashAttn) | 17.36 ms (57.6 FPS) | **16.00 ms (62.5 FPS)** | *(cuDNN SDPA)* | **1.09x** |
| `WeDetectRefPredictor` varying proposals (`M=33..44`) | ~12,000 ms (recompile) | **22.9–23.8 ms (bucketed)** | *(zero recompile)* | **>500x** |

## Verification & Numerical Parity

Every component, backward pass, and real official pretrained checkpoint (`wedetect_base_uni.pth` and `wedetect_tiny.pth`) is verified in `float32` against upstream `WeChatCV/WeDetect` PyTorch and HuggingFace `transformers` (`36/36` parity tests passing):

| Component | Forward `max_abs_diff` | Backward Grad `max_abs_diff` | Notes |
|---|---|---|---|
| `ConvNeXt` (`tiny`, eval/train) | `4.35e-06` (`c1..c4`) | `dx=5.82e-10`, `stem=1.86e-08` | Exact erf GELU + LN `eps=1e-6` |
| `CSPRepBiFPANNeck` (`tiny`, eval/train) | `3.58e-07` / `3.84e-05` | micro `dx=3.64e-11` / `5.46e-08` | Neck BN `eps=1e-5`, `TransposeBlock` `0.00e+00` |
| `YOLOWorldHeadModule` + `BNContrastiveHead` | `cls=4.17e-07`, `box=1.91e-06`, `emb=2.38e-07` | `dx=6.52e-09`, `dtxt=1.86e-08` | Head BN `eps=1e-3`, `RepBNContrastiveHead` `4.77e-07` |
| `MlvlPointGenerator`, `distance2bbox`, `bbox2distance` | `0.00e+00` | — | Bit-exact |
| `XLMRobertaLanguageBackbone` & `XLMRobertaTokenizer` | `raw=4.77e-07`, `l2=8.94e-08` | `head=8.38e-09` | 100% exact tokenization vs HF (ZH/EN/mixed) |
| Full `WeDetect` + `reparameterize()` | `scores=5.96e-08`, `bboxes=6.10e-05`, `reparam=5.96e-08` | — | `WeDetect-Tiny` vs `SimpleYOLOWorldDetector`: `2.38e-07` |
| `WeDetectUni` + `WeDetectAnything` | `scores=1.79e-07`, `embeds=1.94e-07`, `probs=8.94e-08` | — | `scales`/`biases` `0.00e+00`, 100% argmax match |
| `BatchTaskAlignedAssigner` & `wedetect_detection_loss` | `fg_mask` 100% (42/42), `total=0.00e+00`, `focal=1.49e-08` | `cls=1.49e-08`, `box=7.45e-09`, `dist=1.12e-08` | Stop-grad CIoU `alpha`, soft IoU targets |
| `roi_align` (all 4 `aligned` x `sampling_ratio` modes) | `2.38e-07` | `3.49e-10` to `1.16e-09` | vs `torchvision.ops.roi_align` |
| `Qwen3VLVisionModel`, 3D M-RoPE, `Qwen3VLTextModel` | `ViT=8.94e-08`, `DeepStack=8.57e-08`, `LLM=4.77e-07` | — | M-RoPE exact vs HF `Qwen3VLModel` |
| Full `WeDetectRef` (ViT + DeepStack + RoI + LLM + `out_proj`) | `logits=3.58e-07`, `probs=5.96e-08`, `hidden=1.19e-06` | `dpix=9.31e-10`, `out_proj=4.77e-07`, `merge=7.92e-09` | Full multimodal forward & backward |
| **Pretrained `wedetect_base_uni.pth`** (434 MB, 819 keys) | `scores=1.11e-05`, `embeds=5.71e-04`, kept NMS `9.16e-05` px | — | **30/30** exact top-K NMS proposals (`obj_diff=4.95e-06`) |
| **Pretrained `wedetect_tiny.pth`** (1.28 GB, 725 keys) | `txt=2.09e-07`, `scores=1.78e-06`, `reparam=1.73e-06` | — | **5/5** exact post-NMS labels (`det_bboxes=3.05e-05` px) |

### Running Tests & Audits

```bash
# Formatting, linting, and static type checking
uv run ruff format --check src tests examples
uv run ruff check src tests examples
uv run pyrefly check
uv run pyright src examples

# Portable CPU unit & integration suite (matches CI)
JAX_PLATFORMS=cpu uv run pytest -m "not parity and not gpu" -v

# Multi-device CPU Explicit Sharding parity tests (spawns multi-device host subprocesses)
JAX_PLATFORMS=cpu uv run pytest tests/test_sharding_multidevice.py -v

# Upstream PyTorch numerical parity suite (requires --group reference and WeChatCV/WeDetect checkout)
WEDETECT_UPSTREAM_DIR=/path/to/WeDetect JAX_PLATFORMS=cpu uv run pytest tests/parity/ -m parity -v

# Native Rust PJRT runtime tests and lints
(cd native/wedetect-pjrt-rs && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)

# JAX-AI-Skills static architecture audit
python3 /path/to/JAX-AI-Skills/skills/jax-advisor/scripts/audit_jax_project.py . --fail-on error
```

## License & Acknowledgements

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** (see [LICENSE](LICENSE)), inherited from the upstream [WeChatCV/WeDetect](https://github.com/WeChatCV/WeDetect) repository (Copyright (c) Tencent Inc. All rights reserved.).

If you use WeDetect or WeDetect-JAX in research, please cite the original CVPR 2026 paper:

```bibtex
@article{fu2025wedetect,
  title={WeDetect: Fast Open-Vocabulary Object Detection as Retrieval},
  author={Fu, Shenghao and Yang, Qize and Mo, Qijie and Yan, Junkai and Wei, Xihan and Meng, Jingke and Xie, Xiaohua and Zheng, Wei-Shi},
  journal={arXiv preprint arXiv:2512.12309},
  year={2025}
}
```
