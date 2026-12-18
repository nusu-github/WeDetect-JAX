# wedetect-jax

100% pure-JAX 0.12 / Flax NNX port of the complete [`WeChatCV/WeDetect`](https://github.com/WeChatCV/WeDetect) foundation model ecosystem (**`WeDetect` Tiny/Base/Large**, **`WeDetect-Uni` / `WeDetect-Anything` Base/Large**, and **`WeDetect-Ref` 2B & 4B** Referring Classifier + Generative Region VLM), covering **inference, distributed Shardy training/fine-tuning across all modes, all evaluation benchmarks, object retrieval, Gradio Web UI, Edge LiteRT (`.tflite`), and a true zero-Python C++20 Direct PJRT GPU engine**.

## Highlights

- **Zero Legacy ML Runtime Dependencies**: Built strictly on `jax>=0.12.1`, `flax>=0.12.12` (NNX), `optax>=0.2.9`, `orbax-checkpoint>=0.12.0` (`orbax.checkpoint.experimental.v1`), `grain>=0.2.18`, `qwix>=0.1.10`, `tokenizers>=0.20`, `jaxtyping`, and `beartype` — zero `mmcv`, `mmdet`, `mmengine`, `torch`, `torchvision`, `transformers` runtime, or `tensorflow` build/runtime dependencies.
- **Complete Model & Task Parity**:
  - **`WeDetect` (`WeDetectVisionTower` + `XLMRobertaTextTower`)**: Native NHWC `ConvNeXt` + `CSPRepBiFPANNeck` + `YOLOWorldHead` supporting live `BatchNorm` training (`fused=False`) and exact FP64 Conv+BN+ContrastiveBN+LayerScale folding (`fused=True`), plus 512-token truncation guards.
  - **`WeDetect-Uni` & `WeDetect-Anything` (`WeDetectProposalTower`)**: Universal region proposal network + 4,585-category open-world recognition with variant-matched embedding banks (`assets/prompt_free.npy` for Base-Uni and `assets/prompt_free_large.npy` for Large-Uni).
  - **`WeDetect-Ref` 2B & 4B (`WeDetectRefModel`)**:
    - Pure Python + NumPy `qwen3_vl_preprocess.py` (`smart_resize`, RGBA white composite, Bicubic `patchify_image_np` & multi-frame `patchify_video_np`, 3D M-RoPE, static bucket padding with `R == 0` empty-proposal support).
    - Stage 3 single-pass `<object>` referring classifier (`out_proj`, ViT+RoI caching `encode_image_and_rois` + `score_proposals_from_cached`, exact last-layer `<object>` pruning).
    - Stage 1/2 generative region-aware VLM (`qwen3vl_grounding.py` port with tied/untied `lm_head`, fused zero-temp `M=1` GEMV & `QuantizedEmbed.attend`, donated in-place 5D `RefKVCache`, and 2× smaller per-token-head `fp8`/`int8` KV-cache compression `--kv-quant`).
  - **Auto-Detecting Checkpoint Loaders**: `load_vision_safetensors`, `load_proposal_safetensors`, and `load_ref_safetensors` transparently load unfused training weights, FP64-folded FP16 weights, `QuantizedLinear` W8A8/W8A16 INT8, fast 2D `FP8Linear`, portable `Int4Linear` (group-wise W4A16 packed `U8` -> `jnp.int4`), Blackwell `MXFP8Linear` & `NVFP4Linear` (`jax.nn.scaled_matmul` + `set_convnext_mlp_tiling` L2 H-strip tiling), and `QuantizedEmbed` (8-bit/4-bit `embed_tokens`) `.safetensors` (plus zero-warning `orbax.checkpoint.experimental.v1` `CheckpointLayout.SAFETENSORS`).
- **Complete Training & Evaluation Suites**:
  - **Training (`src/wedetect_jax/training/`)**: `BatchTaskAlignedAssigner`, YOLOv5 CIoU + Soft-BCE + DFL (`yolo_world_loss`), `WeDetect` 4 modes (`ov_full`, `ov_mask_refine` with 1,000-vertex polygon resampling & `merge_multi_segment`, `closed_set`, `uni_*` 3 freeze levels), `WeDetect-Ref` Stage 1/2 visual-masked causal LM SFT & Stage 3 proposal-injection focal SFT (`nnx.LoRALinear`, `optax.MultiSteps`, Qwix `OdmlQatProvider`), Shardy `AxisType.Explicit` data parallelism, `nnx.remat` (`--remat`) + in-place `donate_argnums=(0, 1)` buffer donation (**-68.4% peak training VRAM**: `7.75 GB -> 2.45 GB` on `WeDetect-Base B=4`), and atomic Orbax v1 + Grain iterator checkpointing.
  - **Evaluation (`src/wedetect_jax/eval/`)**: COCO `val2017` mAP (`--tta` horizontal flip), Proposal `AR@100`/`AR@300` (COCO/LVIS/PACO), Object Retrieval `extract` + `metric` (COCO 80 & LVIS 1,203 canonical categories), and all 7 `WeDetect-Ref` benchmarks (`coco`, `refcoco`, `grefcoco`, `d3`, `humanref`, `odinw13`, `odinw35`).
  - **Visualization & UI**: Chinese typography (`assets/simsun.ttc`) in `vis.py` and 3-tab Gradio Web UI (`scripts/wedetect_unified_app.py`).
- **True Zero-Python C++20 Direct PJRT GPU Engine (`cpp_pjrt/wedetect_pjrt_runner`)**:
  - Vendored `pjrt_c_api.h` + `libjpeg`/`libpng` C++ image decoding + PIL-compatible Bilinear/Bicubic resize + C++ Qwen3-VL Byte-Level BPE & XLM-RoBERTa Unigram Viterbi tokenizers + strict overflow-checked `J-FFI-BOUNDARY` Safetensors validation.
  - Explicit `PJRT_Client_Create` `preallocate=false` on-demand allocator (eliminating default 75% GPU VRAM preallocation: **73.5 GB -> 1.12 GB** for `Base-Uni`, **2.68 GB** for E2E `Uni + Ref-2B NVFP4`, and **4.73 GB** for E2E `Uni + Ref-4B NVFP4`!).
  - Runs full end-to-end `--pipeline ref`, `--pipeline wedetect`, and `--pipeline anything` with zero Python, supporting `--batch-jsonl <file|->` persistent streaming (with prompt embedding caching, async DMA input upload, IEEE-754 radix-2048 exact NMS: **154.2 FPS** `WeDetect-Base`, **20.5 FPS** `Uni + Ref-2B NVFP4`, **17.3 FPS** `Uni + Ref-4B NVFP4`), `--sequential-vram` ultra-low-VRAM staging, `--aot-cache` automatic local compilation from Turing SM 7.5+ portable `.vhlo` graphs, and precompiled `*_sm120.pjrt` Blackwell executables.

---

## Benchmarks

### 1. NVIDIA RTX PRO 6000 Blackwell (CUDA 13.0, Batch=1, p50 latency, CUDA Graphs enabled)

#### Detectors (Fused Conv+BN+LayerScale FP16 — 100% Turing SM 7.5+ Portable `.vhlo`)

| Model | Input | JAX Fused FP32 | JAX Fused FP16 | Direct PJRT C++ FP16 AOT | Weights |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **WeDetect-Tiny** | `640×640` | 3.45 ms (290 FPS) | 2.03 ms (492 FPS) | **2.01 ms (498 FPS)** | 74.6 MB |
| **WeDetect-Base** | `640×640` | 7.12 ms (140 FPS) | **4.16 ms (241 FPS)** | 4.32 ms (231 FPS) | 214.2 MB |
| **WeDetect-Large** | `1280×1280` | 29.36 ms (34 FPS) | **15.21 ms (66 FPS)** | **15.18 ms (66 FPS, `MXFP8` 298 MB, `mAP +0.17`)** / 15.24 ms (`FP16`) | 470.3 MB (`FP16`) / **297.6 MB (`MXFP8`)** |
| **WeDetect-Base-Uni** | `640×640` | — | **4.16 ms (240 FPS)** | 4.24 ms (236 FPS) | 214.6 MB |
| **WeDetect-Large-Uni** | `1280×1280` | — | **15.31 ms (65 FPS)** | **15.20 ms (66 FPS, `MXFP8` 298 MB)** / 15.31 ms (`FP16`) | 470.7 MB (`FP16`) / **298.0 MB (`MXFP8`)** |

#### WeDetect-Ref 2B & 4B — Stage 3 Referring (`R_pad=100, S_pad=1280`) & Stage 1/2 Generative VLM Decode (`max_cache_len=2048`)

| Model | Turing SM 7.5+ Portable `W4A16` | SM 8.9+ `FP8-Fast` (`cudnn`) | Blackwell `MXFP8` (`cudnn`) | Blackwell `NVFP4` (`cudnn`) | Stage 1/2 Generative Decode (`NVFP4` / `FP8 KV`) | Peak GPU VRAM (`NVFP4` / `W4A16`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Ref-2B** | 50.13 ms (**1.26 GB**) | 24.27 ms (41.2 FPS, 2.41 GB) | 22.92 ms (43.6 FPS, 2.47 GB) | **20.45 ms (48.9 FPS, 1.35 GB)** | **353.0 tok/s** (`tmp 4.4 MB`) / **323.1 tok/s** (`1.07 GB` total, `KV 119 MB`) | **2.66 GB** (E2E + Uni: **2.68 GB**, 20.5 FPS stream) |
| **WeDetect-Ref-4B** | 88.41 ms (**2.54 GB**) | 39.54 ms (25.3 FPS, 4.87 GB) | 37.83 ms (26.4 FPS, 5.00 GB) | **30.54 ms (32.7 FPS, 2.74 GB)** | **221.9 tok/s** (`tmp 4.7 MB`) / **230.5 tok/s** (`2.39 GB` total, `KV 153 MB`) | **4.71 GB** (E2E + Uni: **4.73 GB**, 17.3 FPS stream) |

### 2. Edge LiteRT (`.tflite`, `ai_edge_litert` XNNPACK CPU, 8 threads, Native `GELU` + `accurate_qd8_afp32`)

| Model | FP32 Size | FP16 (`ML Drift`) | `QD8` Size | `QD8` CPU p50 (8T) | Peak RAM (`VmHWM`) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **WeDetect-Tiny Vision** | 149.2 MB | 74.9 MB | **39.8 MB** (3.7×) | **78.8 ms (12.7 FPS, 2.8×)** | **459 MiB (-48%)** | 630 ops; E2E+NMS **81.1 ms (12.3 FPS)** |
| **WeDetect-Base Vision** | 428.6 MB | 214.8 MB | **133.1 MB** (3.2×) | **204.5 ms (4.9 FPS, 2.8×)** | **708 MiB (-59%)** | 1,050 ops; COCO `mAP=53.20` (`+0.58` vs WI8) |
| **WeDetect-Large Vision** | 940.9 MB | 471.1 MB | **255.7 MB** (3.7×) | **1,336.9 ms (0.75 FPS, 3.4×)** | **1,697 MiB (-63%)** | 1280px; saves **2.83 GB RAM** vs legacy |
| **WeDetect-Base-Uni** | 431.0 MB | — | **135.5 MB** (3.2×) | **237.4 ms (4.2 FPS, 2.4×)** | **772 MiB (-57%)** | Universal proposal network |
| **WeDetect-Large-Uni** | 943.2 MB | — | **258.0 MB** (3.7×) | **1,689.4 ms (0.59 FPS, 2.7×)** | **1,899 MiB (-60%)** | 1280px universal proposal network |
| **Tiny / Base Text (`XLM-R-Base`)** | 1112.4 MB | — | **281.7 MB (G8) / 185.7 MB (G4)** | **9.1 ms (110 FPS, 1.9×)** | **388 MiB** | `cos = 0.9999 / 0.9983`, 629 ops |
| **Large Text (`XLM-R-Large`)** | ~1470 MB | — | **566.1 MB (G8) / 438.1 MB (G4)** | **24.5 ms (41 FPS, 1.9×)** | **811 MiB** | `cos = 0.9984 / 0.9984`, 1,205 ops |

### 3. Real-Dataset Accuracy & Multi-Runtime Parity vs CVPR 2026 Paper (`arXiv:2512.12309`)

| Benchmark / Metric | Variant | Paper (PyTorch) | **JAX 0.12 GPU** | **Quantized / Edge Deployment Parity** |
| :--- | :--- | ---: | ---: | :--- |
| **COCO `val2017` `mAP`** (5,000 imgs) | Tiny / Base / Large | 44.9 / 52.1 / 54.5 | **44.90 / 52.20 (`52.46` TTA) / 54.40** | LiteRT INT8 + 4-bit Text (`N=500`): `ΔmAP = -0.11 / -0.25 / -0.08 AP` |
| **LVIS `v1 minival` Fixed-AP** (4,809 imgs, 1,203 cls) | Tiny / Base / Large | 37.4 / 47.3 / 55.0 | **37.45 / 47.20 / 54.79** | Pure-NumPy federated `LVISEval` (`APr/c/f` verified) |
| **ODinW-13 Macro `mAP`** (13 wild datasets) | Tiny / Base / Large | 46.4 / 53.1 / — | **46.73 / 53.43 / 45.18** | CUDA 13 Blackwell `N=1` strided-batched FP16 GEMM guard |
| **Proposal Recall `AR@100 / AR@300`** (COCO 5k) | Base-Uni / Large-Uni | 66.7/69.6 \| 69.3/73.2 | **66.88/69.76 \| 69.27/73.18** | `R@300@0.5 = 92.37% / 95.31%` |
| **Object Retrieval `Macro F1`** (COCO 80 @ `0.2`) | Base-Uni / Large-Uni | 82.5% / 83.6% | **82.58% / 83.56%** | LVIS `minival` (804 cls) `Macro Recall = 60.71% / 67.88%` |
| **RefCOCO/+/g 8-Split Avg `P@1`** (22,770 queries) | Ref-2B / Ref-4B | 91.30% / 93.20% | **91.44% (33.2 q/s) / 93.25% (16.2 q/s)** | **Qwix FP8**: **91.33%** (`2.9GB`) / **93.13%** (`5.4GB`) |
| **HumanRef `DensityF1@50`** (6,000 queries) | Ref-2B / Ref-4B | 79.8% / 81.8% | **79.85% / 81.58%** (`@ thr=0.3`) | `@ thr=0.5` Rejection Acc = `73.60% / 75.50%` |

---

## Quick Start

```bash
# 1. Static checks & 4-virtual-CPU Shardy invariant test suite
ruff check . && ruff format --check . && pyrefly check
XLA_FLAGS="--xla_force_host_platform_device_count=4" JAX_PLATFORMS=cpu pytest -v tests/

# 2. Pure JAX inference CLIs (Open-Vocab, Prompt-Free Anything, 2-Stage Referring & Generative VLM)
python3 scripts/infer_wedetect.py --variant base --image assets/demo.jpeg --text "鞋,床,人,椅子,桌子,画,灯,枕头" --output pred_ov.jpg
python3 scripts/infer_anything.py --variant large --image assets/demo.jpeg --output pred_anything.jpg
python3 scripts/infer_wedetect_ref.py --variant 2b --uni-variant base --image assets/demo.jpeg --query "床头灯" --output pred_ref.jpg
python3 scripts/infer_wedetect_ref.py --variant 2b --image assets/demo.jpeg --generative --kv-quant fp8 --boxes "404.8,204.5,596.5,514.4" --query "Describe <object>."

# 3. 3-Tab Gradio Web UI
python3 scripts/wedetect_unified_app.py --port 7860

# 4. Distributed Shardy Training (WeDetect & WeDetect-Ref Stages 1-3)
python3 scripts/train_wedetect.py --mode ov_mask_refine --variant base --ann-file /path/to/train.json --img-dir /path/to/imgs
python3 scripts/train_wedetect_ref.py --stage 3 --variant 2b --ann-file /path/to/ref_sft.jsonl --img-dir /path/to/imgs --use-lora

# 5. Evaluation Suites (COCO mAP + TTA, LVIS Fixed-AP, ODinW-13, Proposal AR@100/300, Retrieval, Ref 7 Benchmarks, LiteRT/PJRT COCO Parity)
python3 scripts/eval_coco.py --variant base --ann-file /path/to/instances_val2017.json --img-dir /path/to/val2017 --tta
python3 scripts/eval_lvis.py --variant base --ann-file /path/to/lvis_v1_minival_inserted_image_name.json --img-dir /path/to/coco
python3 scripts/eval_odinw.py --variant base --manifest /path/to/odinw13_manifest.json --subset odinw13
python3 scripts/eval_recall.py --variant large --dataset coco --ann-file /path/to/instances_val2017.json --img-dir /path/to/val2017
python3 scripts/eval_retrieval.py extract --variant large --dataset lvis --ann-file /path/to/lvis_v1_val.json --img-dir /path/to/coco --output lvis_emb.npz
python3 scripts/eval_grounding.py --dataset refcoco --variant 4b --ann-file /path/to/eval_refcoco --img-dir /path/to/coco2014 --proposals-json /path/to/refcoco_proposals_all.json
python3 scripts/eval_deploy_coco.py --ann-file /path/to/instances_val2017.json --img-dir /path/to/val2017 --num-images 500

# 6. Zero-Python C++20 Direct PJRT 2-Stage GPU Engine (single-shot or persistent --batch-jsonl streaming)
bash cpp_pjrt/build.sh
./cpp_pjrt/wedetect_pjrt_runner \
  --pipeline ref \
  --plugin /usr/local/lib/python3.13/dist-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so \
  --image assets/demo.jpeg --query "床头灯" \
  --uni-manifest exports/pjrt/wedetect_base_uni_fused_fp16/wedetect_base_uni_fused_fp16_manifest.txt \
  --uni-aot exports/pjrt/wedetect_base_uni_fused_fp16/wedetect_base_uni_fused_fp16_sm120.pjrt \
  --ref-manifest exports/pjrt/wedetect_ref_2b_fused_nvfp4_cudnn/wedetect_ref_2b_fused_nvfp4_cudnn_manifest.txt \
  --ref-aot exports/pjrt/wedetect_ref_2b_fused_nvfp4_cudnn/wedetect_ref_2b_fused_nvfp4_cudnn_sm120.pjrt \
  --tokenizer-dir assets/tokenizers/qwen3-vl
# Streaming mode: replace --image/--query with `--batch-jsonl -` and pipe `{"image":"...","query":"..."}` lines on stdin!
```
