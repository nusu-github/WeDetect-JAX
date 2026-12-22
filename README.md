# wedetect-jax

100% pure-JAX 0.12 / Flax NNX port of the complete [`WeChatCV/WeDetect`](https://github.com/WeChatCV/WeDetect) foundation model ecosystem (**`WeDetect` Tiny/Base/Large**, **`WeDetect-Uni` / `WeDetect-Anything` Base/Large**, and **`WeDetect-Ref` 2B & 4B** Referring Classifier + Generative Region VLM), covering **inference, distributed Shardy training/fine-tuning across all modes, all evaluation benchmarks, object retrieval, Gradio Web UI, Edge LiteRT (`.tflite`), and a true zero-Python C++20 Direct PJRT GPU engine**.

## Highlights

- **Zero Legacy ML Runtime Dependencies**: Built strictly on `jax>=0.12.2`, `flax>=0.12.12` (NNX), `optax>=0.2.9`, `orbax-checkpoint>=0.12.13` (`orbax.checkpoint.v1`), `grain>=0.2.19`, `qwix>=0.1.10`, `ai-edge-litert>=2.5.0`, `tokenizers>=0.20`, `jaxtyping`, and `beartype>=0.23` — zero `mmcv`, `mmdet`, `mmengine`, `torch`, `torchvision`, `transformers` runtime, or `tensorflow` build/runtime dependencies.
- **Complete Model & Task Parity**:
  - **`WeDetect` (`WeDetectVisionTower` + `XLMRobertaTextTower`)**: Native NHWC `ConvNeXt` + `CSPRepBiFPANNeck` + `YOLOWorldHead` supporting live `BatchNorm` training (`fused=False`) and exact FP64 Conv+BN+ContrastiveBN+LayerScale folding (`fused=True`), plus 512-token truncation guards.
  - **`WeDetect-Uni` & `WeDetect-Anything` (`WeDetectProposalTower`)**: Universal region proposal network + 4,585-category open-world recognition with variant-matched embedding banks (`assets/prompt_free.npy` for Base-Uni and `assets/prompt_free_large.npy` for Large-Uni).
  - **`WeDetect-Ref` 2B & 4B (`WeDetectRefModel`)**:
    - Pure Python + NumPy `qwen3_vl_preprocess.py` (`smart_resize`, RGBA white composite, Bicubic `patchify_image_np` & multi-frame `patchify_video_np`, 3D M-RoPE, static bucket padding with `R == 0` empty-proposal support).
    - Stage 3 single-pass `<object>` referring classifier (`out_proj`, ViT+RoI caching `encode_image_and_rois` + `score_proposals_from_cached`, exact last-layer `<object>` pruning).
    - Stage 1/2 generative region-aware VLM (`qwen3vl_grounding.py` port with tied/untied `lm_head`, fused zero-temp `M=1` GEMV & `QuantizedEmbed.attend`, donated in-place 5D `RefKVCache`, and 2× smaller per-token-head `fp8`/`int8` KV-cache compression `--kv-quant`).
  - **Auto-Detecting Checkpoint Loaders**: `load_vision_safetensors`, `load_proposal_safetensors`, and `load_ref_safetensors` transparently load unfused training weights, FP64-folded FP16 weights, `QuantizedLinear` W8A8/W8A16 INT8, fast 2D `FP8Linear`, portable `Int4Linear` (group-wise W4A16 packed `U8` -> `jnp.int4`), Blackwell `MXFP8Linear` & `NVFP4Linear` (`jax.nn.scaled_matmul` + `set_convnext_mlp_tiling` L2 H-strip tiling), and `QuantizedEmbed` (8-bit/4-bit `embed_tokens`) `.safetensors` (plus zero-warning `orbax.checkpoint.v1` `CheckpointLayout.SAFETENSORS`).
- **Complete Training & Evaluation Suites**:
  - **Training (`src/wedetect_jax/training/`)**: `BatchTaskAlignedAssigner`, YOLOv5 CIoU + Soft-BCE + DFL (`yolo_world_loss`), `WeDetect` 4 modes (`ov_full`, `ov_mask_refine` with 1,000-vertex polygon resampling & `merge_multi_segment`, `closed_set`, `uni_*` 3 freeze levels), `WeDetect-Ref` Stage 1/2 visual-masked causal LM SFT & Stage 3 proposal-injection focal SFT (`nnx.LoRALinear`, `optax.MultiSteps`, Qwix `OdmlQatProvider`), Shardy `AxisType.Explicit` data parallelism (`jax.sharding.auto_axes`), `nnx.remat` (`--remat`) + in-place `donate_argnums=(0, 1)` buffer donation (**-68.4% XLA compiled buffer peak**: `7.75 GB -> 2.45 GB` on `WeDetect-Base B=4`; **-10.12 GB / -37.7% isolated GPU peak VRAM**: `26.86 GB -> 16.74 GB` on `WeDetect-Ref-2B Stage 3 B=2`), and atomic `orbax.checkpoint.v1` (`save_checkpointables` / `load_checkpointables`) + Grain iterator checkpointing with `ShapeDtypeStruct` topology resharding.
  - **Evaluation (`src/wedetect_jax/eval/`)**: COCO `val2017` mAP (`--tta` horizontal flip), Proposal `AR@100`/`AR@300` (COCO/LVIS/PACO), Object Retrieval `extract` + `metric` (COCO 80 & LVIS 1,203 canonical categories), and all 7 `WeDetect-Ref` benchmarks (`coco`, `refcoco`, `grefcoco`, `d3`, `humanref`, `odinw13`, `odinw35`).
  - **Visualization & UI**: Chinese typography (`assets/simsun.ttc`) in `vis.py` and 3-tab Gradio Web UI (`scripts/wedetect_unified_app.py`).
- **True Zero-Python C++20 Direct PJRT GPU Engine (`cpp_pjrt/wedetect_pjrt_runner`)**:
  - Vendored `pjrt_c_api.h` + `libjpeg`/`libpng` C++ image decoding + PIL-compatible Bilinear/Bicubic resize + C++ Qwen3-VL Byte-Level BPE & XLM-RoBERTa Unigram Viterbi tokenizers + strict overflow-checked `J-FFI-BOUNDARY` Safetensors & manifest validation prior to PJRT plugin `dlopen` (plus GPU-free `--check-artifacts`).
  - Explicit `PJRT_Client_Create` `preallocate=false` on-demand allocator (eliminating default 75% GPU VRAM preallocation: **73.55 GB -> 1.11 GB** for `Base-Uni`, **2.65 GB** for E2E `Uni + Ref-2B NVFP4`, and **4.70 GB** for E2E `Uni + Ref-4B NVFP4`!).
  - Runs full end-to-end `--pipeline ref`, `--pipeline wedetect`, and `--pipeline anything` with zero Python, supporting `--batch-jsonl <file|->` persistent streaming (with prompt embedding caching, RAII-safe async DMA input upload, IEEE-754 radix-2048 exact NMS: **154.6 FPS** `WeDetect-Base`, **21.1 FPS** `Uni + Ref-2B NVFP4`, **17.4 FPS** `Uni + Ref-4B NVFP4`), `--sequential-vram` ultra-low-VRAM staging, `--aot-cache` automatic local compilation from Turing SM 7.5+ portable `.vhlo` graphs, and precompiled `*_sm120.pjrt` Blackwell executables.

---

## Benchmarks

### 1. NVIDIA RTX PRO 6000 Blackwell (CUDA 13.0, Batch=1, p50 latency, CUDA Graphs enabled)

#### Detectors (Fused Conv+BN+LayerScale FP16 — 100% Turing SM 7.5+ Portable `.vhlo`, plus Blackwell `MXFP8` + 4-Strip L2 Tiling)

| Model | Input | JAX Fused FP32 | JAX Fused FP16 | Direct PJRT C++ AOT | Weights / Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **WeDetect-Tiny** | `640×640` | 3.47 ms (288 FPS) | 2.02 ms (496 FPS) | **2.00 ms (500 FPS)** | 74.6 MB |
| **WeDetect-Base** | `640×640` | 7.15 ms (140 FPS) | 4.22 ms (237 FPS) | **4.19 ms (239 FPS)** | 214.2 MB |
| **WeDetect-Large** | `1280×1280` | 30.46 ms (33 FPS) | 15.23 ms (66 FPS) | **14.64 ms (68.3 FPS, `MXFP8`, COCO 5k `54.42 mAP`)** / 15.18 ms (`FP16`) | **287.8 MB (`1,108 MiB` VRAM)** / 470.3 MB (`1,626 MiB`) |
| **WeDetect-Base-Uni** | `640×640` | — | 4.25 ms (235 FPS) | **4.24 ms (236 FPS)** | 214.6 MB (`1,106 MiB` VRAM) |
| **WeDetect-Large-Uni** | `1280×1280` | — | 15.38 ms (65 FPS) | **14.34 ms (69.7 FPS, `MXFP8`)** / 15.12 ms (`FP16`) | **288.1 MB (`MXFP8`)** / 470.7 MB (`FP16`) |

#### WeDetect-Ref 2B & 4B — Stage 3 Referring (`R_pad=100, S_pad=1280, roi_sampling_ratio=4`) & Stage 1/2 Generative VLM Decode (`max_cache_len=2048`)

| Model | Turing SM 7.5+ Portable `W4A16` | SM 8.9+ `FP8-Fast` (`cudnn`) | Blackwell `MXFP8` (`cudnn`) | Blackwell `NVFP4` (`cudnn`) | Stage 1/2 Generative Decode (`NVFP4` / `FP8 KV`) | Peak GPU VRAM (`NVFP4` / `W4A16`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Ref-2B** | 50.38 ms (**1.26 GB**) | 24.41 ms (41.0 FPS, 2.41 GB) | 23.07 ms (43.3 FPS, 2.47 GB) | **20.17 ms (49.6 FPS, 1.35 GB)** | **342.8 tok/s** (`tmp 4.3 MB`) / **309.4 tok/s** (`KV 119.3 MB`, `tmp 2.3 MB`) | **2.64 GB** (E2E + Uni: **2.65 GB**, 21.1 FPS stream) |
| **WeDetect-Ref-4B** | 92.03 ms (**2.54 GB**) | 39.73 ms (25.2 FPS, 4.87 GB) | 37.78 ms (26.5 FPS, 5.00 GB) | **29.73 ms (33.6 FPS, 2.74 GB)** | **212.9 tok/s** (`tmp 4.4 MB`) / **212.9 tok/s** (`KV 153.4 MB`, `tmp 2.4 MB`) | **4.69 GB** (E2E + Uni: **4.70 GB**, 17.4 FPS stream) |

### 2. Edge LiteRT (`.tflite`, `ai_edge_litert` XNNPACK CPU, 8 threads, Native `GELU` + `accurate_qd8_afp32` + 200K Head Protection)

| Model | FP32 Size | FP16 (`ML Drift`) | `QD8` Size | `QD8` CPU p50 (8T) | Peak RAM (`VmHWM`) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **WeDetect-Tiny Vision** | 149.2 MB | 74.9 MB | **52.3 MB** (2.9×) | **85.6 ms (11.7 FPS, 2.6×)** | **484 MiB (-45%)** | 630 ops; E2E+NMS **89.0 ms (11.2 FPS)**; COCO `ΔmAP=-0.11` |
| **WeDetect-Base Vision** | 428.6 MB | 214.8 MB | **133.1 MB** (3.2×) | **199.8 ms (5.0 FPS, 2.8×)** | **709 MiB (-59%)** | 1,050 ops; COCO `N=500` `mAP=56.44` (`ΔmAP=-0.08`, `+0.15` vs WI8) |
| **WeDetect-Large Vision** | 940.9 MB | 471.1 MB | **255.7 MB** (3.7×) | **1,313.9 ms (0.76 FPS, 3.4×)** | **1,698 MiB (-63%)** | 1280px; saves **2.83 GB RAM**; COCO `N=500` `mAP=58.42` (`+0.04` vs FP16) |
| **WeDetect-Base-Uni** | 431.0 MB | — | **135.5 MB** (3.2×) | **200.0 ms (5.0 FPS, 2.8×)** | **773 MiB (-57%)** | Universal proposal network |
| **WeDetect-Large-Uni** | 943.2 MB | — | **258.0 MB** (3.7×) | **1,316.8 ms (0.76 FPS, 3.4×)** | **1,899 MiB (-60%)** | 1280px universal proposal network |
| **Tiny / Base Text (`XLM-R-Base`)** | 1112.4 MB | — | **281.7 MB (G8) / 185.7 MB (G4)** | **8.6 ms (116 FPS, 2.0×) / 8.9 ms** | **388 MiB** | `cos = 0.9999 / 0.9983`, 629 ops |
| **Large Text (`XLM-R-Large`)** | ~1470 MB | — | **566.1 MB (G8) / 438.1 MB (G4)** | **25.3 ms (39.5 FPS, 1.9×) / 26.1 ms** | **811 MiB** | `cos = 0.9984 / 0.9984`, 1,205 ops |

### 3. Real-Dataset Accuracy & Multi-Runtime Parity vs CVPR 2026 Paper (`arXiv:2512.12309`)

| Benchmark / Metric | Variant | Paper (PyTorch) | **JAX 0.12 GPU** | **Quantized / Edge Deployment Parity** |
| :--- | :--- | ---: | ---: | :--- |
| **COCO `val2017` `mAP`** (5,000 imgs) | Tiny / Base / Large | 44.9 / 52.1 / 54.5 | **44.90 / 52.20 (`52.46` TTA) / 54.40** | **`Large MXFP8` (5k): `54.42 mAP`**; LiteRT `GELU+QD8` (`N=500`): `ΔmAP = -0.11 / -0.08 / +0.04 AP` (4.2×–5.0× faster) |
| **LVIS `v1 minival` Fixed-AP** (4,809 imgs, 1,203 cls) | Tiny / Base / Large | 37.4 / 47.3 / 55.0 | **37.45 / 47.20 / 54.79** | Pure-NumPy federated `LVISEval` (`APr/c/f` verified) |
| **ODinW-13 Macro `mAP`** (13 wild datasets) | Tiny / Base / Large | 46.4 / 53.1 / — | **46.73 / 53.43 / 45.18** | CUDA 13 Blackwell `N=1` strided-batched FP16 GEMM guard |
| **Proposal Recall `AR@100 / AR@300`** (COCO 5k) | Base-Uni / Large-Uni | 66.7/69.6 \| 69.3/73.2 | **66.88/69.76 \| 69.27/73.18** | `R@300@0.5 = 92.37% / 95.31%` |
| **Object Retrieval `Macro F1`** (COCO 80 @ `0.2`) | Base-Uni / Large-Uni | 82.5% / 83.6% | **82.58% / 83.56%** | LVIS `minival` (804 cls) `Macro Recall = 60.71% / 67.88%` |
| **RefCOCO/+/g 8-Split Avg `P@1`** (22,770 queries) | Ref-2B / Ref-4B | 91.30% / 93.20% | **91.44% (33.2 q/s) / 93.25% (16.2 q/s)** | **`4B NVFP4`**: **`91.96%` (27.9 q/s, `2.74GB`)**; `2B NVFP4`: `88.78%` (40.0 q/s, `1.35GB`); `refcoco_val` `MXFP8`: **`94.15% / 95.62%`**, `FP8-Fast`: **`94.28% / 95.36%`**, `W4A16`: `92.63% / 94.20%` |
| **HumanRef `DensityF1@50`** (6,000 queries) | Ref-2B / Ref-4B | 79.8% / 81.8% | **79.85% / 81.58%** (`@ thr=0.3`) | `@ thr=0.5` Rejection Acc = `73.60% / 75.50%` |

---

## Quick Start

```bash
# 1. Static checks & 8-virtual-CPU Shardy + package-wide jaxtyping+beartype invariant test suite
ruff check . && ruff format --check . && pyrefly check
pytest -v

# 2. Pure JAX inference CLIs (Open-Vocab, Prompt-Free Anything, 2-Stage Referring & Generative VLM)
python3 scripts/infer_wedetect.py --variant base --image assets/demo.jpeg --text "鞋,床,人,椅子,桌子,画,灯,枕头" --output pred_ov.jpg
python3 scripts/infer_anything.py --variant large --image assets/demo.jpeg --output pred_anything.jpg
python3 scripts/infer_wedetect_ref.py --variant 2b --uni-variant base --image assets/demo.jpeg --query "床头灯" --output pred_ref.jpg
python3 scripts/infer_wedetect_ref.py --variant 2b --image assets/demo.jpeg --generative --kv-quant fp8 --boxes "404.8,204.5,596.5,514.4" --query "Describe <object>."

# 3. 3-Tab Gradio Web UI
python3 scripts/wedetect_unified_app.py --port 7860

# 4. Distributed Shardy Training (WeDetect & WeDetect-Ref Stages 1-3)
python3 scripts/train_wedetect.py --mode ov_mask_refine --variant base --ann-file /path/to/train.json --img-dir /path/to/imgs
python3 scripts/train_wedetect_ref.py --stage 3 --variant 2b --dataset-json /path/to/ref_sft.json --data-folder /path/to/imgs --use-lora

# 5. Evaluation Suites (COCO mAP + TTA, LVIS Fixed-AP, ODinW-13, Proposal AR@100/300, Retrieval, Ref 7 Benchmarks, LiteRT/PJRT COCO Parity)
python3 scripts/eval_coco.py --variant base --ann-file /path/to/instances_val2017.json --img-dir /path/to/val2017 --tta
python3 scripts/eval_lvis.py --variant base --ann-file /path/to/lvis_v1_minival_inserted_image_name.json --img-dir /path/to/coco
python3 scripts/eval_odinw.py --variant base --manifest /path/to/odinw13_manifest.json --subset odinw13
python3 scripts/eval_recall.py --variant large --dataset coco --ann-file /path/to/instances_val2017.json --img-dir /path/to/val2017
python3 scripts/eval_retrieval.py extract --variant large --dataset lvis --ann-file /path/to/lvis_v1_val.json --img-dir /path/to/coco --output lvis_emb.npz
python3 scripts/eval_grounding.py --dataset refcoco --variant 4b --ann-file /path/to/eval_refcoco --img-dir /path/to/coco2014 --proposals-json /path/to/refcoco_proposals_all.json
python3 scripts/eval_deploy_coco.py --ann-file /path/to/instances_val2017.json --img-dir /path/to/val2017 --num-images 500

# 6. Zero-Python C++20 Direct PJRT 2-Stage GPU Engine (plugin-free artifact validation + single-shot or --batch-jsonl streaming)
bash cpp_pjrt/build.sh
./cpp_pjrt/wedetect_pjrt_runner --check-artifacts --manifest exports/pjrt/wedetect_base_uni_fused_fp16/wedetect_base_uni_fused_fp16_manifest.txt --check-inputs
./cpp_pjrt/wedetect_pjrt_runner \
  --pipeline ref \
  --plugin /path/to/jax_plugins/xla_cuda13/xla_cuda_plugin.so \
  --image assets/demo.jpeg --query "床头灯" \
  --uni-manifest exports/pjrt/wedetect_base_uni_fused_fp16/wedetect_base_uni_fused_fp16_manifest.txt \
  --uni-aot exports/pjrt/wedetect_base_uni_fused_fp16/wedetect_base_uni_fused_fp16_sm120.pjrt \
  --ref-manifest exports/pjrt/wedetect_ref_2b_fused_nvfp4_cudnn/wedetect_ref_2b_fused_nvfp4_cudnn_manifest.txt \
  --ref-aot exports/pjrt/wedetect_ref_2b_fused_nvfp4_cudnn/wedetect_ref_2b_fused_nvfp4_cudnn_sm120.pjrt \
  --tokenizer-dir assets/tokenizers/qwen3-vl
# Streaming mode: replace --image/--query with `--batch-jsonl -` and pipe `{"image":"...","query":"..."}` lines on stdin!
```

---

## License

Licensed under the GNU General Public License v3.0 (GPL-3.0) (see [LICENSE](LICENSE)), inherited from [`WeChatCV/WeDetect`](https://github.com/WeChatCV/WeDetect).

If you use WeDetect or WeDetect-JAX in research, please cite the original CVPR 2026 paper:

```bibtex
@article{fu2025wedetect,
  title={WeDetect: Fast Open-Vocabulary Object Detection as Retrieval},
  author={Fu, Shenghao and Yang, Qize and Mo, Qijie and Yan, Junkai and Wei, Xihan and Meng, Jingke and Xie, Xiaohua and Zheng, Wei-Shi},
  journal={arXiv preprint arXiv:2512.12309},
  year={2025}
}
```
