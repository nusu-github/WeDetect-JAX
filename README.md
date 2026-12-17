# wedetect-jax

Pure JAX 0.12 / Flax NNX port of the complete WeDetect model family (`WeDetect`, `WeDetect-Uni` / `WeDetect-Anything`, `WeDetect-Ref` 2B & 4B) optimized for NVIDIA Blackwell GPU, zero-Python Direct PJRT C++ AOT serving, and LiteRT edge deployment.

## Architecture & Contracts

- **Core stack**: `jax>=0.12.1`, `flax>=0.12.12` (NNX), `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`, `qwix>=0.1.10`, `litert-converter>=0.6.0`, `ai-edge-litert>=2.3.0`. Zero `mmcv`/`mmdet`/`mmengine`/`transformers Flax*`/`jax2tf` dependencies.
- **Vision & Proposal Towers (`WeDetectVisionTower`, `WeDetectProposalTower`)**: Native `NHWC` `ConvNeXt` + `CSPRepBiFPANNeck` + `YOLOWorldHead` (`BNContrastiveHead` + DFL box decoding). Input `(B, H, W, 3)` RGB in `[0, 1]`; outputs decoded `bboxes (B, N, 4)` and sigmoid `scores (B, N, K)` (plus `embeds (B, N, 768)` for Uni/Anything).
- **Language Tower (`XLMRobertaTextTower`)**: Pure Flax NNX XLM-RoBERTa (`base` / `large`) + Linear projection + L2 norm. Input `(K, L)` int32 tokens & mask; output `(K, 768)` unit-norm class embeddings.
- **Referring Grounding (`WeDetectRefModel`)**: Pure Flax NNX `Qwen3-VL` (2B / 4B) with 2D axial RoPE, DeepStack visual mergers, 3-scale `ConvTranspose2d`, static-shape `roi_align_nhwc` (`sampling_ratio=2`), interleaved 3D M-RoPE, `cuDNN` FlashAttention, and single-pass `<object>` binary classifier.
- **Zero-Python GPU Runner (`cpp_pjrt/wedetect_pjrt_runner`)**: Direct PJRT C API binary (`dlopen("xla_cuda_plugin.so")`) reading Safetensors weights natively into persistent GPU VRAM and executing portable StableHLO `.vhlo` or precompiled AOT `.pjrt` executables (`J-FFI-BOUNDARY`).
- **Edge Deployment (`export_litert.py`)**: Direct `jax.export` StableHLO -> `litert_converter` -> `.tflite` (FP32 and INT8 `dynamic_wi8_afp32`), benchmarked on `ai_edge_litert` XNNPACK.

## Benchmarks

### NVIDIA RTX PRO 6000 Blackwell (CUDA 13.0, Batch=1, p50 latency)

| Model | Input | PyTorch BF16 Eager | JAX FP32 (TF32) | JAX BF16 | Direct PJRT C++ BF16 AOT | Direct PJRT C++ Qwix FP8 AOT | AOT Load |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Tiny** | `640×640` | 4.74 ms (211 FPS) | 3.55 ms (282 FPS) | 2.06 ms (485 FPS) | **2.06 ms (486 FPS)** | — | 25 ms |
| **WeDetect-Base** | `640×640` | 7.72 ms (130 FPS) | 7.29 ms (137 FPS) | **4.21 ms (237 FPS)** | 4.23 ms (237 FPS) | 4.37 ms (pwconv) | 43 ms |
| **WeDetect-Large** | `1280×1280` | 25.95 ms (39 FPS) | 29.66 ms (34 FPS) | 15.55 ms (64 FPS) | **15.28 ms (65 FPS)** | — | 42 ms |
| **WeDetect-Base-Uni** | `640×640` | — | — | **4.07 ms (246 FPS)** | 4.19 ms (239 FPS) | — | 43 ms |
| **WeDetect-Large-Uni** | `1280×1280` | — | — | 15.57 ms (64 FPS) | **15.33 ms (65 FPS)** | — | 43 ms |
| **WeDetect-Ref-2B** | 38 boxes, S=985 | 40.87 ms\* (24.5 FPS) | — | 27.95 ms (35.8 FPS) | 27.65 ms (36.2 FPS) | **23.08 ms (43.3 FPS)** | 70 / 149 ms |
| **WeDetect-Ref-4B** | 38 boxes, S=985 | 57.45 ms\* (17.4 FPS) | — | 45.16 ms (22.1 FPS) | 45.46 ms (22.0 FPS) | **34.74 ms (28.8 FPS)** | 88 / 182 ms |

*\*PyTorch Ref baseline measures Qwen3-VL backbone only (without 3-scale ConvTranspose + RoIAlign + grounding head); JAX and Direct PJRT C++ timings include the entire end-to-end grounding pipeline.*

### Edge LiteRT (`.tflite`, `ai_edge_litert` XNNPACK CPU, 8 threads)

| Model | FP32 Size | FP32 p50 | FP32 Max Score Diff vs JAX | INT8 (`dynamic_wi8_afp32`) Size | INT8 p50 | Size Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Tiny Vision** | 149.4 MB | 238.0 ms (4.2 FPS) | `1.15e-5` | **38.4 MB** | **202.4 ms (4.9 FPS)** | **3.9×** |
| **WeDetect-Base Vision** | 428.9 MB | 577.6 ms (1.7 FPS) | `1.60e-5` | **109.6 MB** | **414.7 ms (2.4 FPS)** | **3.9×** |
| **WeDetect-Large Vision** | 941.1 MB | 4842.3 ms (0.2 FPS) | `1.16e-4` | **238.7 MB** | **3558.7 ms (0.3 FPS)** | **3.9×** |
| **WeDetect-Base-Uni** | 431.2 MB | 568.6 ms (1.8 FPS) | `1.91e-5` | **110.2 MB** | **471.6 ms (2.1 FPS)** | **3.9×** |
| **WeDetect-Large-Uni** | 943.5 MB | 4598.0 ms (0.2 FPS) | `1.64e-4` | **239.3 MB** | **3151.2 ms (0.3 FPS)** | **3.9×** |
| **XLM-RoBERTa-Base Text** | 1112.4 MB | 28.5 ms (35.0 FPS) | `2.98e-7` | **856.8 MB** | **11.5 ms (87.2 FPS)** | **1.3×** |

## Quick Start

```bash
# Install editable package
pip install -e . --no-deps

# Run invariant test suite on CPU
JAX_PLATFORMS=cpu pytest -v tests/test_invariants.py

# Pure JAX inference demos
python3 scripts/demo_infer.py --mode wedetect --variant base --image assets/demo.jpeg --text "鞋,床,桌子,画"
python3 scripts/demo_infer.py --mode anything --variant base --image assets/demo.jpeg

# Build & run zero-Python Direct PJRT C++ GPU executable (WeDetect-Ref-2B FP8 AOT)
bash cpp_pjrt/build.sh
./cpp_pjrt/wedetect_pjrt_runner \
  --plugin /usr/local/lib/python3.13/dist-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so \
  --manifest exports/pjrt/wedetect_ref_2b_fp8/wedetect_ref_2b_fp8_manifest.txt \
  --aot exports/pjrt/wedetect_ref_2b_fp8/wedetect_ref_2b_fp8.pjrt \
  --warmup 5 --iters 30
```
