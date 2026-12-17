# wedetect-jax

Pure JAX 0.12 / Flax NNX port of the complete WeDetect model family (`WeDetect`, `WeDetect-Uni` / `WeDetect-Anything`, `WeDetect-Ref` 2B & 4B) optimized across **NVIDIA Turing (SM 7.5, non-BF16)**, **Ampere/Ada/Hopper/Blackwell (SM 8.0–12.0)**, zero-Python **Direct PJRT C++ AOT** serving, and **LiteRT** edge deployment.

## Architecture & Multi-Generation Optimizations

- **Core stack**: `jax>=0.12.1`, `flax>=0.12.12` (NNX), `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`, `qwix>=0.1.10`, `litert-converter>=0.6.0`, `ai-edge-litert>=2.3.0`. Zero `mmcv`/`mmdet`/`mmengine`/`transformers Flax*`/`jax2tf` dependencies.
- **WeDetect & WeDetect-Uni (`WeDetectVisionTower`, `WeDetectProposalTower`)**:
  - Native `NHWC` `ConvNeXt` + `CSPRepBiFPANNeck` + `YOLOWorldHead`.
  - **FP64 Inference Folding (`fused=True`)**: Mathematically folds all ~50 `BatchNorm` layers (neck, head, and `BNContrastiveHead`) and ConvNeXt `LayerScale` (`gamma`) into adjacent `Conv`/`Linear` weights in FP64 before casting to **FP16** (peak Tensor Core throughput on **Turing SM 7.5 through Blackwell SM 12.0**, with 10×–30× tighter score accuracy than unfused BF16 and up to 16% faster Edge LiteRT CPU inference).
- **Language Tower (`XLMRobertaTextTower`)**: Pure Flax NNX XLM-RoBERTa with FP32 additive attention masking (`0.0 / -1e9`) so FP16 on Turing never produces `0 * -inf = NaN`.
- **Referring Grounding (`WeDetectRefModel`, Qwen3-VL 2B / 4B)**:
  - **Fused QKV (`qkv_proj`) & Gate+Up (`gate_up_proj`)** projections (140→56 GEMMs on 2B, 180→72 GEMMs on 4B).
  - **Exact Last-Layer `<object>` Token Pruning**: Skips ~96% of attention, `o_proj`, SwiGLU MLP, and final `RMSNorm` on non-`<object>` tokens in the last decoder layer with zero numerical approximation.
  - **Turing SM 7.5+ Portable Attention (`attn_impl="turing_chunked"`)**: Q-chunked FP16-accumulate bidirectional ViT attention (FP32 softmax) + XLA GQA LLM attention — **100% pure StableHLO** (`allow_cudnn_fmha=False`, zero SM 80+ `__cudnn$fmha` custom calls), **1.85–2.0× faster** than naive XLA and **14× lower ViT attention VRAM**.
  - **Turing-Native INT8 Tensor Core `QuantizedLinear` (`w8a8` / `w8a16`)**: Pure Flax NNX per-token INT8 × per-channel INT8 → INT32 → FP32-scale → FP16 linear layer (bypasses Qwix 0.1.10's FP16 zeroing bug, halves VRAM to **3.05 GB / 5.74 GB** so both 2B & 4B fit on 8–16 GB Turing GPUs like Tesla T4 / RTX 2080 Ti).
  - **Auto GPU Profile (`detect_gpu_profile()`)**: Automatically picks `turing_chunked` + `FP16/W8A8` on SM 7.5, `cudnn` + `W8A8` on SM 8.0–8.6, and `cudnn` + `FP8/W8A8` on SM 8.9+.
- **Zero-Python GPU Runner (`cpp_pjrt/wedetect_pjrt_runner`)**: Direct PJRT C API binary (`dlopen("xla_cuda_plugin.so")`) with zero-copy POSIX `mmap` + async pipelined H2D DMA Safetensors weight upload and XLA GPU Command Buffers (CUDA Graphs) (`J-FFI-BOUNDARY`).

## Benchmarks

### NVIDIA RTX PRO 6000 Blackwell (CUDA 13.0, Batch=1, p50 latency, CUDA Graphs enabled)

#### Detectors (Fused Conv+BN+LayerScale FP16 — 100% Turing SM 7.5+ Portable)

| Model | Input | PyTorch BF16 Eager | JAX Fused FP32 | JAX Fused FP16 | Direct PJRT C++ FP16 AOT | Weights | AOT Load |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Tiny** | `640×640` | 4.74 ms (211 FPS) | 3.47 ms (288 FPS) | 2.02 ms (494 FPS) | **2.02 ms (495 FPS)** | 74.6 MB | 21 ms |
| **WeDetect-Base** | `640×640` | 7.72 ms (130 FPS) | 7.13 ms (140 FPS) | **4.17 ms (240 FPS)** | 4.24 ms (236 FPS) | 214.2 MB | 37 ms |
| **WeDetect-Large** | `1280×1280` | 25.95 ms (39 FPS) | 29.53 ms (34 FPS) | 15.30 ms (65 FPS) | **15.25 ms (66 FPS)** | 470.3 MB | 34 ms |
| **WeDetect-Base-Uni** | `640×640` | — | — | 4.19 ms (238 FPS) | **4.17 ms (240 FPS)** | 214.6 MB | 35 ms |
| **WeDetect-Large-Uni** | `1280×1280` | — | — | 15.37 ms (65 FPS) | **15.30 ms (65 FPS)** | 470.7 MB | 35 ms |

#### WeDetect-Ref 2B & 4B (42 proposals, S=989, Fused QKV/Gate+Up + Last-Layer Pruning, Zero-Python Direct PJRT C++ AOT)

| Model | Naive XLA FP16 (Before) | Turing SM 7.5+ Portable FP16 (`turing_chunked`) | Turing SM 7.5+ Portable W8A8 INT8 (`turing_chunked`) | SM 8.0+ W8A8 INT8 (`cudnn`) | SM 8.9+ Qwix FP8 (`cudnn`) | W8A8 / FP8 VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Ref-2B** | 68.57 ms (14.6 FPS) | **37.16 ms (26.9 FPS)** (`cos=0.99994`) | **35.39 ms (28.3 FPS)** (`cos=0.99963`) | **23.43 ms (42.7 FPS)** (`cos=0.99979`) | **22.61 ms (44.2 FPS)** (`cos=0.99914`) | **3.05 GB** |
| **WeDetect-Ref-4B** | — | **56.64 ms (17.7 FPS)** (`cos=0.99986`) | **51.48 ms (19.4 FPS)** (`cos=0.99617`) | **35.46 ms (28.2 FPS)** (`cos=0.99988`) | **33.90 ms (29.5 FPS)** (`cos=0.98941`) | **5.74 GB** |

*All `Turing SM 7.5+ Portable` `.vhlo` graphs are exported with `allow_cudnn_fmha=False` (zero SM 80+ cuDNN FMHA custom calls, zero BF16, zero FP8). On a Turing GPU (e.g. Tesla T4 / RTX 2080 Ti), compile the `.vhlo` once with `--vhlo ... --save-aot turing.pjrt` and serve from `turing.pjrt`.*

### Edge LiteRT (`.tflite`, Conv+BN+LayerScale Folded, `ai_edge_litert` XNNPACK CPU, 8 threads)

| Model | FP32 Size | FP32 p50 | INT8 (`dynamic_wi8_afp32`) Size | INT8 p50 | Size Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **WeDetect-Tiny Vision** | 149.4 MB | 218.2 ms (4.6 FPS) | **38.4 MB** | **172.0 ms (5.8 FPS)** | **3.9×** |
| **WeDetect-Base Vision** | 428.8 MB | 566.6 ms (1.8 FPS) | **109.6 MB** | **415.1 ms (2.4 FPS)** | **3.9×** |
| **WeDetect-Large Vision** | 941.1 MB | 4489.1 ms (0.2 FPS) | **238.7 MB** | **3243.8 ms (0.3 FPS)** | **3.9×** |
| **WeDetect-Base-Uni** | 431.2 MB | 562.2 ms (1.8 FPS) | **110.2 MB** | **396.5 ms (2.5 FPS)** | **3.9×** |
| **WeDetect-Large-Uni** | 943.4 MB | 4496.7 ms (0.2 FPS) | **239.3 MB** | **3177.4 ms (0.3 FPS)** | **3.9×** |
| **XLM-RoBERTa-Base Text** | 1112.4 MB | 23.8 ms (42.0 FPS) | **856.8 MB** | **10.9 ms (91.7 FPS)** | **1.3×** |

## Quick Start

```bash
# Install editable package & run 9-test CPU invariant suite
pip install -e . --no-deps
JAX_PLATFORMS=cpu pytest -v tests/test_invariants.py

# Pure JAX inference demos
python3 scripts/demo_infer.py --mode wedetect --variant base --image assets/demo.jpeg --text "鞋,床,桌子,画"
python3 scripts/demo_infer.py --mode anything --variant base --image assets/demo.jpeg

# Zero-Python Direct PJRT C++ GPU runner:
bash cpp_pjrt/build.sh

# On Turing (SM 7.5, e.g. Tesla T4 / RTX 2080 Ti) — compile portable .vhlo once -> AOT .pjrt:
./cpp_pjrt/wedetect_pjrt_runner \
  --plugin /path/to/xla_cuda_plugin.so \
  --manifest exports/pjrt/wedetect_ref_2b_turing_w8a8/wedetect_ref_2b_turing_w8a8_manifest.txt \
  --vhlo exports/pjrt/wedetect_ref_2b_turing_w8a8/wedetect_ref_2b_turing_w8a8.vhlo \
  --save-aot wedetect_ref_2b_turing_w8a8_sm75.pjrt --warmup 3 --iters 20

# On Blackwell / SM 8.9+ — load precompiled FP8 AOT .pjrt in ~145ms:
./cpp_pjrt/wedetect_pjrt_runner \
  --plugin /usr/local/lib/python3.13/dist-packages/jax_plugins/xla_cuda13/xla_cuda_plugin.so \
  --manifest exports/pjrt/wedetect_ref_2b_fused_fp8_cudnn/wedetect_ref_2b_fused_fp8_cudnn_manifest.txt \
  --aot exports/pjrt/wedetect_ref_2b_fused_fp8_cudnn/wedetect_ref_2b_fused_fp8_cudnn.pjrt \
  --warmup 5 --iters 30
```
