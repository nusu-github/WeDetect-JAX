# wedetect-pjrt

Zero-Python Rust 2024 inference CLI executing `wedetect_pjrt_v1` AOT bundles directly against the OpenXLA PJRT C API (`CPU`, `CUDA`, and `TPU`).

## Build

Requires Rust 1.85+ (Edition 2024) and no Python or C++ toolchain:

```bash
cd native/wedetect-pjrt-rs
cargo build --release
```

The compiled binary is written to `target/release/wedetect-pjrt`.

## Exporting Compatible Bundles

Generate a `wedetect_pjrt_v1` bundle from `WeDetect-JAX`:

```bash
# Closed-vocabulary reparameterized detector (images -> scores, bboxes)
uv run wedetect-jax export --model wedetect_base --mode wedetect_reparam --format pjrt \
    --embeddings coco_embeddings.npy --class-names coco_classes.json -o artifacts/wedetect_reparam_pjrt

# Open-vocabulary detector (images, text_embeddings -> scores, bboxes)
uv run wedetect-jax export --model wedetect_base --mode wedetect_ov --format pjrt \
    --num-classes 80 -o artifacts/wedetect_ov_pjrt

# WeDetect-Uni universal proposal & retrieval encoder (images -> scores, bboxes, embeds)
uv run wedetect-jax export --model wedetect_base_uni --mode wedetect_uni --format pjrt \
    -o artifacts/wedetect_uni_pjrt
```

## CLI Usage

Every runtime command (`detect`, `propose`, `anything`, `benchmark`) accepts `--bundle <DIR>`, optional `--plugin <PATH>` (or `WEDETECT_PJRT_PLUGIN`), `--allocator {default,bfc,cuda_async,platform}`, and `--preallocate {true,false}`.

```bash
# Inspect metadata.json and payload type (AOT PJRT vs VHLO StableHLO) without loading a plugin
wedetect-pjrt inspect --bundle artifacts/wedetect_uni_pjrt [--json]

# Closed-vocabulary detection (wedetect_reparam)
wedetect-pjrt detect --bundle artifacts/wedetect_reparam_pjrt \
    --image photo.jpg --score-thr 0.25 --iou-thr 0.7 --max-dets 300 \
    --json det.json --output det.png

# Open-vocabulary detection (wedetect_ov) with precomputed [K, 768] float32 .npy embeddings
wedetect-pjrt detect --bundle artifacts/wedetect_ov_pjrt \
    --image photo.jpg --text-embeddings class_embeds.npy --class-names classes.json \
    --score-thr 0.25 --output det_ov.png

# WeDetect-Uni class-agnostic proposals (optionally saving kept [M, 768] float32 embeddings)
wedetect-pjrt propose --bundle artifacts/wedetect_uni_pjrt \
    --image photo.jpg --score-thr 0.1 --iou-thr 0.7 --keep-top-k 100 \
    --embeddings-output proposal_embeds.npy --json props.json --output props.png

# WeDetect-Anything prompt-free detection against an open-world vocabulary .npy bank
wedetect-pjrt anything --bundle artifacts/wedetect_uni_pjrt \
    --image photo.jpg --vocab-embeddings prompt_free.npy --vocab-names prompt_free_names.json \
    --score-thr 0.1 --iou-thr 0.7 --keep-top-k 100 --match-thr 0.4 \
    --json anything.json --output anything.png

# Warmup + timed execution latency (mean, median, p95, min/max) and FPS
wedetect-pjrt benchmark --bundle artifacts/wedetect_uni_pjrt --warmup 3 --iterations 20
```

## `wedetect_pjrt_v1` Bundle Format

A bundle directory contains `metadata.json` and the serialized executable (`executable.pjrt` by default, or raw VHLO StableHLO bytecode detected automatically via the `ML\xefR` magic header and compiled via `PJRT_Client_Compile`):

```json
{
  "format": "wedetect_pjrt_v1",
  "mode": "wedetect_uni",
  "model_name": "wedetect_base_uni",
  "platform": "cpu",
  "executable_file": "executable.pjrt",
  "const_args": 0,
  "stripped_ifrt_header_bytes": 102,
  "input_size": [640, 640],
  "inputs": [
    { "name": "images", "shape": [1, 640, 640, 3], "dtype": "float32" }
  ],
  "outputs": [
    { "name": "scores", "shape": [1, 8400, 256], "dtype": "float32" },
    { "name": "bboxes", "shape": [1, 8400, 4], "dtype": "float32" },
    { "name": "embeds", "shape": [1, 8400, 768], "dtype": "float32" }
  ],
  "grid_sizes": [6400, 1600, 400],
  "logit_scale_exp": [0.060884383, 0.19966304, 0.27937073],
  "bias": [-12.315344, -10.9335, -9.573644]
}
```

Supported `mode` values: `wedetect_reparam`, `wedetect_ov`, `wedetect_uni`, `wedetect_text`. Supported tensor dtypes: `float32`, `float16`, `bfloat16`, `int32`, `int64`, `uint8`, `bool`. `const_args` must be `0` (all weights embedded as HLO constants).

## PJRT Plugin Discovery

`wedetect-pjrt` dynamically loads the PJRT plugin shared library (`GetPjrtApi`) using the following precedence order (filtered by `metadata.json`'s `platform` field):

1. Explicit CLI flag: `--plugin /path/to/plugin.so`
2. Environment variables: `WEDETECT_PJRT_PLUGIN`, followed by platform-specific overrides (`PJRT_CUDA_PLUGIN_PATH`, `PJRT_CPU_PLUGIN_PATH`, `TPU_LIBRARY_PATH`), then generic `PJRT_PLUGIN_PATH`
3. Local virtual environments (`.venv`, `../.venv`, `../../.venv` site-packages):
   - CUDA: `jax_plugins/xla_cuda{13,12,}/xla_cuda_plugin.so`
   - CPU: `jaxlib/pjrt_c_api_cpu_plugin.so` or `jax_plugins/xla_cpu/pjrt_c_api_cpu_plugin.so`
   - TPU: `libtpu/libtpu.so`
4. System library directories (`/usr/local/lib`, `/usr/lib`)

## Testing & Linting

```bash
cd native/wedetect-pjrt-rs
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## License

Licensed under **GNU General Public License v3.0 (GPL-3.0)** — see the repository root [LICENSE](../../LICENSE).
