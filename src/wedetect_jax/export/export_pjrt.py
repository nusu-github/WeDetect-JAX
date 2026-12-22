"""Export Flax NNX models to StableHLO VHLO + manifest for zero-Python Direct PJRT C++ GPU execution."""

import functools
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from jax import export as jexport

_DTYPE_TO_STR = {
    jnp.dtype(jnp.float32): "F32",
    jnp.dtype(jnp.float16): "F16",
    jnp.dtype(jnp.bfloat16): "BF16",
    jnp.dtype(jnp.int32): "S32",
    jnp.dtype(jnp.int64): "S64",
    jnp.dtype(jnp.uint8): "U8",
    jnp.dtype(jnp.int8): "S8",
    jnp.dtype(jnp.bool_): "BOOL",
    jnp.dtype(jnp.float8_e4m3fn): "F8_E4M3",
    jnp.dtype(jnp.float8_e8m0fnu): "F8_E8M0",
    jnp.dtype(jnp.int4): "S4",
    jnp.dtype(jnp.float4_e2m1fn): "F4_E2M1",
}


def _dtype_str(dt: Any) -> str:
    return _DTYPE_TO_STR[jnp.dtype(dt)]


def _shape_str(shape: Sequence[int]) -> str:
    return "scalar" if len(shape) == 0 else "x".join(str(d) for d in shape)


def _array_to_raw_bytes(arr: Any) -> bytes:
    """Serialize a JAX or NumPy array (including bfloat16/float8) to raw contiguous bytes."""
    np_arr = np.ascontiguousarray(np.asarray(arr))
    return np_arr.tobytes()


@functools.partial(
    jax.jit,
    static_argnames=("graphdef", "weight_paths", "call_fn", "n_weights"),
)
def _flat_export_forward(
    *all_args: Any,
    graphdef: Any,
    weight_paths: tuple[tuple[Any, ...], ...],
    call_fn: Callable[..., Any],
    n_weights: int,
) -> tuple[jax.Array, ...]:
    w_leaves = all_args[:n_weights]
    rt_inputs = all_args[n_weights:]
    rebuilt_state = nnx.from_flat_state(list(zip(weight_paths, w_leaves, strict=True)))
    rebuilt_mod = nnx.merge(graphdef, rebuilt_state)
    out = call_fn(rebuilt_mod, *rt_inputs)
    if isinstance(out, tuple):
        return out
    return (out,)


def export_nnx_module_for_pjrt(
    module: nnx.Module,
    call_fn: Callable[..., Any],
    safetensors_path: str | Path,
    sample_inputs: Sequence[tuple[str, Any]],
    output_names: Sequence[str],
    out_dir: str | Path,
    model_name: str,
    platform: str = "cuda",
    allow_cudnn_fmha: bool = True,
    allow_block_scaled_dot: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an NNX module to portable StableHLO VHLO + relocatable Direct PJRT manifest + golden I/O.

    Weights are passed as flat StableHLO arguments (loaded directly from ``safetensors_path``
    into GPU VRAM once by ``wedetect_pjrt_runner``), keeping the ``.vhlo`` graph compact
    even for 4B-parameter models like WeDetect-Ref-4B. All paths inside ``manifest.txt``
    are written relative to ``out_dir`` so exported artifacts are 100% relocatable across hosts.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()

    graphdef, state = nnx.split(module)
    flat_state = list(nnx.to_flat_state(state))
    weight_paths = tuple(tuple(p) for p, _ in flat_state)
    weight_keys = [".".join(str(p) for p in path) for path in weight_paths]
    weight_specs = [jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) for _, leaf in flat_state]
    n_weights = len(weight_specs)

    input_arrays = [jnp.asarray(arr) for _, arr in sample_inputs]
    input_specs = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in input_arrays]

    # 1. Export portable StableHLO VHLO bytecode via top-level jax.export.
    # For Turing SM 7.5+ portable exports, pass allow_cudnn_fmha=False so jax.export
    # guarantees zero SM 80+ __cudnn$fmha custom calls in the exported VHLO graph.
    disabled_list: list[Any] = []
    if platform == "cuda" and allow_cudnn_fmha:
        disabled_list.extend(
            [
                jexport.DisabledSafetyCheck.custom_call("__cudnn$fmhaSoftmax"),
                jexport.DisabledSafetyCheck.custom_call("__cudnn$fmhaScaleBiasSoftmax"),
                jexport.DisabledSafetyCheck.custom_call("__cudnn$fmhaSoftmaxDropout"),
                jexport.DisabledSafetyCheck.custom_call("__cudnn$fmhaScaleBiasMaskSoftmax"),
            ]
        )
    if platform == "cuda" and allow_block_scaled_dot:
        disabled_list.append(jexport.DisabledSafetyCheck.custom_call("__op$block_scaled_dot"))
    disabled_checks = tuple(disabled_list)
    exported = jexport.export(
        _flat_export_forward,
        platforms=(platform,),
        disabled_checks=disabled_checks,
    )(
        *weight_specs,
        *input_specs,
        graphdef=graphdef,
        weight_paths=weight_paths,
        call_fn=call_fn,
        n_weights=n_weights,
    )
    vhlo_path = out_dir / f"{model_name}.vhlo"
    vhlo_path.write_bytes(exported.mlir_module_serialized)

    # 2. Compute golden JAX reference outputs for C++ parity verification
    weight_arrays = [leaf for _, leaf in flat_state]
    jax_outs = _flat_export_forward(
        *weight_arrays,
        *input_arrays,
        graphdef=graphdef,
        weight_paths=weight_paths,
        call_fn=call_fn,
        n_weights=n_weights,
    )
    jax_outs_np = [np.asarray(o) for o in jax_outs]
    if len(jax_outs_np) != len(output_names):
        raise ValueError(f"Expected {len(output_names)} outputs, got {len(jax_outs_np)}")

    # 3. Dump runtime inputs & golden reference outputs as raw .bin files
    in_bin_paths: list[Path] = []
    for name, arr in zip((n for n, _ in sample_inputs), input_arrays, strict=True):
        p = out_dir / f"{model_name}_in_{name}.bin"
        p.write_bytes(_array_to_raw_bytes(arr))
        in_bin_paths.append(p)

    out_bin_paths: list[Path] = []
    golden_bin_paths: list[Path] = []
    for name, arr_np in zip(output_names, jax_outs_np, strict=True):
        gp = out_dir / f"{model_name}_golden_{name}.bin"
        gp.write_bytes(_array_to_raw_bytes(arr_np))
        golden_bin_paths.append(gp)
        out_bin_paths.append(out_dir / f"{model_name}_pjrt_out_{name}.bin")

    # 4. Write relocatable manifest.txt (relative paths resolved against manifest parent dir)
    rel_sf = os.path.relpath(Path(safetensors_path).resolve(), out_dir_resolved)
    manifest_lines = [
        f"# Direct PJRT C++ manifest for {model_name}",
        f"SAFETENSORS {rel_sf}",
    ]
    if metadata:
        for mk, mv in metadata.items():
            manifest_lines.append(f"META {mk} {mv}")
    for key, spec in zip(weight_keys, weight_specs, strict=True):
        manifest_lines.append(f"WEIGHT {key} {_dtype_str(spec.dtype)} {_shape_str(spec.shape)}")
    for (name, _), spec, bp in zip(sample_inputs, input_specs, in_bin_paths, strict=True):
        manifest_lines.append(
            f"INPUT {name} {_dtype_str(spec.dtype)} {_shape_str(spec.shape)} {bp.name}"
        )
    for name, arr_np, op in zip(output_names, jax_outs_np, out_bin_paths, strict=True):
        manifest_lines.append(
            f"OUTPUT {name} {_dtype_str(arr_np.dtype)} {_shape_str(arr_np.shape)} {op.name}"
        )

    manifest_path = out_dir / f"{model_name}_manifest.txt"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    return {
        "vhlo": vhlo_path,
        "manifest": manifest_path,
        "pjrt_out_paths": out_bin_paths,
        "golden_out_paths": golden_bin_paths,
        "jax_outputs": jax_outs_np,
    }


def _pjrt_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")
    xla_flags = env.get("XLA_FLAGS", "")
    if "--xla_gpu_enable_command_buffer" not in xla_flags:
        xla_flags = (
            xla_flags + " --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL"
        ).strip()
        env["XLA_FLAGS"] = xla_flags
    return env


def run_pjrt_cpp_binary(
    runner_bin: str | Path,
    plugin_path: str | Path,
    manifest_path: str | Path,
    vhlo_path: str | Path | None = None,
    aot_path: str | Path | None = None,
    aot_cache_path: str | Path | None = None,
    save_aot_path: str | Path | None = None,
    weights_override: str | Path | None = None,
    warmup: int = 3,
    iters: int = 20,
) -> str:
    """Invoke the zero-Python C++ Direct PJRT GPU runner in single-manifest mode."""
    cmd = [
        str(runner_bin),
        "--plugin",
        str(plugin_path),
        "--manifest",
        str(manifest_path),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
    ]
    if aot_path is not None:
        cmd += ["--aot", str(aot_path)]
    elif vhlo_path is not None:
        cmd += ["--vhlo", str(vhlo_path)]
    else:
        raise ValueError("Must specify either vhlo_path or aot_path")
    if aot_cache_path is not None:
        cmd += ["--aot-cache", str(aot_cache_path)]
    if save_aot_path is not None:
        cmd += ["--save-aot", str(save_aot_path)]
    if weights_override is not None:
        cmd += ["--weights", str(weights_override)]

    proc = subprocess.run(
        cmd, capture_output=True, text=True, check=True, env=_pjrt_subprocess_env()
    )
    return proc.stdout.strip()


def run_pjrt_cpp_pipeline(
    runner_bin: str | Path,
    plugin_path: str | Path,
    pipeline: str,
    extra_args: Sequence[str],
) -> str:
    """Invoke ``wedetect_pjrt_runner --pipeline <ref|wedetect|anything|test-tokenizers>``."""
    cmd = [
        str(runner_bin),
        "--pipeline",
        pipeline,
        "--plugin",
        str(plugin_path),
        *extra_args,
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, check=True, env=_pjrt_subprocess_env()
    )
    return proc.stdout.strip()
