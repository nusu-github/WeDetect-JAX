#!/usr/bin/env python3
"""Generate L2-normalized class vocabulary embeddings (.npy) for WeDetect / WeDetect-Anything.

Pure JAX port of ``wedetect_anything/generate_class_embedding.py`` supporting Base (12L)
and Large (24L) XLM-RoBERTa text towers without ``transformers`` or ``torch``.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from wedetect_jax.config import WeDetectConfig
from wedetect_jax.data.vocab import PROMPT_FREE_VOCAB_ZH
from wedetect_jax.models.xlm_roberta import tokenize_xlmr_prompts
from wedetect_jax.runtime import enable_xla_persistent_cache
from wedetect_jax.weights import load_text_safetensors

ROOT = Path(__file__).resolve().parents[1]


def _parse_vocab_input(vocab_arg: str) -> list[str]:
    if vocab_arg == "prompt_free":
        return list(PROMPT_FREE_VOCAB_ZH)
    p = Path(vocab_arg)
    if p.is_file():
        if p.suffix == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw and isinstance(raw[0], list):
                return [str(syns[0]) for syns in raw]
            return [str(x) for x in raw]
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [s.strip() for s in vocab_arg.split(",") if s.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate WeDetect class embedding bank (.npy).")
    parser.add_argument("--variant", choices=["tiny", "base", "large"], default="base")
    parser.add_argument("--text-checkpoint", default="")
    parser.add_argument(
        "--vocab",
        default="prompt_free",
        help="'prompt_free', path to .json/.txt, or comma-separated class names",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=32)
    parser.add_argument("--output", required=True, help="Output .npy path")
    args = parser.parse_args()

    enable_xla_persistent_cache(ROOT / ".jax_cache")
    cfg = WeDetectConfig.from_variant(args.variant)
    ckpt = (
        Path(args.text_checkpoint)
        if args.text_checkpoint
        else ROOT / f"checkpoints_jax/wedetect/wedetect_{args.variant}_text_jax.safetensors"
    )
    txt_model = load_text_safetensors(cfg.language_variant, ckpt, dtype=jnp.float32)
    encode_jit = jax.jit(lambda ids, m: txt_model(ids, m, l2_normalize=True))

    names = _parse_vocab_input(args.vocab)
    if not names:
        raise ValueError("Vocabulary is empty.")

    bs = int(args.batch_size)
    dev_chunks: list[jax.Array] = []
    for start in range(0, len(names), bs):
        sub = names[start : start + bs]
        pad_n = bs - len(sub)
        padded = sub + ([""] * pad_n)
        ids, mask = tokenize_xlmr_prompts(
            padded, lang_variant=cfg.language_variant, max_len=args.max_len
        )
        feats = encode_jit(jnp.asarray(ids), jnp.asarray(mask))
        dev_chunks.append(feats[: len(sub)])

    bank = np.asarray(jax.device_get(jnp.concatenate(dev_chunks, axis=0)), dtype=np.float32)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, bank)
    print(f"Saved {bank.shape} float32 embeddings (variant={args.variant}) to {out}")


if __name__ == "__main__":
    main()
