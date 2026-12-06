"""Pure ``tokenizers`` / ``sentencepiece`` XLM-RoBERTa tokenizer wrapper.

Loads HuggingFace ``tokenizer.json`` (preferred) or ``sentencepiece.bpe.model``
directly with zero ``transformers`` dependency, preserving exact Fairseq/XLM-R
special token IDs (``bos=0``, ``pad=1``, ``eos=2``, ``unk=3``, ``mask=250001``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

# Canonical XLM-RoBERTa / Fairseq special token IDs.
BOS_TOKEN_ID: int = 0
PAD_TOKEN_ID: int = 1
EOS_TOKEN_ID: int = 2
UNK_TOKEN_ID: int = 3
MASK_TOKEN_ID: int = 250001


class TokenizedBatch(NamedTuple):
    """Padded NumPy batch returned by :class:`XLMRobertaTokenizer`.

    Attributes:
        input_ids: ``int32`` token IDs of shape ``(B, L)``.
        attention_mask: ``int32`` binary mask of shape ``(B, L)`` (``1`` valid, ``0`` pad).
    """

    input_ids: np.ndarray
    attention_mask: np.ndarray


def _sp_id_to_fairseq_id(sp_id: int) -> int:
    """Map raw SentencePiece piece ID to XLM-RoBERTa Fairseq vocabulary ID.

    SentencePiece uses ``<unk>=0, <s>=1, </s>=2`` and regular pieces starting at
    ``3``. Fairseq/XLM-RoBERTa remaps special tokens to ``<s>=0, <pad>=1, </s>=2,
    <unk>=3`` and shifts every regular SentencePiece piece ID up by ``+1``.
    """
    if sp_id == 0:
        return UNK_TOKEN_ID
    if sp_id == 1:
        return BOS_TOKEN_ID
    if sp_id == 2:
        return EOS_TOKEN_ID
    return sp_id + 1


class XLMRobertaTokenizer:
    """Dependency-free XLM-RoBERTa tokenizer backed by ``tokenizers`` or ``sentencepiece``.

    Args:
        backend: Either ``"tokenizers"`` or ``"sentencepiece"``.
        impl: Underlying ``tokenizers.Tokenizer`` or ``sentencepiece.SentencePieceProcessor``.
        max_length: Default maximum sequence length (including ``<s>`` and ``</s>``).
    """

    bos_token_id: int = BOS_TOKEN_ID
    pad_token_id: int = PAD_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    unk_token_id: int = UNK_TOKEN_ID
    mask_token_id: int = MASK_TOKEN_ID

    def __init__(
        self,
        *,
        backend: str,
        impl: Any,
        max_length: int = 512,
    ) -> None:
        if backend not in ("tokenizers", "sentencepiece"):
            msg = f"Unsupported tokenizer backend {backend!r}."
            raise ValueError(msg)
        if max_length < 2:
            msg = f"max_length must be >= 2 to fit BOS/EOS tokens, got {max_length}."
            raise ValueError(msg)
        self._backend = backend
        self._impl = impl
        self.max_length = max_length

    @property
    def backend(self) -> str:
        """Active tokenizer backend name (``'tokenizers'`` or ``'sentencepiece'``)."""
        return self._backend

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | os.PathLike[str],
        *,
        max_length: int = 512,
        prefer_sentencepiece: bool = False,
    ) -> XLMRobertaTokenizer:
        """Load an XLM-RoBERTa tokenizer from a directory or tokenizer file.

        Args:
            path_or_dir: Path to a directory containing ``tokenizer.json`` and/or
                ``sentencepiece.bpe.model``, or a direct path to either file.
            max_length: Default maximum sequence length for truncation.
            prefer_sentencepiece: When given a directory containing both files,
                load ``sentencepiece.bpe.model`` instead of ``tokenizer.json``.

        Returns:
            Configured :class:`XLMRobertaTokenizer`.
        """
        target = Path(path_or_dir)
        if not target.exists():
            msg = f"Tokenizer path does not exist: {target}"
            raise FileNotFoundError(msg)

        if target.is_dir():
            tok_json = target / "tokenizer.json"
            sp_model = target / "sentencepiece.bpe.model"
            if prefer_sentencepiece and sp_model.is_file():
                target = sp_model
            elif tok_json.is_file():
                target = tok_json
            elif sp_model.is_file():
                target = sp_model
            else:
                msg = (
                    f"Directory {target} contains neither 'tokenizer.json' nor "
                    "'sentencepiece.bpe.model'."
                )
                raise FileNotFoundError(msg)

        if target.suffix == ".json":
            return cls.from_tokenizer_json(target, max_length=max_length)
        if target.suffix == ".model":
            return cls.from_sentencepiece(target, max_length=max_length)
        msg = (
            f"Unsupported tokenizer file extension {target.suffix!r} for {target}; "
            "expected '.json' or '.model'."
        )
        raise ValueError(msg)

    @classmethod
    def from_tokenizer_json(
        cls,
        path: str | os.PathLike[str],
        *,
        max_length: int = 512,
    ) -> XLMRobertaTokenizer:
        """Load from a HuggingFace ``tokenizer.json`` file via ``tokenizers``."""
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        # Disable internal truncation/padding so we control exact padding & max_length.
        tok.no_padding()
        tok.no_truncation()
        return cls(backend="tokenizers", impl=tok, max_length=max_length)

    @classmethod
    def from_sentencepiece(
        cls,
        path: str | os.PathLike[str],
        *,
        max_length: int = 512,
    ) -> XLMRobertaTokenizer:
        """Load from a ``sentencepiece.bpe.model`` file via ``sentencepiece``."""
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor()
        loaded = sp.Load(str(path))
        if not loaded:
            msg = f"Failed to load SentencePiece model from {path}."
            raise RuntimeError(msg)
        return cls(backend="sentencepiece", impl=sp, max_length=max_length)

    def encode_single(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        truncation: bool = True,
    ) -> list[int]:
        """Encode a single string to Fairseq/XLM-RoBERTa token IDs."""
        if self._backend == "tokenizers":
            ids = list(self._impl.encode(text, add_special_tokens=add_special_tokens).ids)
        else:
            raw_ids: list[int] = list(self._impl.EncodeAsIds(text))
            mapped = [_sp_id_to_fairseq_id(i) for i in raw_ids]
            ids = [BOS_TOKEN_ID, *mapped, EOS_TOKEN_ID] if add_special_tokens else mapped

        limit = self.max_length if max_length is None else max_length
        if truncation and limit is not None and len(ids) > limit:
            if add_special_tokens and limit >= 2:
                ids = [*ids[: limit - 1], EOS_TOKEN_ID]
            else:
                ids = ids[:limit]
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool | str = True,
        pad_to_multiple_of: int | None = None,
        truncation: bool = True,
    ) -> TokenizedBatch:
        """Tokenize and pad a batch of strings to NumPy ``int32`` arrays.

        Args:
            texts: Sequence of input text prompts (must be non-empty).
            add_special_tokens: Whether to wrap sequences with ``<s>`` and ``</s>``.
            max_length: Maximum sequence length; defaults to ``self.max_length``.
            padding: ``True`` / ``"longest"`` pads to longest sequence in batch;
                ``"max_length"`` pads to ``max_length``; ``False`` requires equal lengths.
            pad_to_multiple_of: Optional integer multiple to round padded length up to
                (useful for reducing JAX JIT shape recompilations).
            truncation: Whether to truncate sequences longer than ``max_length``.

        Returns:
            :class:`TokenizedBatch` of ``(input_ids, attention_mask)`` with shape
            ``(len(texts), L)`` and dtype ``np.int32``.
        """
        if len(texts) == 0:
            msg = "texts must be a non-empty sequence."
            raise ValueError(msg)

        limit = self.max_length if max_length is None else max_length
        encoded = [
            self.encode_single(
                t,
                add_special_tokens=add_special_tokens,
                max_length=limit,
                truncation=truncation,
            )
            for t in texts
        ]

        longest = max(len(seq) for seq in encoded)
        if padding == "max_length":
            if limit is None:
                msg = "padding='max_length' requires max_length to be set."
                raise ValueError(msg)
            target_len = max(limit, longest) if not truncation else limit
        elif padding in (True, "longest"):
            target_len = longest
        elif padding is False:
            if any(len(seq) != longest for seq in encoded):
                msg = "All sequences must have identical length when padding=False."
                raise ValueError(msg)
            target_len = longest
        else:
            msg = f"Unsupported padding mode: {padding!r}."
            raise ValueError(msg)

        if pad_to_multiple_of is not None and pad_to_multiple_of > 1:
            rem = target_len % pad_to_multiple_of
            if rem != 0:
                target_len += pad_to_multiple_of - rem

        batch_size = len(encoded)
        input_ids = np.full((batch_size, target_len), PAD_TOKEN_ID, dtype=np.int32)
        attention_mask = np.zeros((batch_size, target_len), dtype=np.int32)
        for i, seq in enumerate(encoded):
            seq_len = len(seq)
            input_ids[i, :seq_len] = seq
            attention_mask[i, :seq_len] = 1

        return TokenizedBatch(input_ids=input_ids, attention_mask=attention_mask)

    def __call__(
        self,
        texts: str | Sequence[str],
        *,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool | str = True,
        pad_to_multiple_of: int | None = None,
        truncation: bool = True,
    ) -> TokenizedBatch:
        """Tokenize a single string or a sequence of strings."""
        batch = [texts] if isinstance(texts, str) else list(texts)
        return self.encode_batch(
            batch,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            pad_to_multiple_of=pad_to_multiple_of,
            truncation=truncation,
        )


__all__ = [
    "BOS_TOKEN_ID",
    "EOS_TOKEN_ID",
    "MASK_TOKEN_ID",
    "PAD_TOKEN_ID",
    "UNK_TOKEN_ID",
    "TokenizedBatch",
    "XLMRobertaTokenizer",
]
