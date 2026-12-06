"""Inference-time algebraic BatchNorm folding for WeDetect and WeDetect-Uni models."""

from __future__ import annotations

from flax import nnx

from wedetect_jax.models._head import RepBNContrastiveHead
from wedetect_jax.models._neck import ConvBNAct


def fold_batch_norm[M: nnx.Module](
    model: M,
    *,
    fold_rep_head: bool = True,
) -> M:
    """Return an inference copy of ``model`` with BatchNorm layers folded into convolutions.

    Folds every :class:`ConvBNAct` (84 layers in ``WeDetect-Base`` / ``WeDetect-Base-Uni``)
    and, when ``fold_rep_head=True``, every :class:`RepBNContrastiveHead` (3 levels in
    reparameterized ``WeDetect``) into its adjacent convolution's kernel and bias. Leaves
    :class:`BNContrastiveHead` untouched so open-vocabulary and ``WeDetect-Uni`` region
    embeddings remain exact.

    Args:
        model: Source Flax NNX model (never mutated in-place).
        fold_rep_head: Whether to also fold ``RepBNContrastiveHead.norm`` into its ``1x1``
            classification convolution.

    Returns:
        Independent cloned module with BatchNorm layers algebraically folded for eval mode.
    """
    cloned = nnx.clone(model)
    for _, module in nnx.iter_modules(cloned):
        if isinstance(module, ConvBNAct) or (
            fold_rep_head and isinstance(module, RepBNContrastiveHead)
        ):
            module.fold_bn()
    return cloned


__all__ = ["fold_batch_norm"]
