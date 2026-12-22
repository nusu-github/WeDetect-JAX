"""Shardy distributed SFT trainer for WeDetect-Ref (Stage 1, Stage 2, and Stage 3).

Supports both:
  - Stage 1 / Stage 2 generative region VLM causal LM SFT (``ref_causal_lm_loss``)
  - Stage 3 single-pass referring grounding focal loss SFT (``ref_stage3_focal_loss``)
across arbitrary batch sizes ``B >= 1`` and ``AxisType.Explicit`` Shardy device meshes.
"""

from collections.abc import Callable
from typing import Any, Literal, cast

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from wedetect_jax.models.qwen3_vl_ref import WeDetectRefModel
from wedetect_jax.training.losses import ref_causal_lm_loss, ref_stage3_focal_loss
from wedetect_jax.types import TrainMetrics


def make_ref_train_step(
    *,
    stage: Literal[1, 2, 3],
    grid_hm: int,
    grid_wm: int,
    donate_state: bool = True,
) -> Callable[[WeDetectRefModel, nnx.Optimizer, dict[str, jax.Array]], TrainMetrics]:
    """Build a pure ``@nnx.jit`` SFT training step for ``WeDetect-Ref`` Stage 1, 2, or 3.

    When ``donate_state=True`` (default), ``model`` and ``optimizer`` buffers are donated
    in-place via ``donate_argnums=(0, 1)``, cutting training peak VRAM significantly.
    """

    @nnx.jit(donate_argnums=(0, 1) if donate_state else ())
    def _train_step(
        model: WeDetectRefModel,
        optimizer: nnx.Optimizer,
        batch: dict[str, jax.Array],
    ) -> TrainMetrics:
        def _compute_loss(m: WeDetectRefModel, b: dict[str, jax.Array]) -> jax.Array:
            if stage == 3:

                def _single_stage3(
                    mod: WeDetectRefModel,
                    ids: jax.Array,
                    amask: jax.Array,
                    pv: jax.Array,
                    ii: jax.Array,
                    iw: jax.Array,
                    vpos: jax.Array,
                    tpos: jax.Array,
                    bxs: jax.Array,
                    pvalid: jax.Array,
                    owh: jax.Array,
                    img_idx: jax.Array,
                    obj_idx: jax.Array,
                ) -> jax.Array:
                    return mod.forward_train_referring(
                        input_ids=ids[None, :],
                        pixel_values=pv,
                        interp_indices=ii,
                        interp_weights=iw,
                        vision_pos_ids=vpos,
                        text_pos_ids=tpos[:, None, :],
                        bboxes=bxs,
                        ori_wh=owh,
                        image_token_indices=img_idx,
                        object_token_indices=obj_idx,
                        grid_hm=grid_hm,
                        grid_wm=grid_wm,
                        attention_mask=amask[None, :],
                        proposal_valid_mask=pvalid,
                    )

                pred_logits = nnx.vmap(
                    _single_stage3,
                    in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                )(
                    m,
                    b["input_ids"],
                    b["attention_mask"],
                    b["pixel_values"],
                    b["interp_indices"],
                    b["interp_weights"],
                    b["vision_pos_ids"],
                    b["text_pos_ids"],
                    b["bboxes"],
                    b["proposal_valid_mask"],
                    b["ori_wh"],
                    b["image_token_indices"],
                    b["object_token_indices"],
                )
                return ref_stage3_focal_loss(
                    pred_logits,
                    b["target_scores"],
                    proposal_valid_mask=b["proposal_valid_mask"],
                )

            # Stage 1 / Stage 2 generative region VLM causal LM SFT
            def _single_lm(
                mod: WeDetectRefModel,
                ids: jax.Array,
                amask: jax.Array,
                pv: jax.Array,
                ii: jax.Array,
                iw: jax.Array,
                vpos: jax.Array,
                tpos: jax.Array,
                bxs: jax.Array,
                owh: jax.Array,
                img_idx: jax.Array,
                obj_idx: jax.Array,
            ) -> jax.Array:
                return mod.forward_train_lm(
                    input_ids=ids[None, :],
                    text_pos_ids=tpos[:, None, :],
                    attention_mask=amask[None, :],
                    pixel_values=pv,
                    interp_indices=ii,
                    interp_weights=iw,
                    vision_pos_ids=vpos,
                    bboxes=bxs,
                    ori_wh=owh,
                    image_token_indices=img_idx,
                    object_token_indices=obj_idx,
                    grid_hm=grid_hm,
                    grid_wm=grid_wm,
                )[0]

            seq_logits = nnx.vmap(
                _single_lm,
                in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            )(
                m,
                b["input_ids"],
                b["attention_mask"],
                b["pixel_values"],
                b["interp_indices"],
                b["interp_weights"],
                b["vision_pos_ids"],
                b["text_pos_ids"],
                b["bboxes"],
                b["ori_wh"],
                b["image_token_indices"],
                b["object_token_indices"],
            )
            return ref_causal_lm_loss(
                seq_logits,
                b["input_ids"],
                attention_mask=b["attention_mask"],
            )

        def _loss_fn(m: WeDetectRefModel) -> jax.Array:
            mesh = jax.typeof(batch["input_ids"]).sharding.mesh
            if not mesh.empty:
                gdef, m_state = nnx.split(m)
                pure_state = nnx.to_pure_dict(m_state)
                auto_fn = cast(Any, jax.sharding.auto_axes)(
                    lambda pst, b: _compute_loss(nnx.merge(gdef, pst), b),
                    out_sharding=NamedSharding(mesh, P()),
                )
                return cast(jax.Array, auto_fn(pure_state, batch))
            return _compute_loss(m, batch)

        loss_val, grads = nnx.value_and_grad(_loss_fn)(model)
        gnorm = optax.tree.norm(jax.tree.map(lambda g: jnp.asarray(g, dtype=jnp.float32), grads))
        optimizer.update(model, grads)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return TrainMetrics(
            loss_total=loss_val,
            loss_cls=loss_val,
            loss_bbox=zero,
            loss_dfl=zero,
            grad_norm=gnorm,
        )

    return _train_step
