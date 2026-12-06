"""Numerical parity tests for CSPRepBiFPANNeck, YOLOWorldHeadModule, and anchor coders."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from wedetect_jax.models import (
    HEAD_BN_EPSILON,
    NECK_BN_EPSILON,
    BepC3,
    BiFusion,
    BNContrastiveHead,
    BottleRep,
    ContrastiveHead,
    CSPRepBiFPANNeck,
    HeadConfig,
    MlvlPointGenerator,
    NeckConfig,
    RepBNContrastiveHead,
    TransposeBlock,
    YOLOWorldHeadModule,
    bbox2distance,
    distance2bbox,
)

torch = pytest.importorskip("torch")

from tests.parity._torch_refs import (  # noqa: E402
    TorchContrastiveHead,
    TorchNeckCustom,
    TorchRepBNContrastiveHead,
    TorchYOLOWorldHeadCustom,
    cleanup_memory,
    copy_bepc3,
    copy_bifusion,
    copy_bn_contrastive_head,
    copy_bottlerep,
    copy_contrastive_head,
    copy_head,
    copy_neck,
    copy_rep_bn_contrastive_head,
    copy_transpose_block,
    load_upstream_anything_models,
    load_upstream_coco_pytorch,
    max_abs_diff,
    nchw_to_nhwc,
    nhwc_to_nchw,
    randomize_module_params,
    torch_bbox2distance,
)

pytestmark = pytest.mark.parity


def test_transpose_block_forward_and_backward_parity() -> None:
    """Verify TransposeBlock (ConvTranspose2d k=2 s=2) forward & backward parity."""
    torch.manual_seed(0)
    up = load_upstream_anything_models()
    pt_mod = up.Transpose(in_channels=16, out_channels=16, kernel_size=2, stride=2)
    jx_mod = TransposeBlock(
        in_channels=16, out_channels=16, kernel_size=2, stride=2, rngs=nnx.Rngs(0)
    )
    copy_transpose_block(pt_mod, jx_mod)

    rng = np.random.default_rng(1)
    x_nhwc = rng.standard_normal((2, 8, 10, 16), dtype=np.float32)
    w_loss = rng.standard_normal((2, 16, 20, 16), dtype=np.float32)

    x_pt = torch.from_numpy(nhwc_to_nchw(x_nhwc)).requires_grad_(True)
    y_pt = pt_mod(x_pt)
    loss_pt = (y_pt * torch.from_numpy(nhwc_to_nchw(w_loss))).mean()
    loss_pt.backward()

    def loss_fn(m: TransposeBlock, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = m(x)
        return jnp.mean(y * jnp.asarray(w_loss)), y

    (_, y_jx), (grads_jx, dx_jx) = nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
        jx_mod, jnp.asarray(x_nhwc)
    )

    fwd_diff = max_abs_diff(y_jx, nchw_to_nhwc(y_pt.detach().numpy()))
    dx_diff = max_abs_diff(dx_jx, nchw_to_nhwc(x_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    dw_diff = max_abs_diff(
        grads_jx.upsample_transpose.kernel[...],
        np.transpose(pt_mod.upsample_transpose.weight.grad.detach().numpy(), (2, 3, 1, 0)),
    )
    print(f"[parity] TransposeBlock: fwd={fwd_diff:.3e}, dx={dx_diff:.3e}, dw={dw_diff:.3e}")
    assert fwd_diff < 1e-5
    assert dx_diff < 1e-5
    assert dw_diff < 1e-5
    cleanup_memory()


@pytest.mark.parametrize("train_mode", [False, True])
def test_bottlerep_bepc3_bifusion_parity(train_mode: bool) -> None:
    """Verify BottleRep (with alpha), BepC3, and BiFusion forward & backward parity."""
    torch.manual_seed(1)
    up = load_upstream_anything_models()
    rng = np.random.default_rng(11)
    mode_tag = "train" if train_mode else "eval"

    # 1. BottleRep with learnable alpha
    pt_br = up.BottleRep(16, 16, basic_block=up.ConvBNSiLU, weight=True)
    randomize_module_params(pt_br, seed=101)
    pt_br.train(train_mode)
    jx_br = BottleRep(16, 16, use_alpha=True, rngs=nnx.Rngs(1))
    copy_bottlerep(pt_br, jx_br)

    x_nhwc = rng.standard_normal((2, 12, 12, 16), dtype=np.float32)
    x_pt = torch.from_numpy(nhwc_to_nchw(x_nhwc)).requires_grad_(True)
    y_pt = pt_br(x_pt)
    (y_pt * y_pt).mean().backward()

    def br_loss(m: BottleRep, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = m(x, train=train_mode)
        return jnp.mean(y * y), y

    (_, y_jx), (g_br, dx_br) = nnx.value_and_grad(
        br_loss, argnums=(nnx.DiffState(0, nnx.Param), 1), has_aux=True
    )(jx_br, jnp.asarray(x_nhwc))
    br_fwd = max_abs_diff(y_jx, nchw_to_nhwc(y_pt.detach().numpy()))
    br_dx = max_abs_diff(dx_br, nchw_to_nhwc(x_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    br_alpha_g = max_abs_diff(g_br.alpha[...], pt_br.alpha.grad.detach().numpy())
    assert br_fwd < 1e-4
    assert br_dx < 1e-4
    assert br_alpha_g < 1e-4

    # 2. BepC3 (n=4 -> 2 BottleRep blocks)
    pt_c3 = up.BepC3(24, 32, n=4, e=0.5)
    randomize_module_params(pt_c3, seed=102)
    pt_c3.train(train_mode)
    jx_c3 = BepC3(24, 32, n=4, e=0.5, rngs=nnx.Rngs(2))
    copy_bepc3(pt_c3, jx_c3)

    x_c3 = rng.standard_normal((2, 10, 10, 24), dtype=np.float32)
    x_c3_pt = torch.from_numpy(nhwc_to_nchw(x_c3)).requires_grad_(True)
    y_c3_pt = pt_c3(x_c3_pt)
    (y_c3_pt * y_c3_pt).mean().backward()

    def c3_loss(m: BepC3, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = m(x, train=train_mode)
        return jnp.mean(y * y), y

    (_, y_c3_jx), (_, dx_c3) = nnx.value_and_grad(
        c3_loss, argnums=(nnx.DiffState(0, nnx.Param), 1), has_aux=True
    )(jx_c3, jnp.asarray(x_c3))
    c3_fwd = max_abs_diff(y_c3_jx, nchw_to_nhwc(y_c3_pt.detach().numpy()))
    c3_dx = max_abs_diff(dx_c3, nchw_to_nhwc(x_c3_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    assert c3_fwd < 1e-4
    assert c3_dx < 1e-4

    # 3. BiFusion
    pt_bf = up.BiFusion(in_channels=[32, 16], out_channels=24)
    randomize_module_params(pt_bf, seed=103)
    pt_bf.train(train_mode)
    jx_bf = BiFusion(in_channels=(32, 16), out_channels=24, rngs=nnx.Rngs(3))
    copy_bifusion(pt_bf, jx_bf)

    f_hi = rng.standard_normal((2, 4, 4, 24), dtype=np.float32)
    f_mid = rng.standard_normal((2, 8, 8, 32), dtype=np.float32)
    f_lo = rng.standard_normal((2, 16, 16, 16), dtype=np.float32)
    pt_inputs = [
        torch.from_numpy(nhwc_to_nchw(f)).requires_grad_(True) for f in (f_hi, f_mid, f_lo)
    ]
    y_bf_pt = pt_bf(pt_inputs)
    (y_bf_pt * y_bf_pt).mean().backward()

    def bf_loss(
        m: BiFusion, feats: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        y = m(feats, train=train_mode)
        return jnp.mean(y * y), y

    (_, y_bf_jx), (_, dfeats_jx) = nnx.value_and_grad(
        bf_loss, argnums=(nnx.DiffState(0, nnx.Param), 1), has_aux=True
    )(jx_bf, (jnp.asarray(f_hi), jnp.asarray(f_mid), jnp.asarray(f_lo)))
    bf_fwd = max_abs_diff(y_bf_jx, nchw_to_nhwc(y_bf_pt.detach().numpy()))
    bf_dx = max(
        max_abs_diff(dj, nchw_to_nhwc(pt_in.grad.detach().numpy()))  # type: ignore[union-attr]
        for dj, pt_in in zip(dfeats_jx, pt_inputs, strict=True)
    )
    print(
        f"[parity] Neck blocks ({mode_tag}): BottleRep(fwd={br_fwd:.3e}, dx={br_dx:.3e}, "
        f"dalpha={br_alpha_g:.3e}), BepC3(fwd={c3_fwd:.3e}, dx={c3_dx:.3e}), "
        f"BiFusion(fwd={bf_fwd:.3e}, dx={bf_dx:.3e})"
    )
    assert bf_fwd < 1e-4
    assert bf_dx < 1e-4
    cleanup_memory()


@pytest.mark.parametrize("train_mode", [False, True])
def test_csp_rep_bifpan_neck_parity_micro_and_tiny(train_mode: bool) -> None:
    """Verify full CSPRepBiFPANNeck (BN eps=1e-5) forward & backward parity for micro & tiny."""
    torch.manual_seed(4)
    up_coco = load_upstream_coco_pytorch()
    rng = np.random.default_rng(44)
    mode_tag = "train" if train_mode else "eval"

    # Verify neck BN epsilon constant matches PyTorch nn.BatchNorm2d default (1e-5).
    assert NECK_BN_EPSILON == 1e-5

    # 1. Micro neck with backward gradients
    micro_cfg = NeckConfig(scale_factor=0.125, num_repeats=(2, 2, 2, 2))
    pt_micro = TorchNeckCustom(scale_factor=0.125, num_repeats=(2, 2, 2, 2))
    randomize_module_params(pt_micro, seed=401)
    pt_micro.train(train_mode)
    jx_micro = CSPRepBiFPANNeck(micro_cfg, rngs=nnx.Rngs(4))
    copy_neck(pt_micro, jx_micro)
    assert jx_micro.reduce_layer0.bn.epsilon == 1e-5

    c_in = micro_cfg.in_channels  # (16, 32, 64, 128)
    shapes = [(2, 16, 16, c_in[0]), (2, 8, 8, c_in[1]), (2, 4, 4, c_in[2]), (2, 2, 2, c_in[3])]
    feats_np = tuple(rng.standard_normal(s, dtype=np.float32) for s in shapes)
    feats_pt = tuple(torch.from_numpy(nhwc_to_nchw(f)).requires_grad_(True) for f in feats_np)

    outs_pt = pt_micro(feats_pt)
    loss_pt = sum((o * o).mean() for o in outs_pt)
    loss_pt.backward()  # type: ignore[union-attr]

    @nnx.jit
    def neck_step(
        m: CSPRepBiFPANNeck,
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[
        tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
        tuple[nnx.State, tuple[jax.Array, jax.Array, jax.Array, jax.Array]],
    ]:
        def neck_loss(
            mod: CSPRepBiFPANNeck,
            inps: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            outs = mod(inps, train=train_mode)
            loss = sum(jnp.mean(o * o) for o in outs)
            return loss, outs  # type: ignore[return-value]

        return nnx.value_and_grad(
            neck_loss, argnums=(nnx.DiffState(0, nnx.Param), 1), has_aux=True
        )(m, xs)

    (_, outs_jx), (_, dxs_jx) = neck_step(jx_micro, tuple(jnp.asarray(f) for f in feats_np))  # type: ignore[arg-type]

    micro_fwd = max(
        max_abs_diff(jo, nchw_to_nhwc(po.detach().numpy()))
        for jo, po in zip(outs_jx, outs_pt, strict=True)
    )
    micro_dx = max(
        max_abs_diff(dj, nchw_to_nhwc(pi.grad.detach().numpy()))  # type: ignore[union-attr]
        for dj, pi in zip(dxs_jx, feats_pt, strict=True)
    )
    assert micro_fwd < 1e-4
    assert micro_dx < 1e-4

    # 2. Official Tiny neck directly from upstream deploy/test_coco_pytorch.py
    tiny_cfg = NeckConfig(scale_factor=0.75, num_repeats=(6, 6, 6, 6))
    pt_tiny = up_coco.CSPRepBiFPANNeck("tiny", scale_factor=0.75)
    randomize_module_params(pt_tiny, seed=402)
    pt_tiny.train(train_mode)
    jx_tiny = CSPRepBiFPANNeck(tiny_cfg, rngs=nnx.Rngs(5))
    copy_neck(pt_tiny, jx_tiny)

    ct_in = tiny_cfg.in_channels  # (96, 192, 384, 768)
    t_shapes = [
        (2, 16, 16, ct_in[0]),
        (2, 8, 8, ct_in[1]),
        (2, 4, 4, ct_in[2]),
        (2, 2, 2, ct_in[3]),
    ]
    t_feats_np = tuple(rng.standard_normal(s, dtype=np.float32) for s in t_shapes)
    t_feats_pt = tuple(torch.from_numpy(nhwc_to_nchw(f)) for f in t_feats_np)
    with torch.no_grad():
        t_outs_pt = pt_tiny(t_feats_pt)

    @nnx.jit
    def run_tiny(
        m: CSPRepBiFPANNeck, xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return m(xs, train=train_mode)

    t_outs_jx = run_tiny(jx_tiny, tuple(jnp.asarray(f) for f in t_feats_np))  # type: ignore[arg-type]
    tiny_fwd = max(
        max_abs_diff(jo, nchw_to_nhwc(po.detach().numpy()))
        for jo, po in zip(t_outs_jx, t_outs_pt, strict=True)
    )
    print(
        f"[parity] CSPRepBiFPANNeck ({mode_tag}): micro_fwd={micro_fwd:.3e}, "
        f"micro_dx={micro_dx:.3e}, tiny_fwd={tiny_fwd:.3e}"
    )
    assert tiny_fwd < 1e-4
    cleanup_memory()


@pytest.mark.parametrize("train_mode", [False, True])
def test_contrastive_and_rep_heads_parity(train_mode: bool) -> None:
    """Verify BNContrastiveHead (eps=1e-3), ContrastiveHead, and RepBNContrastiveHead parity."""
    torch.manual_seed(5)
    up_coco = load_upstream_coco_pytorch()
    rng = np.random.default_rng(55)
    mode_tag = "train" if train_mode else "eval"
    assert HEAD_BN_EPSILON == 1e-3

    # 1. BNContrastiveHead (batched 3D text embeddings) + grads
    pt_bn = up_coco.BNContrastiveHead(embed_dims=32, use_einsum=True)
    randomize_module_params(pt_bn, seed=501)
    pt_bn.train(train_mode)
    jx_bn = BNContrastiveHead(embed_dims=32, rngs=nnx.Rngs(5))
    copy_bn_contrastive_head(pt_bn, jx_bn)
    assert jx_bn.norm.epsilon == 1e-3

    x_np = rng.standard_normal((2, 8, 8, 32), dtype=np.float32)
    w_np = rng.standard_normal((2, 7, 32), dtype=np.float32)

    x_pt = torch.from_numpy(nhwc_to_nchw(x_np)).requires_grad_(True)
    w_pt = torch.from_numpy(w_np).requires_grad_(True)
    y_pt = pt_bn(x_pt, w_pt)
    (y_pt * y_pt).mean().backward()

    def bn_loss(m: BNContrastiveHead, x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = m(x, w, train=train_mode)
        return jnp.mean(y * y), y

    (_, y_jx), (g_bn, dx_jx, dw_jx) = nnx.value_and_grad(
        bn_loss, argnums=(nnx.DiffState(0, nnx.Param), 1, 2), has_aux=True
    )(jx_bn, jnp.asarray(x_np), jnp.asarray(w_np))

    bn_fwd = max_abs_diff(y_jx, nchw_to_nhwc(y_pt.detach().numpy()))
    bn_dx = max_abs_diff(dx_jx, nchw_to_nhwc(x_pt.grad.detach().numpy()))  # type: ignore[union-attr]
    bn_dw = max_abs_diff(dw_jx, w_pt.grad.detach().numpy())  # type: ignore[union-attr]
    bn_dscale = max_abs_diff(g_bn.logit_scale[...], pt_bn.logit_scale.grad.detach().numpy())
    assert bn_fwd < 1e-5
    assert bn_dx < 1e-5
    assert bn_dw < 1e-5
    assert bn_dscale < 1e-5

    # 2. ContrastiveHead
    pt_ch = TorchContrastiveHead(embed_dims=32)
    randomize_module_params(pt_ch, seed=502)
    jx_ch = ContrastiveHead(embed_dims=32)
    copy_contrastive_head(pt_ch, jx_ch)
    with torch.no_grad():
        ch_pt = pt_ch(torch.from_numpy(nhwc_to_nchw(x_np)), torch.from_numpy(w_np))
    ch_jx = jx_ch(jnp.asarray(x_np), jnp.asarray(w_np))
    ch_fwd = max_abs_diff(ch_jx, nchw_to_nhwc(ch_pt.numpy()))
    assert ch_fwd < 1e-5

    # 3. RepBNContrastiveHead direct vs TorchRepBNContrastiveHead + reparameterize equivalence
    pt_rep = TorchRepBNContrastiveHead(embed_dims=32, num_guide_embeds=7)
    randomize_module_params(pt_rep, seed=503)
    pt_rep.train(train_mode)
    jx_rep = RepBNContrastiveHead(embed_dims=32, num_classes=7, rngs=nnx.Rngs(6))
    copy_rep_bn_contrastive_head(pt_rep, jx_rep)
    with torch.no_grad():
        rep_pt = pt_rep(torch.from_numpy(nhwc_to_nchw(x_np)))
    rep_jx = jx_rep(jnp.asarray(x_np), train=train_mode)
    rep_fwd = max_abs_diff(rep_jx, nchw_to_nhwc(rep_pt.numpy()))
    assert rep_fwd < 1e-5

    # Reparameterized BNContrastiveHead vs un-reparameterized PyTorch BNContrastiveHead (eval)
    if not train_mode:
        w_shared = rng.standard_normal((7, 32), dtype=np.float32)
        rep_from_bn = RepBNContrastiveHead.reparameterize_from_text_embeddings(
            jx_bn, jnp.asarray(w_shared), normalize_text=True
        )
        with torch.no_grad():
            pt_ref = pt_bn(
                torch.from_numpy(nhwc_to_nchw(x_np)),
                torch.from_numpy(np.broadcast_to(w_shared[None], (2, 7, 32)).copy()),
            )
        jx_ref_rep = rep_from_bn(jnp.asarray(x_np), train=False)
        reparam_diff = max_abs_diff(jx_ref_rep, nchw_to_nhwc(pt_ref.numpy()))
        assert reparam_diff < 1e-5
    else:
        reparam_diff = 0.0

    print(
        f"[parity] ContrastiveHeads ({mode_tag}): BNHead(fwd={bn_fwd:.3e}, dx={bn_dx:.3e}, "
        f"dw={bn_dw:.3e}), CosineHead={ch_fwd:.3e}, RepHead={rep_fwd:.3e}, "
        f"Reparam={reparam_diff:.3e}"
    )
    cleanup_memory()


@pytest.mark.parametrize("train_mode", [False, True])
def test_yolo_world_head_module_parity(train_mode: bool) -> None:
    """Verify YOLOWorldHeadModule logits, DFL bbox_preds, cls_embeds, and backward grads."""
    torch.manual_seed(6)
    rng = np.random.default_rng(66)
    mode_tag = "train" if train_mode else "eval"

    in_channels = (16, 32, 64)
    embed_dims = 32
    head_cfg = HeadConfig(
        in_channels=in_channels,
        embed_dims=embed_dims,
        reg_max=16,
        reg_out_channels=32,
        cls_out_channels=32,
        use_bn_head=True,
    )
    pt_head = TorchYOLOWorldHeadCustom(
        in_channels=list(in_channels),
        embed_dims=embed_dims,
        reg_max=16,
        reg_out_channels=32,
        cls_out_channels=32,
        use_bn_head=True,
    )
    randomize_module_params(pt_head, seed=601)
    pt_head.train(train_mode)

    jx_head = YOLOWorldHeadModule(head_cfg, rngs=nnx.Rngs(6))
    copy_head(pt_head, jx_head)

    feats_np = (
        rng.standard_normal((2, 8, 8, 16), dtype=np.float32),
        rng.standard_normal((2, 4, 4, 32), dtype=np.float32),
        rng.standard_normal((2, 2, 2, 64), dtype=np.float32),
    )
    txt_np = rng.standard_normal((2, 5, embed_dims), dtype=np.float32)

    feats_pt = [torch.from_numpy(nhwc_to_nchw(f)).requires_grad_(True) for f in feats_np]
    txt_pt = torch.from_numpy(txt_np).requires_grad_(True)

    pt_cls, pt_box, pt_dist, pt_emb = [], [], [], []
    for i in range(3):
        c_l, b_l, d_l, e_l = pt_head.forward_single(feats_pt[i], i, txt_pt, normalize_text=True)
        pt_cls.append(c_l)
        pt_box.append(b_l)
        pt_dist.append(d_l)
        pt_emb.append(e_l)

    loss_pt = (
        sum((c * c).mean() for c in pt_cls)
        + sum((b * b).mean() for b in pt_box)
        + sum((d * d).mean() for d in pt_dist)
    )
    loss_pt.backward()  # type: ignore[union-attr]

    def head_loss(
        m: YOLOWorldHeadModule,
        xs: tuple[jax.Array, jax.Array, jax.Array],
        t: jax.Array,
    ) -> tuple[
        jax.Array, tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...]]
    ]:
        cls_s, box_s, dist_s = m.forward_train(xs, t, train=train_mode, normalize_text=True)
        loss = (
            sum(jnp.mean(c * c) for c in cls_s)
            + sum(jnp.mean(b * b) for b in box_s)
            + sum(jnp.mean(d * d) for d in dist_s)
        )
        return loss, (cls_s, box_s, dist_s)  # type: ignore[return-value]

    (_, (jx_cls, jx_box, jx_dist)), (_, dfeats_jx, dtxt_jx) = nnx.value_and_grad(
        head_loss, argnums=(nnx.DiffState(0, nnx.Param), 1, 2), has_aux=True
    )(jx_head, tuple(jnp.asarray(f) for f in feats_np), jnp.asarray(txt_np))  # type: ignore[arg-type]

    cls_diff = max(
        max_abs_diff(jc, nchw_to_nhwc(pc.detach().numpy()))
        for jc, pc in zip(jx_cls, pt_cls, strict=True)
    )
    box_diff = max(
        max_abs_diff(jb, nchw_to_nhwc(pb.detach().numpy()))
        for jb, pb in zip(jx_box, pt_box, strict=True)
    )
    dist_diff = max(
        max_abs_diff(jd, pd.detach().numpy()) for jd, pd in zip(jx_dist, pt_dist, strict=True)
    )
    dx_diff = max(
        max_abs_diff(df, nchw_to_nhwc(pf.grad.detach().numpy()))  # type: ignore[union-attr]
        for df, pf in zip(dfeats_jx, feats_pt, strict=True)
    )
    dtxt_diff = max_abs_diff(dtxt_jx, txt_pt.grad.detach().numpy())  # type: ignore[union-attr]

    # Also check forward_infer (decoded boxes, post-sigmoid scores, cls_embeds) in eval mode
    emb_diff = 0.0
    if not train_mode:
        jx_scores, jx_bboxes, jx_embeds = jx_head.forward_infer(
            tuple(jnp.asarray(f) for f in feats_np), jnp.asarray(txt_np), train=False
        )
        pt_emb_cat = np.concatenate(
            [nchw_to_nhwc(e.detach().numpy()).reshape(2, -1, embed_dims) for e in pt_emb], axis=1
        )
        pt_scores_cat = (
            torch.cat([c.detach().permute(0, 2, 3, 1).reshape(2, -1, 5) for c in pt_cls], dim=1)
            .sigmoid()
            .numpy()
        )
        emb_diff = max_abs_diff(jx_embeds, pt_emb_cat)
        score_diff = max_abs_diff(jx_scores, pt_scores_cat)
        assert emb_diff < 1e-4
        assert score_diff < 1e-4
        assert jx_bboxes.shape == (2, 8 * 8 + 4 * 4 + 2 * 2, 4)

    print(
        f"[parity] YOLOWorldHeadModule ({mode_tag}): cls={cls_diff:.3e}, box={box_diff:.3e}, "
        f"dist={dist_diff:.3e}, emb={emb_diff:.3e}, dx={dx_diff:.3e}, dtxt={dtxt_diff:.3e}"
    )
    assert cls_diff < 1e-4
    assert box_diff < 1e-4
    assert dist_diff < 1e-4
    assert dx_diff < 1e-4
    assert dtxt_diff < 1e-4
    cleanup_memory()


def test_mlvl_point_generator_and_box_coders_parity() -> None:
    """Verify MlvlPointGenerator, distance2bbox, and bbox2distance vs upstream PyTorch."""
    up_coco = load_upstream_coco_pytorch()
    featmap_sizes = [(80, 80), (40, 40), (20, 20)]

    pt_gen = up_coco.MlvlPointGenerator(strides=[8, 16, 32], offset=0.5)
    jx_gen = MlvlPointGenerator(strides=(8, 16, 32), offset=0.5)

    pt_priors = pt_gen.grid_priors(
        featmap_sizes, dtype=torch.float32, device="cpu", with_stride=True
    )
    jx_priors = jx_gen.grid_priors(featmap_sizes, with_stride=True)
    prior_diff = max(max_abs_diff(j, p.numpy()) for j, p in zip(jx_priors, pt_priors, strict=True))
    assert prior_diff == 0.0

    rng = np.random.default_rng(77)
    pts_np = np.concatenate([p[:, :2].numpy() for p in pt_priors], axis=0)
    dist_np = rng.uniform(0.0, 120.0, size=(2, pts_np.shape[0], 4)).astype(np.float32)

    pt_boxes = up_coco.distance2bbox(
        torch.from_numpy(pts_np)[None], torch.from_numpy(dist_np), max_shape=(640, 640)
    )
    jx_boxes = distance2bbox(jnp.asarray(pts_np)[None], jnp.asarray(dist_np), max_shape=(640, 640))
    d2b_diff = max_abs_diff(jx_boxes, pt_boxes.numpy())

    # bbox2distance parity
    pts_scaled = pts_np / 16.0
    gt_boxes = rng.uniform(0.0, 40.0, size=(2, pts_np.shape[0], 4)).astype(np.float32)
    gt_boxes[..., 2:] = gt_boxes[..., :2] + rng.uniform(
        1.0, 20.0, size=(2, pts_np.shape[0], 2)
    ).astype(np.float32)
    pt_ltrb = torch_bbox2distance(
        torch.from_numpy(pts_scaled)[None], torch.from_numpy(gt_boxes), max_dis=15.0, eps=0.01
    )
    jx_ltrb = bbox2distance(
        jnp.asarray(pts_scaled)[None], jnp.asarray(gt_boxes), max_dis=15.0, eps=0.01
    )
    b2d_diff = max_abs_diff(jx_ltrb, pt_ltrb.numpy())

    print(
        f"[parity] PointGen & BoxCoders: priors={prior_diff:.3e}, "
        f"distance2bbox={d2b_diff:.3e}, bbox2distance={b2d_diff:.3e}"
    )
    assert d2b_diff < 1e-5
    assert b2d_diff < 1e-5
    cleanup_memory()
