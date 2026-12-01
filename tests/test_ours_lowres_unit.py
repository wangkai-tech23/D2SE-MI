import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from attacks.ours_lowres import (
    LowResChannelSparseAdapter,
    LowResChannelSparseVGG16,
    _compute_v2_identity_loss,
    _dual_domain_grad_on_imgs_v1,
    _dual_domain_grad_on_imgs_v2,
    apply_lowres_eot,
    cw_margin_loss,
    total_variation_loss,
)
from models.facenet import IR152
from models.vgg import VGG16
from utils.tensor_io import low2high_gpu, pil_to_tensor_01, tensor_to_np, tensor_to_pil


def test_sparse_vgg16_and_bn_freeze():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vgg = VGG16(n_classes=1000, pretrained=False).to(device).eval()
    with torch.no_grad():
        vgg.bn.running_mean.copy_(torch.randn_like(vgg.bn.running_mean))
        vgg.bn.running_var.copy_(torch.rand_like(vgg.bn.running_var) + 0.5)
        vgg.bn.num_batches_tracked.fill_(123)
        for m in vgg.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.copy_(torch.randn_like(m.running_mean))
                m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
                m.num_batches_tracked.fill_(123)

    bn_snapshot = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for m in vgg.modules()
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
    ]

    sparse = LowResChannelSparseVGG16(vgg)
    x = torch.rand(4, 3, 64, 64, device=device, requires_grad=True)

    with torch.no_grad():
        f_ref, l_ref = vgg(x)
        f_zero, l_zero = sparse(x, drop_p=0.0, drop_p_mid=0.0)
    assert (f_ref - f_zero).abs().max().item() == 0.0
    assert (l_ref - l_zero).abs().max().item() == 0.0

    f_d1, l_d1 = sparse(x, drop_p=0.35, drop_p_mid=0.15)
    f_d2, l_d2 = sparse(x, drop_p=0.35, drop_p_mid=0.15)
    assert not torch.allclose(l_d1, l_d2), "Multi-stage stochastic masking should differ across calls"

    loss = cw_margin_loss(l_d1, torch.tensor([1, 2, 3, 4], device=device), kappa=12.0) + total_variation_loss(x)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.norm().item() > 0.0

    cur_bns = [m for m in vgg.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    for m, (rm, rv, nt) in zip(cur_bns, bn_snapshot):
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nt)
    print("[PASS] test_sparse_vgg16_and_bn_freeze (multi-stage + all BN frozen)")


def test_cw_v2_and_tv():
    logits = torch.tensor([[10.0, 2.0, 1.0], [1.0, 30.0, 2.0]])
    targets = torch.tensor([0, 1])
    # sample 0: other_max=2, target=10 -> -8 >= -12 -> -8
    # sample 1: other_max=2, target=30 -> -28 clamped to -12
    val = cw_margin_loss(logits, targets, kappa=12.0).item()
    assert abs(val - (-10.0)) < 1e-5, f"Expected -10.0, got {val}"
    tv = total_variation_loss(torch.zeros(2, 3, 64, 64)).item()
    assert tv == 0.0
    print("[PASS] test_cw_v2_and_tv")


def test_apply_lowres_eot():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = torch.rand(3, 3, 64, 64, device=device, requires_grad=True)
    views = apply_lowres_eot(x, k=8)
    assert len(views) == 8
    for v in views:
        assert v.shape == (3, 3, 64, 64)
        assert v.min().item() >= 0.0 and v.max().item() <= 1.0
        assert torch.isfinite(v).all()
    total = sum(v.pow(2).mean() for v in views)
    total.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.norm().item() > 0.0
    print("[PASS] test_apply_lowres_eot")


def test_tensor_io_no_numpy_abi():
    pil_in = Image.new("RGB", (64, 64), color=(123, 45, 67))
    t = pil_to_tensor_01(pil_in)
    assert t.shape == (3, 64, 64)
    assert abs(t[0, 0, 0].item() - 123.0 / 255.0) < 1e-5
    arr = tensor_to_np(t)
    assert arr.shape == (3, 64, 64)
    pil_out = tensor_to_pil(t)
    assert pil_out.size == (64, 64)
    hi = low2high_gpu(t.unsqueeze(0), size=(112, 112))
    assert hi.shape == (1, 3, 112, 112)
    assert hi.min().item() >= 0.0 and hi.max().item() <= 1.0
    print("[PASS] test_tensor_io_no_numpy_abi")


def test_sparse_ir152_and_bn_freeze():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ir152 = IR152(num_classes=526).to(device).eval()
    with torch.no_grad():
        for m in ir152.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.copy_(torch.randn_like(m.running_mean))
                m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
                m.num_batches_tracked.fill_(77)

    bn_snapshot = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for m in ir152.modules()
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
    ]

    sparse = LowResChannelSparseAdapter(ir152)
    assert sparse.arch_kind == "ir"
    x = torch.rand(4, 3, 64, 64, device=device, requires_grad=True)

    with torch.no_grad():
        f_ref, l_ref = ir152(x)
        f_zero, l_zero = sparse(x, drop_p=0.0, drop_p_mid=0.0)
    assert (f_ref - f_zero).abs().max().item() == 0.0
    assert (l_ref - l_zero).abs().max().item() == 0.0

    f_d1, l_d1 = sparse(x, drop_p=0.35, drop_p_mid=0.15)
    f_d2, l_d2 = sparse(x, drop_p=0.35, drop_p_mid=0.15)
    assert f_d1.shape == (4, 512) and l_d1.shape == (4, 526)
    assert not torch.allclose(l_d1, l_d2), "IR152 multi-stage masking should differ across calls"

    loss = cw_margin_loss(l_d1, torch.tensor([0, 1, 2, 3], device=device), kappa=50.0) + total_variation_loss(x)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm().item() > 0.0

    cur_bns = [m for m in ir152.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    for m, (rm, rv, nt) in zip(cur_bns, bn_snapshot):
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nt)
    print("[PASS] test_sparse_ir152_and_bn_freeze (multi-stage + all BN frozen)")


def test_eot_chunk_equivalence():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ir152 = IR152(num_classes=100).to(device).eval()
    sparse = LowResChannelSparseAdapter(ir152)
    imgs = torch.rand(6, 3, 64, 64, device=device)
    targets = torch.tensor([0, 1, 2, 3, 4, 5], device=device)

    torch.manual_seed(1234)
    g1, l1, _ = _dual_domain_grad_on_imgs_v1(
        imgs, sparse, targets, step_idx=5, num_iterations=10, k_views=4,
        drop_start=0.0, drop_end=0.0, loss_mode="cw", kappa=50.0,
        eot_chunk_views=4,
    )
    torch.manual_seed(1234)
    g2, l2, _ = _dual_domain_grad_on_imgs_v1(
        imgs, sparse, targets, step_idx=5, num_iterations=10, k_views=4,
        drop_start=0.0, drop_end=0.0, loss_mode="cw", kappa=50.0,
        eot_chunk_views=2,
    )
    # Note: chunking triggers only for bsz*k_views > 200; verify both finite & identical when deterministic
    assert torch.isfinite(g1).all() and torch.isfinite(g2).all() and abs(l1 - l2) < 1e-4

    g3, l3, _ = _dual_domain_grad_on_imgs_v2(
        imgs, sparse, targets, step_idx=5, num_iterations=10, k_views=4,
        drop_start=0.2, drop_end=0.0, kappa=50.0, eot_chunk_views=2,
    )
    assert torch.isfinite(g3).all() and g3.norm().item() > 0.0 and isinstance(l3, float)
    print("[PASS] test_eot_chunk_equivalence")


def test_v2_ablation_modes():
    logits_toy = torch.tensor([[10.0, 2.0, 1.0], [1.0, 30.0, 2.0]])
    targets_toy = torch.tensor([0, 1])
    loss_cw_toy = _compute_v2_identity_loss(logits_toy, targets_toy, loss_mode="cw", kappa=12.0)
    loss_ce_toy = _compute_v2_identity_loss(logits_toy, targets_toy, loss_mode="ce", kappa=12.0)
    assert abs(loss_cw_toy.item() - (-10.0)) < 1e-5
    assert loss_ce_toy.item() > 0.0 and abs(loss_cw_toy.item() - loss_ce_toy.item()) > 9.0
    try:
        _compute_v2_identity_loss(logits_toy, targets_toy, loss_mode="unknown")
        raise AssertionError("Expected ValueError for unsupported loss_mode")
    except ValueError:
        pass

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ir152 = IR152(num_classes=100).to(device).eval()
    with torch.no_grad():
        for m in ir152.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.copy_(torch.randn_like(m.running_mean))
                m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
                m.num_batches_tracked.fill_(42)

    bn_snapshot = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for m in ir152.modules()
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
    ]

    sparse = LowResChannelSparseAdapter(ir152)
    imgs = torch.rand(4, 3, 64, 64, device=device)
    targets = torch.tensor([0, 1, 2, 3], device=device)

    torch.manual_seed(99)
    g_cw, _, _ = _dual_domain_grad_on_imgs_v2(
        imgs, sparse, targets, step_idx=3, num_iterations=10, k_views=4,
        drop_start=0.35, drop_end=0.0, drop_mid_start=0.15, drop_mid_end=0.0,
        kappa=50.0, loss_mode="cw",
    )
    torch.manual_seed(99)
    g_ce, l_ce, _ = _dual_domain_grad_on_imgs_v2(
        imgs, sparse, targets, step_idx=3, num_iterations=10, k_views=4,
        drop_start=0.35, drop_end=0.0, drop_mid_start=0.15, drop_mid_end=0.0,
        kappa=50.0, loss_mode="ce",
    )
    assert torch.isfinite(g_ce).all() and g_ce.norm().item() > 0.0 and isinstance(l_ce, float)
    assert not torch.allclose(g_cw, g_ce)

    g_nosp, l_nosp, _ = _dual_domain_grad_on_imgs_v2(
        imgs, sparse, targets, step_idx=3, num_iterations=10, k_views=8,
        drop_start=0.0, drop_end=0.0, drop_mid_start=0.0, drop_mid_end=0.0,
        kappa=50.0, loss_mode="cw",
    )
    assert torch.isfinite(g_nosp).all() and g_nosp.norm().item() > 0.0 and isinstance(l_nosp, float)

    for kv in (1, 12):
        g_kv, l_kv, _ = _dual_domain_grad_on_imgs_v2(
            imgs, sparse, targets, step_idx=3, num_iterations=10, k_views=kv,
            drop_start=0.35, drop_end=0.0, drop_mid_start=0.15, drop_mid_end=0.0,
            kappa=50.0, eot_chunk_views=2, loss_mode="cw",
        )
        assert g_kv.shape == imgs.shape and torch.isfinite(g_kv).all() and g_kv.norm().item() > 0.0

    cur_bns = [m for m in ir152.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    for m, (rm, rv, nt) in zip(cur_bns, bn_snapshot):
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nt)
    print("[PASS] test_v2_ablation_modes (CE, no-sparse, k=1/12, BN frozen)")


if __name__ == '__main__':
    test_tensor_io_no_numpy_abi()
    test_cw_v2_and_tv()
    test_apply_lowres_eot()
    test_sparse_vgg16_and_bn_freeze()
    test_sparse_ir152_and_bn_freeze()
    test_eot_chunk_equivalence()
    test_v2_ablation_modes()
    print("ALL UNIT TESTS PASSED!")
