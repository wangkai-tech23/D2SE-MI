import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm

from losses.reg_loss import reg_loss


def unwrap_target_core(target_model: nn.Module) -> nn.Module:
    """Unwrap DataParallel / Classifier wrappers to obtain the underlying backbone module."""
    m = target_model
    while hasattr(m, "module") or hasattr(m, "model"):
        if hasattr(m, "module"):
            m = m.module
        elif hasattr(m, "model"):
            m = m.model
    return m


unwrap_vgg16_core = unwrap_target_core


class LowResChannelSparseAdapter(nn.Module):
    """
    Zero-intrusion multi-stage channel-sparse adapter for low-resolution VGG16 and IR152/FaceNet64.

    - VGG16:
      - Mid-stage sparsity after feature[:34] ([B, 512, 4, 4]) before Conv block 5.
      - Final-stage sparsity strictly AFTER BN1d(2048) and BEFORE fc_layer.
    - IR152 / FaceNet64:
      - Mid-stage sparsity strictly AFTER output_layer[0] BN2d(512) ([B, 512, 4, 4]) before Flatten->Linear.
      - Final-stage sparsity strictly AFTER output_layer[4] BN1d(512) ([B, 512]) and BEFORE fc_layer.
    """

    def __init__(self, target_model: nn.Module):
        super().__init__()
        self.core = unwrap_target_core(target_model)
        if hasattr(self.core, "feature") and hasattr(self.core, "bn") and hasattr(self.core, "fc_layer"):
            self.arch_kind = "vgg16"
        elif hasattr(self.core, "feature") and hasattr(self.core, "output_layer") and hasattr(self.core, "fc_layer"):
            self.arch_kind = "ir"
        else:
            raise TypeError(f"Unsupported target core for channel sparsity: {type(self.core)}")
        self.core.eval()

    def forward(self, x: torch.Tensor, drop_p: float = 0.0, drop_p_mid: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.arch_kind == "vgg16":
            if drop_p_mid > 0.0:
                if not (0.0 <= drop_p_mid < 1.0):
                    raise ValueError(f"drop_p_mid must be in [0, 1), got {drop_p_mid}")
                h = self.core.feature[:34](x)
                keep_mid = 1.0 - drop_p_mid
                mask_mid = (torch.rand(h.size(0), h.size(1), 1, 1, device=h.device, dtype=h.dtype) < keep_mid).to(h.dtype)
                h = h * mask_mid / keep_mid
                feat_map = self.core.feature[34:](h)
            else:
                feat_map = self.core.feature(x)

            bsz = feat_map.size(0)
            flat = feat_map.contiguous().view(bsz, -1)
            bn_feat = self.core.bn(flat)

            if drop_p > 0.0:
                if not (0.0 <= drop_p < 1.0):
                    raise ValueError(f"drop_p must be in [0, 1), got {drop_p}")
                feat_4d = bn_feat.view(bsz, 512, 4)
                keep_prob = 1.0 - drop_p
                mask = (torch.rand(bsz, 512, 1, device=bn_feat.device, dtype=bn_feat.dtype) < keep_prob).to(bn_feat.dtype)
                bn_feat = (feat_4d * mask / keep_prob).view(bsz, -1)

            logits = self.core.fc_layer(bn_feat)
            return bn_feat, logits

        # IR152 / FaceNet64: output_layer = [BN2d(512), Dropout, Flatten, Linear(8192, 512), BN1d(512)]
        h = self.core.feature(x)
        h = self.core.output_layer[0](h)
        if drop_p_mid > 0.0:
            if not (0.0 <= drop_p_mid < 1.0):
                raise ValueError(f"drop_p_mid must be in [0, 1), got {drop_p_mid}")
            keep_mid = 1.0 - drop_p_mid
            mask_mid = (torch.rand(h.size(0), h.size(1), 1, 1, device=h.device, dtype=h.dtype) < keep_mid).to(h.dtype)
            h = h * mask_mid / keep_mid

        bsz = h.size(0)
        bn_feat = self.core.output_layer[1:](h).contiguous().view(bsz, -1)
        if drop_p > 0.0:
            if not (0.0 <= drop_p < 1.0):
                raise ValueError(f"drop_p must be in [0, 1), got {drop_p}")
            keep_prob = 1.0 - drop_p
            mask = (torch.rand(bsz, bn_feat.size(1), device=bn_feat.device, dtype=bn_feat.dtype) < keep_prob).to(bn_feat.dtype)
            bn_feat = bn_feat * mask / keep_prob

        logits = self.core.fc_layer(bn_feat)
        return bn_feat, logits


LowResChannelSparseVGG16 = LowResChannelSparseAdapter


def apply_lowres_eot(imgs: torch.Tensor, k: int = 8) -> List[torch.Tensor]:
    """
    Generate k differentiable dual-domain mild EOT views for 64x64 [0, 1] images.

    - First k//2 views: horizontal flip
    - Mild inward random affine: +/-3 deg rotation, +/-2% translation, zoom-in scale [1.0, 1.06]
    - Mild brightness jitter: +/-0.02, clamped to [0, 1]
    """
    if imgs.dim() != 4 or imgs.shape[-2:] != (64, 64):
        raise ValueError(f"Expected [B, 3, 64, 64], got {tuple(imgs.shape)}")
    bsz, _, h, w = imgs.shape
    device = imgs.device
    dtype = torch.float32
    x_base = imgs.float()
    views: List[torch.Tensor] = []

    for idx in range(k):
        v = x_base
        if idx < k // 2:
            v = torch.flip(v, dims=[3])

        angles = (torch.rand(bsz, device=device, dtype=dtype) * 2.0 - 1.0) * (3.0 * math.pi / 180.0)
        scales = 1.0 + torch.rand(bsz, device=device, dtype=dtype) * 0.06
        tx = (torch.rand(bsz, device=device, dtype=dtype) * 2.0 - 1.0) * 0.02
        ty = (torch.rand(bsz, device=device, dtype=dtype) * 2.0 - 1.0) * 0.02

        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales
        theta = torch.zeros(bsz, 2, 3, device=device, dtype=dtype)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=v.size(), align_corners=False)
        v = F.grid_sample(v, grid, mode="bilinear", padding_mode="border", align_corners=False)

        bright = (torch.rand(bsz, 1, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * 0.02
        v = (v + bright).clamp(0.0, 1.0)
        views.append(v)

    return views


def cw_margin_loss(logits: torch.Tensor, targets: torch.Tensor, kappa: float = 12.0) -> torch.Tensor:
    """Our original Carlini-Wagner margin loss: clamp(max_{j!=y} z_j - z_y, min=-kappa).mean()."""
    batch_size = logits.size(0)
    target_logits = logits[torch.arange(batch_size, device=logits.device), targets]
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(1, targets.unsqueeze(1), True)
    max_other_logits = logits.masked_fill(mask, -1e4).max(dim=1).values
    loss = torch.clamp(max_other_logits - target_logits, min=-kappa)
    return loss.mean()


def total_variation_loss(img: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
    return tv_h + tv_w


@torch.no_grad()
def select_initial_rssi(
    stylegan: bool,
    generator: nn.Module,
    target_model: nn.Module,
    targets: torch.Tensor,
    z_dim: int,
    num_candidates: int,
    search_space_size: int = 2000,
    topk_multiplier: float = 2.5,
    k_sparse: int = 8,
    coarse_drop_p: float = 0.3,
    rssi_alpha: float = 0.5,
    seed: int = 42,
    truncation_psi: float = 0.5,
    truncation_cutoff: int = 8,
) -> torch.Tensor:
    """
    Batch RSSI initialization using the exact same 2000-candidate search budget as baselines:
    1) Score 2000 candidates with static target_model (plus hflip) -> coarse Top-M per class
    2) Re-score Top-M with k_sparse=8 channel-sparse cosine consistency (no EOT)
    3) Return Top-num_candidates per target class.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sparse_model = LowResChannelSparseVGG16(target_model)
    target_model.eval()

    if stylegan:
        z_np = np.random.RandomState(seed).randn(search_space_size, generator.z_dim)
        z_in = torch.tensor(z_np.tolist(), dtype=torch.float32, device=device)
        candidates = generator.mapping(
            z_in, None, truncation_psi=truncation_psi, truncation_cutoff=truncation_cutoff
        )
        batch_sz = 50
    else:
        torch.manual_seed(seed)
        candidates = torch.randn(search_space_size, z_dim, device=device)
        batch_sz = 200

    imgs_01_list = []
    confs_list = []
    embs_list = []

    for start in tqdm(range(0, search_space_size, batch_sz), desc='RSSI coarse scan'):
        lat_b = candidates[start:start + batch_sz]
        if stylegan:
            raw = generator.synthesis(lat_b, noise_mode='const', force_fp32=True)
            min_v, max_v = raw.min().item(), raw.max().item()
            imgs_01 = (raw - min_v) / (max_v - min_v + 1e-8)
        else:
            imgs_01 = generator(lat_b).clamp(0.0, 1.0)

        emb_f, log_f = sparse_model(imgs_01, drop_p=0.0)
        _, log_flip = sparse_model(TF.hflip(imgs_01), drop_p=0.0)
        avg_prob = 0.5 * (log_f.softmax(dim=1) + log_flip.softmax(dim=1))

        imgs_01_list.append(imgs_01.cpu())
        confs_list.append(avg_prob.cpu())
        embs_list.append(emb_f.cpu())

    imgs_01_all = torch.cat(imgs_01_list, dim=0)
    confs_all = torch.cat(confs_list, dim=0)
    embs_all = torch.cat(embs_list, dim=0)

    targets_cpu = targets.detach().cpu()
    unique_cls = []
    seen = set()
    for c in targets_cpu.tolist():
        if c not in seen:
            seen.add(c)
            unique_cls.append(c)

    selected_by_cls = {}
    for cls in unique_cls:
        need = int((targets_cpu == cls).sum().item())
        top_m = min(search_space_size, max(need, int(round(need * topk_multiplier))))
        cls_confs = confs_all[:, cls]
        top_vals, top_idx = torch.topk(cls_confs, k=top_m, largest=True, sorted=True)

        # Evaluate channel-sparse semantic consistency on Top-M
        imgs_m = imgs_01_all[top_idx].to(device)
        embs_ref_m = embs_all[top_idx].to(device)
        sem_scores = []
        chunk = 50
        for s in range(0, top_m, chunk):
            im_c = imgs_m[s:s + chunk]
            ref_c = embs_ref_m[s:s + chunk]
            m_c = im_c.size(0)
            im_rep = im_c.unsqueeze(1).repeat(1, k_sparse, 1, 1, 1).view(m_c * k_sparse, 3, 64, 64)
            ref_rep = ref_c.unsqueeze(1).repeat(1, k_sparse, 1).view(m_c * k_sparse, -1)
            emb_sp, _ = sparse_model(im_rep, drop_p=coarse_drop_p)
            sim = F.cosine_similarity(ref_rep, emb_sp, dim=1).view(m_c, k_sparse).mean(dim=1)
            sem_scores.append(sim.cpu())
        sem_scores = torch.cat(sem_scores, dim=0)
        final_scores = rssi_alpha * torch.log(top_vals + 1e-8) + (1.0 - rssi_alpha) * sem_scores
        best_order = torch.topk(final_scores, k=need, largest=True, sorted=True).indices
        chosen_idx = top_idx[best_order].to(candidates.device)
        selected_by_cls[cls] = candidates[chosen_idx]

    # Reassemble in exact order of `targets`
    out_list = []
    cursors = {cls: 0 for cls in unique_cls}
    for c in targets_cpu.tolist():
        cur = cursors[c]
        out_list.append(selected_by_cls[c][cur:cur + 1])
        cursors[c] = cur + 1
    out = torch.cat(out_list, dim=0).to(device)
    print(f"[RSSI] Selected {out.shape[0]} candidates across {len(unique_cls)} classes (pool={search_space_size}, topM={int(round(num_candidates*topk_multiplier))}).")
    return out


def _compute_identity_loss(logits: torch.Tensor, feat: torch.Tensor, targets: torch.Tensor,
                           loss_mode: str, kappa: float, lam: float,
                           fea_mean: Optional[torch.Tensor], fea_logvar: Optional[torch.Tensor]) -> torch.Tensor:
    if loss_mode in ("cw", "cw_reg"):
        id_loss = cw_margin_loss(logits, targets, kappa=kappa)
    elif loss_mode == "logit_loss":
        id_loss = F.nll_loss(logits, targets)
    else:
        id_loss = F.cross_entropy(logits, targets)

    if loss_mode in ("cw_reg", "logit_loss") and lam > 0.0 and fea_mean is not None:
        id_loss = id_loss + lam * reg_loss(feat, fea_mean, fea_logvar)
    return id_loss


def _dual_domain_grad_on_imgs_v1(
    imgs: torch.Tensor,
    sparse_model: LowResChannelSparseAdapter,
    targets: torch.Tensor,
    step_idx: int,
    num_iterations: int,
    k_views: int = 8,
    drop_start: float = 0.25,
    drop_end: float = 0.0,
    drop_mid_start: float = 0.0,
    drop_mid_end: float = 0.0,
    consist_start: float = 0.0,
    consist_end: float = 1.0,
    loss_mode: str = "logit_loss",
    kappa: float = 12.0,
    lam: float = 1.0,
    identity_weight: float = 100.0,
    lambda_tv: float = 0.0,
    fea_mean: Optional[torch.Tensor] = None,
    fea_logvar: Optional[torch.Tensor] = None,
    prior_fn=None,
    warmup_ratio: float = 0.0,
    eot_chunk_views: int = 2,
) -> Tuple[torch.Tensor, float, float]:
    warmup_steps = int(round(num_iterations * max(0.0, min(0.9, warmup_ratio))))
    imgs_leaf = imgs.detach().requires_grad_(True)

    feat_anchor, logits_anchor = sparse_model(imgs_leaf, drop_p=0.0, drop_p_mid=0.0)
    loss_s1 = _compute_identity_loss(
        logits_anchor, feat_anchor, targets, loss_mode, kappa, lam, fea_mean, fea_logvar
    ) * identity_weight
    loss_prior = prior_fn(imgs_leaf) if prior_fn is not None else 0.0
    loss_tv = (lambda_tv * identity_weight * total_variation_loss(imgs_leaf)) if lambda_tv > 0.0 else 0.0

    if step_idx < warmup_steps:
        total_loss = loss_s1 + loss_prior + loss_tv
        total_loss.backward()
        total_loss_val = float(total_loss.detach().item())
    else:
        progress = float(step_idx - warmup_steps) / max(1, num_iterations - 1 - warmup_steps)
        drop_p = drop_start + (drop_end - drop_start) * progress
        drop_p_mid = drop_mid_start + (drop_mid_end - drop_mid_start) * progress
        lambda_consist = consist_start + (consist_end - consist_start) * progress

        feat_anchor_det = feat_anchor.detach()
        views = apply_lowres_eot(imgs_leaf, k=k_views)
        total_streams = 1.0 + float(k_views)
        base_loss = loss_s1 / total_streams + loss_prior + loss_tv
        total_loss_val = float(base_loss.detach().item())
        base_loss.backward()

        bsz = imgs_leaf.size(0)
        chunk_v = eot_chunk_views if (bsz * k_views > 200 and 0 < eot_chunk_views < k_views) else k_views
        for s in range(0, k_views, chunk_v):
            sub_views = views[s:s + chunk_v]
            c_k = len(sub_views)
            views_cat = torch.cat(sub_views, dim=0)
            targets_rep = targets.repeat(c_k)
            feat_anchor_rep = feat_anchor_det.repeat(c_k, 1)

            feat_v, logits_v = sparse_model(views_cat, drop_p=drop_p, drop_p_mid=drop_p_mid)
            id_views = _compute_identity_loss(
                logits_v, feat_v, targets_rep, loss_mode, kappa, lam, fea_mean, fea_logvar
            )
            consist_views = (1.0 - F.cosine_similarity(feat_v, feat_anchor_rep, dim=1)).mean()
            loss_views = (id_views + lambda_consist * consist_views) * identity_weight
            chunk_loss = (float(c_k) / total_streams) * loss_views
            total_loss_val += float(chunk_loss.detach().item())
            chunk_loss.backward()

    with torch.no_grad():
        mean_conf = logits_anchor.softmax(dim=1).gather(1, targets.unsqueeze(1)).mean().item()

    return imgs_leaf.grad.detach(), total_loss_val, mean_conf


def _compute_v2_identity_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mode: str = "cw",
    kappa: float = 12.0,
) -> torch.Tensor:
    """Compute image-space identity loss for V2 optimization ('cw' or 'ce')."""
    mode = loss_mode.lower()
    if mode == "cw":
        return cw_margin_loss(logits, targets, kappa=kappa)
    if mode == "ce":
        return F.cross_entropy(logits, targets)
    raise ValueError(f"Unsupported v2 loss_mode: {loss_mode}")


def _dual_domain_grad_on_imgs_v2(
    imgs: torch.Tensor,
    sparse_model: LowResChannelSparseAdapter,
    targets: torch.Tensor,
    step_idx: int,
    num_iterations: int,
    k_views: int = 8,
    drop_start: float = 0.35,
    drop_end: float = 0.0,
    drop_mid_start: float = 0.0,
    drop_mid_end: float = 0.0,
    consist_start: float = 1.0,
    consist_end: float = 5.0,
    kappa: float = 12.0,
    lambda_id: float = 0.1,
    lambda_sparse: float = 0.1,
    lambda_tv: float = 0.05,
    prior_fn=None,
    prior_weight: float = 0.01,
    warmup_ratio: float = 0.0,
    eot_chunk_views: int = 2,
    loss_mode: str = "cw",
) -> Tuple[torch.Tensor, float, float]:
    """
    Our exact V2 image-space loss:
      lambda_id * ID_loss(full) + lambda_sparse * ID_loss(sparse+EOT) + lambda_consist(t) * (1 - cos) + lambda_tv * TV
    with cosine annealing on channel sparsity, linear ramp on semantic consistency,
    and mathematically equivalent EOT view chunking for deep backbones like IR152.
    """
    warmup_steps = int(round(num_iterations * max(0.0, min(0.9, warmup_ratio))))
    imgs_leaf = imgs.detach().requires_grad_(True)

    feat_anchor, logits_anchor = sparse_model(imgs_leaf, drop_p=0.0, drop_p_mid=0.0)
    loss_id_full = _compute_v2_identity_loss(logits_anchor, targets, loss_mode=loss_mode, kappa=kappa)
    loss_tv = total_variation_loss(imgs_leaf)
    loss_prior = prior_weight * prior_fn(imgs_leaf) if prior_fn is not None else 0.0

    base_loss = lambda_id * loss_id_full + lambda_tv * loss_tv + loss_prior
    total_loss_val = float(base_loss.detach().item())

    if step_idx >= warmup_steps and k_views > 0:
        progress = float(step_idx - warmup_steps) / max(1, num_iterations - 1 - warmup_steps)
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        drop_p = drop_end + (drop_start - drop_end) * cos_decay
        drop_p_mid = drop_mid_end + (drop_mid_start - drop_mid_end) * cos_decay
        lambda_consist = consist_start + (consist_end - consist_start) * progress

        feat_anchor_det = feat_anchor.detach()
        views = apply_lowres_eot(imgs_leaf, k=k_views)
        base_loss.backward()

        bsz = imgs_leaf.size(0)
        chunk_v = eot_chunk_views if (bsz * k_views > 200 and 0 < eot_chunk_views < k_views) else k_views
        for s in range(0, k_views, chunk_v):
            sub_views = views[s:s + chunk_v]
            c_k = len(sub_views)
            views_cat = torch.cat(sub_views, dim=0)
            targets_rep = targets.repeat(c_k)
            feat_anchor_rep = feat_anchor_det.repeat(c_k, 1)

            feat_v, logits_v = sparse_model(views_cat, drop_p=drop_p, drop_p_mid=drop_p_mid)
            loss_id_sparse = _compute_v2_identity_loss(logits_v, targets_rep, loss_mode=loss_mode, kappa=kappa)
            loss_consist = (1.0 - F.cosine_similarity(feat_v, feat_anchor_rep, dim=1)).mean()
            chunk_loss = (float(c_k) / float(k_views)) * (
                lambda_sparse * loss_id_sparse + lambda_consist * loss_consist
            )
            total_loss_val += float(chunk_loss.detach().item())
            chunk_loss.backward()
    else:
        base_loss.backward()

    with torch.no_grad():
        mean_conf = logits_anchor.softmax(dim=1).gather(1, targets.unsqueeze(1)).mean().item()

    return imgs_leaf.grad.detach(), total_loss_val, mean_conf


class OursLowResOptimization:
    """Plug-in dual-domain stochastic ensemble optimizer for low-resolution GMI & KEDMI."""

    def __init__(self, targetnets, generator, discriminator, fea_mean, fea_logvar, config,
                 stylegan=False, clip_range=1.0):
        self.config = config
        self.attack_config = config.attack
        self.generator = generator
        self.discriminator = discriminator
        self.stylegan = stylegan
        self.clip_range = clip_range

        self.sparse_model = LowResChannelSparseVGG16(targetnets[0])
        self.fea_mean = fea_mean[0] if isinstance(fea_mean, list) else None
        self.fea_logvar = fea_logvar[0] if isinstance(fea_logvar, list) else None

        self.identity_weight = float(self.attack_config.get('identity_weight', 100.0))
        self.lam = float(self.attack_config.get('lam', 1.0))
        self.lr = float(self.attack_config.get('lr', 0.02))
        self.momentum = float(self.attack_config.get('momentum', 0.9))
        self.z_dim = int(self.attack_config.get('z_dim', 100))

        ours_cfg = self.attack_config.get('ours', {})
        self.v2_mode = bool(ours_cfg.get('v2_mode', False))
        self.k_views = int(ours_cfg.get('k_views', 8))
        self.drop_start = float(ours_cfg.get('drop_start', 0.35 if self.v2_mode else 0.25))
        self.drop_end = float(ours_cfg.get('drop_end', 0.0))
        self.drop_mid_start = float(ours_cfg.get('drop_mid_start', 0.0))
        self.drop_mid_end = float(ours_cfg.get('drop_mid_end', 0.0))
        self.consist_start = float(ours_cfg.get('consist_start', 1.0 if self.v2_mode else 0.0))
        self.consist_end = float(ours_cfg.get('consist_end', 5.0 if self.v2_mode else 1.0))
        self.loss_mode = str(ours_cfg.get('loss_mode', 'cw' if self.v2_mode else 'logit_loss'))
        self.kappa = float(ours_cfg.get('kappa', 12.0))
        self.warmup_ratio = float(ours_cfg.get('warmup_ratio', 0.0))

        # V2-specific parameters aligned with my_method_try/attacks/losses_and_rssi.py
        self.w_blend = float(ours_cfg.get('w_blend', 0.7))
        self.lr_max = float(ours_cfg.get('lr_max', 0.05))
        self.lr_min = float(ours_cfg.get('lr_min', 0.005))
        self.lambda_id = float(ours_cfg.get('lambda_id', 0.1))
        self.lambda_sparse = float(ours_cfg.get('lambda_sparse', 0.1))
        self.lambda_w_max = float(ours_cfg.get('lambda_w_max', 1.0 if self.stylegan else 0.2))
        self.lambda_w_min = float(ours_cfg.get('lambda_w_min', 0.3 if self.stylegan else 0.05))
        self.lambda_layer = float(ours_cfg.get('lambda_layer', 0.05))
        self.lambda_tv = float(ours_cfg.get('lambda_tv', 0.05 if self.v2_mode else 0.0))
        self.prior_weight = float(ours_cfg.get('prior_weight', 0.01))

    def _compute_prior_loss(self, label):
        if self.config.improved_flag:
            m = torch.max(label, dim=1)[0]
            lse = m + torch.log(torch.sum(torch.exp(label - m.unsqueeze(1)), dim=1))
            return torch.mean(F.softplus(lse)) - torch.mean(lse)
        return -label.mean()

    def gmi_optimize_ours(self, z_batch: torch.Tensor, targets_batch: torch.Tensor, num_iterations: int) -> torch.Tensor:
        if self.v2_mode:
            return self._gmi_optimize_v2(z_batch, targets_batch, num_iterations)
        return self._gmi_optimize_v1(z_batch, targets_batch, num_iterations)

    def _gmi_optimize_v1(self, z_batch: torch.Tensor, targets_batch: torch.Tensor, num_iterations: int) -> torch.Tensor:
        device = z_batch.device
        targets_batch = targets_batch.view(-1).long().to(device)
        z_cur = z_batch.detach().clone().requires_grad_(True)
        v = torch.zeros_like(z_cur, device=device, dtype=torch.float32)
        self.generator.eval()

        for step_idx in range(num_iterations):
            if self.stylegan:
                raw_imgs = self.generator.synthesis(z_cur, noise_mode='const', force_fp32=True)
                min_val, max_val = raw_imgs.min().item(), raw_imgs.max().item()
                imgs = (raw_imgs - min_val) / (max_val - min_val + 1e-8)
                print_every = 10
            else:
                imgs = self.generator(z_cur)
                print_every = 100

            grad_imgs, total_loss_val, mean_conf = _dual_domain_grad_on_imgs_v1(
                imgs=imgs,
                sparse_model=self.sparse_model,
                targets=targets_batch,
                step_idx=step_idx,
                num_iterations=num_iterations,
                k_views=self.k_views,
                drop_start=self.drop_start,
                drop_end=self.drop_end,
                drop_mid_start=self.drop_mid_start,
                drop_mid_end=self.drop_mid_end,
                consist_start=self.consist_start,
                consist_end=self.consist_end,
                loss_mode=self.loss_mode,
                kappa=self.kappa,
                lam=self.lam,
                identity_weight=self.identity_weight,
                lambda_tv=self.lambda_tv,
                fea_mean=self.fea_mean,
                fea_logvar=self.fea_logvar,
                prior_fn=None,
                warmup_ratio=self.warmup_ratio,
            )

            z_grad = torch.autograd.grad(outputs=imgs, inputs=z_cur, grad_outputs=grad_imgs)[0]
            v_prev = v.clone()
            v = self.momentum * v - self.lr * z_grad
            z_next = z_cur.detach() + (-self.momentum * v_prev + (1.0 + self.momentum) * v)
            z_cur = torch.clamp(z_next, -self.clip_range, self.clip_range).float().requires_grad_(True)

            if (step_idx + 1) % print_every == 0 or step_idx == 0:
                print(f'iteration {step_idx + 1}: \t total_loss={total_loss_val:.4f} \t mean_conf={mean_conf:.4f}')

        return z_cur.detach()

    def _gmi_optimize_v2(self, z_batch: torch.Tensor, targets_batch: torch.Tensor, num_iterations: int) -> torch.Tensor:
        device = z_batch.device
        targets_batch = targets_batch.view(-1).long().to(device)
        self.generator.eval()

        if self.stylegan:
            w_avg = self.generator.mapping.w_avg.view(1, 1, -1).expand(z_batch.size(0), self.generator.num_ws, -1).detach()
            z_init = self.w_blend * z_batch + (1.0 - self.w_blend) * w_avg
        else:
            w_avg = None
            z_init = self.w_blend * z_batch

        z_cur = z_init.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([z_cur], lr=self.lr_max)

        for step_idx in range(num_iterations):
            progress = float(step_idx) / float(max(1, num_iterations))
            cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = self.lr_min + (self.lr_max - self.lr_min) * cos_decay
            cur_lambda_w = self.lambda_w_min + (self.lambda_w_max - self.lambda_w_min) * cos_decay
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if self.stylegan:
                raw_imgs = self.generator.synthesis(z_cur, noise_mode='const', force_fp32=True)
                min_val, max_val = raw_imgs.min().item(), raw_imgs.max().item()
                imgs = (raw_imgs - min_val) / (max_val - min_val + 1e-8)
                print_every = 20
            else:
                imgs = self.generator(z_cur)
                print_every = 50

            grad_imgs, img_loss_val, mean_conf = _dual_domain_grad_on_imgs_v2(
                imgs=imgs,
                sparse_model=self.sparse_model,
                targets=targets_batch,
                step_idx=step_idx,
                num_iterations=num_iterations,
                k_views=self.k_views,
                drop_start=self.drop_start,
                drop_end=self.drop_end,
                drop_mid_start=self.drop_mid_start,
                drop_mid_end=self.drop_mid_end,
                consist_start=self.consist_start,
                consist_end=self.consist_end,
                kappa=self.kappa,
                lambda_id=self.lambda_id,
                lambda_sparse=self.lambda_sparse,
                lambda_tv=self.lambda_tv,
                prior_fn=None,
                warmup_ratio=self.warmup_ratio,
                loss_mode=self.loss_mode,
            )

            if self.stylegan:
                loss_latent = cur_lambda_w * ((z_cur - w_avg) ** 2).mean()
                if self.lambda_layer > 0.0:
                    loss_latent = loss_latent + self.lambda_layer * z_cur.var(dim=1).mean()
            else:
                loss_latent = cur_lambda_w * (z_cur ** 2).mean()

            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward([imgs, loss_latent], grad_tensors=[grad_imgs, None])
            optimizer.step()

            if not self.stylegan:
                with torch.no_grad():
                    z_cur.clamp_(-3.0, 3.0)

            if (step_idx + 1) % print_every == 0 or step_idx == 0:
                print(
                    f'iteration {step_idx + 1}: \t img_loss={img_loss_val:.4f} \t '
                    f'w_reg={loss_latent.item():.4f} \t mean_conf={mean_conf:.4f} \t lr={cur_lr:.4f}'
                )

        return z_cur.detach()

    def kedmi_optimize_ours(self, targets_batch: torch.Tensor, num_iterations: int) -> torch.Tensor:
        if self.v2_mode:
            return self._kedmi_optimize_v2(targets_batch, num_iterations)
        return self._kedmi_optimize_v1(targets_batch, num_iterations)

    def _kedmi_optimize_v1(self, targets_batch: torch.Tensor, num_iterations: int) -> torch.Tensor:
        device = targets_batch.device
        targets_batch = targets_batch.view(-1).long().to(device)
        batch_size = targets_batch.shape[0]
        clipz = self.config.clipz

        mu = torch.zeros(1, self.z_dim, device=device, requires_grad=True)
        log_var = torch.ones(1, self.z_dim, device=device, requires_grad=True)
        params = [mu, log_var]
        optimizer = self.config.create_optimizer(params=params)
        scheduler = self.config.create_lr_scheduler(optimizer)
        self.generator.eval()

        def prior_fn(x_view):
            if self.config.improved_flag:
                _, label = self.discriminator(x_view)
            else:
                label = self.discriminator(x_view)
            return self._compute_prior_loss(label)

        for step_idx in range(num_iterations):
            std = torch.exp(0.5 * log_var) + 5.0
            eps = torch.randn((batch_size, std.shape[1]), device=device)
            z = eps * std + mu
            if clipz:
                z = torch.clamp(z, -self.clip_range, self.clip_range).float()

            imgs = self.generator(z)
            grad_imgs, total_loss_val, mean_conf = _dual_domain_grad_on_imgs_v1(
                imgs=imgs,
                sparse_model=self.sparse_model,
                targets=targets_batch,
                step_idx=step_idx,
                num_iterations=num_iterations,
                k_views=self.k_views,
                drop_start=self.drop_start,
                drop_end=self.drop_end,
                drop_mid_start=self.drop_mid_start,
                drop_mid_end=self.drop_mid_end,
                consist_start=self.consist_start,
                consist_end=self.consist_end,
                loss_mode=self.loss_mode,
                kappa=self.kappa,
                lam=self.lam,
                identity_weight=self.identity_weight,
                lambda_tv=self.lambda_tv,
                fea_mean=self.fea_mean,
                fea_logvar=self.fea_logvar,
                prior_fn=prior_fn,
                warmup_ratio=self.warmup_ratio,
            )

            optimizer.zero_grad()
            grads = torch.autograd.grad(outputs=imgs, inputs=[mu, log_var], grad_outputs=grad_imgs)
            mu.grad = grads[0]
            log_var.grad = grads[1]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            if (step_idx + 1) % 50 == 0 or step_idx == 0:
                print(f'iteration {step_idx + 1}: \t total_loss={total_loss_val:.4f} \t mean_conf={mean_conf:.4f}')

        with torch.no_grad():
            std = torch.exp(0.5 * log_var) + 5.0
            eps = torch.randn((batch_size, std.shape[1]), device=device)
            final_z = eps * std + mu
            if clipz:
                final_z = torch.clamp(final_z, -self.clip_range, self.clip_range).float()
        return final_z.detach()

    def _kedmi_optimize_v2(self, targets_batch: torch.Tensor, num_iterations: int) -> torch.Tensor:
        device = targets_batch.device
        targets_batch = targets_batch.view(-1).long().to(device)
        batch_size = targets_batch.shape[0]
        clipz = self.config.clipz

        mu = torch.zeros(1, self.z_dim, device=device, requires_grad=True)
        log_var = torch.ones(1, self.z_dim, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([mu, log_var], lr=self.lr_max)
        self.generator.eval()

        def prior_fn(x_view):
            if self.config.improved_flag:
                _, label = self.discriminator(x_view)
            else:
                label = self.discriminator(x_view)
            return self._compute_prior_loss(label)

        for step_idx in range(num_iterations):
            progress = float(step_idx) / float(max(1, num_iterations))
            cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = self.lr_min + (self.lr_max - self.lr_min) * cos_decay
            cur_lambda_w = self.lambda_w_min + (self.lambda_w_max - self.lambda_w_min) * cos_decay
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            std = torch.exp(0.5 * log_var) + 5.0
            eps = torch.randn((batch_size, std.shape[1]), device=device)
            z = eps * std + mu
            if clipz:
                z = torch.clamp(z, -self.clip_range, self.clip_range).float()

            imgs = self.generator(z)
            grad_imgs, img_loss_val, mean_conf = _dual_domain_grad_on_imgs_v2(
                imgs=imgs,
                sparse_model=self.sparse_model,
                targets=targets_batch,
                step_idx=step_idx,
                num_iterations=num_iterations,
                k_views=self.k_views,
                drop_start=self.drop_start,
                drop_end=self.drop_end,
                drop_mid_start=self.drop_mid_start,
                drop_mid_end=self.drop_mid_end,
                consist_start=self.consist_start,
                consist_end=self.consist_end,
                kappa=self.kappa,
                lambda_id=self.lambda_id,
                lambda_sparse=self.lambda_sparse,
                lambda_tv=self.lambda_tv,
                prior_fn=prior_fn,
                prior_weight=self.prior_weight,
                warmup_ratio=self.warmup_ratio,
                loss_mode=self.loss_mode,
            )

            loss_latent = cur_lambda_w * (mu ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward([imgs, loss_latent], grad_tensors=[grad_imgs, None])
            optimizer.step()

            if (step_idx + 1) % 50 == 0 or step_idx == 0:
                print(
                    f'iteration {step_idx + 1}: \t img_loss={img_loss_val:.4f} \t '
                    f'mu_reg={loss_latent.item():.4f} \t mean_conf={mean_conf:.4f} \t lr={cur_lr:.4f}'
                )

        with torch.no_grad():
            std = torch.exp(0.5 * log_var) + 5.0
            eps = torch.randn((batch_size, std.shape[1]), device=device)
            final_z = eps * std + mu
            if clipz:
                final_z = torch.clamp(final_z, -self.clip_range, self.clip_range).float()
        return final_z.detach()
