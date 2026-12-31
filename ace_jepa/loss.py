"""
ACE-JEPA: Action-Counterfactual Energy JEPA (12-Line Drop-In Objective)
=======================================================================
One encoder E_theta, one unbiased forward predictor P_phi, two loss terms.
Zero decoders, zero object slots, zero auxiliary inverse heads, zero EMA.
"""
from __future__ import annotations

import contextlib
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@contextlib.contextmanager
def freeze_params(module: nn.Module):
    """Temporarily disables parameter gradients while keeping input gradients intact."""
    prev = [p.requires_grad for p in module.parameters()]
    try:
        for p in module.parameters():
            p.requires_grad_(False)
        yield
    finally:
        for p, req in zip(module.parameters(), prev):
            p.requires_grad_(req)


def scale_hyperparams(d_z: int, base_d: int = 32, base_tau: float = 0.15, base_beta: float = 0.008) -> tuple[float, float]:
    """Scale-invariant (tau/D, beta*D) scaling law for latent dimension D."""
    ratio = float(d_z) / float(base_d)
    return base_tau * ratio, base_beta / ratio


def ace_jepa_loss(
    enc: Callable[[torch.Tensor], torch.Tensor],
    pred: nn.Module,
    x_seq: torch.Tensor,
    a_seq: torch.Tensor,
    *,
    n_neg: int = 63,
    tau: float | None = None,
    sigma: float = 0.08,
    beta: float | None = None,
    lam_anc: float = 0.05,
    gate_slope: float = 20.0,
    gate_center: float = 0.90,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Computes the ACE-JEPA training loss (loss_pred + loss_enc).

    Args:
        enc: Observation encoder mapping (N, ...) -> (N, D).
        pred: Action-conditioned forward predictor mapping (z_t, a_t) -> z_{t+1}.
        x_seq: Observation sequence of shape (B, H + 1, ...).
        a_seq: Action sequence of shape (B, H, A).
        n_neg: Number of counterfactual action sequences K sampled from the mini-batch.
        tau: InfoNCE temperature (defaults to scale-invariant 0.15 * D / 32).
        sigma: Gaussian Information Bottleneck channel noise std.
        beta: Minimal-rate L2 penalty (defaults to scale-invariant 0.008 * 32 / D).
        lam_anc: Positive predictive anchor weight.
        gate_slope: Steepness of the smooth sigmoid self-gate.
        gate_center: Center of the smooth sigmoid self-gate on normalized L_CF / ln(1+K).

    Returns:
        total_loss: Scalar tensor (loss_pred + loss_enc).
        metrics: Dict of detached scalar diagnostics.
    """
    B, H1 = x_seq.shape[:2]
    H = H1 - 1
    z_seq = enc(x_seq.flatten(0, 1)).view(B, H1, -1)
    D = z_seq.shape[-1]
    if tau is None or beta is None:
        tau_s, beta_s = scale_hyperparams(D)
        tau = tau_s if tau is None else tau
        beta = beta_s if beta is None else beta

    z_tilde = z_seq + sigma * torch.randn_like(z_seq)

    # 1. Unbiased forward world model on detached latents
    z_hat = z_tilde[:, 0].detach()
    loss_pred = torch.zeros((), device=z_seq.device)
    for k in range(H):
        z_hat = pred(z_hat, a_seq[:, k])
        loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean() / H

    # 2. Counterfactual Action-Contrastive InfoNCE through frozen predictor weights
    with freeze_params(pred):
        neg = a_seq[torch.randint(0, B, (B, n_neg), device=a_seq.device)]
        a_all = torch.cat([a_seq.unsqueeze(1), neg], dim=1)
        z_r = z_tilde[:, 0:1].expand(B, 1 + n_neg, D)
        loss_cf = torch.zeros((), device=z_seq.device)
        loss_anc = torch.zeros((), device=z_seq.device)
        tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
        for k in range(H):
            z_r = pred(z_r.flatten(0, 1), a_all[:, :, k].flatten(0, 1)).view(B, 1 + n_neg, D)
            err = -(z_r - z_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau
            loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
            loss_anc = loss_anc + (z_r[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean() / H

    # Smooth scale-free self-gating (attenuates z=0 cold-start trap; works down to K=7)
    g = torch.sigmoid(torch.tensor(gate_slope, device=z_seq.device) * (gate_center - loss_cf.detach() / math.log(1 + n_neg)))
    rate = z_seq[:, 0].pow(2).sum(-1).mean()
    loss_enc = loss_cf + (lam_anc * g) * loss_anc + (beta * g) * rate

    metrics = {
        "loss_pred": float(loss_pred.detach().item()),
        "loss_cf": float(loss_cf.detach().item()),
        "loss_anc": float(loss_anc.detach().item()),
        "rate": float(rate.detach().item()),
        "gate": float(g.detach().item()),
    }
    return loss_pred + loss_enc, metrics
