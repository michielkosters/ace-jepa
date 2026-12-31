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
    """Temporarily disables parameter gradients while keeping input gradients intact.

    Preserves the prior ``requires_grad`` state of any already-frozen sub-modules.
    Note: mutates ``requires_grad_`` in-place (avoid BatchNorm in ``.train()`` mode
    inside ``pred`` when using this context manager).
    """
    prev = [p.requires_grad for p in module.parameters()]
    try:
        for p in module.parameters():
            p.requires_grad_(False)
        yield
    finally:
        for p, req in zip(module.parameters(), prev):
            p.requires_grad_(req)


def scale_hyperparams(
    d_z: int, base_d: int = 32, base_tau: float = 0.15, base_beta: float = 0.008
) -> tuple[float, float]:
    """Scale-invariant ``(tau / D, beta * D)`` scaling law for latent dimension ``D``."""
    if d_z <= 0:
        raise ValueError(f"d_z must be positive, got {d_z}")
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
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Computes the ACE-JEPA training loss (``loss_pred + loss_enc``).

    Args:
        enc: Observation encoder mapping ``(N, ...) -> (N, D)``.
        pred: Action-conditioned forward predictor mapping ``(z_t, a_t) -> z_{t+1}``.
        x_seq: Observation sequence of shape ``(B, H + 1, ...)`` with ``B >= 2, H >= 1``.
        a_seq: Action sequence of shape ``(B, H, A)``.
        n_neg: Number of counterfactual action sequences ``K >= 1`` sampled from other batch items.
        tau: InfoNCE temperature (defaults to scale-invariant ``0.15 * D / 32``).
        sigma: Gaussian Information Bottleneck channel noise std (``>= 0``).
        beta: Minimal-rate L2 penalty (defaults to scale-invariant ``0.008 * 32 / D``).
        lam_anc: Positive predictive anchor weight (``>= 0``).
        gate_slope: Steepness of the smooth sigmoid self-gate.
        gate_center: Center of the smooth sigmoid self-gate on normalized ``L_CF / ln(1 + K)``.

    Returns:
        total_loss: Scalar tensor (``loss_pred + loss_enc``).
        metrics: Dict of detached 0-D tensors (avoids per-step host-device syncs).
    """
    if x_seq.ndim < 2:
        raise ValueError(f"x_seq must have shape (B, H+1, ...), got {tuple(x_seq.shape)}")
    B, H1 = x_seq.shape[0], x_seq.shape[1]
    H = H1 - 1
    if B < 2:
        raise ValueError(f"Batch size B must be >= 2 for in-batch counterfactuals, got {B}")
    if H < 1:
        raise ValueError(f"Sequence length H+1 must be >= 2, got {H1}")
    if a_seq.ndim < 2 or a_seq.shape[0] != B or a_seq.shape[1] != H:
        raise ValueError(f"a_seq must have shape ({B}, {H}, ...), got {tuple(a_seq.shape)}")
    if n_neg < 1:
        raise ValueError(f"n_neg must be >= 1, got {n_neg}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if lam_anc < 0.0:
        raise ValueError(f"lam_anc must be >= 0, got {lam_anc}")

    z_seq = enc(x_seq.flatten(0, 1)).reshape(B, H1, -1)
    D = z_seq.shape[-1]
    if tau is None or beta is None:
        tau_s, beta_s = scale_hyperparams(D)
        tau = tau_s if tau is None else tau
        beta = beta_s if beta is None else beta
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if beta < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta}")

    z_tilde = z_seq + sigma * torch.randn_like(z_seq) if sigma > 0.0 else z_seq

    # 1. Unbiased forward world model on detached latents
    z_hat = z_tilde[:, 0].detach()
    loss_pred = z_seq.new_zeros(())
    for k in range(H):
        z_hat = pred(z_hat, a_seq[:, k])
        loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean() / H

    # 2. Counterfactual Action-Contrastive InfoNCE through frozen predictor weights
    # Exclude self-index i from negative samples via cyclic offset in [1, B - 1]
    with freeze_params(pred):
        offset = torch.randint(1, B, (B, n_neg), device=a_seq.device)
        neg_idx = (torch.arange(B, device=a_seq.device).unsqueeze(1) + offset) % B
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[neg_idx]], dim=1)
        z_r = z_tilde[:, 0:1].expand(B, 1 + n_neg, D)
        loss_cf = z_seq.new_zeros(())
        loss_anc = z_seq.new_zeros(())
        tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
        for k in range(H):
            z_r = pred(z_r.reshape(B * (1 + n_neg), D), a_all[:, :, k].reshape(B * (1 + n_neg), -1)).reshape(
                B, 1 + n_neg, D
            )
            err = -(z_r - z_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau
            loss_cf = loss_cf + F.cross_entropy(err, tgt) / H
            loss_anc = loss_anc + (z_r[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean() / H

    # Smooth scale-free self-gating (attenuates z=0 cold-start trap; works down to K=7)
    g = torch.sigmoid(gate_slope * (gate_center - loss_cf.detach() / math.log(1 + n_neg)))
    rate = z_seq[:, 0].pow(2).sum(-1).mean()
    loss_enc = loss_cf + (lam_anc * g) * loss_anc + (beta * g) * rate

    metrics = {
        "loss_pred": loss_pred.detach(),
        "loss_cf": loss_cf.detach(),
        "loss_anc": loss_anc.detach(),
        "rate": rate.detach(),
        "gate": g.detach(),
    }
    return loss_pred + loss_enc, metrics
