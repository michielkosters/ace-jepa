"""
Minimal 40-line ACE-JEPA example on the Linear-Gaussian MDP (Theorem 1).
Directly uses ``from ace_jepa import ace_jepa_loss`` and runs in ~3 seconds on CPU.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ace_jepa import ace_jepa_loss


class MLPPred(nn.Module):
    def __init__(self, d_z: int = 2, d_a: int = 1, h: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, h), nn.GELU(), nn.Linear(h, d_z))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, a], dim=-1))


def main():
    torch.manual_seed(0)
    N = 12_000
    s0 = torch.randn(N, 3)  # [c_t (Tier-1), e_t (Tier-2 hazard), d_t (slow distractor)]
    a0 = torch.randn(N, 1)
    c1 = 0.7 * s0[:, 0:1] + a0 + 0.85 * s0[:, 1:2] + 0.05 * torch.randn(N, 1)
    e1 = 0.85 * s0[:, 1:2] + 0.25 * torch.randn(N, 1)
    d1 = 0.995 * s0[:, 2:3] + 0.01 * torch.randn(N, 1)
    x_seq = torch.stack([s0, torch.cat([c1, e1, d1], dim=-1)], dim=1)  # (N, 2, 3)
    a_seq = a0.unsqueeze(1)  # (N, 1, 1)

    enc = nn.Linear(3, 2, bias=False)
    pred = MLPPred(d_z=2, d_a=1)
    opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=1e-2)

    for step in range(400):
        idx = torch.randint(0, N, (512,))
        opt.zero_grad(set_to_none=True)
        loss, _ = ace_jepa_loss(enc, pred, x_seq[idx], a_seq[idx], n_neg=63, tau=0.5, sigma=0.12, beta=0.02, lam_anc=0.0)
        loss.backward()
        opt.step()

    with torch.no_grad():
        Z = enc(s0).numpy()
        S = s0.numpy()
        r2 = []
        for j in range(3):
            w = np.linalg.lstsq(Z, S[:, j], rcond=None)[0]
            pred_j = Z @ w
            r2.append(1.0 - np.sum((S[:, j] - pred_j) ** 2) / np.sum((S[:, j] - S[:, j].mean()) ** 2))
    print(f"ACE-JEPA Linear-Gaussian Verification -> Tier-1 c R^2={r2[0]:.4f} | Tier-2 e R^2={r2[1]:.4f} | Slow Distractor d R^2={r2[2]:.4f}")


if __name__ == "__main__":
    main()
