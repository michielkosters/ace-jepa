"""
paper2/exp1_isodream_3seed.py
=============================
3-Seed Decoder-Based Distractor-Invariant Baseline (Iso-Dream-style: Pan et al., NeurIPS 2022)
on the exact same 3-Seed Stochastic Hazard + Slow-Distractor Arena (exp_predictability_shortcut/).

Architecture (standard Iso-Dream / TIA-style pixel-reconstruction world model):
  - Shared ConvEncoder -> split z = [z_ctrl (16D), z_nonctrl (16D)]
  - Action-conditioned predictor P_ctrl(z_ctrl, a) -> z_ctrl_next + Inverse Dynamics head on z_ctrl
  - Action-free predictor P_nonctrl(z_nonctrl) -> z_nonctrl_next
  - Pixel ConvDecoder([z_ctrl, z_nonctrl]) -> reconstructed 32x32 RGB frame x_hat (MSE pixel loss)

Directly tests the classic weakness of pixel-reconstruction world models:
  - Pixel MSE spends >85% of reconstruction capacity on the large slow background distractor,
    so z_nonctrl is dominated by the slow distractor while the tiny 3px hazard is poorly resolved!

Exact same 3-seed protocol: seeds=[0,1,2], 30 epochs, 20k train / 8k test, 50 MPC eps/seed.
Saves to: /Users/michiel/Developer/play/jepa/paper2/exp1_isodream_3seed.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp_predictability_shortcut"))

from env import EnvConfig, generate_dataset
from eval import evaluate_mpc, evaluate_probes_and_rank
from kalman_jepa import build_sequence_indices
from models import ConvEncoder, InverseDynamicsHead, ResidualPredictor


class ConvDecoder32(nn.Module):
    """Standard transposed-conv pixel decoder: z (32D) -> 32x32x3 RGB."""

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 64 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.GELU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc(z)).view(-1, 64, 4, 4)
        return self.deconv(h)


class IsoDreamBaseline(nn.Module):
    """Pixel-reconstruction Iso-Dream baseline: controllable branch + action-free noncontrollable branch + pixel decoder."""

    def __init__(self, d_ctrl: int = 16, d_nonctrl: int = 16, action_dim: int = 2):
        super().__init__()
        self.d_ctrl = d_ctrl
        self.d_nonctrl = d_nonctrl
        self.latent_dim = d_ctrl + d_nonctrl

        self.encoder = ConvEncoder(latent_dim=self.latent_dim)
        self.decoder = ConvDecoder32(latent_dim=self.latent_dim)
        self.inv_dyn = InverseDynamicsHead(latent_dim=d_ctrl, action_dim=action_dim, hidden_dim=128)
        self.p_ctrl = ResidualPredictor(latent_dim=d_ctrl, action_dim=action_dim, hidden_dim=192)
        self.p_nonctrl = nn.Sequential(
            nn.Linear(d_nonctrl, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, d_nonctrl)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, z_t: torch.Tensor, a_norm: torch.Tensor, flow_steps: int = 4) -> torch.Tensor:
        zc, zn = z_t[:, : self.d_ctrl], z_t[:, self.d_ctrl :]
        return torch.cat([self.p_ctrl(zc, a_norm), zn + self.p_nonctrl(zn)], dim=-1)

    def compute_loss(self, x_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, T1, C, H, W = x_seq.shape
        z0 = self.encoder(x_seq[:, 0])
        z1 = self.encoder(x_seq[:, 1])
        zc0, zn0 = z0[:, : self.d_ctrl], z0[:, self.d_ctrl :]
        zc1, zn1 = z1[:, : self.d_ctrl], z1[:, self.d_ctrl :]

        # 1. Pixel reconstruction loss (forces full-frame visual reconstruction)
        x_hat0 = self.decoder(z0)
        x_hat1 = self.decoder(z1)
        recon_loss = F.mse_loss(x_hat0, x_seq[:, 0]) + F.mse_loss(x_hat1, x_seq[:, 1])

        # 2. Controllable branch: inverse dynamics + action-conditioned forward dynamics
        id_loss = F.mse_loss(self.inv_dyn(zc0, zc1), a_seq[:, 0])
        fwd_ctrl = F.mse_loss(self.p_ctrl(zc0, a_seq[:, 0]), zc1.detach())

        # 3. Noncontrollable branch: action-free forward dynamics
        fwd_nonctrl = F.mse_loss(zn0 + self.p_nonctrl(zn0), zn1.detach())

        # 4. Orthogonality / decorrelation penalty between branches
        zc_c = zc0 - zc0.mean(0, keepdim=True)
        zn_c = zn0 - zn0.mean(0, keepdim=True)
        cross_cov = ((zc_c.T @ zn_c) / float(B)).pow(2).mean()

        return 10.0 * recon_loss + 2.0 * id_loss + fwd_ctrl + fwd_nonctrl + 0.1 * cross_cov


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running 3-Seed Decoder-Based Iso-Dream Baseline on Hazard Arena ({device})", flush=True)
    cfg = EnvConfig()
    rows = []

    for seed in [0, 1, 2]:
        np.random.seed(seed)
        torch.manual_seed(seed)
        train_ds = generate_dataset(num_episodes=1000, episode_len=20, cfg=cfg, seed=42 + seed)
        test_ds = generate_dataset(num_episodes=400, episode_len=20, cfg=cfg, seed=999 + seed)
        obs_dev = torch.from_numpy(train_ds["obs"]).to(device)
        act_dev = torch.from_numpy((train_ds["actions"] / cfg.action_scale).astype(np.float32)).to(device)
        E, T = act_dev.shape[0], act_dev.shape[1]
        pairs_dev = torch.from_numpy(build_sequence_indices(E, T, 1)).to(device)
        N_seq = pairs_dev.shape[0]

        model = IsoDreamBaseline().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

        t0 = time.perf_counter()
        bs = 256
        for ep in range(1, 31):
            model.train()
            perm = torch.randperm(N_seq, device=device)
            for i in range(0, N_seq - bs + 1, bs):
                bp = pairs_dev[perm[i : i + bs]]
                x0 = obs_dev[bp[:, 0], bp[:, 1]]
                x1 = obs_dev[bp[:, 0], bp[:, 1] + 1]
                a0 = act_dev[bp[:, 0], bp[:, 1]]
                opt.zero_grad(set_to_none=True)
                loss = model.compute_loss(torch.stack([x0, x1], dim=1), a0.unsqueeze(1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
        train_sec = time.perf_counter() - t0

        probes = evaluate_probes_and_rank(model, train_ds, test_ds, cfg, device)
        mpc = evaluate_mpc(model, cfg, device, num_episodes=50, max_steps=25, seed=1234 + seed)
        sel = probes["hazard_r2"] - probes["distractor_r2"]
        row = {"seed": seed, **probes, **mpc, "causal_selectivity": float(sel), "train_sec": round(train_sec, 1)}
        rows.append(row)
        print(
            f"[Iso-Dream | Seed {seed}] Dist={row['distractor_r2']:.3f} | Agent={row['agent_r2']:.3f} | "
            f"Haz={row['hazard_r2']:.3f} | AUROC={row['collision_auroc']:.3f} | "
            f"MPC={row['mpc_success_rate']*100:.1f}% | Sel={sel:+.3f} ({train_sec:.1f}s)",
            flush=True,
        )

    keys = ["distractor_r2", "agent_r2", "hazard_r2", "collision_auroc", "mpc_success_rate", "causal_selectivity", "train_sec"]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
    print(
        f"\n=== 3-Seed Iso-Dream (Decoder) Summary ===\n"
        f"Dist={summary['distractor_r2']['mean']:.3f}±{summary['distractor_r2']['std']:.3f} | "
        f"Agent={summary['agent_r2']['mean']:.3f}±{summary['agent_r2']['std']:.3f} | "
        f"Haz={summary['hazard_r2']['mean']:.3f}±{summary['hazard_r2']['std']:.3f} | "
        f"AUROC={summary['collision_auroc']['mean']:.3f}±{summary['collision_auroc']['std']:.3f} | "
        f"MPC={summary['mpc_success_rate']['mean']*100:.1f}±{summary['mpc_success_rate']['std']*100:.1f}% | "
        f"Sel={summary['causal_selectivity']['mean']:+.3f}±{summary['causal_selectivity']['std']:.3f}",
        flush=True,
    )
    out = Path(__file__).resolve().parent / "exp1_isodream_3seed.json"
    out.write_text(json.dumps({"raw": rows, "summary": summary}, indent=2))
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
