"""
paper2/exp1_hazard_cfjepa.py
============================
Fast verification of CF-JEPA (Counterfactual Action-Contrastive InfoNCE + Minimal-Rate IB)
on the exact 3-Seed Stochastic Hazard + Slow-Distractor Arena (exp_predictability_shortcut/).

ONE encoder, ONE residual forward predictor, TWO loss terms, ZERO Kalman split, ZERO SIGReg, ZERO EMA!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp_predictability_shortcut"))

from env import EnvConfig, generate_dataset
from eval import evaluate_mpc, evaluate_probes_and_rank
from kalman_jepa import build_sequence_indices
from models import ConvEncoder, ResidualPredictor


class CFJEPA(nn.Module):
    """Counterfactual JEPA: ONE encoder, ONE forward predictor, TWO loss terms."""

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        horizon: int = 3,
        n_neg: int = 63,
        tau: float = 0.02,
        sigma: float = 0.10,
        beta: float = 5e-3,
        lam_anchor: float = 0.25,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_neg = n_neg
        self.tau = tau
        self.sigma = sigma
        self.beta = beta
        self.lam_anchor = lam_anchor

        self.encoder = ConvEncoder(latent_dim=latent_dim)
        self.predictor = ResidualPredictor(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=256)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, z_t: torch.Tensor, a_norm: torch.Tensor, flow_steps: int = 4) -> torch.Tensor:
        return self.predictor(z_t, a_norm)

    def compute_losses(
        self, x_seq: torch.Tensor, a_seq: torch.Tensor, ib_scale: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        B, T1, C, H_img, W_img = x_seq.shape
        H = T1 - 1

        z_seq = self.encoder(x_seq.reshape(B * T1, C, H_img, W_img)).reshape(B, T1, self.latent_dim)
        sig = self.sigma * ib_scale
        z_tilde = z_seq + sig * torch.randn_like(z_seq)

        # 1. Exact unbiased forward world-model loss on sg(z)
        z_hat = z_tilde[:, 0].detach()
        loss_pred = torch.zeros((), device=x_seq.device)
        for k in range(H):
            z_hat = self.predictor(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(dim=-1).mean()
        loss_pred = loss_pred / float(H)

        # 2. Counterfactual Action-Contrastive InfoNCE on encoder (freeze pred params, keep grad w.r.t. z_tilde!)
        for p in self.predictor.parameters():
            p.requires_grad_(False)

        K = self.n_neg
        idx = torch.randint(0, B, (B, K), device=a_seq.device)
        a_neg = a_seq[idx]  # (B, K, H, d_a)
        a_all = torch.cat([a_seq.unsqueeze(1), a_neg], dim=1)  # (B, 1+K, H, d_a)

        z_roll = z_tilde[:, 0].unsqueeze(1).expand(B, 1 + K, self.latent_dim)
        loss_cf = torch.zeros((), device=x_seq.device)
        loss_anchor = torch.zeros((), device=x_seq.device)
        targets = torch.zeros(B, dtype=torch.long, device=x_seq.device)
        for k in range(H):
            z_roll = self.predictor(
                z_roll.reshape(B * (1 + K), self.latent_dim),
                a_all[:, :, k].reshape(B * (1 + K), self.action_dim),
            ).reshape(B, 1 + K, self.latent_dim)
            sq_err = (z_roll - z_tilde[:, k + 1].unsqueeze(1)).pow(2).sum(dim=-1)
            logits = -sq_err / self.tau
            loss_cf = loss_cf + F.cross_entropy(logits, targets)
            # 1-line Positive Predictive Anchor (raw MSE, delayed warmup after CF breaks symmetry -> 0 cold-start collapse!)
            loss_anchor = loss_anchor + (z_roll[:, 0] - z_seq[:, k + 1]).pow(2).sum(dim=-1).mean()
        loss_cf = loss_cf / float(H)
        loss_anchor = loss_anchor / float(H)

        for p in self.predictor.parameters():
            p.requires_grad_(True)

        # Minimal-rate AWGN-IB bottleneck
        rate = z_seq[:, 0].pow(2).sum(dim=-1).mean()
        # Scale-free self-gated symmetry-breaking relative to ln(1+K) -> impossible to cold-start collapse for any K!
        cf_val = float(loss_cf.detach().item())
        max_cf = float(np.log(1.0 + self.n_neg))
        beta_w = (self.beta * ib_scale) if cf_val < 0.92 * max_cf else 0.0
        anc_w = self.lam_anchor if cf_val < 0.84 * max_cf else 0.0
        loss_enc = loss_cf + anc_w * loss_anchor + beta_w * rate
        return loss_pred, loss_enc, {
            "pred": float(loss_pred.detach()),
            "cf": float(loss_cf.detach()),
            "anc": float(loss_anchor.detach()),
            "rate": float(rate.detach()),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--beta", type=float, default=5e-3)
    parser.add_argument("--lam-anchor", type=float, default=0.25)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--n-neg", type=int, default=127)
    parser.add_argument("--out-name", type=str, default="exp1_hazard_cfjepa_k127_3seed.json")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Testing CF-JEPA on Hazard Arena ({device}) | tau={args.tau} sigma={args.sigma} beta={args.beta} lam={args.lam_anchor} H={args.horizon}", flush=True)
    cfg = EnvConfig()

    rows = []
    for seed in args.seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        train_ds = generate_dataset(num_episodes=1000, episode_len=20, cfg=cfg, seed=42 + seed)
        test_ds = generate_dataset(num_episodes=400, episode_len=20, cfg=cfg, seed=999 + seed)
        obs_dev = torch.from_numpy(train_ds["obs"]).to(device)
        act_dev = torch.from_numpy((train_ds["actions"] / cfg.action_scale).astype(np.float32)).to(device)

        E, T = act_dev.shape[0], act_dev.shape[1]
        H = args.horizon
        pairs_dev = torch.from_numpy(build_sequence_indices(E, T, H)).to(device)
        N_seq = pairs_dev.shape[0]
        h_obs = torch.arange(H + 1, device=device)
        h_act = torch.arange(H, device=device)

        model = CFJEPA(latent_dim=32, action_dim=2, horizon=H, n_neg=args.n_neg, tau=args.tau, sigma=args.sigma, beta=args.beta, lam_anchor=args.lam_anchor).to(device)
        opt = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": 1e-3},
            {"params": model.predictor.parameters(), "lr": 1.5e-3},
        ], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

        t0 = time.perf_counter()
        bs = 256
        for ep in range(1, args.epochs + 1):
            model.train()
            ib_scale = min(1.0, float(ep - 1) / 5.0)
            perm = torch.randperm(N_seq, device=device)
            for i in range(0, N_seq - bs + 1, bs):
                bp = pairs_dev[perm[i : i + bs]]
                xb = obs_dev[bp[:, 0:1], bp[:, 1:2] + h_obs[None, :]]
                ab = act_dev[bp[:, 0:1], bp[:, 1:2] + h_act[None, :]]
                opt.zero_grad(set_to_none=True)
                l_pred, l_enc, logs = model.compute_losses(xb, ab, ib_scale=ib_scale)
                (l_pred + l_enc).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if ep in (1, 15, args.epochs):
                print(f"  [Seed {seed} | ep {ep:2d}] pred={logs['pred']:.4f} cf={logs['cf']:.4f} rate={logs['rate']:.2f}", flush=True)
        train_sec = time.perf_counter() - t0

        probes = evaluate_probes_and_rank(model, train_ds, test_ds, cfg, device)
        mpc = evaluate_mpc(model, cfg, device, num_episodes=50, max_steps=25, seed=1234 + seed)
        sel = probes["hazard_r2"] - probes["distractor_r2"]
        row = {"seed": seed, **probes, **mpc, "causal_selectivity": float(sel), "train_sec": round(train_sec, 1)}
        rows.append(row)
        print(
            f"[CF-JEPA | Seed {seed}] Dist={row['distractor_r2']:.3f} | Agent={row['agent_r2']:.3f} | "
            f"Haz={row['hazard_r2']:.3f} | AUROC={row['collision_auroc']:.3f} | "
            f"MPC={row['mpc_success_rate']*100:.1f}% | Sel={sel:+.3f} ({train_sec:.1f}s)",
            flush=True,
        )

    keys = ["distractor_r2", "agent_r2", "hazard_r2", "collision_auroc", "mpc_success_rate", "causal_selectivity", "train_sec"]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys} if len(rows) > 1 else {}
    if summary:
        print(
            f"\n=== 3-Seed CF-JEPA (K={args.n_neg}) Summary ===\n"
            f"Dist={summary['distractor_r2']['mean']:.3f}±{summary['distractor_r2']['std']:.3f} | "
            f"Agent={summary['agent_r2']['mean']:.3f}±{summary['agent_r2']['std']:.3f} | "
            f"Haz={summary['hazard_r2']['mean']:.3f}±{summary['hazard_r2']['std']:.3f} | "
            f"AUROC={summary['collision_auroc']['mean']:.3f}±{summary['collision_auroc']['std']:.3f} | "
            f"MPC={summary['mpc_success_rate']['mean']*100:.1f}±{summary['mpc_success_rate']['std']*100:.1f}% | "
            f"Sel={summary['causal_selectivity']['mean']:+.3f}±{summary['causal_selectivity']['std']:.3f}",
            flush=True,
        )
    out = Path(__file__).resolve().parent / args.out_name
    out.write_text(json.dumps({"args": vars(args), "rows": rows, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
