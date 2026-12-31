"""
paper2/exp2_swimmer_tier2_cfjepa.py
===================================
CF-JEPA on 64x64 3D Distracting MuJoCo Swimmer-v5 + 3D Exogenous Causal Hazard!

ONE single ConvEncoder64, ONE single forward predictor, TWO loss terms:
  1. Unbiased multi-step forward world-model loss on sg(z)
  2. Counterfactual Action-Contrastive InfoNCE + delayed Positive Predictive Anchor + AWGN-IB

Directly tests whether CF-JEPA breaks Paper #1's 3D Tier-2 trade-off:
  - Paper #1 AWGN-IB: 3D-Haz=0.403, Dist=0.660 (high leakage!)
  - Paper #1 6D FSQ:  3D-Haz=0.106, Dist=0.173 (collapsed hazard!)
  - ACRO (ext.):      3D-Haz=0.062, Dist=0.033 (blind to 3D Tier-2 hazard!)
  - Target CF-JEPA:   3D-Haz > 0.50 AND Dist < 0.15 AND best 3D MPC simultaneously!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_swimmer_tier2_hazard import (
    collect_swimmer_hazard_data,
    encode_dataset,
    eval_swimmer_hazard_mpc,
    set_seed,
)
from kalman_sq_jepa_core import ConvEncoder64, StateGatedCayleyPredictor, fit_ridge_r2


class CFJEPA3D(nn.Module):
    """ONE encoder, ONE contractive forward predictor, TWO loss terms."""

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        horizon: int = 3,
        n_neg: int = 63,
        tau: float = 0.15,
        sigma: float = 0.08,
        beta: float = 5e-3,
        lam_anchor: float = 0.05,
        use_contractive: bool = True,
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
        self.use_contractive = use_contractive

        self.encoder = ConvEncoder64(latent_dim=latent_dim, in_channels=6)
        if use_contractive:
            self.predictor = StateGatedCayleyPredictor(latent_dim=latent_dim, action_dim=action_dim, n_basis=6)
        else:
            self.predictor = nn.Sequential(
                nn.Linear(latent_dim + action_dim, 256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
                nn.Linear(256, latent_dim),
            )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8 or x.max() > 1.5:
            x = x.float() / 255.0
        return self.encoder(x)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if self.use_contractive:
            return self.predictor(z, a)
        return z + self.predictor(torch.cat([z, a], dim=-1))

    def compute_losses(self, x_seq: torch.Tensor, a_seq: torch.Tensor, ib_scale: float = 1.0):
        B, T1, C, H_img, W_img = x_seq.shape
        H = T1 - 1
        x_f = x_seq.float() / 255.0

        z_seq = self.encoder(x_f.reshape(B * T1, C, H_img, W_img)).reshape(B, T1, self.latent_dim)
        z_tilde = z_seq + (self.sigma * ib_scale) * torch.randn_like(z_seq)

        # 1. Exact unbiased forward predictor loss on sg(z)
        z_hat = z_tilde[:, 0].detach()
        loss_pred = torch.zeros((), device=x_seq.device)
        for k in range(H):
            z_hat = self.predict_next(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(dim=-1).mean()
        loss_pred = loss_pred / float(H)

        # 2. Counterfactual Action-Contrastive InfoNCE + delayed Positive Predictive Anchor + AWGN-IB
        for p in self.predictor.parameters():
            p.requires_grad_(False)

        K = self.n_neg
        idx = torch.randint(0, B, (B, K), device=a_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)  # (B, 1+K, H, 2)

        z_roll = z_tilde[:, 0].unsqueeze(1).expand(B, 1 + K, self.latent_dim)
        loss_cf = torch.zeros((), device=x_seq.device)
        loss_anc = torch.zeros((), device=x_seq.device)
        targets = torch.zeros(B, dtype=torch.long, device=a_seq.device)
        for k in range(H):
            z_roll = self.predict_next(
                z_roll.reshape(B * (1 + K), self.latent_dim),
                a_all[:, :, k].reshape(B * (1 + K), self.action_dim),
            ).reshape(B, 1 + K, self.latent_dim)
            sq_err = (z_roll - z_tilde[:, k + 1].unsqueeze(1)).pow(2).sum(dim=-1)
            loss_cf = loss_cf + F.cross_entropy(-sq_err / self.tau, targets)
            loss_anc = loss_anc + (z_roll[:, 0] - z_seq[:, k + 1]).pow(2).sum(dim=-1).mean()
        loss_cf = loss_cf / float(H)
        loss_anc = loss_anc / float(H)

        for p in self.predictor.parameters():
            p.requires_grad_(True)

        rate = z_seq[:, 0].pow(2).sum(dim=-1).mean()
        # Identical self-gated symmetry-breaking across ALL benchmarks (kills Trap 2 + boosts 1st-order Tier-2!)
        cf_val = float(loss_cf.detach().item())
        beta_w = (self.beta * ib_scale) if cf_val < 3.8 else 0.0
        anc_w = self.lam_anchor if cf_val < 3.5 else 0.0
        loss_enc = loss_cf + anc_w * loss_anc + beta_w * rate
        return loss_pred, loss_enc, {
            "pred": float(loss_pred.detach()),
            "cf": float(loss_cf.detach()),
            "rate": float(rate.detach()),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--beta", type=float, default=5e-3)
    parser.add_argument("--lam-anchor", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default="/content/cfjepa_swimmer_out")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running CF-JEPA on 3D MuJoCo Swimmer-v5 + 3D Tier-2 Hazard ({device})", flush=True)

    t0 = time.time()
    cache_path = out_dir / "swimmer_t2_dataset.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        tr = {k[3:]: d[k] for k in d.files if k.startswith("tr_")}
        te = {k[3:]: d[k] for k in d.files if k.startswith("te_")}
    else:
        tr = collect_swimmer_hazard_data(180, 28, 4, seed=100)
        te = collect_swimmer_hazard_data(40, 28, 4, seed=999)
        np.savez(cache_path, **{f"tr_{k}": v for k, v in tr.items()}, **{f"te_{k}": v for k, v in te.items()})
    print(f"Dataset ready in {time.time()-t0:.1f}s", flush=True)

    E, T = tr["actions"].shape[0], tr["actions"].shape[1]
    H = 3
    pairs = np.array([(e, t) for e in range(E) for t in range(T - H + 1)], dtype=np.int64)
    j_tr, j_te = tr["joints"].reshape(-1, 2), te["joints"].reshape(-1, 2)
    h_tr, h_te = tr["hazard"].reshape(-1, 2), te["hazard"].reshape(-1, 2)
    d_tr, d_te = tr["dist"].reshape(-1, 4), te["dist"].reshape(-1, 4)

    rows = []
    for seed in args.seeds:
        set_seed(seed)
        model = CFJEPA3D(
            latent_dim=32, action_dim=2, horizon=H,
            tau=args.tau, sigma=args.sigma, beta=args.beta, lam_anchor=args.lam_anchor,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        rng = np.random.default_rng(seed)

        ts = time.time()
        bs = 128
        for ep in range(1, args.epochs + 1):
            model.train()
            ib_scale = min(1.0, float(ep - 1) / 8.0)
            perm = rng.permutation(len(pairs))
            for i in range(0, len(pairs) - bs + 1, bs):
                bp = pairs[perm[i : i + bs]]
                xb = np.stack([tr["obs"][bp[:, 0], bp[:, 1] + k] for k in range(H + 1)], axis=1)
                ab = np.stack([tr["actions"][bp[:, 0], bp[:, 1] + k] for k in range(H)], axis=1)
                opt.zero_grad(set_to_none=True)
                l_pred, l_enc, logs = model.compute_losses(
                    torch.from_numpy(xb).to(device), torch.from_numpy(ab).to(device), ib_scale
                )
                (l_pred + l_enc).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if ep in (1, 20, args.epochs):
                print(f"  [Seed {seed} | ep {ep:2d}] pred={logs['pred']:.3f} cf={logs['cf']:.3f} rate={logs['rate']:.2f}", flush=True)
        train_sec = time.time() - ts

        Z_tr = encode_dataset(model, tr["obs"], device)
        Z_te = encode_dataset(model, te["obs"], device)
        joint_r2 = fit_ridge_r2(Z_tr, j_tr, Z_te, j_te)
        haz_r2 = fit_ridge_r2(Z_tr, h_tr, Z_te, h_te)
        dist_r2 = fit_ridge_r2(Z_tr, d_tr, Z_te, d_te)
        sel_t2 = haz_r2 - dist_r2
        mpc_err = eval_swimmer_hazard_mpc(model, device, sub_dim=None, n_eps=16, seed=2026 + seed)

        row = {
            "seed": seed,
            "joint_r2": joint_r2,
            "hazard_r2": haz_r2,
            "dist_r2": dist_r2,
            "tier2_sel": sel_t2,
            "mpc_err": mpc_err,
            "train_sec": round(train_sec, 1),
        }
        rows.append(row)
        print(
            f"[CF-JEPA 3D | Seed {seed}] Joint={joint_r2:+.3f} | 3D-Haz={haz_r2:+.3f} | Dist={dist_r2:+.3f} | "
            f"T2-Sel={sel_t2:+.3f} | MPC={mpc_err:.3f} rad ({train_sec:.1f}s)",
            flush=True,
        )

    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in ["joint_r2", "hazard_r2", "dist_r2", "tier2_sel", "mpc_err", "train_sec"]}
    print(
        f"\n=== 3-Seed CF-JEPA on 3D MuJoCo Swimmer-v5 + Tier-2 Hazard ===\n"
        f"Joint={summary['joint_r2']['mean']:.3f}±{summary['joint_r2']['std']:.3f} | "
        f"3D-Haz={summary['hazard_r2']['mean']:.3f}±{summary['hazard_r2']['std']:.3f} | "
        f"Dist={summary['dist_r2']['mean']:.3f}±{summary['dist_r2']['std']:.3f} | "
        f"T2-Sel={summary['tier2_sel']['mean']:+.3f}±{summary['tier2_sel']['std']:.3f} | "
        f"MPC={summary['mpc_err']['mean']:.3f}±{summary['mpc_err']['std']:.3f} rad",
        flush=True,
    )
    out_path = out_dir / "cfjepa_swimmer_t2_3seed.json"
    out_path.write_text(json.dumps({"args": vars(args), "raw": rows, "summary": summary}, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
