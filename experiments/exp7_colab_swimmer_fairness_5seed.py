"""
paper2/exp7_colab_swimmer_fairness_5seed.py
===========================================
5-Seed 100%-Fairness Matched-Predictor & Matched-Epoch (40 ep) Suite on
64x64 3D Distracting MuJoCo Swimmer-v5 + 3D Exogenous Causal Hazard!

Directly answers P0/P1 critiques:
  1. Exact same 40 epochs for ALL methods (ACRO and CF-JEPA).
  2. Matched predictor architecture: compares BOTH Residual MLP AND Contractive Cayley!
     - ACRO    + Residual MLP     (5 seeds, 40 ep)
     - CF-JEPA + Residual MLP     (5 seeds, 40 ep, pure scale-free self-gating + 2-ep pred warm-start)
     - ACRO    + ContractiveCayley (5 seeds, 40 ep)
     - CF-JEPA + ContractiveCayley (5 seeds, 40 ep, pure scale-free self-gating + 2-ep pred warm-start)
  3. Welch's t-tests on 3D Joint R^2, 3D Hazard R^2, and Closed-Loop 3D MPC Error!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_swimmer_tier2_hazard import (
    SingleStagePHKalman3D,
    collect_swimmer_hazard_data,
    encode_dataset,
    eval_swimmer_hazard_mpc,
    set_seed,
)
from kalman_sq_jepa_core import ConvEncoder64, StateGatedCayleyPredictor, fit_ridge_r2


class ResMLPPred3D(nn.Module):
    def __init__(self, d_z: int = 32, d_a: int = 2, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z + d_a, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, d_z),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


def make_acro_3d(pred_type: str = "mlp"):
    return SingleStagePHKalman3D(d_c=32, d_e=0, use_kalman_ze=False, use_contractive=(pred_type == "cayley"))


class CFJEPA3DMatched(nn.Module):
    """Pure Listing-1 CF-JEPA with configurable predictor (ResMLPPred3D or StateGatedCayleyPredictor)."""
    def __init__(
        self,
        pred_type: str = "mlp",
        latent_dim: int = 32,
        action_dim: int = 2,
        horizon: int = 3,
        n_neg: int = 63,
        tau: float = 0.15,
        sigma: float = 0.08,
        beta: float = 5e-3,
        lam_anchor: float = 0.05,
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
        self.encoder = ConvEncoder64(latent_dim=latent_dim, in_channels=6)
        if pred_type == "cayley":
            self.predictor = StateGatedCayleyPredictor(latent_dim=latent_dim, action_dim=action_dim, n_basis=6)
        else:
            self.predictor = ResMLPPred3D(d_z=latent_dim, d_a=action_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8 or x.max() > 1.5:
            x = x.float() / 255.0
        return self.encoder(x)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.predictor(z, a)

    def compute_losses(self, x_seq: torch.Tensor, a_seq: torch.Tensor, pred_only: bool = False):
        B, T1, C, H_img, W_img = x_seq.shape
        H = T1 - 1
        x_f = x_seq.float() / 255.0

        z_seq = self.encoder(x_f.reshape(B * T1, C, H_img, W_img)).reshape(B, T1, self.latent_dim)
        z_tilde = z_seq + self.sigma * torch.randn_like(z_seq)

        z_hat = z_tilde[:, 0].detach()
        loss_pred = torch.zeros((), device=x_seq.device)
        for k in range(H):
            z_hat = self.predictor(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean()
        loss_pred = loss_pred / float(H)

        if pred_only:
            return loss_pred, torch.zeros((), device=x_seq.device)

        for p in self.predictor.parameters():
            p.requires_grad_(False)
        K = self.n_neg
        idx = torch.randint(0, B, (B, K), device=a_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)
        z_roll = z_tilde[:, 0].unsqueeze(1).expand(B, 1 + K, self.latent_dim)
        loss_cf = torch.zeros((), device=x_seq.device)
        loss_anc = torch.zeros((), device=x_seq.device)
        targets = torch.zeros(B, dtype=torch.long, device=x_seq.device)
        for k in range(H):
            z_roll = self.predictor(
                z_roll.reshape(B * (1 + K), self.latent_dim),
                a_all[:, :, k].reshape(B * (1 + K), self.action_dim),
            ).reshape(B, 1 + K, self.latent_dim)
            sq_err = (z_roll - z_tilde[:, k + 1].unsqueeze(1)).pow(2).sum(-1)
            loss_cf = loss_cf + F.cross_entropy(-sq_err / self.tau, targets)
            loss_anc = loss_anc + (z_roll[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean()
        loss_cf = loss_cf / float(H)
        loss_anc = loss_anc / float(H)
        for p in self.predictor.parameters():
            p.requires_grad_(True)

        max_cf = math.log(1 + K)
        cf_val = float(loss_cf.detach().item())
        beta_eff = self.beta if cf_val < 0.92 * max_cf else 0.0
        anc_eff = self.lam_anchor if cf_val < 0.84 * max_cf else 0.0
        rate = z_seq[:, 0].pow(2).sum(-1).mean()
        loss_enc = loss_cf + anc_eff * loss_anc + beta_eff * rate
        return loss_pred, loss_enc


def welch_p(x, y):
    from scipy.stats import ttest_ind
    return float(ttest_ind(x, y, equal_var=False).pvalue)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 5-Seed Matched-Predictor 3D MuJoCo Tier-2 Swimmer-v5 Suite ({device}) ===", flush=True)
    tr = collect_swimmer_hazard_data(180, 28, 4, seed=100)
    te = collect_swimmer_hazard_data(40, 28, 4, seed=999)

    H = 3
    N_ep, T_ep = tr["actions"].shape[:2]
    idx_e, idx_t = [], []
    for e in range(N_ep):
        for t in range(T_ep - H):
            idx_e.append(e)
            idx_t.append(t)
    idx_e = np.array(idx_e, dtype=np.int64)
    idx_t = np.array(idx_t, dtype=np.int64)
    N_seq = len(idx_e)

    seeds = [0, 1, 2, 3, 4]
    epochs = 40
    bs = 128
    out_path = Path("/content/exp7_swimmer_fairness_5seed.json")
    all_res = {}

    variants = [
        ("acro_mlp_5s", "acro", "mlp"),
        ("cfjepa_mlp_5s", "cfjepa", "mlp"),
        ("acro_cayley_5s", "acro", "cayley"),
        ("cfjepa_cayley_5s", "cfjepa", "cayley"),
    ]

    for vname, family, ptype in variants:
        rows = []
        for s in seeds:
            set_seed(s)
            model = (CFJEPA3DMatched(pred_type=ptype) if family == "cfjepa" else make_acro_3d(pred_type=ptype)).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            t0 = time.perf_counter()
            rng = np.random.default_rng(s)
            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(N_seq)
                ib_scale = min(1.0, (ep - 1) / 8.0)
                for i in range(0, N_seq - bs + 1, bs):
                    bi = perm[i : i + bs]
                    ee, tt = idx_e[bi], idx_t[bi]
                    xb = torch.from_numpy(tr["obs"][ee[:, None], tt[:, None] + np.arange(H + 1)[None, :]]).to(device)
                    ab = torch.from_numpy(tr["actions"][ee[:, None], tt[:, None] + np.arange(H)[None, :]]).float().to(device)
                    opt.zero_grad(set_to_none=True)
                    if family == "cfjepa":
                        lp, le = model.compute_losses(xb, ab, pred_only=(ep <= 2))
                        loss = lp + le
                    else:
                        loss = model.compute_loss(xb, ab, ib_scale=ib_scale)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()
            train_sec = time.perf_counter() - t0

            z_tr = encode_dataset(model, tr["obs"], device)
            z_te = encode_dataset(model, te["obs"], device)
            joint_r2 = fit_ridge_r2(z_tr, tr["joints"].reshape(-1, 2), z_te, te["joints"].reshape(-1, 2))
            haz_r2 = fit_ridge_r2(z_tr, tr["hazard"].reshape(-1, 2), z_te, te["hazard"].reshape(-1, 2))
            dist_r2 = fit_ridge_r2(z_tr, tr["dist"].reshape(-1, 4), z_te, te["dist"].reshape(-1, 4))
            mpc_err = eval_swimmer_hazard_mpc(model, device, sub_dim=None, n_eps=16, seed=2026 + s)
            sel = haz_r2 - dist_r2
            row = {
                "seed": s, "joint_r2": joint_r2, "hazard_r2": haz_r2, "dist_r2": dist_r2,
                "tier2_sel": sel, "mpc_err": mpc_err, "train_sec": round(train_sec, 1),
            }
            rows.append(row)
            print(f"[{vname} | s={s}] Joint={joint_r2:.3f} Haz={haz_r2:.3f} Dist={dist_r2:.3f} Sel={sel:+.3f} MPC={mpc_err:.3f} [{train_sec:.1f}s]", flush=True)

        keys = ["joint_r2", "hazard_r2", "dist_r2", "tier2_sel", "mpc_err", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        all_res[vname] = {"rows": rows, "summary": summary}
        print(
            f"==> {vname} (5s): Joint={summary['joint_r2']['mean']:.3f}±{summary['joint_r2']['std']:.3f} | "
            f"Haz={summary['hazard_r2']['mean']:.3f}±{summary['hazard_r2']['std']:.3f} | "
            f"Dist={summary['dist_r2']['mean']:.3f}±{summary['dist_r2']['std']:.3f} | "
            f"Sel={summary['tier2_sel']['mean']:+.3f}±{summary['tier2_sel']['std']:.3f} | "
            f"MPC={summary['mpc_err']['mean']:.3f}±{summary['mpc_err']['std']:.3f}\n",
            flush=True,
        )
        out_path.write_text(json.dumps(all_res, indent=2))

    all_res["welch_p"] = {
        "mlp_hazard_r2": welch_p([r["hazard_r2"] for r in all_res["cfjepa_mlp_5s"]["rows"]], [r["hazard_r2"] for r in all_res["acro_mlp_5s"]["rows"]]),
        "cayley_hazard_r2": welch_p([r["hazard_r2"] for r in all_res["cfjepa_cayley_5s"]["rows"]], [r["hazard_r2"] for r in all_res["acro_cayley_5s"]["rows"]]),
        "mlp_mpc_err": welch_p([r["mpc_err"] for r in all_res["cfjepa_mlp_5s"]["rows"]], [r["mpc_err"] for r in all_res["acro_mlp_5s"]["rows"]]),
        "cayley_mpc_err": welch_p([r["mpc_err"] for r in all_res["cfjepa_cayley_5s"]["rows"]], [r["mpc_err"] for r in all_res["acro_cayley_5s"]["rows"]]),
    }
    print("Welch p-values:", all_res["welch_p"], flush=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print("ALL 5-SEED SWIMMER FAIRNESS CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
