"""
Paper #2 — P0/P1 Component Ablations, Action-NCE Comparison & Scale-Free K-Sweep.
ALL methods run for EXACTLY 30 epochs (matching LeWM, Flow-LeWM, ID-LeWM, ACRO, Iso-Dream),
with ZERO epoch-based warmup schedules (pure Listing 1 self-gating) and single unified LR (1e-3).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp_predictability_shortcut"))
sys.path.insert(0, str(ROOT / "paper2"))

from contextlib import contextmanager

from env import EnvConfig, generate_dataset
from eval import evaluate_mpc, evaluate_probes_and_rank
from kalman_jepa import build_sequence_indices
from models import ConvEncoder, ResidualPredictor


@contextmanager
def freeze_params(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in module.parameters():
            p.requires_grad_(True)


class CFJEPAAblation(nn.Module):
    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        horizon: int = 3,
        n_neg: int = 127,
        tau: float = 0.15,
        sigma: float = 0.08,
        beta: float = 0.008,
        lam_anchor: float = 0.05,
        use_self_gating: bool = True,
    ):
        super().__init__()
        self.encoder = ConvEncoder(latent_dim=latent_dim)
        self.predictor = ResidualPredictor(latent_dim=latent_dim, action_dim=action_dim)
        self.latent_dim = latent_dim
        self.horizon = horizon
        self.n_neg = n_neg
        self.tau = tau
        self.sigma = sigma
        self.beta = beta
        self.lam_anchor = lam_anchor
        self.use_self_gating = use_self_gating

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor, flow_steps: int = 4) -> torch.Tensor:
        return self.predictor(z, a)

    def compute_losses(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, Hp1, C, Himg, Wimg = x_seq.shape
        H = Hp1 - 1
        D = self.latent_dim
        K = self.n_neg

        z_seq = self.encoder(x_seq.reshape(B * Hp1, C, Himg, Wimg)).view(B, Hp1, D)
        z_tilde = z_seq + self.sigma * torch.randn_like(z_seq)

        # 1. Unbiased forward predictor on detached latents
        z_hat = z_tilde[:, 0].detach()
        loss_pred = 0.0
        for k in range(H):
            z_hat = self.predictor(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean()
        loss_pred = loss_pred / H

        # 2. Counterfactual Action-Contrastive InfoNCE through frozen predictor
        neg_idx = torch.randint(0, B, (B, K), device=x_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[neg_idx]], dim=1)

        with freeze_params(self.predictor):
            z_roll = z_tilde[:, 0].unsqueeze(1).expand(B, 1 + K, D).reshape(B * (1 + K), D)
            loss_cf = 0.0
            loss_anc = 0.0
            targets = torch.zeros(B, dtype=torch.long, device=x_seq.device)
            for k in range(H):
                ak = a_all[:, :, k].reshape(B * (1 + K), -1)
                z_roll = self.predictor(z_roll, ak)
                z_roll_v = z_roll.view(B, 1 + K, D)
                z_tgt = z_tilde[:, k + 1].unsqueeze(1)
                logits = -(z_roll_v - z_tgt).pow(2).sum(-1) / self.tau
                loss_cf = loss_cf + F.cross_entropy(logits, targets)
                loss_anc = loss_anc + (z_roll_v[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean()
            loss_cf = loss_cf / H
            loss_anc = loss_anc / H

        loss_rate = z_seq[:, 0].pow(2).sum(-1).mean()
        max_cf = math.log(1 + K)
        if self.use_self_gating:
            cf_val = float(loss_cf.detach().item())
            beta_eff = self.beta if cf_val < 0.92 * max_cf else 0.0
            anc_eff = self.lam_anchor if cf_val < 0.84 * max_cf else 0.0
        else:
            beta_eff = self.beta
            anc_eff = self.lam_anchor

        loss_enc = loss_cf + anc_eff * loss_anc + beta_eff * loss_rate
        return loss_pred, loss_enc


class ActionNCEIBModel(nn.Module):
    """
    Boylan & Hokamp (2026) Action-NCE + AWGN-IB + detached forward predictor baseline:
    Contrasts true vs. counterfactual action sequences through a SEPARATE inverse-dynamics
    InfoNCE critic s(z_t, z_{t+k}, a_{t:t+k-1}) rather than through the forward predictor's energy.
    """
    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        horizon: int = 3,
        n_neg: int = 127,
        tau: float = 0.15,
        sigma: float = 0.08,
        beta: float = 0.008,
    ):
        super().__init__()
        self.encoder = ConvEncoder(latent_dim=latent_dim)
        self.predictor = ResidualPredictor(latent_dim=latent_dim, action_dim=action_dim)
        self.latent_dim = latent_dim
        self.horizon = horizon
        self.n_neg = n_neg
        self.tau = tau
        self.sigma = sigma
        self.beta = beta
        # Separate inverse-dynamics InfoNCE heads for each horizon k=1..H
        self.inv_pair = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * latent_dim, 128), nn.SiLU(),
                nn.Linear(128, 64),
            ) for _ in range(horizon)
        ])
        self.act_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear((k + 1) * action_dim, 128), nn.SiLU(),
                nn.Linear(128, 64),
            ) for k in range(horizon)
        ])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor, flow_steps: int = 4) -> torch.Tensor:
        return self.predictor(z, a)

    def compute_losses(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, Hp1, C, Himg, Wimg = x_seq.shape
        H = Hp1 - 1
        D = self.latent_dim
        K = self.n_neg

        z_seq = self.encoder(x_seq.reshape(B * Hp1, C, Himg, Wimg)).view(B, Hp1, D)
        z_tilde = z_seq + self.sigma * torch.randn_like(z_seq)

        # 1. Detached forward predictor (not used for encoder contrast)
        z_hat = z_tilde[:, 0].detach()
        loss_pred = 0.0
        for k in range(H):
            z_hat = self.predictor(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean()
        loss_pred = loss_pred / H

        # 2. Separate inverse-dynamics Action-NCE critic + AWGN-IB
        neg_idx = torch.randint(0, B, (B, K), device=x_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[neg_idx]], dim=1)  # (B, 1+K, H, A)
        targets = torch.zeros(B, dtype=torch.long, device=x_seq.device)
        loss_nce = 0.0
        for k in range(H):
            q = self.inv_pair[k](torch.cat([z_tilde[:, 0], z_tilde[:, k + 1]], dim=-1))  # (B, 64)
            ak_flat = a_all[:, :, : k + 1, :].reshape(B, 1 + K, -1)
            v = self.act_proj[k](ak_flat)  # (B, 1+K, 64)
            logits = -(v - q.unsqueeze(1)).pow(2).sum(-1) / self.tau
            loss_nce = loss_nce + F.cross_entropy(logits, targets)
        loss_nce = loss_nce / H

        loss_rate = z_seq[:, 0].pow(2).sum(-1).mean()
        max_cf = math.log(1 + K)
        beta_eff = self.beta if float(loss_nce.detach().item()) < 0.92 * max_cf else 0.0
        loss_enc = loss_nce + beta_eff * loss_rate
        return loss_pred, loss_enc


def run_variant(name: str, make_model, seeds: list[int], epochs: int, device: torch.device, horizon: int = 3):
    cfg = EnvConfig()
    rows = []
    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        train_ds = generate_dataset(num_episodes=1000, episode_len=20, cfg=cfg, seed=42 + seed)
        test_ds = generate_dataset(num_episodes=400, episode_len=20, cfg=cfg, seed=999 + seed)
        obs_dev = torch.from_numpy(train_ds["obs"]).to(device)
        act_dev = torch.from_numpy((train_ds["actions"] / cfg.action_scale).astype(np.float32)).to(device)

        E, T = act_dev.shape[0], act_dev.shape[1]
        pairs_dev = torch.from_numpy(build_sequence_indices(E, T, horizon)).to(device)
        N_seq = pairs_dev.shape[0]
        h_obs = torch.arange(horizon + 1, device=device)
        h_act = torch.arange(horizon, device=device)

        model = make_model().to(device)
        # Single unified LR (1e-3), zero epoch warmup schedules!
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        t0 = time.perf_counter()
        bs = 256
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(N_seq, device=device)
            for i in range(0, N_seq - bs + 1, bs):
                bp = pairs_dev[perm[i : i + bs]]
                xb = obs_dev[bp[:, 0:1], bp[:, 1:2] + h_obs[None, :]]
                ab = act_dev[bp[:, 0:1], bp[:, 1:2] + h_act[None, :]]
                opt.zero_grad(set_to_none=True)
                l_pred, l_enc = model.compute_losses(xb, ab)
                (l_pred + l_enc).backward()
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
            f"[{name} | s={seed}] Dist={row['distractor_r2']:.3f} Agent={row['agent_r2']:.3f} "
            f"Haz={row['hazard_r2']:.3f} AUROC={row['collision_auroc']:.3f} "
            f"MPC={row['mpc_success_rate']*100:.1f}% Sel={sel:+.3f} ({train_sec:.1f}s)",
            flush=True,
        )

    keys = ["distractor_r2", "agent_r2", "hazard_r2", "collision_auroc", "mpc_success_rate", "causal_selectivity", "train_sec"]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0} for k in keys}
    print(
        f"==> {name} ({len(seeds)}s): Dist={summary['distractor_r2']['mean']:.3f}±{summary['distractor_r2']['std']:.3f} | "
        f"Agent={summary['agent_r2']['mean']:.3f}±{summary['agent_r2']['std']:.3f} | "
        f"Haz={summary['hazard_r2']['mean']:.3f}±{summary['hazard_r2']['std']:.3f} | "
        f"MPC={summary['mpc_success_rate']['mean']*100:.1f}±{summary['mpc_success_rate']['std']*100:.1f}% | "
        f"Sel={summary['causal_selectivity']['mean']:+.3f}±{summary['causal_selectivity']['std']:.3f}\n",
        flush=True,
    )
    return {"rows": rows, "summary": summary}


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Paper #2 P0/P1 Component Ablations & Action-NCE Comparison ({device}, 30 epochs exact match) ===", flush=True)
    out_path = Path(__file__).resolve().parent / "exp5_component_ablations.json"
    results = {}

    # 1. Exact-epoch (30 ep), zero-warmup, single-LR pure Listing-1 CF-JEPA (K=127, 3 seeds)
    results["cfjepa_pure_30ep_k127"] = run_variant(
        "CF-JEPA (Pure Listing 1, 30ep, K=127)",
        lambda: CFJEPAAblation(n_neg=127, beta=0.008, lam_anchor=0.05, use_self_gating=True),
        seeds=[0, 1, 2], epochs=30, device=device,
    )
    out_path.write_text(json.dumps(results, indent=2))

    # 2. Separate-head Action-NCE + AWGN-IB + detached forward predictor (3 seeds, 30 ep)
    results["action_nce_ib_30ep"] = run_variant(
        "Action-NCE + AWGN-IB (Separate Head, 30ep)",
        lambda: ActionNCEIBModel(n_neg=127, beta=0.008),
        seeds=[0, 1, 2], epochs=30, device=device,
    )
    out_path.write_text(json.dumps(results, indent=2))

    # 3. Ablation: w/o Positive Anchor (lam_anc = 0, 3 seeds, 30 ep)
    results["wo_anchor_30ep"] = run_variant(
        "CF-JEPA w/o Anchor (lam_anc=0, 30ep)",
        lambda: CFJEPAAblation(n_neg=127, beta=0.008, lam_anchor=0.0, use_self_gating=True),
        seeds=[0, 1, 2], epochs=30, device=device,
    )
    out_path.write_text(json.dumps(results, indent=2))

    # 4. Ablation: w/o Gaussian Rate Bottleneck (beta = 0, 3 seeds, 30 ep)
    results["wo_ib_30ep"] = run_variant(
        "CF-JEPA w/o IB (beta=0, 30ep)",
        lambda: CFJEPAAblation(n_neg=127, beta=0.0, lam_anchor=0.05, use_self_gating=True),
        seeds=[0, 1, 2], epochs=30, device=device,
    )
    out_path.write_text(json.dumps(results, indent=2))

    # 5. Ablation: w/o Self-Gating (always-on beta & lam_anc from step 1, 3 seeds, 30 ep)
    results["wo_self_gating_30ep"] = run_variant(
        "CF-JEPA w/o Self-Gating (30ep)",
        lambda: CFJEPAAblation(n_neg=127, beta=0.008, lam_anchor=0.05, use_self_gating=False),
        seeds=[0, 1, 2], epochs=30, device=device,
    )
    out_path.write_text(json.dumps(results, indent=2))

    # 6. Fixed scale-free K-sweep (K = 7, 15, 31, 63, 127; Seed 0, 30 ep)
    k_sweep = {}
    for K in [7, 15, 31, 63, 127]:
        k_sweep[f"K={K}"] = run_variant(
            f"Scale-Free K={K} (30ep)",
            lambda K=K: CFJEPAAblation(n_neg=K, beta=0.008, lam_anchor=0.05, use_self_gating=True),
            seeds=[0], epochs=30, device=device,
        )
        results["k_sweep_scale_free"] = k_sweep
        out_path.write_text(json.dumps(results, indent=2))

    print("ALL P0/P1 COMPONENT ABLATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
