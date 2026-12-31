"""
paper2/exp9_offline_bias_stress.py
==================================
Fast 3-seed Stress Test on Narrow / Expert-Biased Offline Datasets (M5 MPS, ~4 min):
Directly tests Limitation #1: what happens when the offline dataset is 85% goal-directed /
narrow (correlated actions) instead of uniform random exploration?
Compares:
  1. LeWM (MSE+SIGReg) on biased offline data
  2. CF-JEPA (mini-batch counterfactuals) on biased offline data
  3. CF-JEPA + Action-Jitter (50% mini-batch + 50% Gaussian action-jitter counterfactuals)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exp_predictability_shortcut"))
sys.path.insert(0, str(ROOT / "paper2"))

from env import EnvConfig, generate_dataset
from eval import evaluate_mpc, evaluate_probes_and_rank
from kalman_jepa import build_sequence_indices
from exp5_component_ablations import CFJEPAAblation


def generate_biased_dataset(num_episodes: int, episode_len: int, cfg: EnvConfig, seed: int, bias_prob: float = 0.95):
    """Generates a strongly policy-coupled / narrow offline dataset (95% episodes steering toward hazard)."""
    return generate_dataset(num_episodes=num_episodes, episode_len=episode_len, cfg=cfg, seed=seed, interaction_bias_frac=bias_prob)


class CFJEPAJitter(CFJEPAAblation):
    """CF-JEPA where half of counterfactual negatives use 1-line uniform action-space jitter for narrow offline data."""
    def compute_losses(self, x_seq: torch.Tensor, a_seq: torch.Tensor):
        B, Hp1, C, Himg, Wimg = x_seq.shape
        H = Hp1 - 1
        D = self.latent_dim
        K = self.n_neg
        z_seq = self.encoder(x_seq.reshape(B * Hp1, C, Himg, Wimg)).view(B, Hp1, D)
        z_tilde = z_seq + self.sigma * torch.randn_like(z_seq)

        z_hat = z_tilde[:, 0].detach()
        loss_pred = 0.0
        for k in range(H):
            z_hat = self.predictor(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean()
        loss_pred = loss_pred / H

        K1 = K // 2
        K2 = K - K1
        neg_idx = torch.randint(0, B, (B, K1), device=x_seq.device)
        a_batch_neg = a_seq[neg_idx]
        a_jitter_neg = torch.empty(B, K2, H, a_seq.shape[-1], device=x_seq.device).uniform_(-1.0, 1.0)
        a_all = torch.cat([a_seq.unsqueeze(1), a_batch_neg, a_jitter_neg], dim=1)

        import math
        import torch.nn.functional as F
        from exp5_component_ablations import freeze_params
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
        cf_val = float(loss_cf.detach().item())
        beta_eff = self.beta if cf_val < 0.92 * max_cf else 0.0
        anc_eff = self.lam_anchor if cf_val < 0.84 * max_cf else 0.0
        return loss_pred, loss_cf + anc_eff * loss_anc + beta_eff * loss_rate


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = EnvConfig()
    out_path = Path(__file__).resolve().parent / "exp9_offline_bias_stress.json"
    res = {}
    for name, cls in [("cfjepa_minibatch_biased", CFJEPAAblation), ("cfjepa_jitter_biased", CFJEPAJitter)]:
        rows = []
        for seed in [0, 1, 2]:
            np.random.seed(seed)
            torch.manual_seed(seed)
            train_ds = generate_biased_dataset(1000, 20, cfg, seed=42 + seed, bias_prob=0.85)
            test_ds = generate_dataset(num_episodes=400, episode_len=20, cfg=cfg, seed=999 + seed)
            obs_dev = torch.from_numpy(train_ds["obs"]).to(device)
            act_dev = torch.from_numpy((train_ds["actions"] / cfg.action_scale).astype(np.float32)).to(device)
            E, T = act_dev.shape[:2]
            H = 3
            pairs_dev = torch.from_numpy(build_sequence_indices(E, T, H)).to(device)
            h_obs = torch.arange(H + 1, device=device)
            h_act = torch.arange(H, device=device)

            model = cls(n_neg=63, beta=0.008, lam_anchor=0.05, use_self_gating=True).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)
            t0 = time.perf_counter()
            for ep in range(1, 31):
                model.train()
                perm = torch.randperm(len(pairs_dev), device=device)
                for i in range(0, len(pairs_dev) - 256 + 1, 256):
                    bp = pairs_dev[perm[i : i + 256]]
                    xb = obs_dev[bp[:, 0:1], bp[:, 1:2] + h_obs[None, :]]
                    ab = act_dev[bp[:, 0:1], bp[:, 1:2] + h_act[None, :]]
                    opt.zero_grad(set_to_none=True)
                    lp, le = model.compute_losses(xb, ab)
                    (lp + le).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()
            tsec = time.perf_counter() - t0
            probes = evaluate_probes_and_rank(model, train_ds, test_ds, cfg, device)
            mpc = evaluate_mpc(model, cfg, device, num_episodes=50, max_steps=25, seed=1234 + seed)
            sel = probes["hazard_r2"] - probes["distractor_r2"]
            row = {"seed": seed, **probes, **mpc, "causal_selectivity": float(sel), "train_sec": round(tsec, 1)}
            rows.append(row)
            print(f"[{name} | s={seed}] Dist={row['distractor_r2']:.3f} Agent={row['agent_r2']:.3f} Haz={row['hazard_r2']:.3f} MPC={row['mpc_success_rate']*100:.1f}% Sel={sel:+.3f} ({tsec:.1f}s)", flush=True)
        keys = ["distractor_r2", "agent_r2", "hazard_r2", "collision_auroc", "mpc_success_rate", "causal_selectivity"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        res[name] = {"rows": rows, "summary": summary}
        out_path.write_text(json.dumps(res, indent=2))
        print(f"==> {name}: Dist={summary['distractor_r2']['mean']:.3f}±{summary['distractor_r2']['std']:.3f} Haz={summary['hazard_r2']['mean']:.3f}±{summary['hazard_r2']['std']:.3f} MPC={summary['mpc_success_rate']['mean']*100:.1f}±{summary['mpc_success_rate']['std']*100:.1f}% Sel={summary['causal_selectivity']['mean']:+.3f}±{summary['causal_selectivity']['std']:.3f}\n", flush=True)
    print("OFFLINE BIAS STRESS TEST COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
