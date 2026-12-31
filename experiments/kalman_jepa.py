"""Kalman-JEPA: Controllability-Causal Subspace Decomposition with AWGN Information Bottleneck.

Evaluated on the exact same Stochastic Hazard + Slow-Distractor Arena benchmark
(env.py, eval.py) as the 5 baselines in results.json, using the EXACT same
ConvEncoder(latent_dim=32) architecture from models.py.

Decomposes the 32D latent z_t = [z_t^c (d_c=8), z_t^e (d_e=24)] into:
  1. Controllable subspace z_t^c: driven by inverse dynamics g(z_t^c, z_{t+1}^c) -> a_t
     + AWGN Information Bottleneck (fixed small channel noise sigma_c + L2 rate penalty
     beta_c * ||z_t^c||^2; NO isotropic SIGReg forcing distractors in).
  2. Causally-coupled environment subspace z_t^e: driven exclusively by multi-step
     forward prediction of the controllable subspace z_{t+k}^c via Counterfactual /
     Free-Space Residual Factorization:
         P_full(z_t^c, z_t^e, a_t) = sg(P_free(z_t^c, a_t)) + Delta_P_int(z_t^c, z_t^e, a_t)
     plus an AWGN Information Bottleneck (sigma_e + beta_e * ||z_t^e||^2) that provably
     compresses decoupled distractors to zero while preventing scale-cheating collapse.
  3. Detached environment dynamics predictor P_e(sg(z_t^e), sg(z_t^c), a_t) -> sg(z_{t+1}^e)
     for multi-step Latent-MPC rollouts without ever creating a predictability shortcut.

Saves:
  - /Users/michiel/Developer/play/jepa/exp_predictability_shortcut/kalman_results.json
  - /Users/michiel/Developer/play/jepa/exp_predictability_shortcut/kalman_results.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import EnvConfig, generate_dataset
from eval import evaluate_mpc, evaluate_probes_and_rank
from models import ConvEncoder, InverseDynamicsHead


OUT_DIR = Path("/Users/michiel/Developer/play/jepa/exp_predictability_shortcut")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class FreeSpacePredictor(nn.Module):
    """Action-conditioned free-space self dynamics: (z_t^c, a_t) -> z_hat_{t+1}^{c,free}."""

    def __init__(self, d_c: int = 8, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_c + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_c),
        )

    def forward(self, z_c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z_c + self.net(torch.cat([z_c, a], dim=-1))


class CausalInteractionPredictor(nn.Module):
    """Causal environment interaction residual: (z_t^c, z_t^e, a_t) -> Delta z_{t+1}^c."""

    def __init__(self, d_c: int = 8, d_e: int = 24, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_c + d_e + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_c),
        )

    def forward(self, z_c: torch.Tensor, z_e: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_c, z_e, a], dim=-1))


class EnvDynamicsPredictor(nn.Module):
    """Detached environment dynamics predictor for MPC rollout: (z_t^e, z_t^c, a_t) -> z_{t+1}^e."""

    def __init__(self, d_c: int = 8, d_e: int = 24, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_e + d_c + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_e),
        )

    def forward(self, z_e: torch.Tensor, z_c: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z_e + self.net(torch.cat([z_e, z_c, a], dim=-1))


class KalmanJEPA(nn.Module):
    """Kalman-JEPA World Model with Controllable/Causal-Environment Subspace Decomposition."""

    def __init__(
        self,
        d_c: int = 8,
        d_e: int = 24,
        action_dim: int = 2,
        horizon: int = 3,
        sigma_c: float = 0.05,
        sigma_e: float = 0.05,
        beta_c: float = 5e-3,
        beta_e: float = 5e-3,
        lambda_id: float = 3.0,
        lambda_causal: float = 2.0,
        surp_alpha: float = 0.0,
        use_residual_factorization: bool = True,
    ):
        super().__init__()
        self.d_c = d_c
        self.d_e = d_e
        self.latent_dim = d_c + d_e
        self.horizon = horizon
        self.sigma_c = sigma_c
        self.sigma_e = sigma_e
        self.beta_c = beta_c
        self.beta_e = beta_e
        self.lambda_id = lambda_id
        self.lambda_causal = lambda_causal
        self.surp_alpha = surp_alpha
        self.use_residual_factorization = use_residual_factorization

        # Exact same ConvEncoder(latent_dim=32) as all 5 baselines in models.py
        self.encoder = ConvEncoder(latent_dim=self.latent_dim)
        self.inv_dyn = InverseDynamicsHead(latent_dim=d_c, action_dim=action_dim, hidden_dim=128)
        self.p_free = FreeSpacePredictor(d_c=d_c, action_dim=action_dim, hidden_dim=128)
        self.delta_p_int = CausalInteractionPredictor(
            d_c=d_c, d_e=d_e, action_dim=action_dim, hidden_dim=256
        )
        self.p_env = EnvDynamicsPredictor(d_c=d_c, d_e=d_e, action_dim=action_dim, hidden_dim=128)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Exact interface required by eval.py: returns (B, 32) = [z_c, z_e]."""
        return self.encoder(x)

    def predict_next(
        self, z_t: torch.Tensor, a_norm: torch.Tensor, flow_steps: int = 4
    ) -> torch.Tensor:
        """Exact interface required by eval.py's CEM planner."""
        z_c = z_t[:, : self.d_c]
        z_e = z_t[:, self.d_c :]
        if self.use_residual_factorization:
            z_c_next = self.p_free(z_c, a_norm) + self.delta_p_int(z_c, z_e, a_norm)
        else:
            z_c_next = z_c + self.delta_p_int(z_c, z_e, a_norm)
        z_e_next = self.p_env(z_e, z_c, a_norm)
        return torch.cat([z_c_next, z_e_next], dim=-1)

    def compute_loss(
        self,
        x_seq: torch.Tensor,
        a_seq: torch.Tensor,
        ib_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute Kalman-JEPA loss on sequences x_seq: (B, H+1, 3, 32, 32), a_seq: (B, H, 2)."""
        B, T_plus_1, C, H_img, W_img = x_seq.shape
        H = T_plus_1 - 1
        assert H == self.horizon

        # 1. Encode t=0 and t=1 with gradients
        z_0 = self.encoder(x_seq[:, 0])
        z_1 = self.encoder(x_seq[:, 1])
        mu_c_0, mu_e_0 = z_0[:, : self.d_c], z_0[:, self.d_c :]
        mu_c_1, mu_e_1 = z_1[:, : self.d_c], z_1[:, self.d_c :]

        # AWGN channel noise prevents scale-cheating while preserving high SNR on active dims
        noise_scale = ib_scale
        z_c_0 = mu_c_0 + (self.sigma_c * noise_scale) * torch.randn_like(mu_c_0)
        z_c_1 = mu_c_1 + (self.sigma_c * noise_scale) * torch.randn_like(mu_c_1)
        z_e_0 = mu_e_0 + (self.sigma_e * noise_scale) * torch.randn_like(mu_e_0)

        # Encode future target frames t=2..H under no_grad (targets are detached)
        target_mu_c: List[torch.Tensor] = [mu_c_1.detach()]
        if H > 1:
            with torch.no_grad():
                x_fut = x_seq[:, 2:].reshape(B * (H - 1), C, H_img, W_img)
                z_fut = self.encoder(x_fut).reshape(B, H - 1, self.latent_dim)
                for k in range(H - 1):
                    target_mu_c.append(z_fut[:, k, : self.d_c].detach())

        # 2. Controllable subspace loss: Inverse Dynamics + AWGN rate bottleneck
        a_pred = self.inv_dyn(z_c_0, z_c_1)
        id_loss = F.mse_loss(a_pred, a_seq[:, 0])
        rate_c = 0.5 * (mu_c_0.pow(2).sum(dim=-1).mean() + mu_c_1.pow(2).sum(dim=-1).mean())

        # 3. Free-space self-dynamics predictor P_free (inputs & targets detached from encoder)
        z_c_free = mu_c_0.detach()
        free_preds: List[torch.Tensor] = []
        free_loss = torch.zeros((), device=x_seq.device)
        for k in range(H):
            z_c_free = self.p_free(z_c_free, a_seq[:, k])
            free_preds.append(z_c_free)
            free_loss = free_loss + (z_c_free - target_mu_c[k]).pow(2).sum(dim=-1).mean()
        free_loss = free_loss / float(H)

        # 4. Causal interaction prediction of z_{t+k}^c using z_t^e
        z_c_full = mu_c_0.detach()
        causal_loss = torch.zeros((), device=x_seq.device)
        mean_surp_err = 0.0
        for k in range(H):
            if self.use_residual_factorization:
                base_next = self.p_free(z_c_full, a_seq[:, k]).detach()
                z_c_full = base_next + self.delta_p_int(z_c_full, z_e_0, a_seq[:, k])
            else:
                z_c_full = z_c_full + self.delta_p_int(z_c_full, z_e_0, a_seq[:, k])

            per_sample_sq = (z_c_full - target_mu_c[k]).pow(2).sum(dim=-1)

            if self.surp_alpha > 0.0:
                with torch.no_grad():
                    free_err = (free_preds[k].detach() - target_mu_c[k]).pow(2).sum(dim=-1)
                    mean_surp_err += float(free_err.mean())
                    rel_err = free_err / (free_err.mean() + 1e-4)
                    w = (1.0 + self.surp_alpha * rel_err).clamp(max=10.0)
                    w = w / (w.mean() + 1e-6)
                step_loss = (w * per_sample_sq).mean()
            else:
                step_loss = per_sample_sq.mean()

            causal_loss = causal_loss + step_loss
        causal_loss = causal_loss / float(H)

        # 5. Environment AWGN rate bottleneck (compresses non-causal distractors to zero)
        rate_e = mu_e_0.pow(2).sum(dim=-1).mean()

        # 6. Detached environment dynamics predictor P_e (zero gradient to encoder!)
        z_e_pred = self.p_env(mu_e_0.detach(), mu_c_0.detach(), a_seq[:, 0])
        env_dyn_loss = (z_e_pred - mu_e_1.detach()).pow(2).sum(dim=-1).mean()

        total_loss = (
            self.lambda_id * id_loss
            + (self.beta_c * ib_scale) * rate_c
            + free_loss
            + self.lambda_causal * causal_loss
            + (self.beta_e * ib_scale) * rate_e
            + env_dyn_loss
        )

        logs = {
            "id_loss": float(id_loss.detach()),
            "free_loss": float(free_loss.detach()),
            "causal_loss": float(causal_loss.detach()),
            "rate_c": float(rate_c.detach()),
            "rate_e": float(rate_e.detach()),
            "env_dyn": float(env_dyn_loss.detach()),
            "total": float(total_loss.detach()),
        }
        if self.surp_alpha > 0.0:
            logs["free_err"] = mean_surp_err / float(H)
        return total_loss, logs


def build_sequence_indices(num_episodes: int, episode_len: int, horizon: int) -> np.ndarray:
    """Return array of (ep_idx, t_start) for all valid H-step windows."""
    max_t = episode_len - horizon + 1
    eps = np.repeat(np.arange(num_episodes), max_t)
    ts = np.tile(np.arange(max_t), num_episodes)
    return np.stack([eps, ts], axis=-1)


def train_kalman_variant(
    name: str,
    model: KalmanJEPA,
    train_ds: Dict[str, np.ndarray],
    cfg: EnvConfig,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    ib_warmup_epochs: int = 5,
    seed: int = 42,
) -> Tuple[KalmanJEPA, Dict[str, float]]:
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    obs_np = train_ds["obs"]  # (E, T+1, 3, 32, 32)
    act_np = (train_ds["actions"] / cfg.action_scale).astype(np.float32)  # (E, T, 2)
    E, T = act_np.shape[0], act_np.shape[1]
    H = model.horizon

    idx_pairs = build_sequence_indices(E, T, H)
    N = idx_pairs.shape[0]
    t0 = time.time()
    last_logs: Dict[str, float] = {}

    obs_t = torch.from_numpy(obs_np)
    act_t = torch.from_numpy(act_np)
    h_obs_offsets = torch.arange(H + 1)
    h_act_offsets = torch.arange(H)

    model.train()
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(N)
        ib_scale = min(1.0, float(ep - 1) / float(max(ib_warmup_epochs, 1)))
        ep_logs: Dict[str, float] = {}
        n_batches = 0

        for i in range(0, N - batch_size + 1, batch_size):
            batch_pairs = idx_pairs[perm[i : i + batch_size]]
            ep_idx = torch.from_numpy(batch_pairs[:, 0])
            t_idx = torch.from_numpy(batch_pairs[:, 1])

            xb = obs_t[ep_idx[:, None], t_idx[:, None] + h_obs_offsets[None, :]].to(
                device, non_blocking=True
            )
            ab = act_t[ep_idx[:, None], t_idx[:, None] + h_act_offsets[None, :]].to(
                device, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)
            loss, logs = model.compute_loss(xb, ab, ib_scale=ib_scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            for k, v in logs.items():
                ep_logs[k] = ep_logs.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        last_logs = {k: v / max(n_batches, 1) for k, v in ep_logs.items()}
        if ep in {1, 3, 5, 10, 20, 30, epochs}:
            msg = " ".join(f"{k}={v:.4f}" for k, v in last_logs.items())
            print(f"  [{name:20s}] ep {ep:2d}/{epochs} ({time.time()-t0:5.1f}s) | {msg}")

    last_logs["train_time_sec"] = round(time.time() - t0, 2)
    return model, last_logs


def evaluate_subspace_probes(
    model: KalmanJEPA,
    train_ds: Dict[str, np.ndarray],
    test_ds: Dict[str, np.ndarray],
    cfg: EnvConfig,
    device: torch.device,
) -> Dict[str, float]:
    """Diagnostic: probe z^c and z^e separately to verify Kalman subspace disentanglement."""
    from eval import encode_dataset, fit_ridge_cv

    obs_tr = train_ds["obs"][:, :-1].reshape(-1, 3, cfg.img_size, cfg.img_size)
    ag_tr = train_ds["agent_pos"][:, :-1].reshape(-1, 2)
    hz_tr = train_ds["hazard_pos"][:, :-1].reshape(-1, 2)
    di_tr = train_ds["distractor_pos"][:, :-1].reshape(-1, 2)
    idx = np.linspace(0, obs_tr.shape[0] - 1, 12000, dtype=int)
    obs_tr, ag_tr, hz_tr, di_tr = obs_tr[idx], ag_tr[idx], hz_tr[idx], di_tr[idx]

    obs_te = test_ds["obs"][:, :-1].reshape(-1, 3, cfg.img_size, cfg.img_size)
    ag_te = test_ds["agent_pos"][:, :-1].reshape(-1, 2)
    hz_te = test_ds["hazard_pos"][:, :-1].reshape(-1, 2)
    di_te = test_ds["distractor_pos"][:, :-1].reshape(-1, 2)

    Z_tr = encode_dataset(model, obs_tr, device).astype(np.float64)
    Z_te = encode_dataset(model, obs_te, device).astype(np.float64)

    Zc_tr, Ze_tr = Z_tr[:, : model.d_c], Z_tr[:, model.d_c :]
    Zc_te, Ze_te = Z_te[:, : model.d_c], Z_te[:, model.d_c :]

    return {
        "zc_agent_r2": fit_ridge_cv(Zc_tr, ag_tr, Zc_te, ag_te)[0],
        "zc_hazard_r2": fit_ridge_cv(Zc_tr, hz_tr, Zc_te, hz_te)[0],
        "zc_distractor_r2": fit_ridge_cv(Zc_tr, di_tr, Zc_te, di_te)[0],
        "ze_agent_r2": fit_ridge_cv(Ze_tr, ag_tr, Ze_te, ag_te)[0],
        "ze_hazard_r2": fit_ridge_cv(Ze_tr, hz_tr, Ze_te, hz_te)[0],
        "ze_distractor_r2": fit_ridge_cv(Ze_tr, di_tr, Ze_te, di_te)[0],
        "zc_std": float(np.std(Zc_te, axis=0).mean()),
        "ze_std": float(np.std(Ze_te, axis=0).mean()),
    }


def plot_comparison(
    all_results: Dict[str, Dict[str, float]],
    entries: List[Tuple[str, str]],
    out_path: Path,
) -> None:
    names = [label for _, label in entries]
    keys = [k for k, _ in entries]
    x = np.arange(len(keys))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5), dpi=180)

    # Panel A: Frozen-Encoder Linear Probe R^2
    ax = axes[0]
    w = 0.20
    metrics_p1 = [
        ("distractor_r2", "Distractor (x,y) [Shortcut]", "#4C78A8"),
        ("agent_r2", "Agent (x,y) [Controllable]", "#54A24B"),
        ("hazard_r2", "Hazard (x,y) [Causal Target]", "#E45756"),
        ("proximity_r2", "Hazard Proximity", "#F58518"),
    ]
    for j, (mkey, mlabel, color) in enumerate(metrics_p1):
        vals = [all_results[k][mkey] for k in keys]
        bars = ax.bar(
            x + (j - 1.5) * w, vals, width=w, label=mlabel, color=color,
            edgecolor="white", linewidth=0.6
        )
        if mkey in {"hazard_r2", "distractor_r2"}:
            for b, v in zip(bars, vals):
                txt_col = "#B22222" if mkey == "hazard_r2" else "#2A4B6C"
                ax.text(
                    b.get_x() + b.get_width() / 2, max(v, 0) + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=txt_col
                )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(-0.03, 1.15)
    ax.set_ylabel("Held-Out Linear Probe $R^2$")
    ax.set_title("A. Representation Quality (Frozen Linear Probes)", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel B: Latent-MPC Planning & Collision Detection
    ax = axes[1]
    w = 0.25
    metrics_p2 = [
        ("mpc_success_rate", "MPC Goal Success (higher=better)", "#2E7D32"),
        ("mpc_collision_rate", "MPC Collision Rate (lower=better)", "#D32F2F"),
        ("collision_auroc", "Collision Probe AUROC", "#7B1FA2"),
    ]
    for j, (mkey, mlabel, color) in enumerate(metrics_p2):
        vals = [all_results[k][mkey] for k in keys]
        bars = ax.bar(
            x + (j - 1.0) * w, vals, width=w, label=mlabel, color=color,
            edgecolor="white", linewidth=0.6
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, max(v, 0) + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.0
            )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Rate / AUROC")
    ax.set_title("B. Downstream Latent-MPC & Causal Collision", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel C: Causal Selectivity (Hazard R^2 - Distractor R^2) & Effective Rank
    ax = axes[2]
    eff_ranks = [all_results[k]["effective_rank"] for k in keys]
    selectivity = [all_results[k]["hazard_r2"] - all_results[k]["distractor_r2"] for k in keys]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars = ax.bar(x - 0.16, eff_ranks, width=0.32, color="#3B7A9E", alpha=0.80, label="Effective Rank (D=32)")
    sel_colors = ["#2E7D32" if v > 0 else "#E15759" for v in selectivity]
    bars2 = ax2.bar(
        x + 0.16, selectivity, width=0.32, color=sel_colors, alpha=0.88,
        label="Causal Selectivity ($R^2_{haz} - R^2_{dist}$)"
    )
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    for b, v in zip(bars, eff_ranks):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1F4E6A")
    for b, v in zip(bars2, selectivity):
        va = "bottom" if v >= 0 else "top"
        offset = 0.03 if v >= 0 else -0.03
        ax2.text(
            b.get_x() + b.get_width() / 2, v + offset, f"{v:+.2f}",
            ha="center", va=va, fontsize=7.0, fontweight="bold",
            color="#1B5E20" if v > 0 else "#A82426"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(0, 36)
    ax2.set_ylim(-1.15, 1.15)
    ax.set_ylabel("Effective Rank (D=32)", color="#1F4E6A")
    ax2.set_ylabel("Causal Selectivity ($R^2_{haz} - R^2_{dist}$)", color="#333333")
    ax.set_title("C. Minimal Causal Rank vs. Shortcut Breaking", fontweight="bold")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Kalman-JEPA vs. LeWorldModel Baselines on the Predictability Shortcut Benchmark",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    with open(OUT_DIR / "results.json") as f:
        baseline_results = json.load(f)

    cfg = EnvConfig()
    print("Generating exact train (2000x20, seed=42) and test (400x20, seed=999) datasets...")
    train_ds = generate_dataset(num_episodes=2000, episode_len=20, seed=42, cfg=cfg)
    test_ds = generate_dataset(num_episodes=400, episode_len=20, seed=999, cfg=cfg)
    print(
        f"Train collision rate: {train_ds['collided'].mean():.3f} | "
        f"Test collision rate: {test_ds['collided'].mean():.3f}"
    )

    kalman_configs = [
        (
            "kalman_jepa_uniform",
            "Kalman-JEPA\n(Uniform)",
            dict(
                d_c=8, d_e=24, horizon=3,
                sigma_c=0.05, sigma_e=0.05,
                beta_c=5e-3, beta_e=5e-3,
                lambda_id=3.0, lambda_causal=2.0,
                surp_alpha=0.0, use_residual_factorization=True,
            ),
        ),
        (
            "kalman_jepa_residual",
            "Kalman-JEPA\n(Residual-Wt)",
            dict(
                d_c=8, d_e=24, horizon=3,
                sigma_c=0.05, sigma_e=0.05,
                beta_c=5e-3, beta_e=5e-3,
                lambda_id=3.0, lambda_causal=2.0,
                surp_alpha=4.0, use_residual_factorization=True,
            ),
        ),
    ]

    kalman_results: Dict[str, Dict[str, float]] = {}

    for key, _label, kwargs in kalman_configs:
        print(f"\n=== Training {key} ===")
        set_seed(42)
        model = KalmanJEPA(**kwargs)
        model, train_logs = train_kalman_variant(
            name=key,
            model=model,
            train_ds=train_ds,
            cfg=cfg,
            device=device,
            epochs=35,
            batch_size=256,
            lr=1e-3,
            ib_warmup_epochs=5,
            seed=42,
        )

        print(f"  Evaluating exact probes, subspace probes, rank, and MPC for {key}...")
        probe_metrics = evaluate_probes_and_rank(model, train_ds, test_ds, cfg, device)
        subspace_metrics = evaluate_subspace_probes(model, train_ds, test_ds, cfg, device)
        mpc_metrics = evaluate_mpc(model, cfg, device, num_episodes=50, max_steps=25, seed=1234)

        combined = {
            **probe_metrics,
            **mpc_metrics,
            **subspace_metrics,
            **{f"train_{k}": v for k, v in train_logs.items()},
        }
        kalman_results[key] = combined
        print(
            f"  -> {key:20s} | Dist R2={combined['distractor_r2']:.3f} "
            f"Agent R2={combined['agent_r2']:.3f} Hazard R2={combined['hazard_r2']:.3f} "
            f"Prox R2={combined['proximity_r2']:.3f} ColAUC={combined['collision_auroc']:.3f} "
            f"Rank={combined['effective_rank']:.1f} | "
            f"MPC Succ={combined['mpc_success_rate']:.2f} ColRate={combined['mpc_collision_rate']:.3f}"
        )
        print(
            f"     Subspace split     | z^c(Ag={combined['zc_agent_r2']:.3f}, Hz={combined['zc_hazard_r2']:.3f}, Di={combined['zc_distractor_r2']:.3f}) "
            f"| z^e(Ag={combined['ze_agent_r2']:.3f}, Hz={combined['ze_hazard_r2']:.3f}, Di={combined['ze_distractor_r2']:.3f})"
        )

    merged_results = {**baseline_results, **kalman_results}
    out_json = OUT_DIR / "kalman_results.json"
    with open(out_json, "w") as f:
        json.dump(merged_results, f, indent=2)

    plot_entries = [
        ("lewm", "LeWM"),
        ("flow_lewm", "Flow-LeWM"),
        ("tc_lewm", "TC-LeWM"),
        ("innov_lewm", "Innov-LeWM"),
        ("id_lewm", "ID-LeWM"),
        ("kalman_jepa_uniform", "Kalman-JEPA\n(Uniform)"),
        ("kalman_jepa_residual", "Kalman-JEPA\n(Residual-Wt)"),
    ]
    out_png = OUT_DIR / "kalman_results.png"
    plot_comparison(merged_results, plot_entries, out_png)

    print(f"\nDone in {time.time() - t_start:.1f}s!")
    print(f"Saved metrics to {out_json}")
    print(f"Saved figure  to {out_png}")


if __name__ == "__main__":
    main()
