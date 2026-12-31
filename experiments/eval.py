"""Rigorous evaluation suite for Track A: Predictability Shortcut in Pixel JEPA.

Computes:
  1. Frozen-encoder linear probe R^2 (Ridge regression with CV alpha) on held-out test set:
     - Distractor (x, y)
     - Agent (x, y)
     - Hazard (x, y)  [primary diagnostic]
     - Hazard proximity (continuous)
     - Collision AUROC (predicting collision_t from [z_t, a_t])
  2. Effective rank of test-set latent embeddings (Roy & Vetterli, 2007).
  3. Latent-MPC / CEM planning test (50 held-out episodes):
     - Goal success rate (reaching within 0.13 of goal within 25 steps)
     - Hazard collision rate (fraction of steps colliding with hazard)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch

from env import EnvConfig, HazardArenaEnv, render_frames_batch
from models import WorldModel


@torch.no_grad()
def encode_dataset(
    model: WorldModel, obs: np.ndarray, device: torch.device, batch_size: int = 512
) -> np.ndarray:
    """Encode (N, 3, H, W) numpy frames -> (N, D) float32 latents."""
    model.eval()
    N = obs.shape[0]
    zs = []
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(obs[i : i + batch_size]).to(device)
        zb = model.encode(xb).cpu().numpy()
        zs.append(zb)
    return np.concatenate(zs, axis=0)


def fit_ridge_cv(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    alphas: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> Tuple[float, np.ndarray]:
    """Closed-form Ridge regression with train-val split for alpha selection; returns test R^2."""
    # Add bias column via centering
    x_mean = X_train.mean(axis=0, keepdims=True)
    y_mean = Y_train.mean(axis=0, keepdims=True)
    Xc = X_train - x_mean
    Yc = Y_train - y_mean

    # 80/20 split of X_train for alpha selection
    n = Xc.shape[0]
    split = int(0.8 * n)
    X_tr, Y_tr = Xc[:split], Yc[:split]
    X_va, Y_va = Xc[split:], Yc[split:]

    D = Xc.shape[1]
    XtX = X_tr.T @ X_tr
    XtY = X_tr.T @ Y_tr
    eye = np.eye(D, dtype=np.float64)

    best_alpha = alphas[0]
    best_val_mse = float("inf")
    for alpha in alphas:
        W = np.linalg.solve(XtX + alpha * eye, XtY)
        pred_va = X_va @ W
        mse = float(np.mean((pred_va - Y_va) ** 2))
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = alpha

    # Refit on full X_train
    W = np.linalg.solve(Xc.T @ Xc + best_alpha * eye, Xc.T @ Yc)
    pred_test = (X_test - x_mean) @ W + y_mean

    # R^2 per output dimension, then mean
    ss_res = np.sum((Y_test - pred_test) ** 2, axis=0)
    ss_tot = np.sum((Y_test - Y_test.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    r2_per_dim = 1.0 - ss_res / ss_tot
    return float(np.mean(r2_per_dim)), pred_test


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistic (Mann-Whitney U)."""
    y_true = y_true.astype(np.float64).ravel()
    y_score = y_score.astype(np.float64).ravel()
    pos = y_true > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sum_pos_ranks = np.sum(ranks[pos])
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_effective_rank(Z: np.ndarray) -> float:
    """Effective rank of centered latent matrix Z: exp(H(sigma / sum(sigma)))."""
    Zc = Z.astype(np.float64) - Z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    s = s[s > 1e-12]
    p = s / np.sum(s)
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def evaluate_probes_and_rank(
    model: WorldModel,
    train_ds: Dict[str, np.ndarray],
    test_ds: Dict[str, np.ndarray],
    cfg: EnvConfig,
    device: torch.device,
    max_probe_train: int = 12000,
) -> Dict[str, float]:
    """Run frozen-encoder linear probes and effective rank on held-out test set."""
    # Use t = 0..T-1 states so we can also probe collision_t using [z_t, a_t]
    obs_tr = train_ds["obs"][:, :-1].reshape(-1, 3, cfg.img_size, cfg.img_size)
    a_tr = train_ds["actions"].reshape(-1, 2) / cfg.action_scale
    ag_tr = train_ds["agent_pos"][:, :-1].reshape(-1, 2)
    hz_tr = train_ds["hazard_pos"][:, :-1].reshape(-1, 2)
    di_tr = train_ds["distractor_pos"][:, :-1].reshape(-1, 2)
    col_tr = train_ds["collided"].reshape(-1, 1)

    if obs_tr.shape[0] > max_probe_train:
        idx = np.linspace(0, obs_tr.shape[0] - 1, max_probe_train, dtype=int)
        obs_tr, a_tr, ag_tr, hz_tr, di_tr, col_tr = (
            obs_tr[idx], a_tr[idx], ag_tr[idx], hz_tr[idx], di_tr[idx], col_tr[idx]
        )

    obs_te = test_ds["obs"][:, :-1].reshape(-1, 3, cfg.img_size, cfg.img_size)
    a_te = test_ds["actions"].reshape(-1, 2) / cfg.action_scale
    ag_te = test_ds["agent_pos"][:, :-1].reshape(-1, 2)
    hz_te = test_ds["hazard_pos"][:, :-1].reshape(-1, 2)
    di_te = test_ds["distractor_pos"][:, :-1].reshape(-1, 2)
    col_te = test_ds["collided"].reshape(-1, 1)

    Z_tr = encode_dataset(model, obs_tr, device).astype(np.float64)
    Z_te = encode_dataset(model, obs_te, device).astype(np.float64)

    distractor_r2, _ = fit_ridge_cv(Z_tr, di_tr.astype(np.float64), Z_te, di_te.astype(np.float64))
    agent_r2, _ = fit_ridge_cv(Z_tr, ag_tr.astype(np.float64), Z_te, ag_te.astype(np.float64))
    hazard_r2, _ = fit_ridge_cv(Z_tr, hz_tr.astype(np.float64), Z_te, hz_te.astype(np.float64))

    # Continuous hazard proximity: exp(-||a - h||^2 / (2 * 0.20^2))
    prox_tr = np.exp(-np.sum((ag_tr - hz_tr) ** 2, axis=-1, keepdims=True) / (2.0 * 0.20 ** 2))
    prox_te = np.exp(-np.sum((ag_te - hz_te) ** 2, axis=-1, keepdims=True) / (2.0 * 0.20 ** 2))
    proximity_r2, _ = fit_ridge_cv(Z_tr, prox_tr.astype(np.float64), Z_te, prox_te.astype(np.float64))

    # Collision indicator from [z_t, a_norm_t]
    ZA_tr = np.concatenate([Z_tr, a_tr.astype(np.float64)], axis=-1)
    ZA_te = np.concatenate([Z_te, a_te.astype(np.float64)], axis=-1)
    col_r2, col_pred = fit_ridge_cv(ZA_tr, col_tr.astype(np.float64), ZA_te, col_te.astype(np.float64))
    collision_auroc = compute_auroc(col_te, col_pred)

    eff_rank = compute_effective_rank(Z_te)
    latent_std = float(np.std(Z_te, axis=0).mean())

    return {
        "distractor_r2": distractor_r2,
        "agent_r2": agent_r2,
        "hazard_r2": hazard_r2,
        "proximity_r2": proximity_r2,
        "collision_r2": col_r2,
        "collision_auroc": collision_auroc,
        "effective_rank": eff_rank,
        "latent_std": latent_std,
    }


@torch.no_grad()
def cem_plan_action(
    model: WorldModel,
    z_curr: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int = 6,
    num_samples: int = 128,
    num_elites: int = 16,
    num_iters: int = 3,
    device: torch.device = torch.device("mps"),
) -> np.ndarray:
    """Cross-Entropy Method (CEM) MPC in latent space -> normalized action in [-1, 1]^2."""
    mean = torch.zeros(horizon, 2, device=device)
    std = torch.ones(horizon, 2, device=device) * 0.7

    z0 = z_curr.expand(num_samples, -1)  # (N, D)
    zg = z_goal.expand(num_samples, -1)  # (N, D)

    for _ in range(num_iters):
        eps = torch.randn(num_samples, horizon, 2, device=device)
        actions = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -1.0, 1.0)

        z = z0
        cost = torch.zeros(num_samples, device=device)
        for h in range(horizon):
            z = model.predict_next(z, actions[:, h, :], flow_steps=4)
            # Weight terminal state more heavily while encouraging steady progress
            w = 2.0 if h == horizon - 1 else 0.5
            cost = cost + w * (z - zg).pow(2).mean(dim=-1)

        elite_idx = torch.topk(cost, k=num_elites, largest=False).indices
        elites = actions[elite_idx]  # (K, H, 2)
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.08)

    return mean[0].cpu().numpy()


@torch.no_grad()
def evaluate_mpc(
    model: WorldModel,
    cfg: EnvConfig,
    device: torch.device,
    num_episodes: int = 50,
    max_steps: int = 25,
    goal_tol: float = 0.13,
    seed: int = 1234,
) -> Dict[str, float]:
    """Evaluate Latent-MPC / CEM planning across held-out episodes with hazard obstacle."""
    model.eval()
    rng = np.random.default_rng(seed)
    env = HazardArenaEnv(cfg=cfg, seed=seed)

    successes = 0
    total_collisions = 0
    total_steps = 0
    final_dists = []

    for ep in range(num_episodes):
        # Start on left/bottom-left, goal on opposite side, hazard in between
        if ep % 2 == 0:
            start_pos = np.array([rng.uniform(0.14, 0.24), rng.uniform(0.25, 0.75)], dtype=np.float32)
            goal_pos = np.array([rng.uniform(0.76, 0.86), rng.uniform(0.25, 0.75)], dtype=np.float32)
        else:
            start_pos = np.array([rng.uniform(0.25, 0.75), rng.uniform(0.14, 0.24)], dtype=np.float32)
            goal_pos = np.array([rng.uniform(0.25, 0.75), rng.uniform(0.76, 0.86)], dtype=np.float32)

        mid = 0.5 * (start_pos + goal_pos) + rng.normal(0.0, 0.04, size=2).astype(np.float32)
        hazard_init = np.clip(mid, 0.20, 0.80)

        obs = env.reset(agent_pos=start_pos, hazard_pos=hazard_init)

        # Render goal image: agent at goal, hazard away from goal, distractor at random pos
        goal_dist_pos = rng.uniform(0.22, 0.78, size=(1, 2)).astype(np.float32)
        # Put hazard in opposite corner from goal in the goal image
        goal_haz_pos = np.clip(1.0 - goal_pos[None], 0.15, 0.85).astype(np.float32)
        goal_img = render_frames_batch(goal_pos[None], goal_haz_pos, goal_dist_pos, cfg)[0]
        z_goal = model.encode(torch.from_numpy(goal_img[None]).to(device))

        reached = False
        for step in range(max_steps):
            z_curr = model.encode(torch.from_numpy(obs[None]).to(device))
            a_norm = cem_plan_action(model, z_curr, z_goal, horizon=6, num_samples=128, num_elites=16, num_iters=3, device=device)
            obs, info = env.step(a_norm * cfg.action_scale)
            total_steps += 1
            if info["collided"] > 0.5:
                total_collisions += 1
            dist_to_goal = float(np.linalg.norm(env.agent_pos - goal_pos))
            if dist_to_goal < goal_tol:
                reached = True
                break

        if reached:
            successes += 1
        final_dists.append(float(np.linalg.norm(env.agent_pos - goal_pos)))

    return {
        "mpc_success_rate": successes / float(num_episodes),
        "mpc_collision_rate": total_collisions / float(max(total_steps, 1)),
        "mpc_mean_final_dist": float(np.mean(final_dists)),
    }
