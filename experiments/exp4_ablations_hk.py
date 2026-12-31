"""
paper2/exp4_ablations_hk.py
===========================
Fast Horizon H in {1, 2, 3, 5} & Counterfactual Negatives K in {7, 15, 63, 127} Ablation Sweep
for CF-JEPA on the Stochastic Hazard + Slow-Distractor Arena (Seed 0, 30 epochs, M5 MPS).
"""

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
from exp1_hazard_cfjepa import CFJEPA


def run_one(H: int, K: int, device: torch.device, train_ds, test_ds, cfg, obs_dev, act_dev) -> dict:
    np.random.seed(0)
    torch.manual_seed(0)
    E, T = act_dev.shape[0], act_dev.shape[1]
    pairs_dev = torch.from_numpy(build_sequence_indices(E, T, H)).to(device)
    N_seq = pairs_dev.shape[0]
    h_obs = torch.arange(H + 1, device=device)
    h_act = torch.arange(H, device=device)

    model = CFJEPA(latent_dim=32, action_dim=2, horizon=H, n_neg=K, tau=0.15, sigma=0.08, beta=0.008, lam_anchor=0.05).to(device)
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-3},
        {"params": model.predictor.parameters(), "lr": 1.5e-3},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

    t0 = time.perf_counter()
    bs = 256
    for ep in range(1, 31):
        model.train()
        ib_scale = min(1.0, float(ep - 1) / 5.0)
        perm = torch.randperm(N_seq, device=device)
        for i in range(0, N_seq - bs + 1, bs):
            bp = pairs_dev[perm[i : i + bs]]
            xb = obs_dev[bp[:, 0:1], bp[:, 1:2] + h_obs[None, :]]
            ab = act_dev[bp[:, 0:1], bp[:, 1:2] + h_act[None, :]]
            opt.zero_grad(set_to_none=True)
            l_pred, l_enc, _ = model.compute_losses(xb, ab, ib_scale=ib_scale)
            (l_pred + l_enc).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0
    probes = evaluate_probes_and_rank(model, train_ds, test_ds, cfg, device)
    mpc = evaluate_mpc(model, cfg, device, num_episodes=50, max_steps=25, seed=1234)
    sel = probes["hazard_r2"] - probes["distractor_r2"]
    res = {
        "H": H, "K": K,
        "dist_r2": probes["distractor_r2"],
        "agent_r2": probes["agent_r2"],
        "haz_r2": probes["hazard_r2"],
        "auroc": probes["collision_auroc"],
        "mpc_pct": mpc["mpc_success_rate"] * 100.0,
        "sel": sel,
        "train_sec": round(train_sec, 1),
    }
    print(f"[H={H}, K={K:3d}] Dist={res['dist_r2']:.3f} | Agent={res['agent_r2']:.3f} | Haz={res['haz_r2']:.3f} | AUROC={res['auroc']:.3f} | MPC={res['mpc_pct']:.1f}% | Sel={res['sel']:+.3f} ({train_sec:.1f}s)", flush=True)
    return res


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = EnvConfig()
    train_ds = generate_dataset(num_episodes=1000, episode_len=20, cfg=cfg, seed=42)
    test_ds = generate_dataset(num_episodes=400, episode_len=20, cfg=cfg, seed=999)
    obs_dev = torch.from_numpy(train_ds["obs"]).to(device)
    act_dev = torch.from_numpy((train_ds["actions"] / cfg.action_scale).astype(np.float32)).to(device)

    configs = [
        (1, 63), (2, 63), (3, 63), (5, 63),
        (3, 7), (3, 15), (3, 127),
    ]
    rows = [run_one(H, K, device, train_ds, test_ds, cfg, obs_dev, act_dev) for H, K in configs]
    out = Path(__file__).resolve().parent / "exp4_ablations_hk.json"
    out.write_text(json.dumps({"rows": rows}, indent=2))
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
