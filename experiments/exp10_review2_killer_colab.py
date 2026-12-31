"""
paper2/exp10_review2_killer_colab.py
====================================
Crushes Review 2's two biggest empirical gaps in ~12 min on Colab T4:
  1. DINO-Action-NCE + AWGN-IB (Separate Head, 3 seeds, 35 ep, Plain MLPPred) on
     Real Natural-Video Push-T (exact same STL-10 dataset & seeds as Table 5!).
  2. Longer-Horizon H=6 DINO-CF-JEPA (3 seeds, 35 ep, Plain MLPPred) on BOTH
     Real Natural-Video Push-T AND Clean (0-Distractor) Push-T — testing whether
     H=6 boosts T-Block R^2 and closed-loop MPC progress!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_dinov2_pusht import (
    FrozenDINOv2Extractor,
    MLPPred,
    PatchAttentionReadout,
    encode_all_tokens,
    extract_dino_tokens,
    fit_ridge_r2,
)
from exp6_colab_pusht_fairness_5seed import DINOCFJEPAMatched
from exp8_landmark_suite_colab import (
    CleanPushT112,
    NaturalVideoBank,
    NaturalVideoPushT112,
    collect_clean_pusht,
    collect_natvid_pusht,
    compute_causal_attn_mass,
    eval_pusht_env_mpc,
    extract_attention_maps,
)


class DINOActionNCEIB(nn.Module):
    """Separate-head Action-NCE + AWGN-IB + detached MLPPred over frozen DINOv2-Small tokens."""
    def __init__(self, d_z: int = 32, horizon: int = 3, n_neg: int = 63, tau: float = 0.15, sigma: float = 0.08, beta: float = 0.008):
        super().__init__()
        self.d_z = d_z
        self.horizon = horizon
        self.n_neg = n_neg
        self.tau = tau
        self.sigma = sigma
        self.beta = beta
        self.enc = PatchAttentionReadout(d_z, n_queries=6)
        self.pred = MLPPred(d_z)
        self.inv_pair = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * d_z, 128), nn.SiLU(), nn.Linear(128, 64))
            for _ in range(horizon)
        ])
        self.act_proj = nn.ModuleList([
            nn.Sequential(nn.Linear((k + 1) * 2, 128), nn.SiLU(), nn.Linear(128, 64))
            for k in range(horizon)
        ])

    def encode_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        return self.enc(tok)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.pred(z, a)

    def compute_losses(self, tok_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T1, N, C = tok_seq.shape
        H = T1 - 1
        z_seq = self.enc(tok_seq.reshape(B * T1, N, C)).reshape(B, T1, self.d_z)
        z_tilde = z_seq + self.sigma * torch.randn_like(z_seq)

        # 1. Detached forward predictor
        z_hat = z_tilde[:, 0].detach()
        loss_pred = torch.zeros((), device=tok_seq.device)
        for k in range(H):
            z_hat = self.pred(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean()
        loss_pred = loss_pred / float(H)

        # 2. Separate inverse-dynamics Action-NCE + AWGN-IB
        K = self.n_neg
        idx = torch.randint(0, B, (B, K), device=a_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)
        targets = torch.zeros(B, dtype=torch.long, device=tok_seq.device)
        loss_nce = torch.zeros((), device=tok_seq.device)
        for k in range(H):
            q = self.inv_pair[k](torch.cat([z_tilde[:, 0], z_tilde[:, k + 1]], dim=-1))
            v = self.act_proj[k](a_all[:, :, : k + 1, :].reshape(B, 1 + K, -1))
            logits = -(v - q.unsqueeze(1)).pow(2).sum(-1) / self.tau
            loss_nce = loss_nce + F.cross_entropy(logits, targets)
        loss_nce = loss_nce / float(H)

        max_cf = math.log(1 + K)
        beta_eff = self.beta if float(loss_nce.detach().item()) < 0.92 * max_cf else 0.0
        rate = z_seq[:, 0].pow(2).sum(-1).mean()
        return loss_pred, loss_nce + beta_eff * rate


def train_and_eval_natvid(name: str, make_model, H: int, tr, te, tr_tok, te_tok, tr_act, extractor, bank, device, epochs: int = 35):
    N_ep, T_ep = tr["actions"].shape[:2]
    idx_e = np.array([e for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    idx_t = np.array([t for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    N_seq = len(idx_e)
    te_flat_tok = te_tok[:, ::4].reshape(-1, 64, 384)[:500]
    te_flat_fg = te["fg_masks"][:, ::4].reshape(-1, 112, 112)[:500]

    rows = []
    bs = 128
    for s in [0, 1, 2]:
        torch.manual_seed(s)
        np.random.seed(s)
        rng = np.random.default_rng(s)
        model = make_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(N_seq)
            for i in range(0, N_seq - bs + 1, bs):
                bi = perm[i : i + bs]
                ee, tt = idx_e[bi], idx_t[bi]
                tok_b = torch.stack([tr_tok[ee, tt + k] for k in range(H + 1)], dim=1).to(device).float()
                act_b = torch.stack([tr_act[ee, tt + k] for k in range(H)], dim=1)
                opt.zero_grad(set_to_none=True)
                lp, le = model.compute_losses(tok_b, act_b)
                (lp + le).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
        train_sec = time.perf_counter() - t0

        z_tr = encode_all_tokens(model, tr_tok, device)
        z_te = encode_all_tokens(model, te_tok, device)
        ag_r2 = fit_ridge_r2(z_tr, tr["agent"].reshape(-1, 2), z_te, te["agent"].reshape(-1, 2))
        blk_r2 = fit_ridge_r2(z_tr, tr["block"].reshape(-1, 4), z_te, te["block"].reshape(-1, 4))
        dst_r2 = fit_ridge_r2(z_tr, tr["dist"].reshape(-1, 4), z_te, te["dist"].reshape(-1, 4))
        attn_500 = extract_attention_maps(model, te_flat_tok, device)
        causal_mass = compute_causal_attn_mass(attn_500, te_flat_fg)
        mpc_dist, mpc_prog = eval_pusht_env_mpc(
            model, extractor, lambda sd: NaturalVideoPushT112(bank, seed=sd), device, n_eps=20, horizon=4, seed=777 + s
        )
        row = {
            "seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "dist_r2": dst_r2,
            "causal_attn_mass": causal_mass, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog, "train_sec": round(train_sec, 1),
        }
        rows.append(row)
        print(f"[{name} | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} AttnMass={causal_mass*100:.1f}% MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%) [{train_sec:.1f}s]", flush=True)

    keys = ["pusher_r2", "block_r2", "dist_r2", "causal_attn_mass", "mpc_dist", "mpc_prog", "train_sec"]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
    print(
        f"==> {name} (3s): Pusher={summary['pusher_r2']['mean']:.3f}±{summary['pusher_r2']['std']:.3f} | "
        f"Blk={summary['block_r2']['mean']:.3f}±{summary['block_r2']['std']:.3f} | "
        f"AttnMass={summary['causal_attn_mass']['mean']*100:.1f}±{summary['causal_attn_mass']['std']*100:.1f}% | "
        f"MPC={summary['mpc_dist']['mean']:.3f}±{summary['mpc_dist']['std']:.3f} ({summary['mpc_prog']['mean']*100:.1f}±{summary['mpc_prog']['std']*100:.1f}%)\n",
        flush=True,
    )
    return {"rows": rows, "summary": summary}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Review-2 Killer Suite: Action-NCE on NatVid + H=6 CF-JEPA ({device}) ===", flush=True)
    extractor = FrozenDINOv2Extractor(device)
    bank = NaturalVideoBank(n_clips=80)
    tr = collect_natvid_pusht(bank, 240, 36, seed=100)
    te = collect_natvid_pusht(bank, 60, 36, seed=200)
    tr_tok = extract_dino_tokens(extractor, tr["obs"], device)
    te_tok = extract_dino_tokens(extractor, te["obs"], device)
    tr_act = torch.from_numpy(tr["actions"]).float().to(device)

    out_path = Path("/content/exp10_review2_killer.json")
    res = {}

    # 1. DINO-Action-NCE + AWGN-IB (Separate Head, H=3, 35ep) on Real Natural-Video Push-T
    res["natvid_action_nce_ib_3s"] = train_and_eval_natvid(
        "NatVid-Action-NCE+IB (Sep. Head, H=3)",
        lambda: DINOActionNCEIB(horizon=3, n_neg=63),
        3, tr, te, tr_tok, te_tok, tr_act, extractor, bank, device, epochs=35,
    )
    out_path.write_text(json.dumps(res, indent=2))

    # 2. Longer-Horizon H=6 DINO-CF-JEPA (35ep) on Real Natural-Video Push-T
    res["natvid_cfjepa_H6_3s"] = train_and_eval_natvid(
        "NatVid-CF-JEPA (H=6, Plain MLP)",
        lambda: DINOCFJEPAMatched(pred_type="mlp", horizon=6, n_neg=63),
        6, tr, te, tr_tok, te_tok, tr_act, extractor, bank, device, epochs=35,
    )
    out_path.write_text(json.dumps(res, indent=2))

    # 3. Longer-Horizon H=6 DINO-CF-JEPA (35ep) on Clean (0-Distractor) Push-T
    print("=== Clean Push-T H=6 DINO-CF-JEPA (3s, 35ep) ===", flush=True)
    ctr = collect_clean_pusht(240, 36, seed=100)
    cte = collect_clean_pusht(60, 36, seed=200)
    ctr_tok = extract_dino_tokens(extractor, ctr["obs"], device)
    cte_tok = extract_dino_tokens(extractor, cte["obs"], device)
    ctr_act = torch.from_numpy(ctr["actions"]).float().to(device)
    H = 6
    N_ep, T_ep = ctr["actions"].shape[:2]
    idx_e = np.array([e for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    idx_t = np.array([t for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    rows = []
    for s in [0, 1, 2]:
        torch.manual_seed(s); np.random.seed(s); rng = np.random.default_rng(s)
        model = DINOCFJEPAMatched(pred_type="mlp", horizon=6, n_neg=63).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=1e-5)
        t0 = time.perf_counter()
        for ep in range(1, 36):
            model.train()
            perm = rng.permutation(len(idx_e))
            for i in range(0, len(idx_e) - 128 + 1, 128):
                bi = perm[i : i + 128]
                ee, tt = idx_e[bi], idx_t[bi]
                tok_b = torch.stack([ctr_tok[ee, tt + k] for k in range(H + 1)], dim=1).to(device).float()
                act_b = torch.stack([ctr_act[ee, tt + k] for k in range(H)], dim=1)
                opt.zero_grad(set_to_none=True)
                lp, le = model.compute_losses(tok_b, act_b)
                (lp + le).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
        tsec = time.perf_counter() - t0
        z_tr = encode_all_tokens(model, ctr_tok, device)
        z_te = encode_all_tokens(model, cte_tok, device)
        ag_r2 = fit_ridge_r2(z_tr, ctr["agent"].reshape(-1, 2), z_te, cte["agent"].reshape(-1, 2))
        blk_r2 = fit_ridge_r2(z_tr, ctr["block"].reshape(-1, 4), z_te, cte["block"].reshape(-1, 4))
        mpc_dist, mpc_prog = eval_pusht_env_mpc(model, extractor, lambda sd: CleanPushT112(seed=sd), device, n_eps=20, horizon=4, seed=777 + s)
        rows.append({"seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog, "train_sec": round(tsec, 1)})
        print(f"[Clean-CF-JEPA H=6 | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%) [{tsec:.1f}s]", flush=True)
    keys = ["pusher_r2", "block_r2", "mpc_dist", "mpc_prog", "train_sec"]
    res["clean_cfjepa_H6_3s"] = {
        "rows": rows,
        "summary": {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys},
    }
    out_path.write_text(json.dumps(res, indent=2))
    print("ALL REVIEW-2 KILLER EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
