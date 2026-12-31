"""
paper2/exp3_dinov2_pusht_cfjepa.py
==================================
3-Seed Frozen DINOv2-Small ViT + CF-JEPA on Contact-Rich Distracting Push-T (gym-pusht/PushT-v0)!

ONE shared frozen DINOv2-Small ViT + ONE lightweight PatchAttentionReadout (6 queries -> 32D)
+ ONE Contractive Lie-Exp forward predictor + TWO loss terms (CF-JEPA)!
ZERO dual trunks, ZERO Kalman split, ZERO P_free / Quantile-EM, ZERO Free-Bits, ZERO IQE!

Exact same dataset seed (100/200/777) and protocol as dinov2_pusht_results.json
so results are 100% apples-to-apples with DINO-LeWM, DINO-Flow-LeWM, DINO-ACRO, and DINO-Kalman-SQ-JEPA!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_dinov2_pusht import (
    ContractiveLieExp,
    FrozenDINOv2Extractor,
    PatchAttentionReadout,
    collect_pusht_dataset,
    encode_all_tokens,
    eval_pusht_mpc,
    extract_dino_tokens,
    fit_ridge_r2,
)


class DINOCFJEPA(nn.Module):
    """ONE PatchAttentionReadout over frozen DINOv2-Small tokens + ONE ContractiveLieExp + TWO loss terms."""

    def __init__(self, d_z: int = 32, horizon: int = 3, n_neg: int = 63, tau: float = 0.15, sigma: float = 0.08, beta: float = 0.008, lam_anchor: float = 0.05):
        super().__init__()
        self.d_z = d_z
        self.horizon = horizon
        self.n_neg = n_neg
        self.tau = tau
        self.sigma = sigma
        self.beta = beta
        self.lam_anchor = lam_anchor

        self.enc = PatchAttentionReadout(d_z, n_queries=6)
        self.pred = ContractiveLieExp(d_z, d_a=2, n_modes=6)

    def encode_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        return self.enc(tok)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.pred(z, a)

    def compute_losses(self, tok_seq: torch.Tensor, a_seq: torch.Tensor, ib_scale: float):
        B, T1, N, C = tok_seq.shape
        H = T1 - 1
        z_seq = self.enc(tok_seq.reshape(B * T1, N, C)).reshape(B, T1, self.d_z)
        z_tilde = z_seq + (self.sigma * ib_scale) * torch.randn_like(z_seq)

        # 1. Exact unbiased forward world-model loss on sg(z)
        z_hat = z_tilde[:, 0].detach()
        loss_pred = torch.zeros((), device=tok_seq.device)
        for k in range(H):
            z_hat = self.pred(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(dim=-1).mean()
        loss_pred = loss_pred / float(H)

        # 2. Counterfactual Action-Contrastive InfoNCE + Self-Gated Positive Anchor + AWGN-IB
        for p in self.pred.parameters():
            p.requires_grad_(False)

        K = self.n_neg
        idx = torch.randint(0, B, (B, K), device=a_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)

        z_roll = z_tilde[:, 0].unsqueeze(1).expand(B, 1 + K, self.d_z)
        loss_cf = torch.zeros((), device=tok_seq.device)
        loss_anc = torch.zeros((), device=tok_seq.device)
        targets = torch.zeros(B, dtype=torch.long, device=tok_seq.device)
        for k in range(H):
            z_roll = self.pred(
                z_roll.reshape(B * (1 + K), self.d_z),
                a_all[:, :, k].reshape(B * (1 + K), 2),
            ).reshape(B, 1 + K, self.d_z)
            sq_err = (z_roll - z_tilde[:, k + 1].unsqueeze(1)).pow(2).sum(dim=-1)
            loss_cf = loss_cf + F.cross_entropy(-sq_err / self.tau, targets)
            loss_anc = loss_anc + (z_roll[:, 0] - z_seq[:, k + 1]).pow(2).sum(dim=-1).mean()
        loss_cf = loss_cf / float(H)
        loss_anc = loss_anc / float(H)

        for p in self.pred.parameters():
            p.requires_grad_(True)

        rate = z_seq[:, 0].pow(2).sum(dim=-1).mean()
        cf_val = float(loss_cf.detach().item())
        beta_w = (self.beta * ib_scale) if cf_val < 3.8 else 0.0
        anc_w = self.lam_anchor if cf_val < 3.5 else 0.0
        loss_enc = loss_cf + anc_w * loss_anc + beta_w * rate
        return loss_pred, loss_enc, {"pred": float(loss_pred.detach()), "cf": cf_val, "rate": float(rate.detach())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out-dir", type=str, default="/content/dinov2_cfjepa_out")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running 3-Seed Frozen DINOv2-Small CF-JEPA on Distracting Push-T ({device})", flush=True)

    t0 = time.time()
    tr = collect_pusht_dataset(240, 36, seed=100)
    te = collect_pusht_dataset(60, 36, seed=200)
    extractor = FrozenDINOv2Extractor(device)
    tok_tr = extract_dino_tokens(extractor, tr["obs"], device)
    tok_te = extract_dino_tokens(extractor, te["obs"], device)
    print(f"Extracted DINOv2 tokens in {time.time()-t0:.1f}s | Contact={tr['contact_rate']*100:.1f}%", flush=True)

    E, T = tr["actions"].shape[0], tr["actions"].shape[1]
    H = 3
    pairs = np.array([(e, t) for e in range(E) for t in range(T - H + 1)], dtype=np.int64)
    ag_tr, ag_te = tr["agent"].reshape(-1, 2), te["agent"].reshape(-1, 2)
    blk_tr, blk_te = tr["block"].reshape(-1, 4), te["block"].reshape(-1, 4)
    dst_tr, dst_te = tr["dist"].reshape(-1, 4), te["dist"].reshape(-1, 4)

    rows = []
    for seed in args.seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = DINOCFJEPA(d_z=32, horizon=H).to(device)
        opt = torch.optim.AdamW([
            {"params": model.enc.parameters(), "lr": 1e-3},
            {"params": model.pred.parameters(), "lr": 1.5e-3},
        ], weight_decay=1e-4)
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
                tb = torch.stack([tok_tr[bp[:, 0], bp[:, 1] + k] for k in range(H + 1)], dim=1).to(device).float()
                ab = np.stack([tr["actions"][bp[:, 0], bp[:, 1] + k] for k in range(H)], axis=1)
                opt.zero_grad(set_to_none=True)
                l_pred, l_enc, logs = model.compute_losses(tb, torch.from_numpy(ab).to(device), ib_scale)
                (l_pred + l_enc).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if ep in (1, 20, args.epochs):
                print(f"  [Seed {seed} | ep {ep:2d}] pred={logs['pred']:.3f} cf={logs['cf']:.3f} rate={logs['rate']:.2f}", flush=True)
        train_sec = time.time() - ts

        Z_tr = encode_all_tokens(model, tok_tr, device)
        Z_te = encode_all_tokens(model, tok_te, device)
        p_r2 = fit_ridge_r2(Z_tr, ag_tr, Z_te, ag_te)
        b_r2 = fit_ridge_r2(Z_tr, blk_tr, Z_te, blk_te)
        d_r2 = fit_ridge_r2(Z_tr, dst_tr, Z_te, dst_te)
        sel = b_r2 - d_r2
        mpc_d, mpc_p = eval_pusht_mpc(model, extractor, device, use_iqe=False, n_eps=20, seed=777 + seed)

        row = {
            "seed": seed,
            "pusher_r2": p_r2,
            "block_r2": b_r2,
            "dist_r2": d_r2,
            "tier2_sel": sel,
            "mpc_dist": mpc_d,
            "mpc_prog": mpc_p,
            "train_sec": round(train_sec, 1),
        }
        rows.append(row)
        print(
            f"[DINO-CF-JEPA | Seed {seed}] Pusher={p_r2:+.3f} | T-Block={b_r2:+.3f} | Dist={d_r2:+.3f} | "
            f"T2-Sel={sel:+.3f} | MPC-Dist={mpc_d:.3f} (Prog={mpc_p*100:.1f}%) ({train_sec:.1f}s)",
            flush=True,
        )

    s = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in ["pusher_r2", "block_r2", "dist_r2", "tier2_sel", "mpc_dist", "mpc_prog", "train_sec"]}
    print(
        f"\n=== 3-Seed Frozen DINOv2-Small CF-JEPA Summary ===\n"
        f"Pusher={s['pusher_r2']['mean']:.3f}±{s['pusher_r2']['std']:.3f} | "
        f"T-Block={s['block_r2']['mean']:.3f}±{s['block_r2']['std']:.3f} | "
        f"Dist={s['dist_r2']['mean']:.3f}±{s['dist_r2']['std']:.3f} | "
        f"T2-Sel={s['tier2_sel']['mean']:+.3f}±{s['tier2_sel']['std']:.3f} | "
        f"MPC={s['mpc_dist']['mean']:.3f}±{s['mpc_dist']['std']:.3f} (Prog={s['mpc_prog']['mean']*100:.1f}%)",
        flush=True,
    )
    out = out_dir / "dinov2_cfjepa_3seed.json"
    out.write_text(json.dumps({"raw": rows, "summary": s}, indent=2))
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
