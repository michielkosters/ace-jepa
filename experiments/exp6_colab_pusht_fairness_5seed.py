"""
paper2/exp6_colab_pusht_fairness_5seed.py
=========================================
5-Seed 100%-Fairness Matched-Predictor & Matched-Epoch (40 ep) Suite on Pretrained DINOv2-Small Push-T!
Directly answers every P0/P1 empirical fairness & statistical-significance critique:
  1. 2x2 Matched-Predictor Matrix (5 seeds, ALL trained for EXACTLY 40 epochs):
     - DINO-ACRO    + MLPPred            (5 seeds, 40 ep)
     - DINO-CF-JEPA + MLPPred            (5 seeds, 40 ep)  <-- 100% matched plain MLP!
     - DINO-ACRO    + ContractiveLieExp  (5 seeds, 40 ep)  <-- gives ACRO the exact same Lie-Exp!
     - DINO-CF-JEPA + ContractiveLieExp  (5 seeds, 40 ep)
  2. Clean-Env (0-distractor) Push-T Sanity Check (3 seeds, 40 ep, MLPPred):
     - DINO-LeWM (Clean) vs DINO-CF-JEPA (Clean)
  3. Reports exact mean ± std (ddof=1), Welch's t-test p-values, and wall-clock train_sec!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_dinov2_pusht import (
    ContractiveLieExp,
    DINOLeWM,
    DINOACRO,
    FrozenDINOv2Extractor,
    MLPPred,
    PatchAttentionReadout,
    collect_pusht_dataset,
    encode_all_tokens,
    eval_pusht_mpc,
    extract_dino_tokens,
    fit_ridge_r2,
    resize_u8,
)


class CleanPushT112:
    """Zero-distractor Push-T for clean-environment sanity check."""
    def __init__(self, img_size: int = 112, max_delta: float = 55.0, seed: int = 0):
        self.img_size = img_size
        self.max_delta = max_delta
        self.rng = np.random.default_rng(seed)
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        self.agent_pos = np.array([256.0, 256.0], dtype=np.float32)

    def _extract(self, obs_dict: dict, info: dict):
        agent = np.asarray(obs_dict["agent_pos"], dtype=np.float32).ravel()[:2]
        self.agent_pos = agent.copy()
        ag_norm = (agent / 256.0) - 1.0
        bp = np.asarray(info["block_pose"], dtype=np.float32).ravel()
        blk_feat = np.array([(bp[0] / 256.0) - 1.0, (bp[1] / 256.0) - 1.0, math.cos(bp[2]), math.sin(bp[2])], dtype=np.float32)
        img = resize_u8(obs_dict["pixels"], self.img_size)
        return img.transpose(2, 0, 1), ag_norm, blk_feat

    def reset(self, seed: int | None = None):
        obs_dict, info = self.env.reset(seed=seed)
        img, ag, blk = self._extract(obs_dict, info)
        return img, ag, blk, np.zeros(4, dtype=np.float32)

    def step(self, action_norm: np.ndarray):
        delta = np.clip(action_norm, -1.0, 1.0) * self.max_delta
        target = np.clip(self.agent_pos + delta, 16.0, 496.0).astype(np.float32)
        obs_dict, reward, terminated, truncated, info = self.env.step(target)
        img, ag, blk = self._extract(obs_dict, info)
        return img, ag, blk, np.zeros(4, dtype=np.float32), float(reward), bool(terminated or truncated)

    def close(self):
        self.env.close()


def collect_clean_pusht(n_eps: int, ep_len: int, seed: int):
    env = CleanPushT112(seed=seed)
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n_eps, ep_len + 1, 3, 112, 112), dtype=np.uint8)
    acts = np.zeros((n_eps, ep_len, 2), dtype=np.float32)
    agents = np.zeros((n_eps, ep_len + 1, 2), dtype=np.float32)
    blocks = np.zeros((n_eps, ep_len + 1, 4), dtype=np.float32)
    for ep in range(n_eps):
        img, ag, blk, _ = env.reset(seed=seed * 1000 + ep)
        imgs[ep, 0], agents[ep, 0], blocks[ep, 0] = img, ag, blk
        for t in range(ep_len):
            if rng.random() < 0.65:
                d = blk[:2] - ag
                a = np.clip(d * 3.0 + rng.normal(0, 0.35, 2), -1.0, 1.0).astype(np.float32)
            else:
                a = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            img, ag, blk, _, _, _ = env.step(a)
            acts[ep, t] = a
            imgs[ep, t + 1], agents[ep, t + 1], blocks[ep, t + 1] = img, ag, blk
    env.close()
    return {"imgs": imgs, "acts": acts, "agents": agents, "blocks": blocks}


@torch.no_grad()
def eval_clean_pusht_mpc(model, extractor, device, n_eps: int = 20, horizon: int = 4, n_cand: int = 64, seed: int = 777):
    model.eval()
    env = CleanPushT112(seed=seed)
    rng = np.random.default_rng(seed)
    dists, progs = [], []
    for ep in range(n_eps):
        img, ag, blk, _ = env.reset(seed=seed * 100 + ep)
        # Generate a reachable goal 10 steps ahead via biased push
        g_env = CleanPushT112(seed=seed + ep)
        g_img, g_ag, g_blk, _ = g_env.reset(seed=seed * 100 + ep)
        for _ in range(10):
            d = g_blk[:2] - g_ag
            a = np.clip(d * 3.0 + rng.normal(0, 0.25, 2), -1.0, 1.0).astype(np.float32)
            g_img, g_ag, g_blk, _, _, _ = g_env.step(a)
        g_env.close()
        init_dist = float(np.linalg.norm(blk[:2] - g_blk[:2])) + 1e-6
        g_tok = extractor.extract(torch.from_numpy(g_img[None]).to(device))
        z_goal = model.encode_tokens(g_tok)
        for _ in range(12):
            c_tok = extractor.extract(torch.from_numpy(img[None]).to(device))
            z_cur = model.encode_tokens(c_tok)
            mean = torch.zeros(horizon, 2, device=device)
            std = torch.ones(horizon, 2, device=device) * 0.7
            for _ in range(3):
                cand = (mean[None] + std[None] * torch.randn(n_cand, horizon, 2, device=device)).clamp(-1.0, 1.0)
                z_r = z_cur.expand(n_cand, -1)
                for h in range(horizon):
                    z_r = model.predict_next(z_r, cand[:, h])
                cost = (z_r - z_goal).pow(2).sum(-1)
                elite = cand[cost.topk(12, largest=False).indices]
                mean, std = elite.mean(0), elite.std(0).clamp(0.08, 1.0)
            a_exec = mean[0].cpu().numpy()
            img, ag, blk, _, _, _ = env.step(a_exec)
        final_dist = float(np.linalg.norm(blk[:2] - g_blk[:2]))
        dists.append(final_dist)
        progs.append(max(0.0, 1.0 - final_dist / init_dist))
    env.close()
    return float(np.mean(dists)), float(np.mean(progs))


class DINOCFJEPAMatched(nn.Module):
    """Pure Listing-1 CF-JEPA with configurable predictor (MLPPred or ContractiveLieExp), ZERO ib_scale warmup!"""
    def __init__(self, pred_type: str = "mlp", d_z: int = 32, horizon: int = 3, n_neg: int = 63,
                 tau: float = 0.15, sigma: float = 0.08, beta: float = 0.008, lam_anchor: float = 0.05):
        super().__init__()
        self.d_z = d_z
        self.horizon = horizon
        self.n_neg = n_neg
        self.tau = tau
        self.sigma = sigma
        self.beta = beta
        self.lam_anchor = lam_anchor
        self.enc = PatchAttentionReadout(d_z, n_queries=6)
        self.pred = MLPPred(d_z) if pred_type == "mlp" else ContractiveLieExp(d_z, d_a=2, n_modes=6)

    def encode_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        return self.enc(tok)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.pred(z, a)

    def compute_losses(self, tok_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T1, N, C = tok_seq.shape
        H = T1 - 1
        z_seq = self.enc(tok_seq.reshape(B * T1, N, C)).reshape(B, T1, self.d_z)
        z_tilde = z_seq + self.sigma * torch.randn_like(z_seq)

        z_hat = z_tilde[:, 0].detach()
        loss_pred = torch.zeros((), device=tok_seq.device)
        for k in range(H):
            z_hat = self.pred(z_hat, a_seq[:, k])
            loss_pred = loss_pred + (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean()
        loss_pred = loss_pred / float(H)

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
            sq_err = (z_roll - z_tilde[:, k + 1].unsqueeze(1)).pow(2).sum(-1)
            loss_cf = loss_cf + F.cross_entropy(-sq_err / self.tau, targets)
            loss_anc = loss_anc + (z_roll[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean()
        loss_cf = loss_cf / float(H)
        loss_anc = loss_anc / float(H)
        for p in self.pred.parameters():
            p.requires_grad_(True)

        max_cf = math.log(1 + K)
        cf_val = float(loss_cf.detach().item())
        beta_eff = self.beta if cf_val < 0.92 * max_cf else 0.0
        anc_eff = self.lam_anchor if cf_val < 0.84 * max_cf else 0.0
        rate = z_seq[:, 0].pow(2).sum(-1).mean()
        loss_enc = loss_cf + anc_eff * loss_anc + beta_eff * rate
        return loss_pred, loss_enc


class DINOACROMatched(DINOACRO):
    """DINO-ACRO with configurable predictor (MLPPred or ContractiveLieExp)."""
    def __init__(self, pred_type: str = "mlp", d_z: int = 32):
        super().__init__(d_z=d_z)
        if pred_type == "lie":
            self.pred = ContractiveLieExp(d_z, d_a=2, n_modes=6)


def welch_p(x, y):
    from scipy.stats import ttest_ind
    return float(ttest_ind(x, y, equal_var=False).pvalue)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 5-Seed Matched-Predictor DINOv2 Push-T Fairness Suite ({device}) ===", flush=True)
    extractor = FrozenDINOv2Extractor(device)

    print("Collecting Distracting Push-T dataset (240 train / 60 test, ep_len=36)...", flush=True)
    tr = collect_pusht_dataset(240, 36, seed=100)
    te = collect_pusht_dataset(60, 36, seed=200)
    tr_tok = extract_dino_tokens(extractor, tr["obs"], device)
    te_tok = extract_dino_tokens(extractor, te["obs"], device)
    tr_act = torch.from_numpy(tr["actions"]).float().to(device)

    H = 3
    N_ep, T_ep = tr["actions"].shape[:2]
    idx_e, idx_t = [], []
    for e in range(N_ep):
        for t in range(T_ep - H + 1):
            idx_e.append(e)
            idx_t.append(t)
    idx_e = np.array(idx_e, dtype=np.int64)
    idx_t = np.array(idx_t, dtype=np.int64)
    N_seq = len(idx_e)

    seeds = [0, 1, 2, 3, 4]
    epochs = 40
    bs = 128
    out_path = Path("/content/exp6_pusht_fairness_5seed.json")
    all_res = {}

    variants = [
        ("acro_mlp_5s", "acro", "mlp"),
        ("cfjepa_mlp_5s", "cfjepa", "mlp"),
        ("acro_lie_5s", "acro", "lie"),
        ("cfjepa_lie_5s", "cfjepa", "lie"),
    ]

    for vname, family, ptype in variants:
        rows = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            rng = np.random.default_rng(s)
            model = (DINOCFJEPAMatched(pred_type=ptype) if family == "cfjepa" else DINOACROMatched(pred_type=ptype)).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            t0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                model.train()
                ib_scale = min(1.0, (ep - 1) / 8.0)
                perm = rng.permutation(N_seq)
                for i in range(0, N_seq - bs + 1, bs):
                    bi = perm[i : i + bs]
                    ee, tt = idx_e[bi], idx_t[bi]
                    tok_b = torch.stack([tr_tok[ee, tt + k] for k in range(H + 1)], dim=1).to(device).float()
                    act_b = torch.stack([tr_act[ee, tt + k] for k in range(H)], dim=1)
                    opt.zero_grad(set_to_none=True)
                    if family == "cfjepa":
                        lp, le = model.compute_losses(tok_b, act_b)
                        loss = lp + le
                    else:
                        loss = model.loss(tok_b, act_b, ib_scale)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()
            train_sec = time.perf_counter() - t0

            z_tr = encode_all_tokens(model, tr_tok, device)
            z_te = encode_all_tokens(model, te_tok, device)
            ag_r2 = fit_ridge_r2(z_tr, tr["agent"].reshape(-1, 2), z_te, te["agent"].reshape(-1, 2))
            blk_r2 = fit_ridge_r2(z_tr, tr["block"].reshape(-1, 4), z_te, te["block"].reshape(-1, 4))
            dst_r2 = fit_ridge_r2(z_tr, tr["dist"].reshape(-1, 4), z_te, te["dist"].reshape(-1, 4))
            mpc_dist, mpc_prog = eval_pusht_mpc(model, extractor, device, use_iqe=False, n_eps=20, seed=777 + s)
            sel = blk_r2 - dst_r2
            row = {
                "seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "dist_r2": dst_r2,
                "tier2_sel": sel, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog, "train_sec": round(train_sec, 1),
            }
            rows.append(row)
            print(f"[{vname} | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} Dist={dst_r2:.3f} Sel={sel:+.3f} MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%) [{train_sec:.1f}s]", flush=True)

        keys = ["pusher_r2", "block_r2", "dist_r2", "tier2_sel", "mpc_dist", "mpc_prog", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        all_res[vname] = {"rows": rows, "summary": summary}
        print(
            f"==> {vname} (5s): Pusher={summary['pusher_r2']['mean']:.3f}±{summary['pusher_r2']['std']:.3f} | "
            f"Blk={summary['block_r2']['mean']:.3f}±{summary['block_r2']['std']:.3f} | "
            f"Dist={summary['dist_r2']['mean']:.3f}±{summary['dist_r2']['std']:.3f} | "
            f"Sel={summary['tier2_sel']['mean']:+.3f}±{summary['tier2_sel']['std']:.3f} | "
            f"MPC={summary['mpc_dist']['mean']:.3f}±{summary['mpc_dist']['std']:.3f} ({summary['mpc_prog']['mean']*100:.1f}±{summary['mpc_prog']['std']*100:.1f}%)\n",
            flush=True,
        )
        out_path.write_text(json.dumps(all_res, indent=2))

    # Welch's t-tests
    all_res["welch_p"] = {
        "mlp_mpc_dist": welch_p([r["mpc_dist"] for r in all_res["cfjepa_mlp_5s"]["rows"]], [r["mpc_dist"] for r in all_res["acro_mlp_5s"]["rows"]]),
        "lie_mpc_dist": welch_p([r["mpc_dist"] for r in all_res["cfjepa_lie_5s"]["rows"]], [r["mpc_dist"] for r in all_res["acro_lie_5s"]["rows"]]),
        "mlp_pusher_r2": welch_p([r["pusher_r2"] for r in all_res["cfjepa_mlp_5s"]["rows"]], [r["pusher_r2"] for r in all_res["acro_mlp_5s"]["rows"]]),
        "mlp_dist_r2": welch_p([r["dist_r2"] for r in all_res["cfjepa_mlp_5s"]["rows"]], [r["dist_r2"] for r in all_res["acro_mlp_5s"]["rows"]]),
    }
    print("Welch p-values:", all_res["welch_p"], flush=True)
    out_path.write_text(json.dumps(all_res, indent=2))

    # Clean-Env (0-distractor) Push-T Sanity Check (3 seeds, 40 ep, MLPPred)
    print("\n=== Clean-Env (0-Distractor) Push-T Sanity Check (3s, 40ep, MLPPred) ===", flush=True)
    ctr = collect_clean_pusht(240, 36, seed=100)
    cte = collect_clean_pusht(60, 36, seed=200)
    ctr_tok = extract_dino_tokens(extractor, ctr["imgs"], device)
    cte_tok = extract_dino_tokens(extractor, cte["imgs"], device)
    ctr_act = torch.from_numpy(ctr["acts"]).float().to(device)
    clean_res = {}
    for cname, family in [("clean_lewm_mlp", "lewm"), ("clean_cfjepa_mlp", "cfjepa")]:
        rows = []
        for s in [0, 1, 2]:
            torch.manual_seed(s)
            np.random.seed(s)
            rng = np.random.default_rng(s)
            model = (DINOLeWM() if family == "lewm" else DINOCFJEPAMatched(pred_type="mlp")).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(N_seq)
                for i in range(0, N_seq - bs + 1, bs):
                    bi = perm[i : i + bs]
                    ee, tt = idx_e[bi], idx_t[bi]
                    tok_b = torch.stack([ctr_tok[ee, tt + k] for k in range(H + 1)], dim=1).to(device).float()
                    act_b = torch.stack([ctr_act[ee, tt + k] for k in range(H)], dim=1)
                    opt.zero_grad(set_to_none=True)
                    loss = model.loss(tok_b, act_b, 1.0) if family == "lewm" else sum(model.compute_losses(tok_b, act_b))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()
            z_tr = encode_all_tokens(model, ctr_tok, device)
            z_te = encode_all_tokens(model, cte_tok, device)
            ag_r2 = fit_ridge_r2(z_tr, ctr["agents"].reshape(-1, 2), z_te, cte["agents"].reshape(-1, 2))
            blk_r2 = fit_ridge_r2(z_tr, ctr["blocks"].reshape(-1, 4), z_te, cte["blocks"].reshape(-1, 4))
            mpc_dist, mpc_prog = eval_clean_pusht_mpc(model, extractor, device, n_eps=20, horizon=4, seed=777 + s)
            rows.append({"seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog})
            print(f"[{cname} | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%)", flush=True)
        keys = ["pusher_r2", "block_r2", "mpc_dist", "mpc_prog"]
        clean_res[cname] = {
            "rows": rows,
            "summary": {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys},
        }
    all_res["clean_pusht_3s"] = clean_res
    out_path.write_text(json.dumps(all_res, indent=2))
    print("ALL PUSHT 5-SEED FAIRNESS & CLEAN-ENV CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
