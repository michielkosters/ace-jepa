"""
paper2/exp14_droid_scaling_224_mps.py
=====================================
3-Minute Local Apple M5 MPS Scaling & Hard-Negative Ablation on Official Real-World DROID (lerobot/droid_100):
  - Scales resolution from 112x112 (8x8 patches) -> 224x224 (16x16 = 256 DINOv2-Small patches, 4x finer!)
  - Scales latent capacity from D=32 (6 queries) -> D=128 (16 queries) with scale-invariant tau/D and beta*D
  - Tests 100% matched 3-seed comparison (40 epochs, exact same 98 real labs/kitchens):
      1. DINO-LeWM            (224x224, D=128)
      2. DINO-Action-NCE + IB (224x224, D=128)
      3. DINO-ACE-JEPA        (224x224, D=128, batch negatives)
      4. DINO-ACE-JEPA + HardNeg (224x224, D=128, 50% batch + 50% local Gaussian action perturbations!)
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

from exp13_real_robot_droid_colab import (
    FrozenDINOv2Extractor,
    MLPPred,
    fit_ridge_r2,
    load_real_droid_episodes,
    sigreg_loss,
)


class PatchAttentionReadout16(nn.Module):
    """Multi-query attention readout over 16x16 = 256 frozen DINOv2-Small patch tokens (224x224 RGB)."""
    def __init__(self, out_dim: int = 128, n_queries: int = 16, d_in: int = 384, d_h: int = 96):
        super().__init__()
        g = torch.linspace(-1.0, 1.0, 16)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("pos", torch.stack([gx, gy], dim=-1).reshape(1, 256, 2))
        self.proj = nn.Linear(d_in + 2, d_h)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_h) * 0.05)
        self.head = nn.Sequential(nn.Linear(n_queries * (d_h + 2), 256), nn.GELU(), nn.Linear(256, out_dim))
        self.scale = d_h ** -0.5

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        pos = self.pos.expand(B, -1, -1)
        h = F.gelu(self.proj(torch.cat([tokens, pos], dim=-1)))
        q = self.queries.expand(B, -1, -1)
        attn = F.softmax((q @ h.transpose(-1, -2)) * self.scale, dim=-1)
        pooled = attn @ h
        coords = attn @ pos
        return self.head(torch.cat([pooled, coords], dim=-1).flatten(1))


@torch.no_grad()
def extract_tokens_224(extractor: FrozenDINOv2Extractor, ep_list: list[dict], device: torch.device, bs: int = 64) -> list[torch.Tensor]:
    toks = []
    for e in ep_list:
        obs = e["obs"]
        outs = []
        for i in range(0, len(obs), bs):
            xb = torch.from_numpy(obs[i : i + bs]).to(device)
            outs.append(extractor(xb).half().cpu())
        toks.append(torch.cat(outs, dim=0))  # (T, 256, 384)
    return toks


class RealRobotModel224(nn.Module):
    def __init__(self, family: str, act_dim: int, d_z: int = 128, horizon: int = 3, n_neg: int = 63, hard_neg: bool = False):
        super().__init__()
        self.family = family
        self.act_dim = act_dim
        self.d_z = d_z
        self.horizon = horizon
        self.n_neg = n_neg
        self.hard_neg = hard_neg
        # Scale-invariant tau & beta with respect to latent dimension D (D=128 = 4 * 32)
        self.tau = 0.15 * (d_z / 32.0)
        self.beta = 0.008 * (32.0 / d_z)
        self.enc = PatchAttentionReadout16(out_dim=d_z, n_queries=16)
        self.pred = MLPPred(d_z, d_a=act_dim, h=256)
        if family == "action_nce":
            self.inv_pair = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_z, 192), nn.SiLU(), nn.Linear(192, 96)) for _ in range(horizon)])
            self.act_proj = nn.ModuleList([nn.Sequential(nn.Linear((k + 1) * act_dim, 192), nn.SiLU(), nn.Linear(192, 96)) for k in range(horizon)])

    def encode_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        return self.enc(tok)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.pred(z, a)

    def compute_loss(self, tok_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, T1, N, C = tok_seq.shape
        H = T1 - 1
        z = self.enc(tok_seq.reshape(B * T1, N, C)).reshape(B, T1, self.d_z)

        if self.family == "lewm":
            zh = z[:, 0]
            lp = 0.0
            for k in range(H):
                zh = self.pred(zh, a_seq[:, k])
                lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean()
            return lp / H + 0.1 * sigreg_loss(z[:, 0])

        zt = z + 0.08 * torch.randn_like(z)
        zh = zt[:, 0].detach()
        lp = 0.0
        for k in range(H):
            zh = self.pred(zh, a_seq[:, k])
            lp = lp + (zh - z[:, k + 1].detach()).pow(2).sum(-1).mean()
        lp = lp / H

        if self.family == "action_nce":
            K = self.n_neg
            idx = torch.randint(0, B, (B, K), device=a_seq.device)
            a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)
            targets = torch.zeros(B, dtype=torch.long, device=tok_seq.device)
            lnce = 0.0
            for k in range(H):
                q = self.inv_pair[k](torch.cat([zt[:, 0], zt[:, k + 1]], dim=-1))
                v = self.act_proj[k](a_all[:, :, : k + 1, :].reshape(B, 1 + K, -1))
                lnce = lnce + F.cross_entropy(-(v - q.unsqueeze(1)).pow(2).sum(-1) / 0.25, targets)
            lnce = lnce / H
            g = 1.0 / (1.0 + math.exp(-20.0 * (0.90 - float(lnce.detach().item()) / math.log(1 + K))))
            return lp + lnce + (self.beta * g) * z[:, 0].pow(2).sum(-1).mean()

        # ACE-JEPA (12 lines, Smooth Sigmoid Self-Gating + optional Local-Perturbation Hard Negatives!)
        for p in self.pred.parameters():
            p.requires_grad_(False)
        K = self.n_neg
        if self.hard_neg:
            K1 = K // 2
            K2 = K - K1
            idx = torch.randint(0, B, (B, K1), device=a_seq.device)
            a_batch_neg = a_seq[idx]
            a_local_neg = (a_seq.unsqueeze(1) + 0.45 * torch.randn(B, K2, H, self.act_dim, device=a_seq.device)).clamp(-3.0, 3.0)
            a_all = torch.cat([a_seq.unsqueeze(1), a_batch_neg, a_local_neg], dim=1)
        else:
            idx = torch.randint(0, B, (B, K), device=a_seq.device)
            a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)

        zr = zt[:, 0].unsqueeze(1).expand(B, 1 + K, self.d_z)
        lcf, lanc = 0.0, 0.0
        targets = torch.zeros(B, dtype=torch.long, device=tok_seq.device)
        for k in range(H):
            zr = self.pred(zr.reshape(B * (1 + K), self.d_z), a_all[:, :, k].reshape(B * (1 + K), self.act_dim)).reshape(B, 1 + K, self.d_z)
            lcf = lcf + F.cross_entropy(-(zr - zt[:, k + 1].unsqueeze(1)).pow(2).sum(-1) / self.tau, targets)
            lanc = lanc + (zr[:, 0] - z[:, k + 1]).pow(2).sum(-1).mean()
        lcf, lanc = lcf / H, lanc / H
        for p in self.pred.parameters():
            p.requires_grad_(True)
        g = 1.0 / (1.0 + math.exp(-20.0 * (0.90 - float(lcf.detach().item()) / math.log(1 + K))))
        return lp + lcf + (0.05 * g) * lanc + (self.beta * g) * z[:, 0].pow(2).sum(-1).mean()


@torch.no_grad()
def eval_ranking_224(model: RealRobotModel224, te_toks: list[torch.Tensor], te_acts: list[np.ndarray], device: torch.device, H: int = 3) -> float:
    model.eval()
    seqs_t, seqs_a = [], []
    for tk, ac in zip(te_toks, te_acts):
        for t in range(0, len(ac) - H, 2):
            seqs_t.append(tk[t : t + H + 1])
            seqs_a.append(ac[t : t + H])
    T_all = torch.stack(seqs_t[:256], dim=0).to(device).float()
    A_all = torch.from_numpy(np.stack(seqs_a[:256], axis=0)).to(device).float()
    B = T_all.shape[0]
    z = model.encode_tokens(T_all.reshape(B * (H + 1), 256, 384)).reshape(B, H + 1, model.d_z)
    rng = torch.Generator(device=device).manual_seed(42)
    idx = torch.randint(0, B, (B, 31), generator=rng, device=device)
    a_cand = torch.cat([A_all.unsqueeze(1), A_all[idx]], dim=1)
    zr = z[:, 0].unsqueeze(1).expand(B, 32, model.d_z)
    for k in range(H):
        zr = model.predict_next(zr.reshape(B * 32, model.d_z), a_cand[:, :, k].reshape(B * 32, model.act_dim)).reshape(B, 32, model.d_z)
    err = (zr - z[:, H].unsqueeze(1)).pow(2).sum(-1)
    return float((err.argmin(dim=-1) == 0).float().mean().item())


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== DROID 224x224 (16x16 Patches, D=128) + Local Hard-Negatives Scaling Ablation ({device}) ===", flush=True)
    ds_name, ep_list = load_real_droid_episodes(max_episodes=100, stride=5, img_size=224)

    tr_eps, te_eps = [], []
    for e in ep_list:
        T = len(e["obs"])
        if T < 12:
            continue
        cut = max(8, int(0.75 * T))
        if T - cut < 4:
            continue
        tr_eps.append({"obs": e["obs"][:cut], "state": e["state"][:cut], "action": e["action"][:cut]})
        te_eps.append({"obs": e["obs"][cut:], "state": e["state"][cut:], "action": e["action"][cut:]})

    act_cat = np.concatenate([e["action"] for e in tr_eps], axis=0)
    act_mean, act_std = act_cat.mean(0), act_cat.std(0) + 1e-5
    tr_acts = [((e["action"] - act_mean) / act_std).clip(-3.0, 3.0).astype(np.float32) for e in tr_eps]
    te_acts = [((e["action"] - act_mean) / act_std).clip(-3.0, 3.0).astype(np.float32) for e in te_eps]
    act_dim = int(act_cat.shape[-1])

    t0_tok = time.perf_counter()
    extractor = FrozenDINOv2Extractor(device)
    tr_toks = extract_tokens_224(extractor, tr_eps, device)
    te_toks = extract_tokens_224(extractor, te_eps, device)
    print(f"Extracted 224x224 (16x16=256 patch) DINOv2-Small tokens in {time.perf_counter()-t0_tok:.1f}s!", flush=True)

    H = 3
    pairs = [(ei, t) for ei, ac in enumerate(tr_acts) for t in range(len(ac) - H)]
    s_tr = np.concatenate([e["state"] for e in tr_eps], axis=0)
    s_te = np.concatenate([e["state"] for e in te_eps], axis=0)

    out_path = Path(__file__).resolve().parent / "exp14_droid_scaling_224.json"
    res = {"dataset": ds_name, "img_size": 224, "d_z": 128, "n_eps": len(tr_eps), "models": {}}

    specs = [
        ("lewm_224_d128", "lewm", False),
        ("action_nce_224_d128", "action_nce", False),
        ("ace_jepa_224_d128", "ace_jepa", False),
        ("ace_jepa_224_d128_hardneg", "ace_jepa", True),
    ]
    for name, fam, hneg in specs:
        rows = []
        for s in [0, 1, 2]:
            torch.manual_seed(s); np.random.seed(s); rng = np.random.default_rng(s)
            model = RealRobotModel224(fam, act_dim=act_dim, d_z=128, horizon=H, n_neg=63, hard_neg=hneg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-5)
            t0 = time.perf_counter()
            bs = 128
            for ep in range(1, 41):
                model.train()
                perm = rng.permutation(len(pairs))
                for i in range(0, len(pairs) - bs + 1, bs):
                    bi = perm[i : i + bs]
                    tb = torch.stack([tr_toks[pairs[j][0]][pairs[j][1] : pairs[j][1] + H + 1] for j in bi], dim=0).to(device).float()
                    ab = torch.from_numpy(np.stack([tr_acts[pairs[j][0]][pairs[j][1] : pairs[j][1] + H] for j in bi], axis=0)).to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = model.compute_loss(tb, ab)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()
            tsec = time.perf_counter() - t0

            model.eval()
            with torch.no_grad():
                z_tr = np.concatenate([model.encode_tokens(tk.to(device).float()).cpu().numpy() for tk in tr_toks], axis=0)
                z_te = np.concatenate([model.encode_tokens(tk.to(device).float()).cpu().numpy() for tk in te_toks], axis=0)
            arm_r2 = fit_ridge_r2(z_tr, s_tr[:, :-1], z_te, s_te[:, :-1])
            grip_r2 = fit_ridge_r2(z_tr, s_tr[:, -1:], z_te, s_te[:, -1:])
            full_r2 = fit_ridge_r2(z_tr, s_tr, z_te, s_te)
            rank_top1 = eval_ranking_224(model, te_toks, te_acts, device, H=H)
            row = {"seed": s, "arm_r2": arm_r2, "grip_r2": grip_r2, "full_r2": full_r2, "rank_top1": rank_top1, "train_sec": round(tsec, 1)}
            rows.append(row)
            print(f"[{name} | s={s}] Arm={arm_r2:.3f} Grip={grip_r2:.3f} Full={full_r2:.3f} CF-Rank@1={rank_top1*100:.1f}% [{tsec:.1f}s]", flush=True)

        keys = ["arm_r2", "grip_r2", "full_r2", "rank_top1", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        res["models"][name] = {"rows": rows, "summary": summary}
        out_path.write_text(json.dumps(res, indent=2))
        print(
            f"==> {name} (3s): Arm={summary['arm_r2']['mean']:.3f}±{summary['arm_r2']['std']:.3f} | "
            f"Grip={summary['grip_r2']['mean']:.3f}±{summary['grip_r2']['std']:.3f} | "
            f"Full={summary['full_r2']['mean']:.3f}±{summary['full_r2']['std']:.3f} | "
            f"CF-Rank@1={summary['rank_top1']['mean']*100:.1f}±{summary['rank_top1']['std']*100:.1f}%\n",
            flush=True,
        )
    print("DROID 224x224 + D=128 + HARD-NEGATIVES SCALING ABLATION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
