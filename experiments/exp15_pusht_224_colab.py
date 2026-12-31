"""
paper2/exp15_pusht_224_colab.py
===============================
224x224 (16x16 = 256 Frozen DINOv2-Small Patches, Q=16, D=128) Closed-Loop Visual MPC
on Official Push-T (Clean 0-Distractor + Real Panning Natural-Video STL-10):
  - Tests whether scaling ACE-JEPA to 224x224 with the exact scale-invariant (tau/D, beta*D)
    law breaks past the 112x112 0.360 coarse-patch T-block ceiling AND boosts closed-loop
    CEM-4 visual MPC on BOTH Clean and Natural-Video Push-T!
  - 100% matched plain MLPPred(128, h=256), 35 epochs, 3 seeds (0, 1, 2).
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
from torchvision.datasets import STL10


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resize_u8(img_hwc: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(img_hwc).permute(2, 0, 1).unsqueeze(0).float()
    out = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0).clamp(0, 255).byte().numpy()


class FrozenDINOv2Extractor(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = (x_u8.float() / 255.0 - self.mean) / self.std
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(x.device.type == "cuda")):
            out = self.model.forward_features(x)
        return out["x_norm_patchtokens"].float()


def sigreg_loss(z: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    B, D = z.shape
    v = F.normalize(torch.randn(D, n_slices, device=z.device), dim=0)
    proj = z @ v
    t = torch.linspace(-2.5, 2.5, 9, device=z.device)
    arg = proj.unsqueeze(-1) * t
    ecf_r = torch.cos(arg).mean(0)
    ecf_i = torch.sin(arg).mean(0)
    target = torch.exp(-0.5 * t.pow(2))
    w = torch.exp(-0.5 * t.pow(2))
    return (((ecf_r - target).pow(2) + ecf_i.pow(2)) * w).mean() * 10.0


def fit_ridge_r2(z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray, y_te: np.ndarray, lam: float = 1e-2) -> float:
    zm, zs = z_tr.mean(0), z_tr.std(0) + 1e-6
    X_tr = (z_tr - zm) / zs
    X_te = (z_te - zm) / zs
    X_tr = np.concatenate([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)], axis=1)
    X_te = np.concatenate([X_te, np.ones((len(X_te), 1), dtype=np.float32)], axis=1)
    D = X_tr.shape[1]
    reg = lam * np.eye(D, dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
    pred = X_te @ W
    ss_res = np.sum((y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((y_te - y_te.mean(0)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot))


class NaturalVideoBank224:
    """Loads 80 real STL-10 test photographs and upsamples to 336x336 for smooth 224x224 panning."""
    def __init__(self, n_clips: int = 80, root: str | None = None):
        if root is None:
            root = str(Path(__file__).resolve().parent.parent / "_cache" / "stl10_data")
        ds = STL10(root=root, split="test", download=True)
        imgs = torch.from_numpy(ds.data[:n_clips]).float()
        up = F.interpolate(imgs, size=(336, 336), mode="bilinear", align_corners=False)
        self.clips = (up * 0.78 + 20.0).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()

    def get_frame(self, clip_id: int, y0: int, x0: int, size: int = 224) -> np.ndarray:
        return self.clips[clip_id, y0 : y0 + size, x0 : x0 + size]


class NaturalVideoPushT224:
    def __init__(self, bank: NaturalVideoBank224, img_size: int = 224, max_delta: float = 55.0, seed: int = 0):
        self.bank = bank
        self.img_size = img_size
        self.max_delta = max_delta
        self.rng = np.random.default_rng(seed)
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        self.agent_pos = np.array([256.0, 256.0], dtype=np.float32)
        self.clip_id = 0
        self.phase = 0.0
        self.omega = 0.12
        self.pan_dir = 0.0

    def _dist_state(self) -> np.ndarray:
        return np.array([math.cos(self.phase), math.sin(self.phase), math.cos(self.pan_dir), math.sin(self.pan_dir)], dtype=np.float32)

    def _overlay(self, rgb_u8: np.ndarray):
        bg_mask = (rgb_u8[..., 0] > 235) & (rgb_u8[..., 1] > 235) & (rgb_u8[..., 2] > 235)
        max_off = 336 - self.img_size  # 112
        cx = max(0, min(max_off, int(round(0.5 * max_off * (1.0 + math.cos(self.phase + self.pan_dir))))))
        cy = max(0, min(max_off, int(round(0.5 * max_off * (1.0 + math.sin(self.phase - self.pan_dir))))))
        bg = self.bank.get_frame(self.clip_id, cy, cx, self.img_size)
        out = rgb_u8.copy()
        out[bg_mask] = bg[bg_mask]
        fg_mask = (~bg_mask).astype(np.float32)
        return out, fg_mask

    def _extract(self, obs_dict: dict, info: dict):
        agent = np.asarray(obs_dict["agent_pos"], dtype=np.float32).ravel()[:2]
        self.agent_pos = agent.copy()
        ag_norm = (agent / 256.0) - 1.0
        bp = np.asarray(info["block_pose"], dtype=np.float32).ravel()
        blk_feat = np.array([(bp[0] / 256.0) - 1.0, (bp[1] / 256.0) - 1.0, math.cos(bp[2]), math.sin(bp[2])], dtype=np.float32)
        raw = resize_u8(obs_dict["pixels"], self.img_size)
        img, fg_mask = self._overlay(raw)
        return img.transpose(2, 0, 1), ag_norm, blk_feat, self._dist_state(), fg_mask

    def reset(self, seed: int | None = None):
        obs_dict, info = self.env.reset(seed=seed)
        self.clip_id = int(self.rng.integers(0, len(self.bank.clips)))
        self.phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.omega = float(self.rng.uniform(0.08, 0.14)) * float(self.rng.choice([-1.0, 1.0]))
        self.pan_dir = float(self.rng.uniform(0.0, 2.0 * math.pi))
        return self._extract(obs_dict, info)

    def step(self, action_norm: np.ndarray):
        delta = np.clip(action_norm, -1.0, 1.0) * self.max_delta
        target = np.clip(self.agent_pos + delta, 16.0, 496.0).astype(np.float32)
        obs_dict, reward, terminated, truncated, info = self.env.step(target)
        self.phase = (self.phase + self.omega) % (2.0 * math.pi)
        img, ag, blk, dst, fg_mask = self._extract(obs_dict, info)
        return img, ag, blk, dst, fg_mask, float(reward), bool(terminated or truncated)

    def close(self):
        self.env.close()


class CleanPushT224:
    def __init__(self, img_size: int = 224, max_delta: float = 55.0, seed: int = 0):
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
        return self._extract(obs_dict, info)

    def step(self, action_norm: np.ndarray):
        delta = np.clip(action_norm, -1.0, 1.0) * self.max_delta
        target = np.clip(self.agent_pos + delta, 16.0, 496.0).astype(np.float32)
        obs_dict, reward, terminated, truncated, info = self.env.step(target)
        img, ag, blk = self._extract(obs_dict, info)
        return img, ag, blk, float(reward), bool(terminated or truncated)

    def close(self):
        self.env.close()


@torch.no_grad()
def collect_and_extract(make_env, extractor: FrozenDINOv2Extractor, n_eps: int, ep_len: int, seed: int, device: torch.device, has_fg: bool):
    env = make_env(seed)
    rng = np.random.default_rng(seed)
    toks = torch.zeros((n_eps, ep_len + 1, 256, 384), dtype=torch.float16)
    acts = np.zeros((n_eps, ep_len, 2), dtype=np.float32)
    agent = np.zeros((n_eps, ep_len + 1, 2), dtype=np.float32)
    block = np.zeros((n_eps, ep_len + 1, 4), dtype=np.float32)
    fg_masks = np.zeros((min(n_eps, 20), ep_len + 1, 224, 224), dtype=np.float32) if has_fg else None
    for ep in range(n_eps):
        ep_imgs = np.zeros((ep_len + 1, 3, 224, 224), dtype=np.uint8)
        res = env.reset(seed=seed * 1000 + ep)
        ep_imgs[0], agent[ep, 0], block[ep, 0] = res[0], res[1], res[2]
        if has_fg and ep < 20:
            fg_masks[ep, 0] = res[4]
        for t in range(ep_len):
            if rng.random() < 0.65:
                d = block[ep, t, :2] - agent[ep, t]
                a = np.clip(d * 3.0 + rng.normal(0, 0.35, 2), -1.0, 1.0).astype(np.float32)
            else:
                a = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            res = env.step(a)
            acts[ep, t] = a
            ep_imgs[t + 1], agent[ep, t + 1], block[ep, t + 1] = res[0], res[1], res[2]
            if has_fg and ep < 20:
                fg_masks[ep, t + 1] = res[4]
        # Extract DINOv2 tokens immediately so we never store gigabytes of 224x224 uint8 arrays in RAM
        toks[ep] = extractor(torch.from_numpy(ep_imgs).to(device)).half().cpu()
    env.close()
    return {"toks": toks, "actions": acts, "agent": agent, "block": block, "fg_masks": fg_masks}


class PatchAttentionReadout16(nn.Module):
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
        return self.head(torch.cat([attn @ h, attn @ pos], dim=-1).flatten(1))


class MLPPred(nn.Module):
    def __init__(self, d_z: int = 128, d_a: int = 2, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d_z))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class PushT224Model(nn.Module):
    def __init__(self, family: str, d_z: int = 128, horizon: int = 3, n_neg: int = 63):
        super().__init__()
        self.family = family
        self.d_z = d_z
        self.horizon = horizon
        self.n_neg = n_neg
        # Exact scale-invariant (tau/D, beta*D) scaling law from D=32 -> D=128
        self.tau = 0.15 * (d_z / 32.0)      # 0.60
        self.beta = 0.008 * (32.0 / d_z)    # 0.002
        self.enc = PatchAttentionReadout16(out_dim=d_z, n_queries=16)
        self.pred = MLPPred(d_z, d_a=2, h=256)
        if family == "acro":
            self.inv = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_z, 192), nn.SiLU(), nn.Linear(192, 2)) for _ in range(horizon)])
        elif family == "action_nce":
            self.inv_pair = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_z, 192), nn.SiLU(), nn.Linear(192, 96)) for _ in range(horizon)])
            self.act_proj = nn.ModuleList([nn.Sequential(nn.Linear((k + 1) * 2, 192), nn.SiLU(), nn.Linear(192, 96)) for k in range(horizon)])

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

        if self.family == "acro":
            lid = sum(F.mse_loss(self.inv[k](torch.cat([zt[:, 0], zt[:, k + 1]], dim=-1)), a_seq[:, k]) for k in range(H)) / H
            return lp + lid + self.beta * z[:, 0].pow(2).sum(-1).mean()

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

        # ACE-JEPA (12 lines, Smooth Sigmoid Self-Gating)
        for p in self.pred.parameters():
            p.requires_grad_(False)
        K = self.n_neg
        idx = torch.randint(0, B, (B, K), device=a_seq.device)
        a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)
        zr = zt[:, 0].unsqueeze(1).expand(B, 1 + K, self.d_z)
        lcf, lanc = 0.0, 0.0
        targets = torch.zeros(B, dtype=torch.long, device=tok_seq.device)
        for k in range(H):
            zr = self.pred(zr.reshape(B * (1 + K), self.d_z), a_all[:, :, k].reshape(B * (1 + K), 2)).reshape(B, 1 + K, self.d_z)
            lcf = lcf + F.cross_entropy(-(zr - zt[:, k + 1].unsqueeze(1)).pow(2).sum(-1) / self.tau, targets)
            lanc = lanc + (zr[:, 0] - z[:, k + 1]).pow(2).sum(-1).mean()
        lcf, lanc = lcf / H, lanc / H
        for p in self.pred.parameters():
            p.requires_grad_(True)
        g = 1.0 / (1.0 + math.exp(-20.0 * (0.90 - float(lcf.detach().item()) / math.log(1 + K))))
        return lp + lcf + (0.05 * g) * lanc + (self.beta * g) * z[:, 0].pow(2).sum(-1).mean()


@torch.no_grad()
def encode_all(model: PushT224Model, toks: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    N, T, P, C = toks.shape
    flat = toks.reshape(N * T, P, C)
    outs = []
    for i in range(0, len(flat), 256):
        outs.append(model.encode_tokens(flat[i : i + 256].to(device).float()).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def compute_causal_attn_mass_16(model: PushT224Model, te_toks: torch.Tensor, fg_masks: np.ndarray, device: torch.device) -> float:
    model.eval()
    tok = te_toks[:20, ::4].reshape(-1, 256, 384).to(device).float()
    fm = torch.from_numpy(fg_masks[:20, ::4].reshape(-1, 224, 224)).unsqueeze(1)
    enc = model.enc
    B = tok.shape[0]
    pos = enc.pos.expand(B, -1, -1)
    h = F.gelu(enc.proj(torch.cat([tok, pos], dim=-1)))
    q = enc.queries.expand(B, -1, -1)
    attn = F.softmax((q @ h.transpose(-1, -2)) * enc.scale, dim=-1).mean(dim=1).view(B, 16, 16).cpu().numpy()
    patch_fg = (F.avg_pool2d(fm, kernel_size=14, stride=14).squeeze(1).numpy() > 0.08).astype(np.float32)
    return float(np.mean((attn * patch_fg).sum(axis=(1, 2))))


@torch.no_grad()
def eval_pusht_mpc_224(model, extractor, make_env, device, n_eps: int = 20, horizon: int = 4, n_cand: int = 64, seed: int = 777):
    model.eval()
    env = make_env(seed)
    rng = np.random.default_rng(seed)
    dists, progs = [], []
    for ep in range(n_eps):
        res = env.reset(seed=seed * 100 + ep)
        img, ag, blk = res[0], res[1], res[2]
        g_env = make_env(seed + ep + 1000)
        gres = g_env.reset(seed=seed * 100 + ep)
        g_img, g_ag, g_blk = gres[0], gres[1], gres[2]
        for _ in range(10):
            d = g_blk[:2] - g_ag
            a = np.clip(d * 3.0 + rng.normal(0, 0.25, 2), -1.0, 1.0).astype(np.float32)
            gres = g_env.step(a)
            g_img, g_ag, g_blk = gres[0], gres[1], gres[2]
        g_env.close()
        init_dist = float(np.linalg.norm(blk[:2] - g_blk[:2])) + 1e-6
        z_goal = model.encode_tokens(extractor(torch.from_numpy(g_img[None]).to(device)))
        for _ in range(12):
            z_cur = model.encode_tokens(extractor(torch.from_numpy(img[None]).to(device)))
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
            res = env.step(mean[0].cpu().numpy())
            img, ag, blk = res[0], res[1], res[2]
        final_dist = float(np.linalg.norm(blk[:2] - g_blk[:2]))
        dists.append(final_dist)
        progs.append(max(0.0, 1.0 - final_dist / init_dist))
    env.close()
    return float(np.mean(dists)), float(np.mean(progs))


def run_suite(label: str, families: list[str], tr, te, make_env, extractor, device, has_fg: bool, epochs: int = 35):
    H = 3
    N_ep, T_ep = tr["actions"].shape[:2]
    idx_e = torch.tensor([e for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=torch.long, device=device)
    idx_t = torch.tensor([t for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=torch.long, device=device)
    # Keep fp16 tokens on GPU (~1.7GB on 15GB T4) -> 20x faster training!
    tr_toks_gpu = tr["toks"].to(device)
    tr_act = torch.from_numpy(tr["actions"]).float().to(device)
    out = {}
    for fam in families:
        rows = []
        for s in [0, 1, 2]:
            torch.manual_seed(s); np.random.seed(s); rng = np.random.default_rng(s)
            model = PushT224Model(fam, d_z=128, horizon=H, n_neg=63).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            t0 = time.perf_counter()
            bs = 128
            for ep in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(len(idx_e), device=device)
                for i in range(0, len(idx_e) - bs + 1, bs):
                    bi = perm[i : i + bs]
                    ee, tt = idx_e[bi], idx_t[bi]
                    tok_b = torch.stack([tr_toks_gpu[ee, tt + k] for k in range(H + 1)], dim=1).float()
                    act_b = torch.stack([tr_act[ee, tt + k] for k in range(H)], dim=1)
                    opt.zero_grad(set_to_none=True)
                    loss = model.compute_loss(tok_b, act_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sched.step()
            tsec = time.perf_counter() - t0
            z_tr = encode_all(model, tr["toks"], device)
            z_te = encode_all(model, te["toks"], device)
            ag_r2 = fit_ridge_r2(z_tr, tr["agent"].reshape(-1, 2), z_te, te["agent"].reshape(-1, 2))
            blk_r2 = fit_ridge_r2(z_tr, tr["block"].reshape(-1, 4), z_te, te["block"].reshape(-1, 4))
            mass = compute_causal_attn_mass_16(model, te["toks"], te["fg_masks"], device) if has_fg else 0.0
            mpc_dist, mpc_prog = eval_pusht_mpc_224(model, extractor, make_env, device, n_eps=20, horizon=4, seed=777 + s)
            row = {"seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "causal_attn_mass": mass, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog, "train_sec": round(tsec, 1)}
            rows.append(row)
            print(f"[{label} | {fam} | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} Mass={mass*100:.1f}% MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%) [{tsec:.1f}s]", flush=True)
        keys = ["pusher_r2", "block_r2", "causal_attn_mass", "mpc_dist", "mpc_prog", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        out[fam] = {"rows": rows, "summary": summary}
        print(
            f"==> {label} | {fam} (3s): Pusher={summary['pusher_r2']['mean']:.3f}±{summary['pusher_r2']['std']:.3f} | "
            f"Blk={summary['block_r2']['mean']:.3f}±{summary['block_r2']['std']:.3f} | "
            f"Mass={summary['causal_attn_mass']['mean']*100:.1f}% | "
            f"MPC={summary['mpc_dist']['mean']:.3f}±{summary['mpc_dist']['std']:.3f} ({summary['mpc_prog']['mean']*100:.1f}±{summary['mpc_prog']['std']*100:.1f}%)\n",
            flush=True,
        )
    del tr_toks_gpu
    torch.cuda.empty_cache()
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Push-T 224x224 (16x16 Patches, D=128) Closed-Loop MPC Suite ({device}) ===", flush=True)
    extractor = FrozenDINOv2Extractor(device)
    out_path = Path(__file__).resolve().parent.parent / "results" / "exp15_pusht_224.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {"img_size": 224, "d_z": 128}

    # 1. Clean (0-Distractor) 224x224 Push-T
    t0 = time.perf_counter()
    ctr = collect_and_extract(lambda sd: CleanPushT224(seed=sd), extractor, 240, 36, 100, device, has_fg=False)
    cte = collect_and_extract(lambda sd: CleanPushT224(seed=sd), extractor, 60, 36, 200, device, has_fg=False)
    print(f"Clean 224x224 Push-T tokens ready in {time.perf_counter()-t0:.1f}s!", flush=True)
    res["clean_224"] = run_suite("Clean-224", ["lewm", "ace_jepa"], ctr, cte, lambda sd: CleanPushT224(seed=sd), extractor, device, has_fg=False)
    out_path.write_text(json.dumps(res, indent=2))
    del ctr, cte

    # 2. Real Natural-Video 224x224 Push-T
    bank = NaturalVideoBank224(n_clips=80)
    t0 = time.perf_counter()
    ntr = collect_and_extract(lambda sd: NaturalVideoPushT224(bank, seed=sd), extractor, 240, 36, 100, device, has_fg=True)
    nte = collect_and_extract(lambda sd: NaturalVideoPushT224(bank, seed=sd), extractor, 60, 36, 200, device, has_fg=True)
    print(f"NatVid 224x224 Push-T tokens ready in {time.perf_counter()-t0:.1f}s!", flush=True)
    res["natvid_224"] = run_suite("NatVid-224", ["lewm", "acro", "action_nce", "ace_jepa"], ntr, nte, lambda sd: NaturalVideoPushT224(bank, seed=sd), extractor, device, has_fg=True)
    out_path.write_text(json.dumps(res, indent=2))
    print("ALL PUSH-T 224x224 CLOSED-LOOP EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
