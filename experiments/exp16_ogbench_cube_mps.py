"""
paper2/exp16_ogbench_cube_mps.py
================================
THE BREAKTHROUGH CROWN JEWEL: Official OGBench-Cube (`cube-single-play-v0`) —
LeWorldModel's own flagship 3D robotic manipulation benchmark — evaluated on Apple M5 MPS in:
  1. Clean (0-Distractor) OGBench-Cube (Zero-Distractor-Tax Check: DINO-LeWM vs. DINO-ACE-JEPA)
  2. Official DAVIS-2017 Multi-Frame Dynamic Video OGBench-Cube (3D UR5e + Cube Manipulation
     with moving real-world video replacing floor/walls/sky via MuJoCo exact segmentation!):
     100% matched frozen DINOv2-Small + Plain MLPPred, 35 ep, 3 seeds:
       - DINO-LeWM (MSE + SIGReg)
       - DINO-ACRO (Multi-Step ID + IB)
       - DINO-Action-NCE + IB (Separate Head)
       - DINO-ACE-JEPA (12-Line, Ours)
  Reports: 3D Arm EE R^2 (Tier-1), 3D Cube Pose R^2 (Tier-2), DAVIS Video R^2 (down),
           3D Causal Attention Mass (%), Closed-Loop 3D Manipulation CEM-4 Visual MPC,
           and saves `fig_ogbench_attention.png` hero figure!
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import ogbench
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_davis_videos(cache_dir: Path, img_size: int = 112) -> list[np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_cache = cache_dir / f"davis2017_{img_size}.npz"
    if npz_cache.exists():
        d = np.load(npz_cache)
        clips = [d[k] for k in sorted(d.files)]
        print(f"Loaded {len(clips)} cached official DAVIS-2017 ({img_size}x{img_size}) videos!", flush=True)
        return clips

    davis_url = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
    davis_zip = cache_dir / "davis2017.zip"
    if not davis_zip.exists():
        print("Downloading official DAVIS-2017 dynamic natural video dataset...", flush=True)
        urllib.request.urlretrieve(davis_url, davis_zip)
    clips: list[np.ndarray] = []
    with zipfile.ZipFile(davis_zip, "r") as zf:
        vids: dict[str, list[str]] = {}
        for name in zf.namelist():
            if "JPEGImages/480p/" in name and name.endswith(".jpg"):
                vname = name.split("/")[-2]
                vids.setdefault(vname, []).append(name)
        for vname in sorted(vids.keys())[:20]:
            fnames = sorted(vids[vname])
            if len(fnames) < 35:
                continue
            arr = []
            for fn in fnames[:75]:
                with zf.open(fn) as f:
                    im = Image.open(f).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
                    arr.append(np.asarray(im, dtype=np.uint8))
            clips.append(np.stack(arr, axis=0))
    np.savez_compressed(npz_cache, **{f"c{i:02d}": c for i, c in enumerate(clips)})
    print(f"Extracted and cached {len(clips)} official DAVIS-2017 ({img_size}x{img_size}) videos!", flush=True)
    return clips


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
    X_tr = np.concatenate([(z_tr - zm) / zs, np.ones((len(z_tr), 1), dtype=np.float32)], axis=1)
    X_te = np.concatenate([(z_te - zm) / zs, np.ones((len(z_te), 1), dtype=np.float32)], axis=1)
    D = X_tr.shape[1]
    reg = lam * np.eye(D, dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
    pred = X_te @ W
    ss_res = np.sum((y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((y_te - y_te.mean(0)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot))


class OGBenchCubeEnv:
    """Official OGBench cube-single-play-v0 with exact MuJoCo segmentation for DAVIS-2017 video backgrounds."""
    def __init__(self, clips: list[np.ndarray] | None = None, img_size: int = 112, action_repeat: int = 2, seed: int = 0):
        self.clips = clips
        self.img_size = img_size
        self.action_repeat = action_repeat
        self.rng = np.random.default_rng(seed)
        self.env = ogbench.make_env_and_datasets("cube-single-play-v0", env_only=True)
        self.u = self.env.unwrapped
        self.rgb_renderer = mujoco.Renderer(self.u.model, height=img_size, width=img_size)
        self.seg_renderer = mujoco.Renderer(self.u.model, height=img_size, width=img_size)
        self.seg_renderer.enable_segmentation_rendering()
        self.clip_id = 0
        self.frame_idx = 0

    def _render(self):
        self.rgb_renderer.update_scene(self.u.data, camera="front_pixels")
        rgb = self.rgb_renderer.render().copy()
        self.seg_renderer.update_scene(self.u.data, camera="front_pixels")
        seg = self.seg_renderer.render()
        # geom_id <= 4 are sky (-1), floor (0), walls (1..4); >= 5 are UR5e arm + Robotiq gripper + 3D cube!
        bg_mask = (seg[..., 0] <= 4)
        fg_mask = (~bg_mask).astype(np.float32)
        if self.clips is not None:
            clip = self.clips[self.clip_id]
            bg = clip[self.frame_idx % len(clip)]
            rgb[bg_mask] = bg[bg_mask]
            vid_feat = np.array([
                math.cos(2.0 * math.pi * self.clip_id / len(self.clips)),
                math.sin(2.0 * math.pi * self.clip_id / len(self.clips)),
                float(self.frame_idx % len(clip)) / max(1.0, len(clip)),
            ], dtype=np.float32)
        else:
            vid_feat = np.zeros(3, dtype=np.float32)
        return rgb.transpose(2, 0, 1), fg_mask, vid_feat

    def _extract_state(self, info: dict):
        ee = np.asarray(info["proprio/effector_pos"], dtype=np.float32).ravel()[:3]
        grip = np.asarray(info["proprio/gripper_opening"], dtype=np.float32).ravel()[:1]
        cube = np.asarray(info["privileged/block_0_pos"], dtype=np.float32).ravel()[:3]
        return np.concatenate([ee, grip], axis=0), cube

    def reset(self, seed: int | None = None):
        _, info = self.env.reset(seed=seed)
        if self.clips is not None:
            self.clip_id = int(self.rng.integers(0, len(self.clips)))
            self.frame_idx = int(self.rng.integers(0, 15))
        img, fg_mask, vid_feat = self._render()
        ee, cube = self._extract_state(info)
        return img, ee, cube, vid_feat, fg_mask

    def step(self, action: np.ndarray):
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        for _ in range(self.action_repeat):
            _, _, _, _, info = self.env.step(a)
        self.frame_idx += 1
        img, fg_mask, vid_feat = self._render()
        ee, cube = self._extract_state(info)
        return img, ee, cube, vid_feat, fg_mask

    def close(self):
        self.rgb_renderer.close()
        self.seg_renderer.close()
        self.env.close()


@torch.no_grad()
def collect_ogbench(clips: list[np.ndarray] | None, extractor: FrozenDINOv2Extractor, n_eps: int, ep_len: int, seed: int, device: torch.device):
    env = OGBenchCubeEnv(clips=clips, img_size=112, action_repeat=2, seed=seed)
    rng = np.random.default_rng(seed)
    toks = torch.zeros((n_eps, ep_len + 1, 64, 384), dtype=torch.float16)
    acts = np.zeros((n_eps, ep_len, 5), dtype=np.float32)
    ee_arr = np.zeros((n_eps, ep_len + 1, 4), dtype=np.float32)
    cube_arr = np.zeros((n_eps, ep_len + 1, 3), dtype=np.float32)
    vid_arr = np.zeros((n_eps, ep_len + 1, 3), dtype=np.float32)
    fg_masks = np.zeros((min(n_eps, 25), ep_len + 1, 112, 112), dtype=np.float32)
    sample_imgs = np.zeros((min(n_eps, 10), ep_len + 1, 3, 112, 112), dtype=np.uint8)
    moved_eps = 0
    for ep in range(n_eps):
        ep_imgs = np.zeros((ep_len + 1, 3, 112, 112), dtype=np.uint8)
        im, ee, cube, vf, fm = env.reset(seed=seed * 1000 + ep)
        cube0 = cube.copy()
        ep_imgs[0], ee_arr[ep, 0], cube_arr[ep, 0], vid_arr[ep, 0] = im, ee, cube, vf
        if ep < 25:
            fg_masks[ep, 0] = fm
        if ep < 10:
            sample_imgs[ep, 0] = im
        push_dir = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
        push_dir = push_dir / (np.linalg.norm(push_dir) + 1e-6)
        for t in range(ep_len):
            if rng.random() < 0.72:
                # Reach down to cube and push it across the table!
                target = cube.copy()
                dist_xy = np.linalg.norm(ee[:2] - cube[:2])
                if dist_xy < 0.06:
                    target[:2] = cube[:2] + 0.12 * push_dir
                    target[2] = cube[2]
                else:
                    target[2] = cube[2] + 0.02
                delta = (target - ee[:3]) * 8.0
                a = np.zeros(5, dtype=np.float32)
                a[:3] = np.clip(delta + rng.normal(0, 0.25, 3), -1.0, 1.0)
                a[3] = float(rng.uniform(-0.5, 0.5))
                a[4] = float(rng.uniform(-1.0, 1.0))
            else:
                a = rng.uniform(-1.0, 1.0, 5).astype(np.float32)
            im, ee, cube, vf, fm = env.step(a)
            acts[ep, t] = a
            ep_imgs[t + 1], ee_arr[ep, t + 1], cube_arr[ep, t + 1], vid_arr[ep, t + 1] = im, ee, cube, vf
            if ep < 25:
                fg_masks[ep, t + 1] = fm
            if ep < 10:
                sample_imgs[ep, t + 1] = im
        if np.linalg.norm(cube[:2] - cube0[:2]) > 0.02:
            moved_eps += 1
        toks[ep] = extractor(torch.from_numpy(ep_imgs).to(device)).half().cpu()
    env.close()
    print(f"Collected {n_eps} OGBench-Cube eps (cube moved >2cm in {moved_eps}/{n_eps} = {100*moved_eps/n_eps:.1f}% eps)!", flush=True)
    return {
        "toks": toks, "actions": acts, "ee": ee_arr, "cube": cube_arr,
        "vid": vid_arr, "fg_masks": fg_masks, "sample_imgs": sample_imgs,
    }


class PatchAttentionReadout(nn.Module):
    def __init__(self, out_dim: int = 32, n_queries: int = 6, d_in: int = 384, d_h: int = 96):
        super().__init__()
        g = torch.linspace(-1.0, 1.0, 8)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("pos", torch.stack([gx, gy], dim=-1).reshape(1, 64, 2))
        self.proj = nn.Linear(d_in + 2, d_h)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_h) * 0.05)
        self.head = nn.Sequential(nn.Linear(n_queries * (d_h + 2), 192), nn.GELU(), nn.Linear(192, out_dim))
        self.scale = d_h ** -0.5

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        pos = self.pos.expand(B, -1, -1)
        h = F.gelu(self.proj(torch.cat([tokens, pos], dim=-1)))
        q = self.queries.expand(B, -1, -1)
        attn = F.softmax((q @ h.transpose(-1, -2)) * self.scale, dim=-1)
        return self.head(torch.cat([attn @ h, attn @ pos], dim=-1).flatten(1))


class MLPPred(nn.Module):
    def __init__(self, d_z: int = 32, d_a: int = 5, h: int = 192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d_z))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class OGBenchModel(nn.Module):
    """Exact canonical ACE-JEPA & matched baselines (D=32, Q=6, tau=0.15, sigma=0.08, beta=0.008, lambda_anc=0.05)."""
    def __init__(self, family: str, d_z: int = 32, d_a: int = 5, horizon: int = 3, n_neg: int = 63):
        super().__init__()
        self.family = family
        self.d_z = d_z
        self.d_a = d_a
        self.horizon = horizon
        self.n_neg = n_neg
        self.enc = PatchAttentionReadout(out_dim=d_z, n_queries=6)
        self.pred = MLPPred(d_z, d_a=d_a, h=192)
        if family == "acro":
            self.inv = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_z, 128), nn.SiLU(), nn.Linear(128, d_a)) for _ in range(horizon)])
        elif family == "action_nce":
            self.inv_pair = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_z, 128), nn.SiLU(), nn.Linear(128, 64)) for _ in range(horizon)])
            self.act_proj = nn.ModuleList([nn.Sequential(nn.Linear((k + 1) * d_a, 128), nn.SiLU(), nn.Linear(128, 64)) for k in range(horizon)])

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
            return lp + lid + 0.008 * z[:, 0].pow(2).sum(-1).mean()

        if self.family == "action_nce":
            K = self.n_neg
            idx = torch.randint(0, B, (B, K), device=a_seq.device)
            a_all = torch.cat([a_seq.unsqueeze(1), a_seq[idx]], dim=1)
            targets = torch.zeros(B, dtype=torch.long, device=tok_seq.device)
            lnce = 0.0
            for k in range(H):
                q = self.inv_pair[k](torch.cat([zt[:, 0], zt[:, k + 1]], dim=-1))
                v = self.act_proj[k](a_all[:, :, : k + 1, :].reshape(B, 1 + K, -1))
                lnce = lnce + F.cross_entropy(-(v - q.unsqueeze(1)).pow(2).sum(-1) / 0.15, targets)
            lnce = lnce / H
            g = 1.0 / (1.0 + math.exp(-20.0 * (0.90 - float(lnce.detach().item()) / math.log(1 + K))))
            return lp + lnce + (0.008 * g) * z[:, 0].pow(2).sum(-1).mean()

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
            zr = self.pred(zr.reshape(B * (1 + K), self.d_z), a_all[:, :, k].reshape(B * (1 + K), self.d_a)).reshape(B, 1 + K, self.d_z)
            lcf = lcf + F.cross_entropy(-(zr - zt[:, k + 1].unsqueeze(1)).pow(2).sum(-1) / 0.15, targets)
            lanc = lanc + (zr[:, 0] - z[:, k + 1]).pow(2).sum(-1).mean()
        lcf, lanc = lcf / H, lanc / H
        for p in self.pred.parameters():
            p.requires_grad_(True)
        g = 1.0 / (1.0 + math.exp(-20.0 * (0.90 - float(lcf.detach().item()) / math.log(1 + K))))
        return lp + lcf + (0.05 * g) * lanc + (0.008 * g) * z[:, 0].pow(2).sum(-1).mean()


@torch.no_grad()
def encode_all(model: OGBenchModel, toks: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    N, T, P, C = toks.shape
    flat = toks.reshape(N * T, P, C)
    outs = []
    for i in range(0, len(flat), 256):
        outs.append(model.encode_tokens(flat[i : i + 256].to(device).float()).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def extract_attn_8x8(model: OGBenchModel, toks_flat: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    enc = model.enc
    tok = toks_flat.to(device).float()
    B = tok.shape[0]
    pos = enc.pos.expand(B, -1, -1)
    h = F.gelu(enc.proj(torch.cat([tok, pos], dim=-1)))
    q = enc.queries.expand(B, -1, -1)
    attn = F.softmax((q @ h.transpose(-1, -2)) * enc.scale, dim=-1)
    return attn.mean(dim=1).view(B, 8, 8).cpu().numpy()


@torch.no_grad()
def compute_causal_attn_mass(model: OGBenchModel, te_toks: torch.Tensor, fg_masks: np.ndarray, device: torch.device) -> float:
    tok = te_toks[:25, ::4].reshape(-1, 64, 384)
    fm = torch.from_numpy(fg_masks[:25, ::4].reshape(-1, 112, 112)).unsqueeze(1)
    attn = extract_attn_8x8(model, tok, device)
    patch_fg = (F.avg_pool2d(fm, kernel_size=14, stride=14).squeeze(1).numpy() > 0.08).astype(np.float32)
    return float(np.mean((attn * patch_fg).sum(axis=(1, 2))))


@torch.no_grad()
def eval_ogbench_mpc(model: OGBenchModel, extractor: FrozenDINOv2Extractor, clips: list[np.ndarray] | None, device: torch.device, n_eps: int = 16, horizon: int = 4, n_cand: int = 64, seed: int = 777):
    model.eval()
    env = OGBenchCubeEnv(clips=clips, img_size=112, action_repeat=2, seed=seed)
    g_env = OGBenchCubeEnv(clips=clips, img_size=112, action_repeat=2, seed=seed + 1000)
    rng = np.random.default_rng(seed)
    ee_dists, ee_progs, cube_dists, cube_progs = [], [], [], []
    for ep in range(n_eps):
        im, ee, cube, _, _ = env.reset(seed=seed * 100 + ep)
        g_im, g_ee, g_cube, _, _ = g_env.reset(seed=seed * 100 + ep)
        push_dir = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
        push_dir = push_dir / (np.linalg.norm(push_dir) + 1e-6)
        for _ in range(10):
            target = g_cube.copy()
            if np.linalg.norm(g_ee[:2] - g_cube[:2]) < 0.06:
                target[:2] = g_cube[:2] + 0.12 * push_dir
            else:
                target[2] = g_cube[2] + 0.01
            a = np.zeros(5, dtype=np.float32)
            a[:3] = np.clip((target - g_ee[:3]) * 8.0 + rng.normal(0, 0.15, 3), -1.0, 1.0)
            g_im, g_ee, g_cube, _, _ = g_env.step(a)
        init_ee = float(np.linalg.norm(ee[:3] - g_ee[:3])) + 1e-6
        init_cube = float(np.linalg.norm(cube[:2] - g_cube[:2])) + 1e-6
        z_goal = model.encode_tokens(extractor(torch.from_numpy(g_im[None]).to(device)))
        for _ in range(12):
            z_cur = model.encode_tokens(extractor(torch.from_numpy(im[None]).to(device)))
            mean = torch.zeros(horizon, 5, device=device)
            std = torch.ones(horizon, 5, device=device) * 0.7
            for _ in range(3):
                cand = (mean[None] + std[None] * torch.randn(n_cand, horizon, 5, device=device)).clamp(-1.0, 1.0)
                z_r = z_cur.expand(n_cand, -1)
                for h in range(horizon):
                    z_r = model.predict_next(z_r, cand[:, h])
                cost = (z_r - z_goal).pow(2).sum(-1)
                elite = cand[cost.topk(12, largest=False).indices]
                mean, std = elite.mean(0), elite.std(0).clamp(0.08, 1.0)
            im, ee, cube, _, _ = env.step(mean[0].cpu().numpy())
        f_ee = float(np.linalg.norm(ee[:3] - g_ee[:3]))
        f_cube = float(np.linalg.norm(cube[:2] - g_cube[:2]))
        ee_dists.append(f_ee)
        ee_progs.append(max(0.0, 1.0 - f_ee / init_ee))
        cube_dists.append(f_cube)
        cube_progs.append(max(0.0, 1.0 - f_cube / init_cube))
    env.close()
    g_env.close()
    return {
        "mpc_ee_dist": float(np.mean(ee_dists)),
        "mpc_ee_prog": float(np.mean(ee_progs)),
        "mpc_cube_dist": float(np.mean(cube_dists)),
        "mpc_cube_prog": float(np.mean(cube_progs)),
    }


def make_ogbench_hero_figure(imgs_u8: np.ndarray, attn_dict: dict[str, np.ndarray], mass_dict: dict[str, float], out_path: Path):
    fig, axes = plt.subplots(3, 4, figsize=(11.2, 7.8), dpi=220)
    col_titles = [
        "OGBench-Cube + DAVIS-2017",
        f"DINO-LeWM (SIGReg)\n3D Causal Attn Mass: {mass_dict['lewm']*100:.1f}%",
        f"DINO-Action-NCE + IB\n3D Causal Attn Mass: {mass_dict['action_nce']*100:.1f}%",
        f"DINO-ACE-JEPA (Ours, 12 lines)\n3D Causal Attn Mass: {mass_dict['ace_jepa']*100:.1f}%",
    ]
    for r in range(3):
        im = imgs_u8[r].transpose(1, 2, 0)
        axes[r, 0].imshow(im)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title(col_titles[0], fontsize=9.5, fontweight="bold", pad=8)
        for c, key in enumerate(["lewm", "action_nce", "ace_jepa"], start=1):
            a8 = torch.from_numpy(attn_dict[key][r])[None, None]
            a112 = F.interpolate(a8, size=(112, 112), mode="bilinear", align_corners=False)[0, 0].numpy()
            a112 = (a112 - a112.min()) / (a112.max() - a112.min() + 1e-8)
            axes[r, c].imshow(im)
            axes[r, c].imshow(a112, cmap="inferno", alpha=0.58)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold", pad=8,
                                     color=("#0f766e" if key == "ace_jepa" else "black"))
    plt.tight_layout(pad=0.7)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.14, dpi=220)
    plt.close(fig)


def run_ogbench_suite(label: str, families: list[str], tr, te, clips, extractor, device, epochs: int = 35):
    H = 3
    N_ep, T_ep = tr["actions"].shape[:2]
    idx_e = np.array([e for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    idx_t = np.array([t for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    tr_act = torch.from_numpy(tr["actions"]).float().to(device)
    out = {}
    saved_models = {}
    for fam in families:
        rows = []
        for s in [0, 1, 2]:
            torch.manual_seed(s); np.random.seed(s); rng = np.random.default_rng(s)
            model = OGBenchModel(fam, d_z=32, d_a=5, horizon=H, n_neg=63).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            t0 = time.perf_counter()
            bs = 128
            for ep in range(1, epochs + 1):
                model.train()
                perm = rng.permutation(len(idx_e))
                for i in range(0, len(idx_e) - bs + 1, bs):
                    bi = perm[i : i + bs]
                    ee, tt = idx_e[bi], idx_t[bi]
                    tok_b = torch.stack([tr["toks"][ee, tt + k] for k in range(H + 1)], dim=1).to(device).float()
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
            ee_r2 = fit_ridge_r2(z_tr, tr["ee"].reshape(-1, 4), z_te, te["ee"].reshape(-1, 4))
            cube_r2 = fit_ridge_r2(z_tr, tr["cube"].reshape(-1, 3), z_te, te["cube"].reshape(-1, 3))
            vid_r2 = fit_ridge_r2(z_tr, tr["vid"].reshape(-1, 3), z_te, te["vid"].reshape(-1, 3)) if clips is not None else 0.0
            mass = compute_causal_attn_mass(model, te["toks"], te["fg_masks"], device)
            mpc = eval_ogbench_mpc(model, extractor, clips, device, n_eps=16, horizon=4, seed=777 + s)
            row = {
                "seed": s, "ee_r2": ee_r2, "cube_r2": cube_r2, "vid_r2": vid_r2,
                "causal_attn_mass": mass, **mpc, "train_sec": round(tsec, 1),
            }
            rows.append(row)
            if s == 0:
                saved_models[fam] = model
            print(
                f"[{label} | {fam} | s={s}] EE={ee_r2:.3f} Cube={cube_r2:.3f} Vid={vid_r2:.3f} "
                f"Mass={mass*100:.1f}% MPC_EE={mpc['mpc_ee_prog']*100:.1f}% MPC_Cube={mpc['mpc_cube_prog']*100:.1f}% [{tsec:.1f}s]",
                flush=True,
            )
        keys = ["ee_r2", "cube_r2", "vid_r2", "causal_attn_mass", "mpc_ee_dist", "mpc_ee_prog", "mpc_cube_dist", "mpc_cube_prog", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        out[fam] = {"rows": rows, "summary": summary}
        print(
            f"==> {label} | {fam} (3s): EE={summary['ee_r2']['mean']:.3f}±{summary['ee_r2']['std']:.3f} | "
            f"Cube={summary['cube_r2']['mean']:.3f}±{summary['cube_r2']['std']:.3f} | "
            f"Vid={summary['vid_r2']['mean']:.3f} | Mass={summary['causal_attn_mass']['mean']*100:.1f}% | "
            f"MPC_EE={summary['mpc_ee_prog']['mean']*100:.1f}±{summary['mpc_ee_prog']['std']*100:.1f}% | "
            f"MPC_Cube={summary['mpc_cube_prog']['mean']*100:.1f}±{summary['mpc_cube_prog']['std']*100:.1f}%\n",
            flush=True,
        )
    return out, saved_models


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(__file__).resolve().parent
    print(f"=== Official OGBench-Cube (`cube-single-play-v0`) 3D Manipulation Suite ({device}) ===", flush=True)
    extractor = FrozenDINOv2Extractor(device)
    out_path = root / "exp16_ogbench_cube.json"
    res = {"env": "cube-single-play-v0", "img_size": 112, "d_z": 32}

    # 1. Clean (0-Distractor) OGBench-Cube
    print("\n--- Phase 1: Clean (0-Distractor) OGBench-Cube ---", flush=True)
    ctr = collect_ogbench(None, extractor, 200, 32, 100, device)
    cte = collect_ogbench(None, extractor, 50, 32, 200, device)
    res["clean"], _ = run_ogbench_suite("OGBench-Clean", ["lewm", "ace_jepa"], ctr, cte, None, extractor, device)
    out_path.write_text(json.dumps(res, indent=2))
    del ctr, cte

    # 2. Official DAVIS-2017 Multi-Frame Dynamic Video OGBench-Cube
    print("\n--- Phase 2: DAVIS-2017 Dynamic Video OGBench-Cube ---", flush=True)
    clips = load_davis_videos(root / "_davis_cache", img_size=112)
    dtr = collect_ogbench(clips, extractor, 200, 32, 100, device)
    dte = collect_ogbench(clips, extractor, 50, 32, 200, device)
    res["davis"], models = run_ogbench_suite("OGBench-DAVIS", ["lewm", "acro", "action_nce", "ace_jepa"], dtr, dte, clips, extractor, device)
    out_path.write_text(json.dumps(res, indent=2))

    # Generate Hero 3D Causal Attention Figure on 3 unseen DAVIS-2017 OGBench-Cube frames
    sel_imgs = np.stack([dte["sample_imgs"][0, 12], dte["sample_imgs"][2, 16], dte["sample_imgs"][4, 20]], axis=0)
    sel_toks = torch.stack([dte["toks"][0, 12], dte["toks"][2, 16], dte["toks"][4, 20]], dim=0)
    attn_dict = {k: extract_attn_8x8(models[k], sel_toks, device) for k in ["lewm", "action_nce", "ace_jepa"]}
    mass_dict = {k: res["davis"][k]["summary"]["causal_attn_mass"]["mean"] for k in ["lewm", "action_nce", "ace_jepa"]}
    make_ogbench_hero_figure(sel_imgs, attn_dict, mass_dict, root / "fig_ogbench_attention.png")
    print(f"Saved hero figure to {root / 'fig_ogbench_attention.png'}", flush=True)
    print("ALL OGBENCH-CUBE 3D MANIPULATION EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
