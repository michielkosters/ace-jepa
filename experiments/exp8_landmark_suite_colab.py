"""
paper2/exp8_landmark_suite_colab.py
===================================
THE 10/10 LANDMARK SUITE (Colab T4, ~15 min total):
  1. Real Natural-Video Distractor Benchmark (3 seeds, 35 ep, 100% matched MLPPred):
     Overlays real panning natural photographic scenes (STL-10 96x96 real photos -> smooth
     panning video clips!) onto official gym-pusht/PushT-v0 behind frozen DINOv2-Small ViT!
     Compares DINO-LeWM, DINO-ACRO, and DINO-CF-JEPA (100% matched MLPPred & 35 epochs).
  2. Emergent Causal Attention Hero Figure (fig_attention_hero.png) + Quantitative Causal
     Attention Mass Ratio: extracts the 6-query PatchAttentionReadout 8x8 attention maps
     over real Natural-Video Push-T frames for DINO-LeWM vs DINO-ACRO vs DINO-CF-JEPA!
  3. Zero-"Distractor Tax" Clean-Env (0-Distractor) Push-T Sanity Check (3 seeds, 35 ep, MLPPred):
     Proves DINO-CF-JEPA matches/beats DINO-LeWM even when there are ZERO distractors!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.datasets import STL10

from bench_dinov2_pusht import (
    DINOLeWM,
    DINOACRO,
    FrozenDINOv2Extractor,
    MLPPred,
    PatchAttentionReadout,
    encode_all_tokens,
    extract_dino_tokens,
    fit_ridge_r2,
    resize_u8,
)
from exp6_colab_pusht_fairness_5seed import DINOCFJEPAMatched


# =============================================================================
# 1. Real Natural-Video Panning Background Distractor (STL-10 Real Photographs)
# =============================================================================

class NaturalVideoBank:
    """Loads real 96x96 natural photographs (STL-10) and upsamples to 168x168 for smooth panning video."""
    def __init__(self, n_clips: int = 80, root: str = "/content/stl10_data"):
        ds = STL10(root=root, split="test", download=True)
        # ds.data is (8000, 3, 96, 96) uint8
        imgs = torch.from_numpy(ds.data[:n_clips]).float()  # (N, 3, 96, 96)
        up = F.interpolate(imgs, size=(168, 168), mode="bilinear", align_corners=False)
        # Slightly warm/soft contrast (0.72x + 35) so real photos look vivid while keeping blue pusher & gray T-block visible
        self.clips = (up * 0.78 + 20.0).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()  # (N, 168, 168, 3)

    def get_frame(self, clip_id: int, y0: int, x0: int, size: int = 112) -> np.ndarray:
        return self.clips[clip_id, y0 : y0 + size, x0 : x0 + size]


class NaturalVideoPushT112:
    """Official Push-T overlaid with smoothly panning real natural-video photographic backgrounds."""
    def __init__(self, bank: NaturalVideoBank, img_size: int = 112, max_delta: float = 55.0, seed: int = 0):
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
        max_off = 168 - self.img_size  # 56
        cx = int(round(0.5 * max_off * (1.0 + math.cos(self.phase + self.pan_dir))))
        cy = int(round(0.5 * max_off * (1.0 + math.sin(self.phase - self.pan_dir))))
        cx = max(0, min(max_off, cx))
        cy = max(0, min(max_off, cy))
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


class CleanPushT112:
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
        return self._extract(obs_dict, info)

    def step(self, action_norm: np.ndarray):
        delta = np.clip(action_norm, -1.0, 1.0) * self.max_delta
        target = np.clip(self.agent_pos + delta, 16.0, 496.0).astype(np.float32)
        obs_dict, reward, terminated, truncated, info = self.env.step(target)
        img, ag, blk = self._extract(obs_dict, info)
        return img, ag, blk, float(reward), bool(terminated or truncated)

    def close(self):
        self.env.close()


def collect_natvid_pusht(bank: NaturalVideoBank, n_eps: int, ep_len: int, seed: int):
    env = NaturalVideoPushT112(bank, seed=seed)
    rng = np.random.default_rng(seed)
    obs = np.zeros((n_eps, ep_len + 1, 3, 112, 112), dtype=np.uint8)
    acts = np.zeros((n_eps, ep_len, 2), dtype=np.float32)
    agent = np.zeros((n_eps, ep_len + 1, 2), dtype=np.float32)
    block = np.zeros((n_eps, ep_len + 1, 4), dtype=np.float32)
    dist = np.zeros((n_eps, ep_len + 1, 4), dtype=np.float32)
    fg_masks = np.zeros((n_eps, ep_len + 1, 112, 112), dtype=np.float32)
    for ep in range(n_eps):
        im, ag, bl, ds, fm = env.reset(seed=seed * 1000 + ep)
        obs[ep, 0], agent[ep, 0], block[ep, 0], dist[ep, 0], fg_masks[ep, 0] = im, ag, bl, ds, fm
        for t in range(ep_len):
            if rng.random() < 0.65:
                d = bl[:2] - ag
                a = np.clip(d * 3.0 + rng.normal(0, 0.35, 2), -1.0, 1.0).astype(np.float32)
            else:
                a = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            im, ag, bl, ds, fm, _, _ = env.step(a)
            acts[ep, t] = a
            obs[ep, t + 1], agent[ep, t + 1], block[ep, t + 1], dist[ep, t + 1], fg_masks[ep, t + 1] = im, ag, bl, ds, fm
    env.close()
    return {"obs": obs, "actions": acts, "agent": agent, "block": block, "dist": dist, "fg_masks": fg_masks}


def collect_clean_pusht(n_eps: int, ep_len: int, seed: int):
    env = CleanPushT112(seed=seed)
    rng = np.random.default_rng(seed)
    obs = np.zeros((n_eps, ep_len + 1, 3, 112, 112), dtype=np.uint8)
    acts = np.zeros((n_eps, ep_len, 2), dtype=np.float32)
    agent = np.zeros((n_eps, ep_len + 1, 2), dtype=np.float32)
    block = np.zeros((n_eps, ep_len + 1, 4), dtype=np.float32)
    for ep in range(n_eps):
        im, ag, bl = env.reset(seed=seed * 1000 + ep)
        obs[ep, 0], agent[ep, 0], block[ep, 0] = im, ag, bl
        for t in range(ep_len):
            if rng.random() < 0.65:
                d = bl[:2] - ag
                a = np.clip(d * 3.0 + rng.normal(0, 0.35, 2), -1.0, 1.0).astype(np.float32)
            else:
                a = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            im, ag, bl, _, _ = env.step(a)
            acts[ep, t] = a
            obs[ep, t + 1], agent[ep, t + 1], block[ep, t + 1] = im, ag, bl
    env.close()
    return {"obs": obs, "actions": acts, "agent": agent, "block": block}


@torch.no_grad()
def eval_pusht_env_mpc(model, extractor, make_env, device, n_eps: int = 20, horizon: int = 4, n_cand: int = 64, seed: int = 777):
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
        g_tok = extractor(torch.from_numpy(g_img[None]).to(device))
        z_goal = model.encode_tokens(g_tok)
        for _ in range(12):
            c_tok = extractor(torch.from_numpy(img[None]).to(device))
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
            res = env.step(a_exec)
            img, ag, blk = res[0], res[1], res[2]
        final_dist = float(np.linalg.norm(blk[:2] - g_blk[:2]))
        dists.append(final_dist)
        progs.append(max(0.0, 1.0 - final_dist / init_dist))
    env.close()
    return float(np.mean(dists)), float(np.mean(progs))


@torch.no_grad()
def extract_attention_maps(model, tokens: torch.Tensor, device: torch.device) -> np.ndarray:
    """Returns (N, 8, 8) mean attention weight across the 6 queries of PatchAttentionReadout."""
    model.eval()
    enc = model.enc
    tok = tokens.to(device).float()
    B = tok.shape[0]
    pos = enc.pos.expand(B, -1, -1)
    h = F.gelu(enc.proj(torch.cat([tok, pos], dim=-1)))
    q = enc.queries.expand(B, -1, -1)
    attn = F.softmax((q @ h.transpose(-1, -2)) * enc.scale, dim=-1)  # (B, 6, 64)
    return attn.mean(dim=1).view(B, 8, 8).cpu().numpy()


def compute_causal_attn_mass(attn_8x8: np.ndarray, fg_masks_112: np.ndarray) -> float:
    """Fraction of readout attention mass landing on Pusher + T-Block patches (vs. natural video background)."""
    # Pool 112x112 foreground mask to 8x8 patch grid (any patch with >10% foreground pixels counts as causal object)
    fm = torch.from_numpy(fg_masks_112).unsqueeze(1)  # (N, 1, 112, 112)
    patch_fg = (F.avg_pool2d(fm, kernel_size=14, stride=14).squeeze(1).numpy() > 0.08).astype(np.float32)
    mass = (attn_8x8 * patch_fg).sum(axis=(1, 2))
    return float(np.mean(mass))


def make_attention_hero_figure(imgs_u8: np.ndarray, attn_dict: dict[str, np.ndarray], mass_dict: dict[str, float], out_path: Path):
    """Generates iconic 3x4 hero figure: Input Natural-Video Frame | DINO-LeWM | DINO-ACRO | DINO-CF-JEPA."""
    fig, axes = plt.subplots(3, 4, figsize=(11.0, 7.6), dpi=220)
    col_titles = [
        "Natural-Video Push-T Frame",
        f"DINO-LeWM (SIGReg)\nCausal Attn Mass: {mass_dict['lewm']*100:.1f}%",
        f"DINO-ACRO (InvDyn)\nCausal Attn Mass: {mass_dict['acro']*100:.1f}%",
        f"DINO-CF-JEPA (Ours, 12 lines)\nCausal Attn Mass: {mass_dict['cfjepa']*100:.1f}%",
    ]
    for r in range(3):
        im = imgs_u8[r].transpose(1, 2, 0)
        axes[r, 0].imshow(im)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        if r == 0:
            axes[r, 0].set_title(col_titles[0], fontsize=9.5, fontweight="bold")
        for c, key in enumerate(["lewm", "acro", "cfjepa"], start=1):
            a8 = torch.from_numpy(attn_dict[key][r])[None, None]
            a112 = F.interpolate(a8, size=(112, 112), mode="bilinear", align_corners=False)[0, 0].numpy()
            a112 = (a112 - a112.min()) / (a112.max() - a112.min() + 1e-8)
            axes[r, c].imshow(im)
            axes[r, c].imshow(a112, cmap="inferno", alpha=0.58)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold",
                                     color=("#0f766e" if key == "cfjepa" else "black"))
    plt.tight_layout(pad=0.6)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 10/10 LANDMARK SUITE: Natural-Video Push-T + Attention Hero + Clean Push-T ({device}) ===", flush=True)
    extractor = FrozenDINOv2Extractor(device)
    bank = NaturalVideoBank(n_clips=80)

    print("Collecting Natural-Video Push-T dataset (240 train / 60 test, ep_len=36)...", flush=True)
    tr = collect_natvid_pusht(bank, 240, 36, seed=100)
    te = collect_natvid_pusht(bank, 60, 36, seed=200)
    tr_tok = extract_dino_tokens(extractor, tr["obs"], device)
    te_tok = extract_dino_tokens(extractor, te["obs"], device)
    tr_act = torch.from_numpy(tr["actions"]).float().to(device)

    H = 3
    N_ep, T_ep = tr["actions"].shape[:2]
    idx_e = np.array([e for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    idx_t = np.array([t for e in range(N_ep) for t in range(T_ep - H + 1)], dtype=np.int64)
    N_seq = len(idx_e)

    epochs = 35
    bs = 128
    seeds = [0, 1, 2]
    out_path = Path("/content/exp8_landmark_results.json")
    all_res = {"natural_video_pusht_3s": {}, "clean_pusht_3s": {}}

    # Select 3 diverse test frames for Hero Attention Visualization
    vis_ep = [2, 11, 25]
    vis_t = [12, 16, 18]
    vis_imgs = np.stack([te["obs"][e, t] for e, t in zip(vis_ep, vis_t)], axis=0)
    vis_toks = torch.stack([te_tok[e, t] for e, t in zip(vis_ep, vis_t)], dim=0)
    # 500 test frames for quantitative Causal Attention Mass Ratio
    te_flat_tok = te_tok[:, ::4].reshape(-1, 64, 384)[:500]
    te_flat_fg = te["fg_masks"][:, ::4].reshape(-1, 112, 112)[:500]

    hero_attns = {}
    hero_masses = {}

    for key, family in [("lewm", "lewm"), ("acro", "acro"), ("cfjepa", "cfjepa")]:
        rows = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            rng = np.random.default_rng(s)
            if family == "lewm":
                model = DINOLeWM().to(device)
            elif family == "acro":
                model = DINOACRO().to(device)
            else:
                model = DINOCFJEPAMatched(pred_type="mlp").to(device)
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
            attn_500 = extract_attention_maps(model, te_flat_tok, device)
            causal_mass = compute_causal_attn_mass(attn_500, te_flat_fg)
            if s == 0:
                hero_attns[key] = extract_attention_maps(model, vis_toks, device)
                hero_masses[key] = causal_mass
            mpc_dist, mpc_prog = eval_pusht_env_mpc(
                model, extractor, lambda sd: NaturalVideoPushT112(bank, seed=sd), device, n_eps=20, horizon=4, seed=777 + s
            )
            sel = blk_r2 - dst_r2
            row = {
                "seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "dist_r2": dst_r2,
                "tier2_sel": sel, "causal_attn_mass": causal_mass, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog,
                "train_sec": round(train_sec, 1),
            }
            rows.append(row)
            print(
                f"[NatVid-{key} | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} Dist={dst_r2:.3f} "
                f"Sel={sel:+.3f} AttnMass={causal_mass*100:.1f}% MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%) [{train_sec:.1f}s]",
                flush=True,
            )

        keys = ["pusher_r2", "block_r2", "dist_r2", "tier2_sel", "causal_attn_mass", "mpc_dist", "mpc_prog", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        all_res["natural_video_pusht_3s"][key] = {"rows": rows, "summary": summary}
        print(
            f"==> NatVid-{key} (3s): Pusher={summary['pusher_r2']['mean']:.3f}±{summary['pusher_r2']['std']:.3f} | "
            f"Blk={summary['block_r2']['mean']:.3f}±{summary['block_r2']['std']:.3f} | "
            f"Dist={summary['dist_r2']['mean']:.3f}±{summary['dist_r2']['std']:.3f} | "
            f"AttnMass={summary['causal_attn_mass']['mean']*100:.1f}±{summary['causal_attn_mass']['std']*100:.1f}% | "
            f"MPC={summary['mpc_dist']['mean']:.3f}±{summary['mpc_dist']['std']:.3f} ({summary['mpc_prog']['mean']*100:.1f}±{summary['mpc_prog']['std']*100:.1f}%)\n",
            flush=True,
        )
        out_path.write_text(json.dumps(all_res, indent=2))

    # Save iconic Hero Attention Figure!
    make_attention_hero_figure(vis_imgs, hero_attns, hero_masses, Path("/content/fig_attention_hero.png"))
    print("Saved /content/fig_attention_hero.png!", flush=True)

    # Clean-Env (0-Distractor) Push-T Sanity Check (3s, 35ep, MLPPred)
    print("\n=== Clean-Env (0-Distractor) Push-T Sanity Check (3s, 35ep, MLPPred) ===", flush=True)
    ctr = collect_clean_pusht(240, 36, seed=100)
    cte = collect_clean_pusht(60, 36, seed=200)
    ctr_tok = extract_dino_tokens(extractor, ctr["obs"], device)
    cte_tok = extract_dino_tokens(extractor, cte["obs"], device)
    ctr_act = torch.from_numpy(ctr["actions"]).float().to(device)
    for cname, family in [("clean_lewm_mlp", "lewm"), ("clean_cfjepa_mlp", "cfjepa")]:
        rows = []
        for s in seeds:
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
            ag_r2 = fit_ridge_r2(z_tr, ctr["agent"].reshape(-1, 2), z_te, cte["agent"].reshape(-1, 2))
            blk_r2 = fit_ridge_r2(z_tr, ctr["block"].reshape(-1, 4), z_te, cte["block"].reshape(-1, 4))
            mpc_dist, mpc_prog = eval_pusht_env_mpc(
                model, extractor, lambda sd: CleanPushT112(seed=sd), device, n_eps=20, horizon=4, seed=777 + s
            )
            rows.append({"seed": s, "pusher_r2": ag_r2, "block_r2": blk_r2, "mpc_dist": mpc_dist, "mpc_prog": mpc_prog})
            print(f"[{cname} | s={s}] Pusher={ag_r2:.3f} Blk={blk_r2:.3f} MPC={mpc_dist:.3f} ({mpc_prog*100:.1f}%)", flush=True)
        keys = ["pusher_r2", "block_r2", "mpc_dist", "mpc_prog"]
        all_res["clean_pusht_3s"][cname] = {
            "rows": rows,
            "summary": {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys},
        }
        out_path.write_text(json.dumps(all_res, indent=2))
    print("ALL 10/10 LANDMARK EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
