"""
paper2/exp13b_droid_clean_eval.py
=================================
Fast (~2 min on M5 MPS) Real-World DROID (lerobot/droid_100, ALL 100 episodes, stride=5 for crisp
visible Franka arm motion!) evaluating 100% camera-consistent metrics:
  1. Held-out future-segment 7-DoF Arm Pose R^2 (train on first 75% of each episode, probe on last 25%)
  2. Cross-episode Gripper State R^2 (unseen real-world labs/kitchens)
  3. 1-of-32 Multi-Step Counterfactual Action-Ranking Top-1 Accuracy (stride=5, H=3)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from exp13_real_robot_droid_colab import (
    FrozenDINOv2Extractor,
    RealRobotModel,
    eval_counterfactual_ranking,
    extract_episode_tokens,
    fit_ridge_r2,
    load_real_droid_episodes,
)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== Real-World DROID (100 eps, stride=5, {device}) ===", flush=True)
    ds_name, ep_list = load_real_droid_episodes(max_episodes=100, stride=5, img_size=112)

    # Split each episode temporally: first 75% train, last 25% test (camera-consistent!)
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
    print(f"Episodes={len(tr_eps)}, act_dim={act_dim}, tr_frames={sum(len(e['obs']) for e in tr_eps)}, te_frames={sum(len(e['obs']) for e in te_eps)}", flush=True)

    extractor = FrozenDINOv2Extractor(device)
    tr_toks = extract_episode_tokens(extractor, tr_eps, device)
    te_toks = extract_episode_tokens(extractor, te_eps, device)

    H = 3
    pairs = [(ei, t) for ei, ac in enumerate(tr_acts) for t in range(len(ac) - H)]
    s_tr = np.concatenate([e["state"] for e in tr_eps], axis=0)
    s_te = np.concatenate([e["state"] for e in te_eps], axis=0)

    out_path = Path(__file__).resolve().parent / "exp13b_droid_clean.json"
    res = {"dataset": ds_name, "n_eps": len(tr_eps), "stride": 5, "models": {}}

    for family, label in [("lewm", "DINO-LeWM"), ("acro", "DINO-ACRO"), ("action_nce", "DINO-Action-NCE+IB"), ("ace_jepa", "DINO-ACE-JEPA")]:
        rows = []
        for s in [0, 1, 2]:
            torch.manual_seed(s); np.random.seed(s); rng = np.random.default_rng(s)
            model = RealRobotModel(family, act_dim=act_dim, d_z=32, horizon=H, n_neg=63).to(device)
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
            rank_top1 = eval_counterfactual_ranking(model, te_toks, te_acts, device, H=H)
            row = {"seed": s, "arm_r2": arm_r2, "grip_r2": grip_r2, "full_r2": full_r2, "rank_top1": rank_top1, "train_sec": round(tsec, 1)}
            rows.append(row)
            print(f"[DROID-t | {label} | s={s}] Arm={arm_r2:.3f} Grip={grip_r2:.3f} Full={full_r2:.3f} CF-Rank@1={rank_top1*100:.1f}% [{tsec:.1f}s]", flush=True)

        keys = ["arm_r2", "grip_r2", "full_r2", "rank_top1", "train_sec"]
        summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))} for k in keys}
        res["models"][family] = {"rows": rows, "summary": summary}
        out_path.write_text(json.dumps(res, indent=2))
        print(
            f"==> DROID-t {label} (3s): Arm={summary['arm_r2']['mean']:.3f}±{summary['arm_r2']['std']:.3f} | "
            f"Grip={summary['grip_r2']['mean']:.3f}±{summary['grip_r2']['std']:.3f} | "
            f"Full={summary['full_r2']['mean']:.3f}±{summary['full_r2']['std']:.3f} | "
            f"CF-Rank@1={summary['rank_top1']['mean']*100:.1f}±{summary['rank_top1']['std']*100:.1f}%\n",
            flush=True,
        )
    print("DROID TEMPORAL-SPLIT EVALUATION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
