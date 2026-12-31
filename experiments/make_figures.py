"""Generate publication-grade figures for Paper #2 (CF-JEPA) directly from verified JSONs."""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


def make_fig1_theory_and_ablation():
    lg = json.loads((DIR / "lg_theory_verification.json").read_text())
    hk = json.loads((DIR / "exp4_ablations_hk.json").read_text())["rows"]
    sw_base = json.loads((ROOT / "colab_benchmarks/swimmer_t2_colab_results/swimmer_tier2_hazard_results.json").read_text())["summary"]
    sw_5s = json.loads((DIR / "exp7_swimmer_fairness_5seed.json").read_text())
    sw_acro = sw_5s["acro_cayley_5s"]["summary"]
    sw_cf = sw_5s["cfjepa_cayley_5s"]["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.4), dpi=200)

    # Panel A: Linear-Gaussian Theory Verification
    ax = axes[0]
    labels = ["Tier-1\n(Controllable $c$)", "Tier-2\n(Hazard $e$)", "Distractor\n(Slow $d$)"]
    x = np.arange(3)
    w = 0.34
    lewm_vals = [lg["LeWM"]["c_r2"], lg["LeWM"]["e_r2"], lg["LeWM"]["d_r2"]]
    cf_vals = [lg["CF-JEPA"]["c_r2"], lg["CF-JEPA"]["e_r2"], lg["CF-JEPA"]["d_r2"]]
    ax.bar(x - w/2, lewm_vals, w, label="LeWM (SIGReg+MSE)", color="#d95f02", alpha=0.88)
    ax.bar(x + w/2, cf_vals, w, label="ACE-JEPA (Ours)", color="#1f77b4", alpha=0.92)
    for i, (v1, v2) in enumerate(zip(lewm_vals, cf_vals)):
        ax.text(i - w/2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w/2, v2 + 0.02, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("Linear Probe $R^2$")
    ax.set_title("A. Linear-Gaussian MDP (Theorem 1)")
    ax.legend(loc="upper center", ncol=2, framealpha=0.92, fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Horizon H Phase Transition (K=63)
    ax = axes[1]
    h_rows = [r for r in hk if r["K"] == 63]
    hs = [r["H"] for r in h_rows]
    ax.plot(hs, [r["haz_r2"] for r in h_rows], "o-", lw=2, color="#1f77b4", label="Hazard $R^2$ (Tier-2)")
    ax.plot(hs, [r["dist_r2"] for r in h_rows], "s--", lw=2, color="#d95f02", label="Distractor $R^2$ (↓)")
    ax.plot(hs, [r["mpc_pct"]/100.0 for r in h_rows], "^-", lw=2.2, color="#2ca02c", label="MPC Success (0–1)")
    ax.set_xticks(hs)
    ax.set_xlabel("Counterfactual Rollout Horizon $H$")
    ax.set_ylim(-0.05, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("B. Horizon $H$ Phase Transition ($K{=}63$)")
    ax.legend(loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel C: 3D MuJoCo Tier-2 Swimmer (5-Seed Matched Cayley)
    ax = axes[2]
    m_names = ["LeWM", "Flow-\nLeWM", "ACRO\n(5s)", "ACE-JEPA\n(5s, Ours)"]
    x3 = np.arange(4)
    w3 = 0.26
    haz_m = [sw_base["LeWM"]["hazard_r2"]["mean"], sw_base["Flow-LeWM"]["hazard_r2"]["mean"], sw_acro["hazard_r2"]["mean"], sw_cf["hazard_r2"]["mean"]]
    haz_s = [sw_base["LeWM"]["hazard_r2"]["std"], sw_base["Flow-LeWM"]["hazard_r2"]["std"], sw_acro["hazard_r2"]["std"], sw_cf["hazard_r2"]["std"]]
    jnt_m = [sw_base["LeWM"]["joint_r2"]["mean"], sw_base["Flow-LeWM"]["joint_r2"]["mean"], sw_acro["joint_r2"]["mean"], sw_cf["joint_r2"]["mean"]]
    jnt_s = [sw_base["LeWM"]["joint_r2"]["std"], sw_base["Flow-LeWM"]["joint_r2"]["std"], sw_acro["joint_r2"]["std"], sw_cf["joint_r2"]["std"]]
    mpc_m = [sw_base["LeWM"]["mpc_err"]["mean"], sw_base["Flow-LeWM"]["mpc_err"]["mean"], sw_acro["mpc_err"]["mean"], sw_cf["mpc_err"]["mean"]]
    mpc_s = [sw_base["LeWM"]["mpc_err"]["std"], sw_base["Flow-LeWM"]["mpc_err"]["std"], sw_acro["mpc_err"]["std"], sw_cf["mpc_err"]["std"]]

    ax.bar(x3 - w3, jnt_m, w3, yerr=jnt_s, capsize=2, label="3D Joint $R^2$ (↑)", color="#1b9e77", alpha=0.88)
    ax.bar(x3, haz_m, w3, yerr=haz_s, capsize=2, label="3D Hazard $R^2$ (↑)", color="#1f77b4", alpha=0.92)
    ax.bar(x3 + w3, [v/2.0 for v in mpc_m], w3, yerr=[v/2.0 for v in mpc_s], capsize=2, label="MPC Err / 2 (↓)", color="#c0392b", alpha=0.82)
    ax.set_xticks(x3)
    ax.set_xticklabels(m_names)
    ax.set_ylim(0, 1.32)
    ax.set_title("C. 3D MuJoCo Swimmer + 3D Hazard (5s)")
    ax.legend(loc="upper center", ncol=2, framealpha=0.92, fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = DIR / "fig1_theory_and_3d.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


def make_fig2_dinov2_pusht():
    dp = json.loads((ROOT / "colab_benchmarks/dinov2_pusht_colab_results/dinov2_pusht_results.json").read_text())["summary"]
    cf = json.loads((DIR / "exp3_dinov2_pusht_cfjepa_3seed.json").read_text())["summary"]

    names = ["DINO-\nLeWM", "DINO-Flow\nLeWM", "DINO-\nACRO", "DINO-CF-JEPA\n(Ours)"]
    x = np.arange(4)

    p_m = [dp["DINO-LeWM"]["pusher_r2"]["mean"], dp["DINO-Flow-LeWM"]["pusher_r2"]["mean"], dp["DINO-ACRO"]["pusher_r2"]["mean"], cf["pusher_r2"]["mean"]]
    p_s = [dp["DINO-LeWM"]["pusher_r2"]["std"], dp["DINO-Flow-LeWM"]["pusher_r2"]["std"], dp["DINO-ACRO"]["pusher_r2"]["std"], cf["pusher_r2"]["std"]]
    d_m = [dp["DINO-LeWM"]["dist_r2"]["mean"], dp["DINO-Flow-LeWM"]["dist_r2"]["mean"], dp["DINO-ACRO"]["dist_r2"]["mean"], cf["dist_r2"]["mean"]]
    d_s = [dp["DINO-LeWM"]["dist_r2"]["std"], dp["DINO-Flow-LeWM"]["dist_r2"]["std"], dp["DINO-ACRO"]["dist_r2"]["std"], cf["dist_r2"]["std"]]
    m_m = [dp["DINO-LeWM"]["mpc_dist"]["mean"], dp["DINO-Flow-LeWM"]["mpc_dist"]["mean"], dp["DINO-ACRO"]["mpc_dist"]["mean"], cf["mpc_dist"]["mean"]]
    m_s = [dp["DINO-LeWM"]["mpc_dist"]["std"], dp["DINO-Flow-LeWM"]["mpc_dist"]["std"], dp["DINO-ACRO"]["mpc_dist"]["std"], cf["mpc_dist"]["std"]]
    pr_m = [dp["DINO-LeWM"]["mpc_prog"]["mean"]*100, dp["DINO-Flow-LeWM"]["mpc_prog"]["mean"]*100, dp["DINO-ACRO"]["mpc_prog"]["mean"]*100, cf["mpc_prog"]["mean"]*100]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), dpi=200)

    # Panel A: Pusher vs Distractor R^2
    ax = axes[0]
    w = 0.34
    ax.bar(x - w/2, p_m, w, yerr=p_s, capsize=3, label="Pusher $R^2$ (↑)", color="#1f77b4", alpha=0.92)
    ax.bar(x + w/2, d_m, w, yerr=d_s, capsize=3, label="Distractor $R^2$ (↓)", color="#d95f02", alpha=0.88)
    for i, (vp, vd) in enumerate(zip(p_m, d_m)):
        ax.text(i - w/2, vp + p_s[i] + 0.02, f"{vp:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(i + w/2, vd + d_s[i] + 0.02, f"{vd:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Linear Probe $R^2$")
    ax.set_title("A. Pretrained DINOv2-Small Push-T Representations (3s)")
    ax.legend(loc="upper center", ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Closed-Loop Visual Push-T MPC
    ax = axes[1]
    colors = ["#95a5a6", "#95a5a6", "#7570b3", "#1f77b4"]
    ax.bar(x, m_m, 0.52, yerr=m_s, capsize=3, color=colors, alpha=0.92)
    ax.axhline(dp["random_mpc_dist"], color="#c0392b", ls="--", lw=1.3, label=f"Random Policy ({dp['random_mpc_dist']:.3f})")
    for i, (vm, vpr) in enumerate(zip(m_m, pr_m)):
        ax.text(i, vm + m_s[i] + 0.005, f"{vm:.3f}\n({vpr:.1f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if i == 3 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 0.21)
    ax.set_ylabel("Final T-Block Dist. to Goal (↓)")
    ax.set_title("B. Closed-Loop Visual Push-T MPC (Lower = Better)")
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = DIR / "fig2_dinov2_pusht.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1_theory_and_ablation()
    make_fig2_dinov2_pusht()
