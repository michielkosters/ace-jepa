# ACE-JEPA: Resolving the Predictability–Controllability Dilemma via Action-Counterfactual Energy World Modeling

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](ace_jepa/loss.py)

<p align="center">
  <img src="paper/fig_attention_hero.png" width="95%" alt="Emergent Causal Object Attention on Natural-Video Push-T" />
</p>

**ACE-JEPA (Action-Counterfactual Energy JEPA)** is a minimal, **12-line drop-in objective** for Joint-Embedding Predictive Architectures (JEPAs) that resolves the **Predictability–Controllability Dilemma** using **one encoder**, **one unbiased forward world model**, and **two loss terms**—with **zero pixel decoders, zero object slots, zero auxiliary inverse-dynamics heads, and zero EMA**.

---

## The Predictability–Controllability Dilemma

1. **Forward-Predictive JEPAs (`LeWorldModel`, `Flow-JEPA`) suffer the *Predictability Shortcut*:** Marginal regularizers (`SIGReg`) prevent dimensional collapse, yet still let the encoder fill its full rank with slow distractors—even atop frozen `DINOv2` ViTs (`7.3%` causal attention mass on Natural-Video `Push-T`, random `3.1%` counterfactual ranking on real-world `DROID`).
2. **Inverse-Dynamics Methods (`ACRO`, `Action-NCE`) suffer *Controllability Blindness*:** Separate inverse-dynamics heads recover controllable agents (Tier 1) in simple scenes, yet discard causally coupled exogenous hazards (Tier 2) and degrade under rich photographic clutter.
3. **Pixel-Reconstruction Models (`Iso-Dream`, `TIA`) suffer *Pixel-Area Bias*:** Pixel decoders spend capacity on high-area background distractors (`0.993` distractor $R^2$ on the Hazard Arena) and cannot operate natively on frozen ViT patch tokens.

## The 12-Line Drop-In Objective

ACE-JEPA trains an unbiased forward predictor $P_\phi$ on detached latents while training the encoder $E_\theta$ via **Counterfactual Action-Contrastive InfoNCE routed directly through $P_\phi$'s own Euclidean energy**, paired with a smooth scale-free self-gated positive anchor and minimal-rate Gaussian bottleneck:

```python
# ACE-JEPA: ONE encoder, ONE forward predictor, TWO loss terms (see ace_jepa/loss.py)
z_seq   = enc(x_seq.flatten(0, 1)).view(B, H + 1, D)
z_tilde = z_seq + sigma * torch.randn_like(z_seq)          # Gaussian IB channel

# 1. Unbiased forward world model on detached latents
z_hat, loss_pred = z_tilde[:, 0].detach(), 0.0
for k in range(H):
    z_hat = pred(z_hat, a_seq[:, k])
    loss_pred += (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean() / H

# 2. Counterfactual Action-Contrastive InfoNCE through frozen predictor weights
with freeze_params(pred):
    neg   = a_seq[torch.randint(0, B, (B, K), device=a_seq.device)]
    a_all = torch.cat([a_seq.unsqueeze(1), neg], dim=1)
    z_r, loss_cf, loss_anc = z_tilde[:, 0:1].expand(B, 1 + K, D), 0.0, 0.0
    tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
    for k in range(H):
        z_r = pred(z_r.flatten(0, 1), a_all[:, :, k].flatten(0, 1)).view(B, 1 + K, D)
        err = -(z_r - z_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau
        loss_cf  += F.cross_entropy(err, tgt) / H
        loss_anc += (z_r[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean() / H

# Scale-free smooth self-gating (attenuates z=0 cold-start trap; works down to K=7)
g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
loss_enc = loss_cf + (lam_anc * g) * loss_anc + (beta * g) * z_seq[:, 0].pow(2).sum(-1).mean()
```

Or import directly:

```python
from ace_jepa import ace_jepa_loss

loss, metrics = ace_jepa_loss(enc, pred, x_seq, a_seq, n_neg=63)
```

---

## Headline Results (All 8 Regimes, Verified Raw JSONs in `results/`)

| Benchmark Regime | `LeWM` (SIGReg) | `ACRO` (InvDyn) | `Action-NCE + IB` | **`ACE-JEPA` (12 Lines, Ours)** |
| --- | :---: | :---: | :---: | :---: |
| **Linear-Gaussian MDP** (`c / e / d` $R^2$) | `0.27 / 0.74 / 1.00` | — | — | **`1.000 / 1.000 / 0.000`** |
| **Hazard Arena** (Tier-2 Sel. / MPC) | `-1.004 / 14.7%` | `+0.133 / 100.0%` | `+0.252 / 99.3%` | **`+0.465 / 100.0%`** |
| **3D MuJoCo `Swimmer-v5` + Hazard** (5s Cayley, Haz. $R^2$ / MPC) | `0.021 / 1.448` | `0.179 / 1.189` | — | **`0.418 / 1.100`** ($p=0.0044$) |
| **`Push-T` `224×224` Clean** (Pusher / T-Block / MPC Prog.) | `0.797 / 0.677 / 18.5%` | — | — | **`0.996 / 0.660 / 48.7%`** (**`2.63×`**) |
| **`Push-T` `224×224` Natural-Video** (Pusher / T-Block / MPC Prog.) | `0.027 / -0.128 / 16.4%` | `0.073 / -0.012 / 17.1%` | `0.231 / 0.085 / 20.0%` | **`0.961 / 0.355 / 41.3%`** (**`4.16×`** T2) |
| **Official `OGBench-Cube` Clean** (3D EE / Cube / MPC Prog.) | `0.405 / 0.235 / 32.5%` | — | `0.766 / 0.463 / 87.3%` | **`0.754 / 0.423 / 84.5%`** (**`2.60×`** LeWM) |
| **Official `OGBench-Cube` + DAVIS-2017** (3D Causal Mass / MPC) | `25.7% / 21.4%` | `26.7% / 28.4%` | `39.5% / 70.1%` | **`46.1%` (best) / `60.6%`** (**`2.83×`** LeWM) |
| **Official Real-World `DROID` `224×224`** (6-DoF Arm / Full / Rank@1) | `0.166 / 0.147 / 3.1%` | — | `0.284 / 0.258 / 12.0%` | **`0.422 / 0.374 / 12.0%`** (**`2.54×`** LeWM) |

<p align="center">
  <img src="paper/fig_ogbench_attention.png" width="95%" alt="3D Emergent Causal Attention on OGBench-Cube + DAVIS-2017" />
</p>

---

## Repository Structure

```text
ace-jepa/
├── ace_jepa/           # Standalone 12-line drop-in PyTorch implementation (loss.py)
├── paper/              # Full 17-page manuscript (main.pdf, main.tex, preprint.sty, figures)
├── experiments/        # Reproducible experiment scripts (Linear-Gaussian, Hazard, Swimmer, Push-T 112/224, OGBench-Cube, DAVIS, DROID)
└── results/            # Complete raw multi-seed JSON logs backing every table in the paper
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Exact Linear-Gaussian theory verification (5 seconds on CPU/MPS/GPU)
python experiments/verify_cfjepa_theory.py

# 2. Official OGBench-Cube (Clean + DAVIS-2017 3D manipulation, ~10 min on Apple Silicon MPS / GPU)
python experiments/exp16_ogbench_cube_mps.py

# 3. Real-World DROID 224x224 scaling (lerobot/droid_100, ~3 min on Apple Silicon MPS / GPU)
python experiments/exp14_droid_scaling_224_mps.py

# 4. 224x224 Clean + Natural-Video Push-T closed-loop visual MPC (Colab T4 / GPU)
python experiments/exp15_pusht_224_colab.py
```

## Citation

```bibtex
@misc{acejepa2026,
  title  = {ACE-JEPA: Resolving the Predictability--Controllability Dilemma via Action-Counterfactual Energy World Modeling},
  year   = {2026},
  note   = {Working research manuscript, \url{https://github.com/michielkosters/ace-jepa}}
}
```

## AI Assistance Disclosure

This research workflow—including literature synthesis, theoretical derivation, experimental implementation, adversarial refereeing, and manuscript drafting—was conducted with the assistance of **Gemini Neon**. All empirical results were executed and verified directly on local Apple Silicon (MPS) and Google Colab Tesla T4 GPU hardware.
