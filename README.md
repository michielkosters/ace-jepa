# ACE-JEPA: Resolving the Predictability–Controllability Dilemma via Action-Counterfactual Energy World Modeling

[![Project Page](https://img.shields.io/badge/Project%20Page-Live%20Demos-00bfa5.svg)](https://michielkosters.github.io/jepa/)
[![CI](https://github.com/michielkosters/ace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/ace-jepa/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](ace_jepa/loss.py)

<p align="center">
  <a href="paper/ace_jepa_clear.mp4">
    <img src="paper/ace_jepa_demo.gif" width="90%" alt="Live 3D ACE-JEPA vs LeWorldModel Demo (Click for HD MP4)" />
  </a>
  <br />
  <em>Live 3D closed-loop visual MPC on OGBench-Cube + DAVIS-2017 dynamic videos (<a href="paper/ace_jepa_clear.mp4">click for 1280×720 HD MP4</a>).</em>
</p>

<p align="center">
  <img src="paper/fig_attention_hero.png" width="95%" alt="Emergent Causal Object Attention on Natural-Video Push-T" />
</p>

**ACE-JEPA (Action-Counterfactual Energy JEPA)** is a minimal, **compact (~20-line) drop-in objective** for Joint-Embedding Predictive Architectures (JEPAs) that resolves the **Predictability–Controllability Dilemma** using **one encoder**, **one unbiased forward world model**, and **two loss terms**—with **zero pixel decoders, zero object slots, zero auxiliary inverse-dynamics heads, and zero EMA**.

---

## The Predictability–Controllability Dilemma

1. **Forward-Predictive JEPAs (`LeWorldModel`, `Flow-JEPA`) suffer the *Predictability Shortcut*:** Marginal regularizers (`SIGReg`) prevent dimensional collapse, yet still let the encoder fill its full rank with slow distractors—even atop frozen `DINOv2` ViTs (`7.3%` causal attention mass on Natural-Video `Push-T`, random `3.1%` counterfactual ranking on real-world `DROID`).
2. **Inverse-Dynamics Methods (`ACRO`, `Action-NCE`) suffer *Controllability Blindness*:** Separate inverse-dynamics heads recover controllable agents (Tier 1) in simple scenes, yet discard causally coupled exogenous hazards (Tier 2) and degrade under rich photographic clutter.
3. **Pixel-Reconstruction Models (`Iso-Dream`, `TIA`) suffer *Pixel-Area Bias*:** Pixel decoders spend capacity on high-area background distractors (`0.993` distractor $R^2$ on the Hazard Arena) and cannot operate natively on frozen ViT patch tokens.

## Why It Works (Theory & The Two Geometric Traps)

- **Exact Per-Sample Distractor Cancellation (Theorem 1):** Because acausal distractors ignore action interventions, the forward predictor's distractor prediction is identical across true and counterfactual actions—so distractor error cancels *identically per sample* in the counterfactual InfoNCE logit difference, even under non-Gaussian contact dynamics.
- **Tier-1 + Tier-2 Causal Completeness (Theorem 1):** Unlike separate inverse-dynamics heads (`ACRO`, `Action-NCE`) that discard uncontrollable hazards, routing action contrast directly through the forward predictor preserves both controllable states (Tier 1) and exogenous hazards/objects that causally perturb the agent (Tier 2).
- **Resolving Two Geometric Traps (Proposition 1):** Naive forward-energy InfoNCE fails due to **(1) a cold-start absorbing attractor at $z \equiv 0$** and **(2) quadratic norm cancellation** causing unbounded encoder overshoot. A single smooth scale-free self-gate $g(t) = \sigma(20(0.90 - \mathcal{L}_{\mathrm{CF}}/\ln(1+K)))$ plus positive anchor eliminates both—validated directly by ablations on the 32×32 Hazard Arena:

| Ablation (3-Seed Hazard Arena, 30 ep) | Distractor $R^2$ ($\downarrow$) | Tier-2 Hazard $R^2$ ($\uparrow$) | Closed-Loop MPC ($\uparrow$) |
| --- | :---: | :---: | :---: |
| **`ACE-JEPA` (Full, Smooth Gate)** | `0.082 ± 0.027` | **`0.547 ± 0.121`** | **`100.0 ± 0.0%`** |
| `w/o Self-Gating` (Trap 1: $z \equiv 0$ collapse) | `0.878 ± 0.038` | `0.270 ± 0.325` | `2.7 ± 3.1%` |
| `w/o Positive Anchor` (Trap 2: norm overshoot) | `0.082 ± 0.023` | `0.492 ± 0.040` | `60.7 ± 35.8%` |
| `w/o Gaussian IB` ($\beta = 0$: `3.06×` leakage vs. Smooth Gate, `4.25×` vs. `exp5` baseline `0.059`) | `0.251 ± 0.025` | `0.578 ± 0.096` | `99.3 ± 1.2%` |

## The Compact Drop-In Objective

ACE-JEPA trains an unbiased forward predictor $P_\phi$ on detached latents while training the encoder $E_\theta$ via **Counterfactual Action-Contrastive InfoNCE** routed directly through the frozen Euclidean energy of $P_\phi$, paired with a smooth scale-free self-gated positive anchor and minimal-rate Gaussian bottleneck:

```python
# ACE-JEPA: ONE encoder, ONE forward predictor, TWO loss terms (see ace_jepa/loss.py)
z_seq   = enc(x_seq.flatten(0, 1)).reshape(B, H + 1, D)
z_tilde = z_seq + sigma * torch.randn_like(z_seq)          # Gaussian IB channel

# 1. Unbiased forward world model on detached latents
z_hat, loss_pred = z_tilde[:, 0].detach(), 0.0
for k in range(H):
    z_hat = pred(z_hat, a_seq[:, k])
    loss_pred += (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean() / H

# 2. Counterfactual Action-Contrastive InfoNCE through frozen predictor weights
with freeze_params(pred):
    offset = torch.randint(1, B, (B, K), device=a_seq.device)
    neg    = a_seq[(torch.arange(B, device=a_seq.device)[:, None] + offset) % B]
    a_all  = torch.cat([a_seq.unsqueeze(1), neg], dim=1)
    z_r, loss_cf, loss_anc = z_tilde[:, 0:1].expand(B, 1 + K, D), 0.0, 0.0
    tgt = torch.zeros(B, dtype=torch.long, device=a_seq.device)
    for k in range(H):
        z_r = pred(z_r.reshape(B * (1 + K), D), a_all[:, :, k].reshape(B * (1 + K), -1)).reshape(B, 1 + K, D)
        err = -(z_r - z_tilde[:, k + 1 : k + 2]).pow(2).sum(-1) / tau
        loss_cf  += F.cross_entropy(err, tgt) / H
        loss_anc += (z_r[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean() / H

# Scale-free smooth self-gating (attenuates z=0 cold-start trap; works down to K=7)
g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
loss_enc = loss_cf + (lam_anc * g) * loss_anc + (beta * g) * z_seq[:, 0].pow(2).sum(-1).mean()
loss = loss_pred + loss_enc
```

### Install & Drop-In Usage

```bash
pip install git+https://github.com/michielkosters/ace-jepa.git
# Or for local development + tests:
git clone https://github.com/michielkosters/ace-jepa.git && cd ace-jepa && pip install -e ".[dev]"
```

```python
from ace_jepa import ace_jepa_loss

# Automatically applies the scale-invariant (tau/D, beta*D) scaling law
loss, metrics = ace_jepa_loss(enc, pred, x_seq, a_seq, n_neg=63)
loss.backward()
```

---

## Headline Results (All 8 Regimes, Verified Raw JSONs in `results/`)

| Benchmark Regime | `LeWM` (SIGReg) | `ACRO` (InvDyn) | `Action-NCE + IB` | **`ACE-JEPA` (Ours)** |
| --- | :---: | :---: | :---: | :---: |
| **Linear-Gaussian MDP** (`c / e / d` $R^2$) | `0.27 / 0.74 / 1.00` | — | — | **`1.000 / 1.000 / 0.000`** |
| **Hazard Arena** (Tier-2 Sel. / MPC) | `-1.004 / 14.7%` | `+0.133 / 100.0%` | `+0.252 / 99.3%` | **`+0.465 / 100.0%`** |
| **3D MuJoCo `Swimmer-v5` + Hazard** (5s Cayley, Haz. $R^2$ / MPC) | `0.021 / 1.448` | `0.179 / 1.189` | — | **`0.418 / 1.100`** ($p=0.0044$) |
| **`Push-T` `224×224` Clean** (Pusher / T-Block / MPC Prog.) | `0.797 / 0.677 / 18.5%` | — | — | **`0.996 / 0.660 / 48.7%`** (**`2.63×`**) |
| **`Push-T` `224×224` Natural-Video** (Pusher / T-Block / MPC Prog.) | `0.027 / -0.128 / 16.4%` | `0.073 / -0.012 / 17.1%` | `0.231 / 0.085 / 20.0%` | **`0.961 / 0.355 / 41.3%`** (**`4.16×`** T2) |
| **Official `OGBench-Cube` Clean** (3D EE / Cube / EE MPC) | `0.405 / 0.235 / 32.5%` | — | `0.766 / 0.463 / 87.3%` | **`0.754 / 0.423 / 84.5%`** (**`2.60×`** LeWM) |
| **Official `OGBench-Cube` + DAVIS-2017** (3D Causal Mass / EE MPC) | `25.7% / 21.4%` | `26.7% / 28.4%` | `39.5% / 70.1%` | **`46.1%` (best) / `60.6%`** (**`2.83×`** LeWM) |
| **Official Real-World `DROID` `224×224`** (6-DoF Arm / Full / Rank@1) | `0.166 / 0.147 / 3.1%` | — | `0.284 / 0.258 / 12.0%` | **`0.422 / 0.374 / 12.0%`** (**`2.54×`** LeWM) |

*Legend: `Sel.` = Tier-2 Causal Selectivity ($R^2_{\mathrm{haz}} - R^2_{\mathrm{dist}}$); `T2` = Tier-2 T-block $R^2$; `5s Cayley` = 5-seed matched contractive Cayley predictor; `Rank@1` = 1-of-32 multi-step counterfactual action ranking (chance = `3.1%`); `—` = not evaluated in that regime.*

> **Honest Trade-Offs & Scope:** Consistent with Theorem 1, on **pure Tier-1** regimes (`OGBench-Cube` Clean `84.5%` vs. `87.3%` and DAVIS `60.6%` vs. `70.1%`, `HalfCheetah` parity), separate-head `Action-NCE+IB` matches or slightly edges `ACE-JEPA`, and `DROID` $224{\times}224$ `Rank@1` ties at `12.0%`. `ACE-JEPA` removes all auxiliary inverse-dynamics networks, achieves the highest 3D causal attention mass (`46.1%`), beats `LeWM` by `2.5–2.8×` across the board, and dominates `Action-NCE+IB` by `1.5–4.2×` whenever **Tier-2 hazards or cluttered contact** govern the task (`Hazard Arena`, `3D Swimmer`, `224×224` Natural-Video `Push-T`, and `DROID` 6-DoF arm pose). All experiments use compact datasets and frozen `DINOv2-Small` / scratch CNN backbones on single-GPU hardware (Apple Silicon MPS / Colab T4).

<p align="center">
  <img src="paper/fig_ogbench_attention.png" width="95%" alt="3D Emergent Causal Attention on OGBench-Cube + DAVIS-2017" />
</p>

---

## Repository Structure

```text
ace-jepa/
├── ace_jepa/           # Standalone compact drop-in PyTorch package (loss.py)
├── examples/           # 40-line minimal runnable example using ace_jepa_loss
├── tests/              # Pytest unit test suite (gradient routing, edge cases, scaling)
├── paper/              # Full 17-page manuscript (main.pdf, main.tex, preprint.sty, figures)
├── experiments/        # Reproducible benchmark scripts + Table-to-JSON map (experiments/README.md)
└── results/            # Complete raw multi-seed JSON logs backing every table in the paper
```

## Quickstart & Reproducibility

```bash
# 1. Install package + run unit tests and 3-second Linear-Gaussian verification
pip install -e ".[dev]"
pytest -v
python examples/minimal_train.py

# 2. Install full experiment dependencies (see experiments/README.md for OGBench-Cube)
pip install -e ".[experiments]"

# 3. Real-World DROID 224x224 scaling (lerobot/droid_100, ~3 min on Apple Silicon MPS / GPU)
python experiments/exp14_droid_scaling_224_mps.py

# 4. 224x224 Clean + Natural-Video Push-T closed-loop visual MPC (GPU)
python experiments/exp15_pusht_224_colab.py

# 5. Official OGBench-Cube (Clean + DAVIS-2017 3D manipulation, ~10 min on MPS / GPU)
#    Requires: pip install --no-deps ogbench dm-control && pip install dm-env dm-tree pyopengl glfw absl-py lxml pyparsing scipy protobuf
python experiments/exp16_ogbench_cube_mps.py
```

See [experiments/README.md](experiments/README.md) for the complete Paper Table / Figure $\to$ Script $\to$ JSON mapping.

## Related Work in This Series

- **Overview Hub & Live 30-FPS Project Page:** [michielkosters/jepa](https://github.com/michielkosters/jepa) · [michielkosters.github.io/jepa](https://michielkosters.github.io/jepa)
- **Paper 1 (Fully Observable MDPs — Tier 1 + Tier 2):** **ACE-JEPA** *(this repository)* — *Resolving the Predictability–Controllability Dilemma via Action-Counterfactual Energy World Modeling*.
- **Paper 2 (Partially Observable POMDPs — Tier 1 + Tier 2 + Tier 3):** [BACE-JEPA](https://github.com/michielkosters/bace-jepa) — *Resolving the History–Leakage Dilemma via Asymmetric Belief–Observation Counterfactual Energy*.

## Citation

```bibtex
@misc{kosters2026acejepa,
  author = {Kosters, Michiel},
  title  = {ACE-JEPA: Resolving the Predictability--Controllability Dilemma via Action-Counterfactual Energy World Modeling},
  year   = {2026},
  url    = {https://github.com/michielkosters/ace-jepa}
}
```

## AI Assistance Disclosure

This research workflow—including literature synthesis, theoretical derivation, experimental implementation, adversarial refereeing, and manuscript drafting—was conducted with the assistance of **Gemini Neon**. All empirical results were executed and verified directly on local Apple Silicon (MPS) and Google Colab Tesla T4 GPU hardware.
