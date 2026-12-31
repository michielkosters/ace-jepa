# Paper Table & Figure Reproducibility Map

Every number reported in `paper/main.pdf` maps directly to a script in `experiments/` and its raw multi-seed JSON log in `results/`:

| Paper Section / Table / Figure | Experiment Script | Raw JSON Log |
| --- | --- | --- |
| **Sec. 4.1 / Fig. 3A** (Linear-Gaussian MDP) | `verify_cfjepa_theory.py` (or `examples/minimal_train.py`) | `results/lg_theory_verification.json` |
| **Sec. 4.1 / Fig. 3B** (Horizon $H$ & Negatives $K$ Sweep) | `exp4_ablations_hk.py` | `results/exp4_ablations_hk.json` |
| **Sec. 4.2 / Table 2** (32×32 Hazard Arena Baselines + Iso-Dream) | `exp1_hazard_cfjepa.py`, `exp1_isodream_3seed.py`, `exp5_component_ablations.py`, `exp11_gate_sensitivity_mps.py` | `results/exp5_component_ablations.json`, `results/exp1_isodream_3seed.json`, `results/exp11_gate_sensitivity.json` |
| **Sec. 4.2 / Table 3** (Ablations, Smooth Gate, 95% Offline Stress) | `exp5_component_ablations.py`, `exp11_gate_sensitivity_mps.py`, `exp9_offline_bias_stress.py` | `results/exp5_component_ablations.json`, `results/exp11_gate_sensitivity.json`, `results/exp9_offline_bias_stress.json` |
| **Sec. 4.3 / Table 4 / Fig. 3C** (5-Seed 2×2 3D MuJoCo Swimmer) | `exp7_colab_swimmer_fairness_5seed.py` | `results/exp7_swimmer_fairness_5seed.json` |
| **Sec. 4.4 / Table 5** (5-Seed 2×2 Canvas & Clean `Push-T`) | `exp6_colab_pusht_fairness_5seed.py`, `exp8_landmark_suite_colab.py`, `exp10_review2_killer_colab.py` | `results/exp6_pusht_fairness_5seed.json`, `results/exp8_landmark_results.json`, `results/exp10_review2_killer.json` |
| **Sec. 4.4 / Table 6 / Fig. 1** (Natural-Video & 224×224 `Push-T`) | `exp8_landmark_suite_colab.py`, `exp10_review2_killer_colab.py`, `exp15_pusht_224_colab.py` | `results/exp8_landmark_results.json`, `results/exp10_review2_killer.json`, `results/exp15_pusht_224.json` |
| **Sec. 4.5 / Table 7 / Fig. 4** (Official `OGBench-Cube` Clean & DAVIS) | `exp16_ogbench_cube_mps.py` | `results/exp16_ogbench_cube.json` |
| **Sec. 4.6 / Table 8** (Official DAVIS-2017 `HalfCheetah-v5`) | `exp12_dmcontrol_real_video_colab.py` | `results/exp12_dmc_real_video.json` |
| **Sec. 4.7 / Table 9 / Fig. 5** (Official Real-World DROID 112 & 224) | `exp13_real_robot_droid_colab.py`, `exp13b_droid_clean_eval.py`, `exp14_droid_scaling_224_mps.py` | `results/exp13_real_robot_droid.json`, `results/exp13b_droid_clean.json`, `results/exp14_droid_scaling_224.json` |

> **Note on `OGBench-Cube` installation:** `ogbench` can be installed cleanly without `labmaze` via `pip install --no-deps ogbench dm-control && pip install dm-env dm-tree pyopengl glfw absl-py lxml pyparsing scipy protobuf`.
