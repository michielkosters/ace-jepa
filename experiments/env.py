"""Stochastic Hazard + Slow-Distractor Arena environment & dataset generator.

32x32 RGB continuous-state environment in [0, 1]^2 with three entities:
1. Slow, large, perfectly predictable distractor (high visual salience, zero causal effect).
2. Small controlled agent driven by 2D continuous action a_t in [-0.1, 0.1]^2.
3. Small, stochastic, causally critical hazard that moves stochastically (random walk +
   occasional abrupt jumps) and causally blocks/bounces the agent on contact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class EnvConfig:
    img_size: int = 32
    # Radii in normalized [0, 1] coordinates (32px canvas)
    distractor_radius: float = 0.23  # ~7.4 px radius -> large, high-contrast
    agent_radius: float = 0.078      # ~2.5 px radius
    hazard_radius: float = 0.078     # ~2.5 px radius
    collision_radius: float = 0.19   # ~6.1 px center-to-center bounce radius
    bounce_margin: float = 0.03
    action_scale: float = 0.10       # a_t in [-0.1, 0.1]^2
    # Distractor deterministic sinusoidal frequencies (rad / step)
    omega_x: float = 0.14
    omega_y: float = 0.11
    # Hazard stochastic dynamics
    hazard_walk_std: float = 0.055
    hazard_jump_prob: float = 0.15
    hazard_jump_mag: float = 0.22
    # Arena bounds
    bound_min: float = 0.08
    bound_max: float = 0.92


def _make_grid(img_size: int) -> Tuple[np.ndarray, np.ndarray]:
    coords = np.linspace(0.0, 1.0, img_size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return xx, yy


def render_frames_batch(
    agent_pos: np.ndarray,
    hazard_pos: np.ndarray,
    distractor_pos: np.ndarray,
    cfg: EnvConfig = EnvConfig(),
) -> np.ndarray:
    """Vectorized rendering of N frames -> float32 array of shape (N, 3, H, W) in [0, 1].

    Args:
        agent_pos: (N, 2) in [0, 1]^2
        hazard_pos: (N, 2) in [0, 1]^2
        distractor_pos: (N, 2) in [0, 1]^2
    """
    n = agent_pos.shape[0]
    s = cfg.img_size
    xx, yy = _make_grid(s)  # (S, S)
    xx = xx[None, :, :]     # (1, S, S)
    yy = yy[None, :, :]

    # Dark slate background with subtle deterministic wave coupled to distractor
    dx = distractor_pos[:, 0:1, None]
    dy = distractor_pos[:, 1:2, None]
    wave = 0.08 * np.sin(2.0 * math.pi * (xx - dx)) * np.cos(2.0 * math.pi * (yy - dy))

    img = np.zeros((n, 3, s, s), dtype=np.float32)
    img[:, 0] = 0.08 + wave
    img[:, 1] = 0.09 + 0.5 * wave
    img[:, 2] = 0.13 - wave

    # 1. Large, bright, high-contrast slow distractor (cyan-yellow orb with soft ring)
    dist_d2 = (xx - dx) ** 2 + (yy - dy) ** 2
    r_d = cfg.distractor_radius
    # Smooth anti-aliased disk + bright core
    mask_d = np.clip((r_d - np.sqrt(dist_d2 + 1e-8)) / 0.04 + 0.5, 0.0, 1.0)
    core_d = np.exp(-dist_d2 / (2.0 * (0.55 * r_d) ** 2))
    img[:, 0] = img[:, 0] * (1.0 - mask_d) + mask_d * (0.20 + 0.75 * core_d)
    img[:, 1] = img[:, 1] * (1.0 - mask_d) + mask_d * (0.85 + 0.15 * core_d)
    img[:, 2] = img[:, 2] * (1.0 - mask_d) + mask_d * (0.95 - 0.35 * core_d)

    # 2. Small stochastic hazard (bright red/orange)
    hx = hazard_pos[:, 0:1, None]
    hy = hazard_pos[:, 1:2, None]
    dist_h2 = (xx - hx) ** 2 + (yy - hy) ** 2
    r_h = cfg.hazard_radius
    mask_h = np.clip((r_h - np.sqrt(dist_h2 + 1e-8)) / 0.03 + 0.5, 0.0, 1.0)
    img[:, 0] = img[:, 0] * (1.0 - mask_h) + mask_h * 0.98
    img[:, 1] = img[:, 1] * (1.0 - mask_h) + mask_h * 0.22
    img[:, 2] = img[:, 2] * (1.0 - mask_h) + mask_h * 0.12

    # 3. Small controlled agent (crisp bright green/white)
    ax = agent_pos[:, 0:1, None]
    ay = agent_pos[:, 1:2, None]
    dist_a2 = (xx - ax) ** 2 + (yy - ay) ** 2
    r_a = cfg.agent_radius
    mask_a = np.clip((r_a - np.sqrt(dist_a2 + 1e-8)) / 0.03 + 0.5, 0.0, 1.0)
    img[:, 0] = img[:, 0] * (1.0 - mask_a) + mask_a * 0.25
    img[:, 1] = img[:, 1] * (1.0 - mask_a) + mask_a * 0.98
    img[:, 2] = img[:, 2] * (1.0 - mask_a) + mask_a * 0.30

    return np.clip(img, 0.0, 1.0)


class HazardArenaEnv:
    """Single-instance step-able environment for MPC evaluation."""

    def __init__(self, cfg: EnvConfig = EnvConfig(), seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.phi = np.zeros(2, dtype=np.float32)
        self.agent_pos = np.zeros(2, dtype=np.float32)
        self.hazard_pos = np.zeros(2, dtype=np.float32)
        self.distractor_pos = np.zeros(2, dtype=np.float32)

    def _distractor_at(self, t: int) -> np.ndarray:
        c = self.cfg
        dx = 0.5 + 0.28 * math.sin(c.omega_x * t + float(self.phi[0]))
        dy = 0.5 + 0.28 * math.cos(c.omega_y * t + float(self.phi[1]))
        return np.array([dx, dy], dtype=np.float32)

    def reset(
        self,
        agent_pos: np.ndarray | None = None,
        hazard_pos: np.ndarray | None = None,
        phi: np.ndarray | None = None,
    ) -> np.ndarray:
        c = self.cfg
        self.t = 0
        self.phi = (
            np.asarray(phi, dtype=np.float32)
            if phi is not None
            else self.rng.uniform(0, 2 * math.pi, size=2).astype(np.float32)
        )
        self.distractor_pos = self._distractor_at(0)
        if agent_pos is not None:
            self.agent_pos = np.asarray(agent_pos, dtype=np.float32).copy()
        else:
            self.agent_pos = self.rng.uniform(c.bound_min, c.bound_max, size=2).astype(np.float32)
        if hazard_pos is not None:
            self.hazard_pos = np.asarray(hazard_pos, dtype=np.float32).copy()
        else:
            self.hazard_pos = self.rng.uniform(c.bound_min + 0.04, c.bound_max - 0.04, size=2).astype(np.float32)
        return self.render()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float32), -c.action_scale, c.action_scale)
        a_nom = np.clip(self.agent_pos + a, c.bound_min, c.bound_max)

        # Causal interaction: check collision against current hazard_pos
        diff = a_nom - self.hazard_pos
        dist = float(np.linalg.norm(diff))
        collided = 0.0
        if dist < c.collision_radius:
            collided = 1.0
            if dist < 1e-5:
                # Fallback push away along opposite of action
                nrm = -a / (float(np.linalg.norm(a)) + 1e-5)
            else:
                nrm = diff / dist
            # Bounce agent back to outside collision radius
            a_next = self.hazard_pos + nrm * (c.collision_radius + c.bounce_margin)
            a_next = np.clip(a_next, c.bound_min, c.bound_max)
        else:
            a_next = a_nom

        # Stochastic hazard motion (random walk + occasional abrupt jump)
        if self.rng.random() < c.hazard_jump_prob:
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            h_step = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * c.hazard_jump_mag
        else:
            h_step = self.rng.normal(0.0, c.hazard_walk_std, size=2).astype(np.float32)
        h_next = np.clip(self.hazard_pos + h_step, c.bound_min + 0.04, c.bound_max - 0.04)

        self.t += 1
        self.agent_pos = a_next.astype(np.float32)
        self.hazard_pos = h_next.astype(np.float32)
        self.distractor_pos = self._distractor_at(self.t)
        return self.render(), {"collided": collided}

    def render(self) -> np.ndarray:
        return render_frames_batch(
            self.agent_pos[None],
            self.hazard_pos[None],
            self.distractor_pos[None],
            self.cfg,
        )[0]


def generate_dataset(
    num_episodes: int,
    episode_len: int = 20,
    seed: int = 42,
    cfg: EnvConfig = EnvConfig(),
    interaction_bias_frac: float = 0.45,
) -> Dict[str, np.ndarray]:
    """Generate vectorized dataset of transitions (obs_t, action_t, obs_{t+1}, states).

    Returns dict with:
        obs: (E, T+1, 3, 32, 32) float32
        actions: (E, T, 2) float32 in [-action_scale, action_scale]
        agent_pos: (E, T+1, 2) float32
        hazard_pos: (E, T+1, 2) float32
        distractor_pos: (E, T+1, 2) float32
        collided: (E, T) float32 in {0, 1}
    """
    rng = np.random.default_rng(seed)
    E, T = num_episodes, episode_len
    c = cfg

    agent_pos = np.zeros((E, T + 1, 2), dtype=np.float32)
    hazard_pos = np.zeros((E, T + 1, 2), dtype=np.float32)
    distractor_pos = np.zeros((E, T + 1, 2), dtype=np.float32)
    actions = np.zeros((E, T, 2), dtype=np.float32)
    collided = np.zeros((E, T), dtype=np.float32)

    phi = rng.uniform(0.0, 2.0 * math.pi, size=(E, 2)).astype(np.float32)
    agent_pos[:, 0] = rng.uniform(c.bound_min, c.bound_max, size=(E, 2)).astype(np.float32)
    hazard_pos[:, 0] = rng.uniform(c.bound_min + 0.04, c.bound_max - 0.04, size=(E, 2)).astype(np.float32)

    # Mark episodes biased toward interacting with the hazard so causal link is rich
    biased_ep = rng.random(E) < interaction_bias_frac
    # Smooth momentum exploration direction
    vel = rng.uniform(-c.action_scale, c.action_scale, size=(E, 2)).astype(np.float32)

    for t in range(T + 1):
        distractor_pos[:, t, 0] = 0.5 + 0.28 * np.sin(c.omega_x * t + phi[:, 0])
        distractor_pos[:, t, 1] = 0.5 + 0.28 * np.cos(c.omega_y * t + phi[:, 1])

    for t in range(T):
        # Update exploration actions
        noise = rng.normal(0.0, 0.05, size=(E, 2)).astype(np.float32)
        vel = np.clip(0.65 * vel + noise, -c.action_scale, c.action_scale)
        act = vel.copy()

        # On biased episodes, with 55% probability steer toward the hazard
        steer_mask = biased_ep & (rng.random(E) < 0.55)
        if np.any(steer_mask):
            to_h = hazard_pos[steer_mask, t] - agent_pos[steer_mask, t]
            nrm = np.linalg.norm(to_h, axis=-1, keepdims=True) + 1e-6
            desired = (to_h / nrm) * c.action_scale + rng.normal(0.0, 0.025, size=to_h.shape).astype(np.float32)
            act[steer_mask] = np.clip(desired, -c.action_scale, c.action_scale)

        actions[:, t] = act

        # Agent nominal move
        a_nom = np.clip(agent_pos[:, t] + act, c.bound_min, c.bound_max)
        diff = a_nom - hazard_pos[:, t]
        dist = np.linalg.norm(diff, axis=-1)
        col = dist < c.collision_radius
        collided[:, t] = col.astype(np.float32)

        a_next = a_nom.copy()
        if np.any(col):
            d_col = diff[col]
            dist_col = dist[col][:, None]
            safe = dist_col > 1e-5
            nrm = np.where(safe, d_col / np.maximum(dist_col, 1e-5), -act[col] / (np.linalg.norm(act[col], axis=-1, keepdims=True) + 1e-5))
            bounced = hazard_pos[col, t] + nrm * (c.collision_radius + c.bounce_margin)
            a_next[col] = np.clip(bounced, c.bound_min, c.bound_max)
        agent_pos[:, t + 1] = a_next

        # Stochastic hazard step
        jump = rng.random(E) < c.hazard_jump_prob
        h_step = rng.normal(0.0, c.hazard_walk_std, size=(E, 2)).astype(np.float32)
        if np.any(jump):
            ang = rng.uniform(0.0, 2.0 * math.pi, size=int(np.sum(jump)))
            h_step[jump, 0] = np.cos(ang) * c.hazard_jump_mag
            h_step[jump, 1] = np.sin(ang) * c.hazard_jump_mag
        hazard_pos[:, t + 1] = np.clip(hazard_pos[:, t] + h_step, c.bound_min + 0.04, c.bound_max - 0.04)

    # Render all frames in chunks to keep peak memory small
    N_total = E * (T + 1)
    a_flat = agent_pos.reshape(N_total, 2)
    h_flat = hazard_pos.reshape(N_total, 2)
    d_flat = distractor_pos.reshape(N_total, 2)

    obs_flat = np.empty((N_total, 3, c.img_size, c.img_size), dtype=np.float32)
    chunk = 4096
    for i in range(0, N_total, chunk):
        j = min(i + chunk, N_total)
        obs_flat[i:j] = render_frames_batch(a_flat[i:j], h_flat[i:j], d_flat[i:j], c)

    obs = obs_flat.reshape(E, T + 1, 3, c.img_size, c.img_size)
    return {
        "obs": obs,
        "actions": actions,
        "agent_pos": agent_pos,
        "hazard_pos": hazard_pos,
        "distractor_pos": distractor_pos,
        "collided": collided,
    }


if __name__ == "__main__":
    import time

    t0 = time.time()
    ds = generate_dataset(2000, 20, seed=42)
    dt = time.time() - t0
    print(f"Generated 2000x20 dataset in {dt:.2f}s")
    print("obs:", ds["obs"].shape, ds["obs"].dtype)
    print("collision rate:", float(ds["collided"].mean()))
