"""World model architectures & SIGReg losses for the Predictability Shortcut experiment.

All 5 variants share the identical CNN encoder (32x32x3 -> D=32) and matched predictor
capacity so differences are strictly due to the training objective / regularizer:
  1. LeWM:            MSE + Epps-Pulley SIGReg on z_t
  2. Flow-LeWM:       Conditional Flow Matching (OT-CFM) + SIGReg on z_t
  3. TC-LeWM:         MSE + Temporal-Delta SIGReg on (z_{t+1} - z_t) + light marginal SIGReg
  4. Innovation-LeWM: MSE + Innovation SIGReg on (z_{t+1} - pred(z_t, a_t)) + marginal SIGReg
  5. ID-LeWM:         MSE + SIGReg + decoder-free Inverse Dynamics head g(z_t, z_{t+1}) -> a_t
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EppsPulleySIGReg(nn.Module):
    """Sliced Epps-Pulley test for isotropic Gaussianity N(0, I_D) (LeJEPA / LeWM)."""

    def __init__(self, num_slices: int = 128, t_max: float = 3.0, num_knots: int = 17):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, num_knots)
        dt = t_max / (num_knots - 1)
        weights = torch.full((num_knots,), 2.0 * dt)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t * t)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute Epps-Pulley SIGReg loss on z: (B, D)."""
        B, D = z.shape
        # Random unit projection directions A: (D, M)
        A = torch.randn(D, self.num_slices, device=z.device, dtype=z.dtype)
        A = F.normalize(A, dim=0)
        proj = z @ A  # (B, M)

        # (B, M, K)
        angles = proj.unsqueeze(-1) * self.t.view(1, 1, -1)
        ecf_real = torch.cos(angles).mean(dim=0)  # (M, K)
        ecf_imag = torch.sin(angles).mean(dim=0)  # (M, K)

        err = (ecf_real - self.phi.unsqueeze(0)).pow(2) + ecf_imag.pow(2)
        stat = (err * self.weights.unsqueeze(0)).sum(dim=-1).mean()
        # Scale by B as in the Epps-Pulley statistic (keeps gradient O(1) across batch sizes)
        return stat * float(B)


class ConvEncoder(nn.Module):
    """Small CNN encoder: (B, 3, 32, 32) -> (B, D) with raw linear output for SIGReg."""

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),  # 2x2
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualPredictor(nn.Module):
    """Action-conditioned residual MLP predictor: (z_t, a_t) -> z_hat_{t+1}."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class FlowVelocityPredictor(nn.Module):
    """Conditional Flow Matching velocity field v_theta(z_tau, tau, z_t, a_t)."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.time_dim = 16
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2 + action_dim + self.time_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        # tau: (B, 1)
        half = self.time_dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(100.0), half, device=tau.device, dtype=tau.dtype)
        )
        args = tau * freqs.unsqueeze(0) * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(
        self, z_tau: torch.Tensor, tau: torch.Tensor, z_t: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        te = self._time_embed(tau)
        return self.net(torch.cat([z_tau, te, z_t, a], dim=-1))


class InverseDynamicsHead(nn.Module):
    """Decoder-free inverse dynamics head g(z_t, z_{t+1}) -> a_t."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next, z_next - z_t], dim=-1))


class WorldModel(nn.Module):
    """Unified wrapper for all 5 LeWorldModel variants."""

    def __init__(
        self,
        variant: str,
        latent_dim: int = 32,
        action_dim: int = 2,
        lambda_sig: float = 0.05,
        lambda_aux: float = 0.05,
        delta_scale: float = 0.5,
        innov_scale: float = 0.4,
        lambda_id: float = 2.0,
    ):
        super().__init__()
        assert variant in {"lewm", "flow_lewm", "tc_lewm", "innov_lewm", "id_lewm"}
        self.variant = variant
        self.latent_dim = latent_dim
        self.lambda_sig = lambda_sig
        self.lambda_aux = lambda_aux
        self.delta_scale = delta_scale
        self.innov_scale = innov_scale
        self.lambda_id = lambda_id

        self.encoder = ConvEncoder(latent_dim=latent_dim)
        self.sigreg = EppsPulleySIGReg(num_slices=128)

        if variant == "flow_lewm":
            self.velocity = FlowVelocityPredictor(latent_dim, action_dim)
            self.predictor = None
        else:
            self.predictor = ResidualPredictor(latent_dim, action_dim)
            self.velocity = None

        self.inv_dyn = InverseDynamicsHead(latent_dim, action_dim) if variant == "id_lewm" else None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, z_t: torch.Tensor, a_norm: torch.Tensor, flow_steps: int = 5) -> torch.Tensor:
        """Predict next latent z_{t+1} given (z_t, a_norm) for rollout / MPC."""
        if self.variant != "flow_lewm":
            return self.predictor(z_t, a_norm)
        # Integrate OT-CFM ODE from z_0 = 0 (mean of prior N(0, I)) via midpoint / Euler
        B = z_t.shape[0]
        z = torch.zeros_like(z_t)
        dt = 1.0 / flow_steps
        for k in range(flow_steps):
            tau = torch.full((B, 1), k * dt, device=z_t.device, dtype=z_t.dtype)
            v = self.velocity(z, tau, z_t, a_norm)
            z = z + dt * v
        return z

    def compute_loss(
        self, x_t: torch.Tensor, a_norm: torch.Tensor, x_next: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z_t = self.encoder(x_t)
        z_next = self.encoder(x_next)

        sig_marg = 0.5 * (self.sigreg(z_t) + self.sigreg(z_next))
        logs: Dict[str, float] = {"sig_marg": float(sig_marg.detach())}

        if self.variant == "lewm":
            z_pred = self.predictor(z_t, a_norm)
            pred_loss = F.mse_loss(z_pred, z_next)
            loss = pred_loss + self.lambda_sig * sig_marg
            logs["pred"] = float(pred_loss.detach())

        elif self.variant == "flow_lewm":
            B = z_t.shape[0]
            tau = torch.rand(B, 1, device=z_t.device, dtype=z_t.dtype)
            z0 = torch.randn_like(z_next)
            z_tau = (1.0 - tau) * z0 + tau * z_next
            u_target = z_next - z0
            v_pred = self.velocity(z_tau, tau, z_t, a_norm)
            pred_loss = F.mse_loss(v_pred, u_target)
            loss = pred_loss + self.lambda_sig * sig_marg
            logs["pred"] = float(pred_loss.detach())

        elif self.variant == "tc_lewm":
            z_pred = self.predictor(z_t, a_norm)
            pred_loss = F.mse_loss(z_pred, z_next)
            delta_z = (z_next - z_t) / self.delta_scale
            sig_delta = self.sigreg(delta_z)
            # Light marginal SIGReg + strong temporal-delta SIGReg
            loss = pred_loss + (0.25 * self.lambda_sig) * sig_marg + self.lambda_aux * sig_delta
            logs["pred"] = float(pred_loss.detach())
            logs["sig_delta"] = float(sig_delta.detach())

        elif self.variant == "innov_lewm":
            z_pred = self.predictor(z_t, a_norm)
            pred_loss = F.mse_loss(z_pred, z_next)
            innov = (z_next - z_pred) / self.innov_scale
            sig_innov = self.sigreg(innov)
            loss = pred_loss + self.lambda_sig * sig_marg + self.lambda_aux * sig_innov
            logs["pred"] = float(pred_loss.detach())
            logs["sig_innov"] = float(sig_innov.detach())

        elif self.variant == "id_lewm":
            z_pred = self.predictor(z_t, a_norm)
            pred_loss = F.mse_loss(z_pred, z_next)
            a_pred = self.inv_dyn(z_t, z_next)
            id_loss = F.mse_loss(a_pred, a_norm)
            loss = pred_loss + self.lambda_sig * sig_marg + self.lambda_id * id_loss
            logs["pred"] = float(pred_loss.detach())
            logs["id_loss"] = float(id_loss.detach())

        else:
            raise ValueError(f"Unknown variant: {self.variant}")

        logs["total"] = float(loss.detach())
        return loss, logs
