"""Unit tests for the standalone ACE-JEPA drop-in objective."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from ace_jepa import ace_jepa_loss, freeze_params, scale_hyperparams


class _DummyPred(nn.Module):
    def __init__(self, d_z: int = 16, d_a: int = 3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, 32), nn.GELU(), nn.Linear(32, d_z))
        self.frozen_bias = nn.Parameter(torch.zeros(d_z), requires_grad=False)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1)) + self.frozen_bias


def test_gradient_routing_and_prefrozen_preservation():
    torch.manual_seed(0)
    enc = nn.Linear(8, 16)
    pred = _DummyPred(16, 3)
    x_seq = torch.randn(8, 4, 8)
    a_seq = torch.randn(8, 3, 3)

    loss, metrics = ace_jepa_loss(enc, pred, x_seq, a_seq, n_neg=7)
    assert torch.isfinite(loss)
    loss.backward()

    # Both enc and trainable pred params receive finite gradients
    assert enc.weight.grad is not None and torch.isfinite(enc.weight.grad).all()
    assert pred.net[0].weight.grad is not None and torch.isfinite(pred.net[0].weight.grad).all()
    # Pre-frozen submodule parameter remains untouched
    assert pred.frozen_bias.requires_grad is False
    assert pred.frozen_bias.grad is None
    # Metrics are detached 0-D tensors (no host-device sync)
    for v in metrics.values():
        assert isinstance(v, torch.Tensor) and v.ndim == 0 and not v.requires_grad


def test_no_grad_eval_mode():
    enc = nn.Linear(8, 16)
    pred = _DummyPred(16, 3)
    x_seq = torch.randn(4, 3, 8)
    a_seq = torch.randn(4, 2, 3)
    with torch.no_grad():
        loss, metrics = ace_jepa_loss(enc, pred, x_seq, a_seq, n_neg=5)
    assert torch.isfinite(loss)
    assert 0.0 <= float(metrics["gate"].item()) <= 1.0


def test_non_contiguous_inputs():
    enc = nn.Linear(8, 16)
    pred = _DummyPred(16, 3)
    x_seq = torch.randn(4, 8, 8).transpose(0, 1)  # (8, 4, 8), non-contiguous
    a_seq = torch.randn(3, 8, 3).transpose(0, 1)  # (8, 3, 3), non-contiguous
    loss, _ = ace_jepa_loss(enc, pred, x_seq, a_seq, n_neg=7)
    loss.backward()
    assert torch.isfinite(loss)


def test_scale_hyperparams_invariance():
    tau32, beta32 = scale_hyperparams(32)
    tau128, beta128 = scale_hyperparams(128)
    assert math.isclose(tau32 / 32.0, tau128 / 128.0)
    assert math.isclose(beta32 * 32.0, beta128 * 128.0)
    with pytest.raises(ValueError):
        scale_hyperparams(0)


@pytest.mark.parametrize(
    "x_shape,a_shape,kwargs",
    [
        ((1, 4, 8), (1, 3, 3), {"n_neg": 7}),      # B < 2
        ((8, 1, 8), (8, 0, 3), {"n_neg": 7}),      # H < 1
        ((8, 4, 8), (8, 2, 3), {"n_neg": 7}),      # H mismatch
        ((8, 4, 8), (6, 3, 3), {"n_neg": 7}),      # B mismatch
        ((8, 4, 8), (8, 3, 3), {"n_neg": 0}),      # n_neg < 1 (would cause NaN)
        ((8, 4, 8), (8, 3, 3), {"tau": 0.0}),      # tau <= 0
        ((8, 4, 8), (8, 3, 3), {"sigma": -0.1}),   # sigma < 0
        ((8, 4, 8), (8, 3, 3), {"beta": -0.01}),   # beta < 0
    ],
)
def test_input_validation(x_shape, a_shape, kwargs):
    enc = nn.Linear(8, 16)
    pred = _DummyPred(16, 3)
    with pytest.raises(ValueError):
        ace_jepa_loss(enc, pred, torch.randn(*x_shape), torch.randn(*a_shape), **kwargs)


def test_freeze_params_restores_on_exception():
    pred = _DummyPred(16, 3)
    with pytest.raises(RuntimeError):
        with freeze_params(pred):
            assert all(not p.requires_grad for p in pred.parameters())
            raise RuntimeError("boom")
    assert pred.net[0].weight.requires_grad is True
    assert pred.frozen_bias.requires_grad is False
