"""Optimization-bias regularizer (Eq. 3-4 of the paper)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def input_gradient(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Per-sample gradient of a scalar-output network w.r.t. its input, shape (B, d).

    Each output depends only on its own row, so the gradient of the summed outputs
    equals the diagonal of the full (B, B, d) Jacobian at a fraction of the cost.
    """
    if not x.requires_grad:
        x = x.detach().requires_grad_(True)
    return torch.autograd.grad(net(x).sum(), x, create_graph=True)[0]


def path_integral(
    net: nn.Module, x_u: torch.Tensor, x_v: torch.Tensor, n_steps: int = 5
) -> torch.Tensor:
    """(x_v - x_u)^T * integral of grad f(x(t)) dt along the line from x_u to x_v.

    Uses the left Riemann sum at t = 0, 1/m, ..., (m-1)/m.
    """
    b, d = x_u.shape
    t = torch.arange(n_steps, dtype=x_u.dtype, device=x_u.device).view(-1, 1, 1) / n_steps
    points = x_u * (1 - t) + x_v * t  # (m, B, d)
    grads = input_gradient(net, points.reshape(-1, d)).view(n_steps, b, d)
    return ((x_v - x_u) * grads.mean(dim=0)).sum(dim=1)


def optreg_loss(
    net: nn.Module, x_seq: torch.Tensor, y_seq: torch.Tensor, n_steps: int = 5
) -> torch.Tensor:
    """Mean squared gap between observed and path-integrated differences over the
    consecutive pairs of one monotonically increasing sequence.

    This is the submitted implementation, which omits the constant 1/2 of Eq. (4).
    """
    predicted = path_integral(net, x_seq[:-1], x_seq[1:], n_steps)
    observed = (y_seq[1:] - y_seq[:-1]).view(-1)
    return F.mse_loss(predicted, observed)
