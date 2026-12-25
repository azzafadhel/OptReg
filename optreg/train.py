"""Monotonic-sequence sampling and surrogate training (Algorithm 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .losses import optreg_loss
from .nets import RegressionNet

SEED_STRIDE = 1753571  # run r uses seed r * SEED_STRIDE, as in the original code


@dataclass(frozen=True)
class TrainConfig:
    method: str = "optreg"  # "optreg" (L_OPT + lambda * MSE) or "mse" (MSE only)
    lam: float = 1.0  # weight on the MSE term
    # The submitted script trained for 100 epochs but evaluated its last saved snapshot, which
    # was taken after 98. The published numbers correspond to 98 completed epochs.
    epochs: int = 98
    seq_len: int = 128  # sequence length = number of percentile bins = batch size
    lr: float = 1e-4
    n_steps: int = 5  # points in the line-integral approximation

    def __post_init__(self):
        if self.method not in ("optreg", "mse"):
            raise ValueError(f"unknown method {self.method!r}; choose 'optreg' or 'mse'")


@dataclass(frozen=True)
class Standardizer:
    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, a: np.ndarray) -> Standardizer:
        std = a.std(axis=0)
        return cls(
            torch.from_numpy(a.mean(axis=0)),
            torch.from_numpy(np.where(std == 0, 1.0, std).astype(a.dtype)),
        )

    def __call__(self, a: np.ndarray) -> torch.Tensor:
        return (torch.from_numpy(a) - self.mean) / self.std


@dataclass
class Surrogate:
    """A trained network with the input scaling it was trained on."""

    net: nn.Module
    x_scale: Standardizer
    history: list[float]

    @torch.no_grad()
    def score(self, x: np.ndarray) -> np.ndarray:
        """Scores for ranking (standardized property units)."""
        device = next(self.net.parameters()).device
        return self.net(self.x_scale(x).to(device)).flatten().cpu().numpy()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def percentile_bins(y: torch.Tensor, n_bins: int) -> list[torch.Tensor]:
    """Split row indices into `n_bins` groups of increasing property value.

    The last bin also takes the remainder.
    """
    if len(y) < n_bins:
        raise ValueError(f"need at least {n_bins} offline rows, got {len(y)}")
    order = torch.argsort(y.flatten(), stable=True)
    size = len(y) // n_bins
    return [order[i * size : (i + 1) * size if i < n_bins - 1 else None] for i in range(n_bins)]


def sample_sequences(bins: list[torch.Tensor]) -> torch.Tensor:
    """Index matrix (n_sequences, n_bins); each row takes one sample from every bin,
    so its property values never decrease from left to right."""
    size = len(bins[0])
    columns = [b[torch.randperm(len(b))[:size]] for b in bins]
    return torch.stack(columns, dim=1)


def fit_surrogate(
    x: np.ndarray, y: np.ndarray, cfg: TrainConfig, run: int = 0, device: str = "cpu"
) -> Surrogate:
    set_seed(run * SEED_STRIDE)
    x_scale, y_scale = Standardizer.fit(x), Standardizer.fit(y)
    xt, yt = x_scale(x).to(device), y_scale(y).to(device)

    bins = percentile_bins(yt.cpu(), cfg.seq_len)
    net = RegressionNet(x.shape[1]).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    history = []
    for _ in range(cfg.epochs):
        epoch_loss = 0.0
        sequences = sample_sequences(bins).to(device)
        for idx in sequences:
            xb, yb = xt[idx], yt[idx]
            loss = F.mse_loss(net(xb), yb)
            if cfg.method == "optreg":
                loss = optreg_loss(net, xb, yb, cfg.n_steps) + cfg.lam * loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        history.append(epoch_loss / len(sequences))
    return Surrogate(net=net, x_scale=x_scale, history=history)
