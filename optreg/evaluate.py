"""Top-b selection and the improvement-over-D(best) metrics."""

from __future__ import annotations

import numpy as np


def select_top(scores: np.ndarray, b: int) -> np.ndarray:
    """Indices of the `b` highest-scoring candidates, best first."""
    if not 0 < b <= len(scores):
        raise ValueError(f"b must be between 1 and {len(scores)}, got {b}")
    return np.argsort(-scores, kind="stable")[:b]


def improvement(value: float, best_offline: float) -> float:
    """Percentage improvement over D(best)."""
    return 100.0 * (value - best_offline) / best_offline


def lower_median(values: np.ndarray) -> float:
    """Lower of the two middle values for an even count (the `torch.median` convention
    behind the paper's tables)."""
    return float(np.sort(values, axis=None)[(values.size - 1) // 2])


def evaluate_top(
    scores: np.ndarray, y_cand: np.ndarray, best_offline: float, budgets: list[int]
) -> list[dict]:
    rows = []
    for b in budgets:
        chosen = y_cand.flatten()[select_top(scores, b)]
        top, med = float(chosen.max()), lower_median(chosen)
        rows.append(
            {
                "b": b,
                "max": top,
                "median": med,
                "max_improvement": improvement(top, best_offline),
                "median_improvement": improvement(med, best_offline),
            }
        )
    return rows
