"""Datasets and the offline / candidate split used in the paper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Default location; override it with the `data_dir` argument or `--data-dir`.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Rows at the end of each table that the original experiments set aside and never
# used, neither for training nor as candidates. See "Protocol details" in the README.
HOLDOUT_ROWS = 500

MOF_FEATURES = ["D", "GSA", "VSA", "VF", "PV", "LCD", "PLD"]
COF_FEATURES = [
    "void_fraction",
    "density",
    "largest_included_sphere_diameter",
    "largest_free_sphere_diameter",
    "surface_area",
    "density_carbon",
    "density_fluorine",
    "density_hydrogen",
    "density_nitrogen",
    "density_oxygen",
    "density_sulfur",
    "density_silicon",
]


@dataclass(frozen=True)
class TaskSpec:
    file: str
    features: list[str]
    target: str
    label: str


TASKS = {
    "cof": TaskSpec("cof.csv.gz", COF_FEATURES, "deliverable_capacity", "COF(NG)"),
    "mof_ug": TaskSpec("mof.csv", MOF_FEATURES, "UG", "MOF(UG)"),
    "mof_uv": TaskSpec("mof.csv", MOF_FEATURES, "UV", "MOF(UV)"),
}


@dataclass(frozen=True)
class OfflineTask:
    """Offline data D (the `n` lowest-valued rows) and candidate set C (the rest)."""

    name: str
    features: list[str]
    x: np.ndarray  # (n, d) offline inputs, sorted by property value
    y: np.ndarray  # (n, 1) offline property values, ascending
    x_cand: np.ndarray  # (m, d) candidate inputs
    y_cand: np.ndarray  # (m, 1) candidate property values, used for evaluation only

    @property
    def best_offline(self) -> float:
        """D(best): the highest property value in the offline data."""
        return float(self.y.max())


def load_task(
    name: str,
    n_offline: int = 3000,
    holdout_rows: int = HOLDOUT_ROWS,
    data_dir: str | Path = DATA_DIR,
) -> OfflineTask:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    spec = TASKS[name]
    path = Path(data_dir) / spec.file
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; see data/README.md for how to get it")
    table = pd.read_csv(path)
    missing = {*spec.features, spec.target} - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks the columns {sorted(missing)}")
    pool = table.iloc[: len(table) - holdout_rows]
    if not 0 < n_offline < len(pool):
        raise ValueError(f"n_offline must be between 1 and {len(pool) - 1}, got {n_offline}")

    # The MOF targets are rounded to 0.1, so many rows tie at the split point. The sort
    # algorithm decides which of them are offline; keep pandas' default, as in the paper.
    pool = pool.sort_values(by=spec.target)
    x = pool[spec.features].to_numpy(dtype=np.float32, copy=True)
    y = pool[[spec.target]].to_numpy(dtype=np.float32, copy=True)
    return OfflineTask(
        name=name,
        features=list(spec.features),
        x=x[:n_offline],
        y=y[:n_offline],
        x_cand=x[n_offline:],
        y_cand=y[n_offline:],
    )
