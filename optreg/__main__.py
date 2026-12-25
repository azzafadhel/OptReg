"""Train a surrogate on offline data and report the best of its top-b candidates.

python -m optreg --task cof --method optreg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from .data import DATA_DIR, TASKS, load_task
from .evaluate import evaluate_top
from .train import TrainConfig, fit_surrogate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="optreg",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--task", nargs="+", choices=sorted(TASKS), default=["cof"])
    p.add_argument("--method", nargs="+", choices=["optreg", "mse"], default=["optreg"])
    p.add_argument("--n", nargs="+", type=int, default=[3000], help="offline dataset size")
    p.add_argument("--b", nargs="+", type=int, default=[100], help="number of selected NPMs")
    p.add_argument("--lam", nargs="+", type=float, default=[1.0], help="weight on the MSE term")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--runs", type=int, default=4, help="number of seeds")
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with the data tables")
    p.add_argument("--out", type=Path, help="write one row per run and budget to this CSV")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for name in args.task:
        for n in args.n:
            task = load_task(name, n_offline=n, data_dir=args.data_dir)
            for method in args.method:
                # lambda weighs the MSE term against L_OPT, so it is moot for plain MSE
                for lam in args.lam if method == "optreg" else [1.0]:
                    cfg = TrainConfig(
                        method=method,
                        lam=lam,
                        epochs=args.epochs,
                        lr=args.lr,
                    )
                    for r in range(args.runs):
                        model = fit_surrogate(task.x, task.y, cfg, run=r, device=args.device)
                        scores = model.score(task.x_cand)
                        for row in evaluate_top(scores, task.y_cand, task.best_offline, args.b):
                            rows.append(
                                {
                                    "task": name,
                                    "n": n,
                                    "method": method,
                                    "lam": lam,
                                    "run": r,
                                    "best_offline": task.best_offline,
                                    **row,
                                }
                            )
                        print(f"{name} n={n} {method} lam={lam:g} run {r}: done", flush=True)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "n", "b", "method", "lam"]
    cols = ["max_improvement", "median_improvement"]
    table = results.groupby(keys)[cols].agg(["mean", "std"])
    table.columns = [f"{c}_{s}" for c, s in table.columns]
    return table.reset_index()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(1)  # the network is small; one thread is fastest and repeatable
    results = run(args)
    print("\nImprovement over D(best), %")
    print(summarize(results).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
