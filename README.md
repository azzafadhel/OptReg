# OptReg

Code for **Nanoporous Materials Discovery via Search Bias-Guided Surrogate Modeling**
(AAAI 2026, AI for Social Impact track) \[[paper](https://ojs.aaai.org/index.php/AAAI/article/view/41183)\].

Given past measurements of nanoporous materials, OptReg trains a surrogate that ranks unevaluated
candidates, so that a small batch of top-ranked materials contains better ones than any measured
so far. It adds a regularizer to the usual regression loss. The regularizer fits the surrogate's
gradient field to sequences of materials with increasing property values, sampled from the data:

$$
\mathcal{L}(\theta) = \mathcal{L}_{\text{OPT}}(\theta) + \lambda\,\mathcal{L}_{\text{MSE}}(\theta),
\qquad
\mathcal{L}_{\text{OPT}} \propto \mathbb{E}\Big[\Delta f - (x'-x)^\top \int_0^1 \nabla f_\theta\big(x(t)\big)\,dt\Big]^2
$$

where $(x, x')$ are neighbors in a sequence, $\Delta f = f(x') - f(x)$ and $x(t) = (1-t)x + t x'$.

## Setup

Python 3.10 or newer. A GPU is not needed.

```bash
git clone https://github.com/azzafadhel/OptReg.git
cd OptReg
pip install -e .
```

The COF data is included. The MOF data is not redistributed here: follow
[data/README.md](data/README.md) to download it and save it as `data/mof.csv`. Use `--data-dir` if
you keep the tables elsewhere.

## Usage

```bash
# OptReg on methane storage in COFs: 4 seeds, 3000 offline materials, 100 selected
python -m optreg --task cof

# OptReg against the MSE surrogate on all three tasks, saved to CSV
python -m optreg --task cof mof_ug mof_uv --method optreg mse --out results/table1.csv
```

One OptReg run takes about 25 seconds on one CPU core. `python -m optreg --help` lists every option.

| Task | Material and property | Features | Rows |
|---|---|---|---|
| `cof` | COFs, methane deliverable capacity (v STP/v) | 12 | 69,839 |
| `mof_ug` | MOFs, usable gravimetric H2 capacity (wt%) | 7 | 98,694 |
| `mof_uv` | MOFs, usable volumetric H2 capacity (g/L) | 7 | 98,694 |

To use the method on your own data:

```python
from optreg.evaluate import select_top
from optreg.train import TrainConfig, fit_surrogate

# x: (n, d) and y: (n, 1) float32 arrays of measured materials, higher y is better
model = fit_surrogate(x, y, TrainConfig())
picks = select_top(model.score(x_candidates), b=100)
```

## Results

`./scripts/reproduce.sh` regenerates the CSV files in `results/` in about 30 minutes on one CPU
core. It skips the MOF tasks if `data/mof.csv` is absent. The tables show the best improvement over
D(best) among the b = 100 selected materials, in percent (mean ± std over 4 seeds).

**Table 1 (n = 3000)**

| | COF(NG) | MOF(UG) | MOF(UV) |
|---|---|---|---|
| MSE, paper | 117.906 ± 2.084 | 7085.714 ± 0.00 | 204.545 ± 49.317 |
| MSE, this code | 116.360 ± 4.741 | 7085.714 ± 0.00 | 180.992 ± 3.571 |
| **OptReg, paper** | 125.805 ± 0.00 | 7085.714 ± 0.00 | 309.091 ± 0.00 |
| **OptReg, this code** | 125.805 ± 0.00 | 7085.714 ± 0.00 | 309.091 ± 0.00 |

**Table 3 (effect of λ, n = 3000)**

| | λ = 0.1 | λ = 1 | λ = 10 |
|---|---|---|---|
| COF, paper | 125.80 ± 0.00 | 125.80 ± 0.00 | 121.03 ± 0.00 |
| COF, this code | 125.80 ± 0.00 | 125.80 ± 0.00 | 118.14 ± 1.98 |
| MOF(UV), paper | 301.86 ± 0.27 | 309.09 ± 0.00 | 309.09 ± 0.00 |
| MOF(UV), this code | 311.98 ± 5.79 | 309.09 ± 0.00 | 249.59 ± 78.57 |

## Protocol details

These choices affect the numbers and are not spelled out in the paper.

- **Epochs.** Results use the network after 98 epochs. The original script ran 100 but evaluated
  its last saved snapshot, taken after 98.
- **Held-out rows.** The last 500 rows of each table are excluded from both the offline data and
  the candidates (`HOLDOUT_ROWS`).
- **Loss constant.** `optreg_loss` omits the factor 1/2 of Eq. (4). In the paper's notation,
  `--lam 1` therefore corresponds to λ = 1/2.
- **Line integral.** The integral is a left Riemann sum with 5 points.
- **Ties.** MOF properties are rounded to 0.1, and the 3000 offline MOF(UG) rows take only 8
  distinct values. Row order then decides how tied rows are binned. This code fixes the order;
  under other orders the MOF(UG) *median* varies widely, so compare it with care.

## Repository layout

```
optreg/       data.py, nets.py, losses.py, train.py, evaluate.py, and the command line
data/         the COF table, plus sources and download steps in data/README.md
scripts/      reproduce.sh regenerates results/; prepare_data.py rebuilds the COF table
results/      one row per run and budget
tests/        pip install -e ".[dev]" && pytest
```

## Citation

```bibtex
@inproceedings{fadhel2026nanoporous,
  title     = {Nanoporous Materials Discovery via Search Bias-Guided Surrogate Modeling},
  author    = {Fadhel, Azza and Chemingui, Yassine and Hoang, Minh and Deshwal, Aryan and
               Hoang, Trong Nghia and Doppa, Jana},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {45},
  pages     = {38422--38431},
  year      = {2026}
}
```

If you use the data, please also cite its sources, listed in [data/README.md](data/README.md).

## Acknowledgment

`optreg/nets.py` comes from our ICML 2024 code,
[MatchOpt](https://github.com/azzafadhel/MatchOpt).

## License

The code is released under the [MIT License](LICENSE). The data keeps the terms of its sources.
