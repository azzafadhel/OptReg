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


## Usage

```bash
# OptReg on methane storage in COFs: 4 seeds, 3000 offline materials, 100 selected
python -m optreg --task cof

# OptReg against the MSE surrogate on all three tasks, saved to CSV
python -m optreg --task cof mof_ug mof_uv --method optreg mse --out results/table1.csv
```


To use the method on your own data:

```python
from optreg.evaluate import select_top
from optreg.train import TrainConfig, fit_surrogate

# x: (n, d) and y: (n, 1) float32 arrays of measured materials, higher y is better
model = fit_surrogate(x, y, TrainConfig())
picks = select_top(model.score(x_candidates), b=100)
```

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

## License

The code is released under the [MIT License](LICENSE). The data keeps the terms of its sources.
