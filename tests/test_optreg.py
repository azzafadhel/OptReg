import numpy as np
import pytest
import torch
from torch.autograd import functional as autof

from optreg.__main__ import main
from optreg.data import DATA_DIR, HOLDOUT_ROWS, TASKS, load_task
from optreg.evaluate import evaluate_top, improvement, lower_median, select_top
from optreg.losses import input_gradient, optreg_loss, path_integral
from optreg.nets import RegressionNet
from optreg.train import TrainConfig, fit_surrogate, percentile_bins, sample_sequences

# D(best) reported in the paper (Table 1 for n=3000; appendix for n=4000)
PAPER_D_BEST = {
    ("cof", 3000): 87.748,
    ("mof_ug", 3000): 0.7,
    ("mof_uv", 3000): 12.1,
    ("cof", 4000): 89.729,
    ("mof_ug", 4000): 0.9,
    ("mof_uv", 4000): 14.5,
}
N_ROWS = {"cof": 69839, "mof_ug": 98694, "mof_uv": 98694}


@pytest.fixture
def net():
    torch.manual_seed(0)
    return RegressionNet(7)


@pytest.mark.parametrize(("key", "expected"), PAPER_D_BEST.items())
def test_split_matches_paper(key, expected):
    name, n = key
    if not (DATA_DIR / TASKS[name].file).exists():
        pytest.skip("MOF table not downloaded")
    task = load_task(name, n)
    assert task.best_offline == pytest.approx(expected, abs=5e-4)
    assert task.x.shape == (n, len(TASKS[name].features))
    assert len(task.x_cand) == N_ROWS[name] - HOLDOUT_ROWS - n
    assert task.y_cand.min() >= task.best_offline
    assert np.isfinite(task.x_cand).all()


def test_missing_table_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_task("mof_ug", data_dir=tmp_path)


def test_input_gradient_equals_jacobian_diagonal(net):
    """The submitted code built the full Jacobian and took its diagonal."""
    x = torch.randn(9, 7)
    jac = autof.jacobian(lambda v: net(v).flatten(), x)
    torch.testing.assert_close(input_gradient(net, x), torch.einsum("aab->ab", jac))


def test_optreg_loss_matches_submitted_formula(net):
    x, y = torch.randn(9, 7), torch.randn(9, 1).sort(0).values
    xu, xv, m = x[:-1], x[1:], 5
    source = 0.0
    for i in range(m):
        t = i / m
        jac = autof.jacobian(lambda v: net(v).flatten(), xu * (1 - t) + xv * t)
        source = source + torch.einsum("aab->ab", jac) / m
    expected = (((source * (xv - xu)).sum(1) - (y[1:] - y[:-1]).view(-1)) ** 2).mean()
    torch.testing.assert_close(optreg_loss(net, x, y, m), expected)


def test_path_integral_converges_to_difference(net):
    """Eq. (5): the exact integral equals f(x') - f(x)."""
    xu, xv = torch.randn(9, 7), torch.randn(9, 7)
    exact = (net(xv) - net(xu)).flatten()
    coarse = (path_integral(net, xu, xv, 5) - exact).abs().max()
    fine = (path_integral(net, xu, xv, 2000) - exact).abs().max()
    assert fine < 1e-3
    assert fine < coarse


def test_optreg_loss_is_differentiable(net):
    optreg_loss(net, torch.randn(9, 7), torch.randn(9, 1)).backward()
    assert net.clf.weight.grad.abs().sum() > 0


def test_sequences_increase_and_do_not_repeat():
    y = torch.randperm(1000).float().view(-1, 1)
    bins = percentile_bins(y, 128)
    assert sorted(torch.cat(bins).tolist()) == list(range(1000))
    seqs = sample_sequences(bins)
    assert seqs.shape == (1000 // 128, 128)
    assert (y[seqs].squeeze(-1).diff(dim=1) > 0).all()
    assert len(seqs.unique()) == seqs.numel()


def test_too_few_rows_is_rejected():
    with pytest.raises(ValueError, match="at least 128"):
        percentile_bins(torch.zeros(100, 1), 128)


def test_metrics():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    y = np.array([[1.0], [2.0], [8.0], [4.0]])
    assert select_top(scores, 2).tolist() == [1, 3]
    assert lower_median(np.array([1.0, 2.0, 3.0, 4.0])) == 2.0
    assert improvement(3.0, 2.0) == 50.0
    (row,) = evaluate_top(scores, y, 2.0, [2])
    assert (row["max"], row["median"], row["max_improvement"]) == (4.0, 2.0, 100.0)


def test_training_is_reproducible():
    task = load_task("cof", 300)
    cfg = TrainConfig(epochs=2)
    a, b = (fit_surrogate(task.x, task.y, cfg, run=1).score(task.x_cand) for _ in range(2))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("method", ["optreg", "mse"])
def test_command_line(tmp_path, method):
    out = tmp_path / "r.csv"
    args = ["--n", "300", "--epochs", "1", "--runs", "1", "--b", "10", "20"]
    main([*args, "--method", method, "--out", str(out)])
    assert len(out.read_text().splitlines()) == 3
