import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.models import MLPFeatures  # noqa: E402
from bp.train import fit, make_loader, predict, rmse_loss, sanity_checks, warmup_cosine  # noqa: E402


def _data(n=2000, seed=0):
    """y depende de forma no lineal de 5 features; todo estandarizado."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = np.stack([X[:, 0] - 0.5 * X[:, 1] ** 2, 0.8 * X[:, 2] + 0.3 * X[:, 0] * X[:, 3]], 1)
    y = y + 0.1 * rng.normal(size=y.shape)
    return X, ((y - y.mean(0)) / y.std(0)).astype(np.float32)


def test_mlp_starts_at_the_mean():
    X, y = _data()
    torch.manual_seed(0)
    p = predict(MLPFeatures(), X)
    assert np.allclose(p, 0.0)                         # cabeza en 0: predice la media de train
    assert abs(((p - y) ** 2).mean() - 1.0) < 0.05     # MSE inicial ≈ 1 con y estandarizada


def test_warmup_then_cosine():
    opt = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=1.0)
    s = warmup_cosine(opt, steps_per_epoch=10, epochs=5, warmup_epochs=1)
    lrs = []
    for _ in range(50):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); s.step()
    assert abs(lrs[0] - 0.1) < 1e-9 and abs(lrs[9] - 1.0) < 1e-9    # sube lineal la 1.ª época
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:])) and lrs[-1] < 0.01   # luego baja hasta ~0


def test_loader_drops_last_and_is_reproducible():
    X, y = _data(n=130)
    a = [xb for xb, _ in make_loader(X, y, 64, seed=0)]
    b = [xb for xb, _ in make_loader(X, y, 64, seed=0)]
    assert len(a) == 2 and all(len(x) == 64 for x in a)
    assert all(torch.equal(u, v) for u, v in zip(a, b))


def test_sanity_checks_pass():
    X, y = _data()
    r = sanity_checks(lambda: MLPFeatures(dropout=0.2), X, y)
    assert all(r["pasa"].values()), r


def test_fit_learns_and_keeps_best_state():
    X, y = _data(3000)
    Xv, yv = _data(800, seed=1)
    for loss in (None, rmse_loss):
        r = fit(lambda: MLPFeatures(), X, y, Xv, yv, cfg={"epochs": 15, "patience": 5, "lr": 3e-3}, loss_fn=loss,
                mlflow_log=False, verbose=False)
        assert r["best_val_loss"] < 0.5                    # aprende bastante más que la media (MSE 1)
        best = min(h["val_loss"] for h in r["history"])
        assert abs(((predict(r["model"], Xv) - yv) ** 2).mean() - best) < 1e-6   # devuelve el mejor estado
