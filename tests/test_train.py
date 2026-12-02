import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.models import GRUFeatures, MLPFeatures, patchify  # noqa: E402
from bp.train import (config_hash, fit, fit_or_load, make_loader, predict, rmse_loss, sanity_checks,  # noqa: E402
                      warmup_cosine)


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


# --- GRU + features (propuesta 2) ---

def _seq_data(n=512, T=100, seed=0):
    """Señal de 2 canales cuya amplitud de la 1.ª mitad determina y[:, 0]; y[:, 1] depende de una feature."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n).astype(np.float32)
    sig = rng.normal(scale=0.1, size=(n, 2, T)).astype(np.float32)
    sig[:, 0, : T // 2] += a[:, None]
    feat = rng.normal(size=(n, 5)).astype(np.float32)
    y = np.stack([a, feat[:, 0]], 1)
    return sig, feat, ((y - y.mean(0)) / y.std(0)).astype(np.float32)


def test_patchify_keeps_each_channel_together():
    x = torch.arange(2 * 2 * 6, dtype=torch.float32).reshape(2, 2, 6)       # B=2, C=2, T=6
    p = patchify(x, 3)
    assert p.shape == (2, 2, 6)                                             # 2 pasos de 2·3 valores
    assert p[0, 0].tolist() == [0, 1, 2, 6, 7, 8]                           # paso 0: canal 0 t0-2, canal 1 t0-2
    assert p[0, 1].tolist() == [3, 4, 5, 9, 10, 11]


def test_gru_starts_at_mean_and_ablation_ignores_features():
    sig, feat, _ = _seq_data(n=8)
    torch.manual_seed(0)
    m = GRUFeatures(patch=10, hidden=8, head=(8,))
    assert np.allclose(predict(m, (sig, feat)), 0.0)                        # cabeza en 0
    torch.manual_seed(0)
    solo = GRUFeatures(patch=10, hidden=8, head=(8,), use_features=False)
    with torch.no_grad():
        solo.head.weight.normal_()                                          # que la salida dependa de la entrada
    a, b = predict(solo, (sig, feat)), predict(solo, (sig, feat * 0 + 5))
    assert np.allclose(a, b)                                                # solo señal: las features no cambian nada


def test_gru_bottleneck_optional():
    sig, feat, _ = _seq_data(n=8)
    base = GRUFeatures(patch=10, hidden=16, head=(8,))
    assert base.bottleneck is None and not any(k.startswith("bottleneck") for k in base.state_dict())  # sin cuello:
    cuello = GRUFeatures(patch=10, hidden=16, head=(8,), bottleneck=4)                                  # mismas claves
    assert cuello.encode(torch.as_tensor(sig[:8], dtype=torch.float32)).shape == (8, 4)
    assert cuello.body[0].in_features == 4 + feat.shape[1]                     # la cabeza recibe cuello + features
    assert sum(p.numel() for p in cuello.parameters()) < sum(p.numel() for p in base.parameters()) + 16 * 4 + 4
    assert np.allclose(predict(cuello, (sig, feat)), 0.0)                      # también empieza en la media


def test_gru_multi_input_checks_fit_and_cache(tmp_path):
    sig, feat, y = _seq_data()
    sv, fv, yv = _seq_data(n=256, seed=1)
    build = lambda: GRUFeatures(patch=10, hidden=16, head=(16,))
    chk = sanity_checks(lambda: GRUFeatures(patch=10, hidden=16, head=(16,), dropout=0.2), (sig, feat), y,
                        {"device": "cpu"}, steps=300)
    assert all(chk["pasa"].values()), chk
    cfg = {"epochs": 8, "patience": 8, "lr": 3e-3, "clip": 1.0, "device": "cpu"}
    f = tmp_path / f"gru_{config_hash(cfg)}.pt"
    r = fit_or_load(f, build, (sig, feat), y, (sv, fv), yv, cfg=cfg, mlflow_log=False, verbose=False)
    assert not r["loaded"] and f.exists() and r["best_val_loss"] < 0.6     # usa señal y features (MSE media = 1)
    r2 = fit_or_load(f, build, (sig, feat), y, (sv, fv), yv, cfg=cfg, mlflow_log=False, verbose=False)
    assert r2["loaded"] and r2["best_epoch"] == r["best_epoch"]
    assert np.allclose(predict(r2["model"], (sv, fv)), predict(r["model"], (sv, fv)), atol=1e-6)
