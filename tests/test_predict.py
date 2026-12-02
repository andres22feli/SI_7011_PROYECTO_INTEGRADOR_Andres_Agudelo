import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import bp.predict as P  # noqa: E402
from bp.contract import ContractError  # noqa: E402
from bp.features import FEATURES, Standardizer  # noqa: E402
from bp.models import GRUFeatures, MLPFeatures  # noqa: E402
from bp.paths import N_SAMPLES  # noqa: E402
from bp.seq_inputs import prepare_segments  # noqa: E402
from bp.train import predict  # noqa: E402

T = np.arange(N_SAMPLES) / 125


def _crudo(n=4):
    rng = np.random.default_rng(0)
    ppg = np.stack([np.sin(2 * np.pi * (1 + 0.1 * i) * T) + 0.01 * rng.standard_normal(N_SAMPLES) for i in range(n)])
    ecg = np.stack([np.cos(2 * np.pi * (1 + 0.1 * i) * T) + 0.01 * rng.standard_normal(N_SAMPLES) for i in range(n)])
    return ppg.astype(np.float32), ecg.astype(np.float32)


def _feat_falsas(ppg, ecg):
    """Features deterministas a partir de la señal; el segmento cuya media de PPG > 10 falla el control de calidad."""
    m = float(np.mean(ppg))
    f = {c: m + k for k, c in enumerate(FEATURES)}
    f["hr_fft"] = 70.0
    f["hr_ecg"] = 70.0 if m <= 10 else 90.0
    return f


def _scalers():
    return (Standardizer(np.arange(5.0), np.ones(5), list(FEATURES)),
            Standardizer([114.0, 58.0], [18.0, 12.0], ["pas", "pad"]))


def _head(n_in, seed=0):
    torch.manual_seed(seed)
    m = MLPFeatures(n_in=n_in, hidden=(8,), dropout=0.5)
    with torch.no_grad():
        m.head.weight.normal_()                                               # que la salida dependa de la entrada
    return m.eval()


def _X_esperado(ppg, ecg):
    return np.array([[_feat_falsas(p, e)[c] for c in FEATURES] for p, e in zip(ppg, ecg)])


def test_mlp_bundle_roundtrip_and_predict(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "segment_features", _feat_falsas)
    sx, sy = _scalers()
    m = _head(5)
    b = P.make_bundle("mlp", m.state_dict(), "MLPFeatures", {"n_in": 5, "hidden": (8,), "dropout": 0.5}, sx, sy)
    P.save_bundle(b, tmp_path / "b.pt")
    ppg, ecg = _crudo()
    r = P.predict_raw(ppg, ecg, tmp_path / "b.pt", device="cpu")
    esperado = sy.inverse(predict(m, sx.transform(_X_esperado(ppg, ecg))))
    assert r["acepta"].all() and np.allclose(r["pred"], esperado, atol=1e-5)
    r1 = P.predict_raw(ppg[0], ecg[0], b, device="cpu")                        # un segmento (3750,)
    assert r1["pred"].shape == (1, 2) and np.allclose(r1["pred"], esperado[:1], atol=1e-5)


def test_contract_and_quality_rejections(monkeypatch):
    monkeypatch.setattr(P, "segment_features", _feat_falsas)
    sx, sy = _scalers()
    b = P.make_bundle("mlp", _head(5).state_dict(), "MLPFeatures", {"n_in": 5, "hidden": (8,), "dropout": 0.5}, sx, sy)
    ppg, ecg = _crudo(3)
    ppg[1] = 0.0                                                              # plana -> contrato
    ppg[2] += 20.0                                                            # FC distinta -> calidad
    r = P.predict_raw(ppg, ecg, b, device="cpu")
    assert r["acepta"].tolist() == [True, False, False]
    assert np.isnan(r["pred"][1:]).all() and np.isfinite(r["pred"][0]).all()
    assert r["motivo"][1].startswith("contrato") and r["motivo"][2].startswith("calidad")
    with pytest.raises(ContractError):
        P.predict_raw(ppg[:, :100], ecg[:, :100], b, device="cpu")              # forma equivocada
    with pytest.raises(ContractError):
        P.predict_raw(ppg, None, b, device="cpu")


def test_gru_bundle_uses_signal_like_cache(monkeypatch):
    monkeypatch.setattr(P, "segment_features", _feat_falsas)
    sx, sy = _scalers()
    torch.manual_seed(0)
    kw = {"n_channels": 2, "n_feat": 5, "patch": 25, "hidden": 8, "layers": 1, "head": (8,), "dropout": 0.0}
    m = GRUFeatures(**kw).eval()
    with torch.no_grad():
        m.head.weight.normal_()
    b = P.make_bundle("gru", m.state_dict(), "GRUFeatures", kw, sx, sy)
    ppg, ecg = _crudo()
    S = prepare_segments(ppg, ecg).astype(np.float16).astype(np.float32)    # como cache/seq_inputs
    esperado = sy.inverse(predict(m, (S, sx.transform(_X_esperado(ppg, ecg)))))
    assert np.allclose(P.predict_raw(ppg, ecg, b, device="cpu")["pred"], esperado, atol=1e-5)


@pytest.mark.parametrize("tipo", ["timesfm2.5", "timesfm3"])
def test_timesfm_bundle_embeddings_scaler_and_pooling(tipo, monkeypatch):
    monkeypatch.setattr(P, "segment_features", _feat_falsas)
    sx, sy = _scalers()
    D = 3

    def enc(x):                                                               # (B, C, T) -> (B, C, 2, D)
        mu = x.mean(-1, keepdim=True)
        return torch.stack([mu.expand(-1, -1, D) + 0.123456, 10 * mu.expand(-1, -1, D)], 2)

    se = Standardizer(np.full(2 * D, 0.5), np.full(2 * D, 2.0))
    m = _head(2 * D + 5)
    encoder = {"id": "falso", "revision": "x", "pooling": "last", "modo": "separado"}
    b = P.make_bundle(tipo, m.state_dict(), "MLPFeatures", {"n_in": 2 * D + 5, "hidden": (8,), "dropout": 0.5}, sx, sy,
                      encoder=encoder, scaler_emb=se)
    ppg, ecg = _crudo()
    S = prepare_segments(ppg, ecg).astype(np.float16).astype(np.float32)
    E = enc(torch.from_numpy(S)).numpy().astype(np.float16).astype(np.float32)[:, :, 1].reshape(len(S), -1)
    esperado = sy.inverse(predict(m, np.hstack([se.transform(E), sx.transform(_X_esperado(ppg, ecg))])))
    r = P.predict_raw(ppg, ecg, b, device="cpu", batch=3, encoder_fn=enc)
    assert np.allclose(r["pred"], esperado, atol=1e-5)
    with pytest.raises(AssertionError):
        P.make_bundle(tipo, m.state_dict(), "MLPFeatures", {}, sx, sy)          # TimesFM sin encoder
