import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.features import FEATURES, Standardizer, build_feature_table, quality_mask, segment_features  # noqa: E402
from bp.signals import build_split_signals  # noqa: E402

FS = 125


def _segment(rr=0.8, delay=0.6, seed=0):
    """ECG con picos R cada rr s y PPG gaussiano centrado delay s después de cada R (más un poco de ruido)."""
    t = np.arange(3750) / FS
    r_times = np.arange(0.5, t[-1] - 1.0, rr)
    ecg = sum(np.exp(-0.5 * ((t - r) / 0.012) ** 2) for r in r_times)
    ppg = sum(np.exp(-0.5 * ((t - r - delay) / 0.08) ** 2) for r in r_times)
    noise = np.random.default_rng(seed).normal(0, 0.01, size=(2, len(t)))
    return ppg + noise[0], ecg + noise[1]


def test_segment_features_on_synthetic_segment():
    ppg, ecg = _segment()
    f = segment_features(ppg, ecg)
    assert set(FEATURES) <= set(f) and all(np.isfinite(f[k]) for k in f)
    assert abs(f["pat_max_slope"] - 0.52) < 0.03          # máxima pendiente de la gaussiana: 0.6 - 0.08 s
    assert abs(f["hr_fft"] - 75) < 2 and abs(f["hr_ecg"] - 75) < 2
    assert 0 < f["ppg_k"] < 1 and f["vpg_a1"] > 0 and f["r21"] > 0


def _write_patient(data, sid, rr):
    segs = [_segment(rr=rr, seed=k) for k in range(30)]
    arrays = {"ppg": np.stack([p for p, _ in segs]), "ecg": np.stack([e for _, e in segs]),
              "labels": np.tile([120.0, 80.0], (30, 1))}
    for mod, arr in arrays.items():
        (data / mod).mkdir(parents=True, exist_ok=True)
        np.save(data / mod / f"{sid}_{mod}.npy", arr)


def test_feature_table_is_cached_and_rebuilt_when_splits_change(tmp_path):
    data, splits, feats = tmp_path / "data", tmp_path / "splits", tmp_path / "features"
    ids = ["p000001", "p000002", "p000003"]
    for sid, rr in zip(ids, (0.8, 0.9, 1.0)):
        _write_patient(data, sid, rr)
    split = {"train": ids[:1], "val": ids[1:2], "test": ids[2:]}
    masks = {s: np.ones(30, bool) for s in ids}
    build_split_signals(split, masks, data_dir=data, out_dir=splits)
    t = build_feature_table("train", splits_dir=splits, out_dir=feats, n_jobs=1)
    assert t["built"] and t["X"].shape == (30, len(FEATURES)) and t["feature_names"] == FEATURES
    assert np.isfinite(t["X"]).all() and quality_mask(t).all()
    assert not build_feature_table("train", splits_dir=splits, out_dir=feats, n_jobs=1)["built"]    # caché
    masks["p000001"] = masks["p000001"].copy(); masks["p000001"][:2] = False                       # cambia el contrato
    build_split_signals(split, masks, data_dir=data, out_dir=splits)
    t2 = build_feature_table("train", splits_dir=splits, out_dir=feats, n_jobs=1)
    assert t2["built"] and len(t2["X"]) == 28


def test_quality_mask_rejects_hr_mismatch_and_nan():
    names = FEATURES
    X = np.tile([0.55, 0.4, 10.0, 80.0, 0.4], (3, 1))
    X[1, names.index("hr_fft")] = 90.0                     # 10 lpm de diferencia con el ECG
    X[2, names.index("ppg_k")] = np.nan
    t = {"X": X, "hr_ecg": np.array([81.0, 80.0, 80.0]), "feature_names": names}
    assert list(quality_mask(t)) == [True, False, False]


def test_standardizer_uses_only_fit_data(tmp_path):
    rng = np.random.default_rng(0)
    tr, va = rng.normal(5, 2, size=(1000, 3)), rng.normal(8, 1, size=(200, 3))
    s = Standardizer().fit(tr, names=["a", "b", "c"])
    z = s.transform(tr)
    assert np.allclose(z.mean(0), 0, atol=1e-6) and np.allclose(z.std(0), 1, atol=1e-6)
    assert s.transform(va).mean() > 1                      # val no se usa para ajustar: queda desplazada
    s.save(tmp_path / "s.json")
    s2 = Standardizer.load(tmp_path / "s.json")
    assert np.allclose(s2.inverse(s2.transform(va)), va, atol=1e-4)
