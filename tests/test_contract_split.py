import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.contract import ContractError, check_patient, validate_patient  # noqa: E402
from bp.preprocess import bandpass  # noqa: E402
from bp.signals import build_split_signals, load_split_signals  # noqa: E402
from bp.split import assert_no_leak, make_split  # noqa: E402


def _write(tmp_path, sid="p000001", ppg=None, ecg=None, labels=None):
    rng = np.random.default_rng(0)
    ppg = rng.normal(size=(30, 3750)) if ppg is None else ppg
    ecg = rng.normal(size=(30, 3750)) if ecg is None else ecg
    labels = np.tile([120.0, 80.0], (30, 1)) if labels is None else labels
    for mod, arr in (("ppg", ppg), ("ecg", ecg), ("labels", labels)):
        (tmp_path / mod).mkdir(parents=True, exist_ok=True)
        np.save(tmp_path / mod / f"{sid}_{mod}.npy", arr)
    return sid


def test_valid_patient(tmp_path):
    sid = _write(tmp_path)
    assert validate_patient(sid, tmp_path).all()


def test_nan_segment_dropped(tmp_path):
    ppg = np.random.default_rng(1).normal(size=(30, 3750)); ppg[3, 10] = np.nan
    sid = _write(tmp_path, ppg=ppg)
    mask = validate_patient(sid, tmp_path)
    assert mask.sum() == 29 and not mask[3]


def test_flat_segment_dropped(tmp_path):
    ecg = np.random.default_rng(2).normal(size=(30, 3750)); ecg[5] = 1.0
    sid = _write(tmp_path, ecg=ecg)
    assert not validate_patient(sid, tmp_path)[5]


def test_wrong_shape_rejected(tmp_path):
    sid = _write(tmp_path, ppg=np.random.default_rng(3).normal(size=(30, 3000)))
    with pytest.raises(ContractError):
        validate_patient(sid, tmp_path)


def test_label_out_of_range_and_sbp_le_dbp(tmp_path):
    labels = np.tile([120.0, 80.0], (30, 1)); labels[0] = [300, 80]; labels[1] = [70, 90]
    sid = _write(tmp_path, labels=labels)
    mask = check_patient(sid, tmp_path)["valid_mask"]
    assert not mask[0] and not mask[1] and mask[2:].all()


def test_too_few_valid_segments_rejected(tmp_path):
    ppg = np.random.default_rng(4).normal(size=(30, 3750)); ppg[:20] = 0.0
    sid = _write(tmp_path, ppg=ppg)
    with pytest.raises(ContractError):
        validate_patient(sid, tmp_path)


def test_split_disjoint_and_sizes():
    ids = [f"p{i:06d}" for i in range(1524)]
    s = make_split(ids, seed=0)
    assert [len(s[k]) for k in ("train", "val", "test")] == [914, 305, 305]
    assert sum(len(v) for v in s.values()) == len(set().union(*map(set, s.values()))) == 1524
    assert make_split(ids, seed=0) == s  # reproducible
    s["test"][0] = s["train"][0]
    with pytest.raises(AssertionError):
        assert_no_leak(s)


def test_bandpass_zero_phase_keeps_shape_and_timing():
    t = np.arange(3750) / 125
    x = np.sin(2 * np.pi * 1.2 * t) + 3.0 + 0.5 * t / 30          # pulso de 1.2 Hz + offset + deriva lenta
    y = bandpass(x, "ppg")
    assert y.shape == x.shape and abs(y.mean()) < 0.05             # quita el offset y la deriva
    mid = slice(500, 3250)                                          # lejos de los bordes
    lag = np.argmax(np.correlate(y[mid], np.sin(2 * np.pi * 1.2 * t[mid]), "full")) - (len(t[mid]) - 1)
    assert lag == 0                                                 # fase cero: sin desplazamiento


def test_split_signals_roundtrip(tmp_path):
    data = tmp_path / "data"
    ids = ["p000001", "p000002", "p000003"]
    masks = {}
    for i, sid in enumerate(ids):
        _write(data, sid=sid, labels=np.tile([120.0 + i, 80.0], (30, 1)))
        m = np.ones(30, bool); m[i] = False                         # un segmento inválido distinto por paciente
        masks[sid] = m
    split = {"train": ids[:1], "val": ids[1:2], "test": ids[2:]}
    out = tmp_path / "splits"
    res = build_split_signals(split, masks, data_dir=data, out_dir=out)
    assert res["built"] and res["train"] == {"n_subjects": 1, "n_segments": 29}
    tr = load_split_signals("train", out_dir=out)
    raw = np.load(data / "ppg" / "p000001_ppg.npy")
    assert tr["ppg"].shape == (29, 3750) and tr["ppg"].dtype == np.float32
    assert np.allclose(tr["ppg"], raw[1:].astype(np.float32))      # segmento 0 descartado, resto crudo
    assert list(tr["seg"]) == list(range(1, 30)) and set(tr["subject"]) == {"p000001"}
    assert np.allclose(load_split_signals("val", out_dir=out)["labels"][:, 0], 121.0)
    assert not build_split_signals(split, masks, data_dir=data, out_dir=out)["built"]  # no recalcula
