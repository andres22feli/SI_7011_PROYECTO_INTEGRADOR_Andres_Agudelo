import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.data_prep import prepare_data  # noqa: E402
from bp.signals import load_split_signals  # noqa: E402


def _write_dataset(data, n_patients=10):
    """Pacientes sintéticos que cumplen el contrato; p000009 tiene 20 segmentos saturados (se excluye) y p000001
    repite su segmento 0 en el 1 (duplicado)."""
    t = np.arange(3750) / 125
    ids = [f"p{i:06d}" for i in range(n_patients)]
    for k, sid in enumerate(ids):
        rng = np.random.default_rng(k)
        ppg, ecg = rng.normal(size=(30, 3750)), rng.normal(size=(30, 3750))
        abp = 90 + 25 * np.sin(2 * np.pi * 1.2 * t) + rng.normal(0, 0.5, size=(30, 3750))
        if sid == "p000001":
            ppg[1], ecg[1] = ppg[0], ecg[0]
        if sid == "p000009":
            abp[:20, 100:130] = 90.0
        arrays = {"ppg": ppg, "ecg": ecg, "abp": abp, "labels": np.tile([120.0, 80.0], (30, 1))}
        for mod, arr in arrays.items():
            (data / mod).mkdir(parents=True, exist_ok=True)
            np.save(data / mod / f"{sid}_{mod}.npy", arr)
    (data / "subject_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return ids


def test_prepare_data_end_to_end(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "cache"
    _write_dataset(data)
    kw = dict(data_dir=data, cache_dir=cache, splits_dir=cache / "splits", split_json=cache / "split.json",
              data_card=tmp_path / "data_card.json", n_jobs=1, verbose=False)
    r = prepare_data(sat_samples=10, **kw)
    assert [e["subject_id"] for e in r["excluded"]] == ["p000009"]          # 20 de 30 segmentos saturados
    assert r["dup"]["n_segments_dropped"] == 1 and not r["masks"]["p000001"][1]
    assert sorted(sum(r["split"].values(), [])) == sorted(r["kept"]) and len(r["kept"]) == 9
    n = sum(v["n_segments"] for v in r["signals"].values())
    assert n == 9 * 30 - 1
    tr = load_split_signals("train", out_dir=cache / "splits")
    assert set(tr["subject"]) == set(r["split"]["train"])
    card = json.loads((tmp_path / "data_card.json").read_text(encoding="utf-8"))
    assert card["n_subjects_kept"] == 9 and card["contract"]["abp_saturation_samples"] == 10
    # con un umbral de saturación más largo, p000009 vuelve a entrar y todo se recalcula solo
    del tr; gc.collect()                                                     # Windows: liberar la memoria mapeada
    r2 = prepare_data(sat_samples=40, **kw)
    assert r2["excluded"] == [] and len(r2["kept"]) == 10
