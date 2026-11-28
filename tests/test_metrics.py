import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.metrics import mae_by_range, paper_metrics, per_patient_metrics  # noqa: E402


def test_paper_metrics_on_known_errors():
    y = np.full((4, 2), 100.0)
    pred = y + np.array([[2, -1], [-2, 1], [4, -1], [-4, 1]], float)
    m = paper_metrics(pred, y)
    assert m["mae_pas"] == pytest.approx(3.0) and m["mae_std_pas"] == pytest.approx(1.0)
    assert m["me_pas"] == pytest.approx(0.0) and m["me_std_pas"] == pytest.approx(np.sqrt(10))
    assert m["mae_pad"] == pytest.approx(1.0) and m["mae_std_pad"] == pytest.approx(0.0)
    assert m["iso_pas"] and m["iso_pad"]                   # |ME| <= 5 y STD <= 8


def test_iso_fails_with_large_spread_or_bias():
    y = np.full((100, 2), 100.0)
    rng = np.random.default_rng(0)
    assert not paper_metrics(y + rng.normal(0, 12, size=(100, 2)), y)["iso_pas"]   # STD 12 > 8
    assert not paper_metrics(y + 6.0, y)["iso_pas"]                                # ME 6 > 5


def test_per_patient_discounts_each_patient_bias():
    patient = np.repeat([0, 1], 30)
    y = np.full((60, 2), 100.0)
    pred = y + np.where(patient[:, None] == 0, 5.0, -3.0)
    pp, pooled = per_patient_metrics(pred, y, patient), paper_metrics(pred, y)
    assert pp["mae_pas"] == pytest.approx(4.0) and pp["me_pas"] == pytest.approx(1.0)
    assert pp["de_pas"] == pytest.approx(0.0)              # sesgo constante por paciente -> DE por paciente 0
    assert pooled["me_std_pas"] == pytest.approx(4.0)      # la STD agrupada sí lo ve


def test_mae_by_range_bins():
    y = np.array([[95.0, 50], [105, 55], [108, 60], [125, 70]])
    pred = np.full_like(y, 110.0)
    rows = {r["rango"]: r for r in mae_by_range(pred, y, "pas")}
    assert set(rows) == {"(90, 100]", "(100, 110]", "(120, 130]"}
    assert rows["(100, 110]"]["segmentos"] == 2 and rows["(100, 110]"]["MAE"] == pytest.approx(3.5)
    assert rows["(90, 100]"]["ME"] == pytest.approx(15.0)
