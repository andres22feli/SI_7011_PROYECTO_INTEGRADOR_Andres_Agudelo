import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.derivatives import parabolic, segment_bc_features  # noqa: E402

FS = 125


def test_parabolic_finds_vertex_between_samples():
    x = np.arange(20, dtype=float)
    y = -(x - 10.3) ** 2 + 5.0
    pos, val = parabolic(y, int(np.argmax(y)))
    assert abs(pos - 10.3) < 1e-9 and abs(val - 5.0) < 1e-9


def _gaussian_pulses(sigma=0.08, period=0.8, n=3750):
    """Tren de pulsos gaussianos. Para una gaussiana: APG a = 2e^{-3/2}/σ² (en μ − √3σ), b = −1/σ² (en μ),
    así que b/a = −e^{3/2}/2 ≈ −2.24; y en la VPG el mínimo es el espejo del máximo: b1/a1 = −1."""
    t = np.arange(n) / FS
    centers = np.arange(0.4, t[-1], period)
    return sum(np.exp(-0.5 * ((t - c) / sigma) ** 2) for c in centers)


def test_bc_features_on_gaussian_pulses():
    f = segment_bc_features(_gaussian_pulses())
    assert f["frac_ab_detected"] > 0.9 and f["frac_b1_detected"] > 0.9
    assert abs(f["apg_b_a"] - (-np.exp(1.5) / 2)) < 0.25
    assert abs(f["vpg_b1_a1"] + 1.0) < 0.1
    assert f["vpg_a1"] > 0 and f["apg_a"] > 0 and f["apg_b"] < 0


def test_band_parameter_changes_filter():
    x = _gaussian_pulses(sigma=0.03)               # pulso angosto: tiene energía por encima de 8 Hz
    f8, f10 = segment_bc_features(x, band=[0.5, 8.0]), segment_bc_features(x, band=[0.5, 10.0])
    assert f10["vpg_a1"] > f8["vpg_a1"]             # con más banda, la pendiente máxima se atenúa menos
