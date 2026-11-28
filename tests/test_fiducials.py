import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.fiducials import detect_r_peaks, pat, ppg_points, ppg_timing, rr_hr, segment_d_features  # noqa: E402
from bp.preprocess import bandpass  # noqa: E402

FS = 125


def _synthetic(rr=0.8, delay=0.6, n=3750, invert_ecg=False):
    """ECG con picos R cada `rr` s y PPG cuyo pulso (gaussiana) está centrado `delay` s después de cada R."""
    t = np.arange(n) / FS
    r_times = np.arange(0.5, t[-1] - 1.0, rr)
    ecg = sum(np.exp(-0.5 * ((t - r) / 0.012) ** 2) for r in r_times)
    ppg = sum(np.exp(-0.5 * ((t - r - delay) / 0.08) ** 2) for r in r_times)
    ecg = -ecg if invert_ecg else ecg
    return t, r_times, ecg, ppg


def test_r_peaks_found_with_either_polarity():
    for invert in (False, True):
        _, r_times, ecg, _ = _synthetic(invert_ecg=invert)
        r, is_qs = detect_r_peaks(bandpass(ecg, "ecg"), return_qs=True)
        assert is_qs == invert                              # ECG invertido: sin onda positiva -> QS
        assert len(r) == len(r_times)
        assert np.abs(r / FS - r_times).max() < 0.02
        rr, hr = rr_hr(r)
        assert np.allclose(hr, 75, atol=2)


def test_rs_complex_marks_r_not_s():
    # complejo RS: R positiva de 0.3 y S de -0.5 que llega 30 ms después (S más profunda que R)
    t, r_times, _, _ = _synthetic()
    ecg = sum(0.3 * np.exp(-0.5 * ((t - r) / 0.008) ** 2) - 0.5 * np.exp(-0.5 * ((t - r - 0.03) / 0.008) ** 2)
              for r in r_times)
    r, is_qs = detect_r_peaks(bandpass(ecg, "ecg"), return_qs=True)
    assert not is_qs and len(r) == len(r_times)
    assert np.abs(r / FS - r_times).max() < 0.01          # en la R, no 30 ms después en la S


def test_pat_when_delay_exceeds_rr():
    # FC alta (RR 0.5 s) y retardo 0.6 s: el pulso de cada latido llega después del R siguiente
    _, _, ecg, ppg = _synthetic(rr=0.5, delay=0.6)
    r = detect_r_peaks(bandpass(ecg, "ecg"))
    p = pat(r, ppg_points(bandpass(ppg, "ppg")))
    assert len(p["r"]) >= len(r) - 2                          # casi todos los latidos emparejados
    # máxima pendiente de una gaussiana: centro - sigma = 0.6 - 0.08 = 0.52 s después del R
    assert abs(np.median(p["max_slope"]) - 0.52) < 0.03
    assert np.median(p["foot"]) < np.median(p["max_slope"]) < np.median(p["peak"])


def _triangles(period=0.8, rise=0.2, n=3750, skip=()):
    """Tren de pulsos triangulares: sube linealmente `rise` s y baja el resto del periodo. K teórico = 0.5."""
    t = np.arange(n) / FS
    phase = (t % period)
    x = np.where(phase < rise, phase / rise, 1 - (phase - rise) / (period - rise))
    for k in skip:                                        # pulso perdido: el ciclo k queda plano
        x[(t >= k * period) & (t < (k + 1) * period)] = 0.0
    return x


def test_ppg_timing_on_triangular_pulses():
    x = bandpass(_triangles(), "ppg")
    t = ppg_timing(x, ppg_points(x))
    assert abs(np.median(t["rise"]) - 0.2) < 0.03
    assert abs(np.median(t["descent"]) - 0.6) < 0.03
    assert abs(np.median(t["ppi"]) - 0.8) < 0.01
    assert abs(np.median(t["rise_frac"]) - 0.25) < 0.04
    assert abs(np.median(t["k"]) - 0.5) < 0.05             # triángulo: área media = mitad de la amplitud


def test_ppg_timing_skips_missing_pulse():
    x = bandpass(_triangles(skip=(10,)), "ppg")
    t = ppg_timing(x, ppg_points(x))
    assert len(t["ppi"]) > 0 and np.all(np.abs(t["ppi"] - 0.8) < 0.05)  # el hueco de 1.6 s no entra como ciclo
    f = segment_d_features(_triangles(skip=(10,)))
    assert 0.8 < f["frac_cycles_valid"] < 1.0 and abs(f["ppg_k"] - 0.5) < 0.05
