import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.fiducials import detect_r_peaks, pat, ppg_points, rr_hr  # noqa: E402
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
