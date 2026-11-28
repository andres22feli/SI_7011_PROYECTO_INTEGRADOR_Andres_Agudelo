import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.spectral import segment_a_features  # noqa: E402

FS = 125
T = np.arange(3750) / FS


def _signal(f0=1.2, amps=(1.0, 0.5, 0.25), phi2=0.7, shift=0.0, noise=0.0):
    """Suma de cosenos en f0, 2f0, 3f0 (1.2 Hz cae justo en un bin con 30 s). La fase del 2.º armónico es phi2."""
    t = T + shift
    x = (amps[0] * np.cos(2 * np.pi * f0 * t) + amps[1] * np.cos(2 * np.pi * 2 * f0 * t + phi2)
         + amps[2] * np.cos(2 * np.pi * 3 * f0 * t))
    return x + noise * np.random.default_rng(0).normal(size=len(t)) + 5.0      # offset: el filtro lo quita


def test_hr_and_harmonic_ratios():
    f = segment_a_features(_signal())
    assert abs(f["hr_fft"] - 72.0) < 0.5
    assert abs(f["r21"] - 0.5) < 0.02 and abs(f["r31"] - 0.25) < 0.02
    assert f["frac_armonica"] > 0.95                     # señal limpia: casi toda la potencia en los armónicos
    assert abs(f["fase_21"] - 0.7) < 0.05


def test_relative_phase_does_not_depend_on_segment_start():
    a, b = segment_a_features(_signal(shift=0.0)), segment_a_features(_signal(shift=0.37))
    assert abs(a["fase_21"] - b["fase_21"]) < 0.05


def test_relative_phase_when_f0_falls_between_bins():
    # f0 = 1.25 Hz cae entre dos bins (resolución 1/30 Hz): con la fase del bin más cercano, φ2 - 2φ1 saltaba ~π
    for f0 in (1.21, 1.25, 1.27):
        f = segment_a_features(_signal(f0=f0, phi2=0.7))
        assert abs(np.angle(np.exp(1j * (f["fase_21"] - 0.7)))) < 0.15, (f0, f["fase_21"])
        assert abs(f["r21"] - 0.5) < 0.03


def test_noise_raises_entropy_and_lowers_harmonic_fraction():
    clean, noisy = segment_a_features(_signal()), segment_a_features(_signal(noise=1.0))
    assert noisy["entropia_espectral"] > clean["entropia_espectral"]
    assert noisy["frac_armonica"] < clean["frac_armonica"]


def test_dominant_second_harmonic_doubles_hr():
    # si el 2.º armónico es más fuerte que la fundamental, f0 cae en 2*f0: por eso se compara con la FC del ECG
    f = segment_a_features(_signal(amps=(0.3, 1.0, 0.2)))
    assert abs(f["hr_fft"] - 144.0) < 1.0
