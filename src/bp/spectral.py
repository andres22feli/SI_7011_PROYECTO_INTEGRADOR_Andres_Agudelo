"""Feature A: espectro del PPG (FFT de los 30 s del segmento).

El PPG es casi periódico: su espectro se concentra en la frecuencia fundamental f0 (la FC) y en sus armónicos 2f0, 3f0.
La forma del pulso queda en cuánta amplitud tiene cada armónico respecto al primero y en su fase relativa.

- Señal: PPG filtrado 0.5-15 Hz de fase cero (quita la deriva y deja plana la zona de los 3 primeros armónicos;
  con 0.5-8 Hz el 3.er armónico de una FC alta caería en la zona que el filtro atenúa), sin la media y con ventana de Hann.
- FFT de las 3 750 muestras: resolución 1/30 s = 0.033 Hz. Amplitudes, no potencias.
- f0: máximo de amplitud entre 0.5 y 3 Hz (30-180 lpm), refinado con interpolación parabólica.
- Armónicos k = 1, 2, 3: máximo a +-0.1 Hz de k*f0. Hasta el 3.º para que todos los segmentos tengan las mismas features.
"""
import numpy as np

from .derivatives import parabolic
from .paths import FS
from .preprocess import bandpass

SPECTRUM_BAND = [0.5, 15.0]   # Hz: filtro previo al espectro
F0_RANGE = (0.5, 3.0)         # Hz: búsqueda de la fundamental (30-180 lpm)
HARM_TOL = 0.1                # Hz: ventana alrededor de k*f0
N_HARM = 3
POWER_BAND = (0.5, 8.0)       # Hz: banda para la fracción armónica y la entropía


def ppg_spectrum(x_f: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frecuencias, amplitud, fase) de la FFT con ventana de Hann. Amplitud escalada para que un coseno de amplitud A dé A."""
    x = np.asarray(x_f, np.float64)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return f, np.abs(X) * 2 / w.sum(), np.angle(X)


def fundamental(f: np.ndarray, amp: np.ndarray, f_range=F0_RANGE) -> float:
    """f0 (Hz): pico más alto en f_range, refinado con interpolación parabólica entre bins."""
    idx = np.flatnonzero((f >= f_range[0]) & (f <= f_range[1]))
    i = idx[int(np.argmax(amp[idx]))]
    pos, _ = parabolic(amp, i)
    return float(np.interp(pos, np.arange(len(f)), f))


def harmonics(f: np.ndarray, amp: np.ndarray, phase: np.ndarray, f0: float, n: int = N_HARM, tol: float = HARM_TOL):
    """Por armónico k = 1..n: (frecuencia, amplitud, fase) del máximo a +-tol de k*f0 (NaN si se sale del espectro)."""
    out = []
    for k in range(1, n + 1):
        m = np.flatnonzero(np.abs(f - k * f0) <= tol)
        if len(m) == 0:
            out.append((np.nan, np.nan, np.nan))
            continue
        i = m[int(np.argmax(amp[m]))]
        out.append((f[i], amp[i], phase[i]))
    return np.array(out)


def dft_at(x_f: np.ndarray, freq: float, fs: int = FS) -> complex:
    """Coeficiente de Fourier (con Hann) en una frecuencia exacta, no en el bin más cercano.

    La fase del bin más cercano se desvía hasta ±π/2 cuando la frecuencia cae entre bins, y en φ2 - 2φ1 eso produce
    saltos de π según dónde cae f0 respecto a la rejilla. Evaluando en k*f0 exacto, la fase relativa es consistente.
    """
    x = np.asarray(x_f, np.float64)
    x = x - x.mean()
    w = np.hanning(len(x))
    n = np.arange(len(x))
    return complex(np.sum(x * w * np.exp(-2j * np.pi * freq * n / fs)) * 2 / w.sum())


def segment_a_features(ppg_raw: np.ndarray, fs: int = FS) -> dict:
    """Features espectrales de un segmento crudo de PPG.

    f0 sale del espectro (pico + interpolación parabólica); amplitud y fase de cada armónico se evalúan en k*f0 exacto.
    """
    x = bandpass(ppg_raw, "ppg", band=SPECTRUM_BAND)
    f, amp, phase = ppg_spectrum(x, fs)
    f0 = fundamental(f, amp)
    c = [dft_at(x, k * f0, fs) for k in range(1, N_HARM + 1)]
    a1, a2, a3 = (abs(v) for v in c)
    phi = [np.angle(v) for v in c]
    power = amp ** 2
    band = (f >= POWER_BAND[0]) & (f <= POWER_BAND[1])
    near = np.zeros_like(band)
    for k in range(1, N_HARM + 1):
        near |= np.abs(f - k * f0) <= HARM_TOL
    p = power[band] / power[band].sum()
    fase = float(np.angle(np.exp(1j * (phi[1] - 2 * phi[0]))))       # φ2 - 2φ1 envuelta a [-π, π]
    return {
        "hr_fft": f0 * 60,
        "r21": float(a2 / a1), "r31": float(a3 / a1),
        "frac_armonica": float(power[band & near].sum() / power[band].sum()),
        "entropia_espectral": float(-(p * np.log(p + 1e-20)).sum() / np.log(len(p))),
        "fase_21": fase, "cos_fase_21": float(np.cos(fase)),
    }
