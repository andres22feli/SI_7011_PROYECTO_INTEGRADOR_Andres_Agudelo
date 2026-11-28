"""Puntos fiduciales de ECG y PPG y feature E: PAT (ECG -> PPG), intervalos RR y frecuencia cardíaca.

Todas las funciones reciben señales ya filtradas con `preprocess.bandpass` (fase cero, sin z-score)
y devuelven tiempos en segundos.
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .paths import FS
from .preprocess import bandpass

MIN_RR = 0.3      # s: frecuencia cardíaca máxima de 200 lpm
# s: ventana tras el pico R donde se busca su pulso PPG. En MIMIC-BP el retardo R -> máxima pendiente
# observado es ~0.57 s (p10-p90 0.51-0.63 s en 60 pacientes), mayor que el RR cuando la FC es alta:
# el pulso de un latido llega después del R siguiente. Por eso la ventana no se corta en el R siguiente.
PAT_WINDOW = (0.35, 1.0)


def _moving_average(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, mode="same")


QS_RATIO = 0.25   # si la onda positiva es < 25 % de la negativa, el QRS es tipo QS (sin onda R real)


def detect_r_peaks(ecg_f: np.ndarray, fs: int = FS, return_qs: bool = False):
    """Índices de los picos R. Estilo Pan-Tompkins simplificado.

    1. Banda 5-15 Hz (donde está la energía del QRS) solo para localizar.
    2. Derivada al cuadrado + media móvil de 0.1 s -> envolvente de energía del QRS.
    3. Picos de la envolvente separados al menos MIN_RR, con umbral relativo.
    4. Se ubica el pico R en el ECG 0.5-40 Hz: el **máximo positivo** del QRS. Aunque la onda S sea más
       profunda que la R (complejos RS, frecuentes en MIMIC-BP), se marca la R, que llega ~20-40 ms antes.
       Solo si casi no hay deflexión positiva (positivo < QS_RATIO x negativo: complejo QS o derivación
       invertida) se marca el valle principal del QRS, porque no existe una onda R.

    Con return_qs=True devuelve (índices, es_qs).
    """
    ecg_f = np.asarray(ecg_f, np.float64)
    qrs = sosfiltfilt(butter(3, [5, 15], btype="band", fs=fs, output="sos"), ecg_f)
    env = _moving_average(np.gradient(qrs) ** 2, max(1, int(0.1 * fs)))
    cand, _ = find_peaks(env, distance=int(MIN_RR * fs), height=0.3 * np.percentile(env, 99))
    if len(cand) == 0:
        return (cand, False) if return_qs else cand
    half = int(0.08 * fs)
    win = [slice(max(0, c - half), min(len(ecg_f), c + half + 1)) for c in cand]
    pos = np.median([ecg_f[w].max() for w in win])
    neg = np.median([-ecg_f[w].min() for w in win])
    is_qs = bool(pos < QS_RATIO * neg)
    sign = -1.0 if is_qs else 1.0
    r = np.unique(np.array([w.start + int(np.argmax(sign * ecg_f[w])) for w in win]))
    return (r, is_qs) if return_qs else r


def ppg_points(ppg_f: np.ndarray, fs: int = FS) -> dict:
    """Por pulso: máxima pendiente (pico de la 1.ª derivada), pico sistólico y pie (tangentes que se cruzan).

    Devuelve tiempos en s: {'max_slope', 'peak', 'foot'} (arrays de igual largo, uno por pulso).
    """
    x = np.asarray(ppg_f, np.float64)
    vpg = np.gradient(x) * fs
    ms, _ = find_peaks(vpg, distance=int(MIN_RR * fs), height=0.3 * np.percentile(vpg, 99))
    t_ms, t_pk, t_ft = [], [], []
    before, after = int(0.3 * fs), int(0.35 * fs)
    for i in ms:
        if i - before < 0 or i + after >= len(x):
            continue                              # pulso incompleto en el borde del segmento
        lo = i - before + int(np.argmin(x[i - before:i + 1]))       # valle previo
        pk = i + int(np.argmax(x[i:i + after]))                      # pico sistólico
        # pie: cruce de la tangente en la máxima pendiente con la horizontal del valle
        foot = i - (x[i] - x[lo]) / vpg[i] * fs
        t_ms.append(i / fs); t_pk.append(pk / fs); t_ft.append(foot / fs)
    return {"max_slope": np.array(t_ms), "peak": np.array(t_pk), "foot": np.array(t_ft)}


def pat(r_idx: np.ndarray, pts: dict, fs: int = FS, window=PAT_WINDOW) -> dict:
    """PAT por latido: tiempo desde cada pico R hasta el pie, la máxima pendiente y el pico del PPG.

    Cada R se empareja con el primer pulso (por máxima pendiente) dentro de `window`.
    Los latidos sin pulso emparejado quedan fuera. Devuelve {'r', 'foot', 'max_slope', 'peak'} en s.
    """
    r_t = np.asarray(r_idx) / fs
    out = {"r": [], "foot": [], "max_slope": [], "peak": []}
    ms = pts["max_slope"]
    for r in r_t:
        j = np.flatnonzero((ms > r + window[0]) & (ms < r + window[1]))
        if len(j) == 0:
            continue
        j = j[0]
        out["r"].append(r)
        for key in ("foot", "max_slope", "peak"):
            out[key].append(pts[key][j] - r)
    return {k: np.array(v) for k, v in out.items()}


def rr_hr(r_idx: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """Intervalos RR (s) y frecuencia cardíaca instantánea (lpm)."""
    rr = np.diff(np.asarray(r_idx)) / fs
    return rr, 60.0 / rr


def segment_e_features(ppg_raw: np.ndarray, ecg_raw: np.ndarray, fs: int = FS) -> dict:
    """Feature E de un segmento crudo: filtra (fase cero), detecta puntos y resume con mediana e IQR."""
    ecg_f, ppg_f = bandpass(ecg_raw, "ecg"), bandpass(ppg_raw, "ppg")
    r, is_qs = detect_r_peaks(ecg_f, fs, return_qs=True)
    pts = ppg_points(ppg_f, fs)
    p = pat(r, pts, fs)
    rr, hr = rr_hr(r, fs)
    pulse_hr = 60.0 / np.diff(pts["max_slope"]) if len(pts["max_slope"]) > 1 else np.array([])
    med = lambda a: float(np.median(a)) if len(a) else np.nan
    iqr = lambda a: float(np.subtract(*np.percentile(a, [75, 25]))) if len(a) else np.nan
    return {
        "pat_foot": med(p["foot"]), "pat_max_slope": med(p["max_slope"]), "pat_peak": med(p["peak"]),
        "pat_max_slope_iqr": iqr(p["max_slope"]),
        "rr": med(rr), "rr_iqr": iqr(rr), "hr_ecg": med(hr), "hr_ppg": med(pulse_hr),
        "n_r": int(len(r)), "n_pulses": int(len(pts["max_slope"])), "ecg_qs": float(is_qs),
        "frac_matched": float(len(p["r"]) / len(r)) if len(r) else 0.0,
    }
