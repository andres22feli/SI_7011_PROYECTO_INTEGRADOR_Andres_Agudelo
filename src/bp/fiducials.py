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

    Devuelve tiempos en s: {'max_slope', 'peak', 'foot', 'valley'} (arrays de igual largo, uno por pulso).
    'valley' es el mínimo previo a la subida (muestra exacta); 'foot' es el pie por tangentes (puede caer entre muestras).
    """
    x = np.asarray(ppg_f, np.float64)
    vpg = np.gradient(x) * fs
    ms, _ = find_peaks(vpg, distance=int(MIN_RR * fs), height=0.3 * np.percentile(vpg, 99))
    t_ms, t_pk, t_ft, t_lo = [], [], [], []
    before, after = int(0.3 * fs), int(0.35 * fs)
    for i in ms:
        if i - before < 0 or i + after >= len(x):
            continue                              # pulso incompleto en el borde del segmento
        lo = i - before + int(np.argmin(x[i - before:i + 1]))       # valle previo
        pk = i + int(np.argmax(x[i:i + after]))                      # pico sistólico
        # pie: cruce de la tangente en la máxima pendiente con la horizontal del valle
        foot = i - (x[i] - x[lo]) / vpg[i] * fs
        t_ms.append(i / fs); t_pk.append(pk / fs); t_ft.append(foot / fs); t_lo.append(lo / fs)
    return {"max_slope": np.array(t_ms), "peak": np.array(t_pk), "foot": np.array(t_ft), "valley": np.array(t_lo)}


MAX_CYCLE = 2.0       # s: un ciclo de más de 2 s (30 lpm) se considera pulso perdido
CYCLE_TOL = 0.3       # el ciclo debe estar a ±30 % del ciclo mediano del segmento (evita pulsos perdidos o dobles)


def ppg_timing(ppg_f: np.ndarray, pts: dict, fs: int = FS) -> dict:
    """Feature D por pulso: tiempos del PPG y PPG-K.

    - rise: pico sistólico - pie (por tangentes) del mismo pulso.
    - descent: pie del pulso siguiente - pico sistólico.
    - ppi: intervalo entre picos sistólicos consecutivos.
    - rise_frac, descent_frac: rise y descent divididos por ppi.
    - k: PPG-K = (P_m - P_min) / (P_max - P_min) en el ciclo valle -> valle siguiente;
      P_m = promedio de las muestras del ciclo (área / T), P_min = mínimo del ciclo (el valle), P_max = pico sistólico.
    'rise' tiene un valor por pulso; las demás, uno por ciclo válido (pulso y siguiente consecutivos, ciclo
    entre MIN_RR y MAX_CYCLE y a ±CYCLE_TOL del ciclo mediano). 'cycle' guarda (inicio, fin, pico) en s para graficar.
    """
    x = np.asarray(ppg_f, np.float64)
    foot, peak, valley = pts["foot"], pts["peak"], pts["valley"]
    out = {"rise": peak - foot, "descent": [], "ppi": [], "rise_frac": [], "descent_frac": [], "k": [], "cycle": []}
    if len(foot) < 2:
        return {k: np.array(v) for k, v in out.items()}
    gaps = np.diff(foot)
    med_gap = np.median(gaps)
    for j, gap in enumerate(gaps):
        if not (MIN_RR <= gap <= MAX_CYCLE and abs(gap - med_gap) <= CYCLE_TOL * med_gap):
            continue
        v0, v1, pk = int(round(valley[j] * fs)), int(round(valley[j + 1] * fs)), int(round(peak[j] * fs))
        if not (v0 < pk < v1):
            continue
        # P_min = mínimo del ciclo (en un ciclo normal es el valle; si el valle siguiente queda más bajo por la
        # línea base, usar el primer valle daría K < 0)
        p_min, p_max, p_m = x[v0:v1].min(), x[pk], x[v0:v1].mean()
        if p_max <= p_min:
            continue
        ppi = peak[j + 1] - peak[j]
        descent = foot[j + 1] - peak[j]
        out["descent"].append(descent); out["ppi"].append(ppi)
        out["rise_frac"].append((peak[j] - foot[j]) / ppi); out["descent_frac"].append(descent / ppi)
        out["k"].append((p_m - p_min) / (p_max - p_min)); out["cycle"].append((valley[j], valley[j + 1], peak[j]))
    return {k: np.array(v) for k, v in out.items()}


def _med(a) -> float:
    return float(np.median(a)) if len(a) else np.nan


def _iqr(a) -> float:
    return float(np.subtract(*np.percentile(a, [75, 25]))) if len(a) else np.nan


def segment_d_features(ppg_raw: np.ndarray, fs: int = FS) -> dict:
    """Feature D de un segmento crudo: filtra el PPG (fase cero, sin z-score) y resume por mediana e IQR."""
    ppg_f = bandpass(ppg_raw, "ppg")
    pts = ppg_points(ppg_f, fs)
    t = ppg_timing(ppg_f, pts, fs)
    n = len(pts["foot"])
    return {
        "rise_time": _med(t["rise"]), "rise_time_iqr": _iqr(t["rise"]),
        "descent_time": _med(t["descent"]), "descent_time_iqr": _iqr(t["descent"]),
        "ppi": _med(t["ppi"]), "ppi_iqr": _iqr(t["ppi"]),
        "rise_frac": _med(t["rise_frac"]), "descent_frac": _med(t["descent_frac"]),
        "ppg_k": _med(t["k"]), "ppg_k_iqr": _iqr(t["k"]),
        "n_pulses_d": int(n), "frac_cycles_valid": float(len(t["k"]) / (n - 1)) if n > 1 else 0.0,
    }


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
