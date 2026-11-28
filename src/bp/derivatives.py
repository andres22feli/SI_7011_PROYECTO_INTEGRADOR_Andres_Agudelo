"""Features B/C: primera (VPG) y segunda (APG) derivada del PPG.

Por pulso (del valle al valle siguiente, con los puntos de `fiducials.ppg_points`):
- VPG: a1 = máximo (máxima pendiente de subida, el mismo punto que cierra el PAT); b1 = mínimo que le sigue
  (bajada más rápida). Amplitudes divididas por la amplitud del pulso (pico sistólico - valle), porque la ganancia
  del PPG de MIMIC no está calibrada; b1/a1 es invariante a escala.
- APG: a = primer máximo en la subida (antes de a1); b = mínimo siguiente (después de a1, hasta poco después del
  pico sistólico). b/a es el AIR de la literatura. Las ondas c, d y e no se usan (dependen de la muesca dicrótica).
Cada máximo / mínimo se refina con interpolación parabólica (resolución por debajo de la muestra de 8 ms).
"""
import numpy as np

from .fiducials import MAX_CYCLE, ppg_points
from .paths import FS
from .preprocess import bandpass

B_AFTER_PEAK = 0.05   # s: la onda b se busca hasta 50 ms después del pico sistólico


def parabolic(y: np.ndarray, i: int) -> tuple[float, float]:
    """Vértice de la parábola por y[i-1], y[i], y[i+1]: (posición fraccional, valor). Si i está en el borde, (i, y[i])."""
    if i <= 0 or i >= len(y) - 1:
        return float(i), float(y[i])
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2 * y1 + y2
    if den == 0:
        return float(i), float(y1)
    d = 0.5 * (y0 - y2) / den
    return i + d, float(y1 - 0.25 * (y0 - y2) * d)


def ppg_derivatives(ppg_f: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """VPG y APG por diferencias finitas centradas (np.gradient) sobre el PPG ya filtrado, en unidades/s y unidades/s²."""
    x = np.asarray(ppg_f, np.float64)
    vpg = np.gradient(x) * fs
    return vpg, np.gradient(vpg) * fs


def _extreme(y: np.ndarray, lo: int, hi: int, kind: str):
    """Máximo o mínimo de y[lo:hi] refinado; None si cae en el borde de la ventana (no es un extremo real)."""
    if hi - lo < 3:
        return None
    seg = y[lo:hi]
    k = int(np.argmax(seg) if kind == "max" else np.argmin(seg))
    if k == 0 or k == len(seg) - 1:
        return None
    return parabolic(y, lo + k)


def pulse_derivative_points(ppg_f: np.ndarray, pts: dict, fs: int = FS) -> list[dict]:
    """Por pulso: posiciones (s) y valores de a1, b1 (VPG) y a, b (APG); None en lo que no se detecta."""
    x = np.asarray(ppg_f, np.float64)
    vpg, apg = ppg_derivatives(x, fs)
    valley, ms, peak, foot = pts["valley"], pts["max_slope"], pts["peak"], pts["foot"]
    out = []
    for j in range(len(valley)):
        v0, i_ms, i_pk = int(round(valley[j] * fs)), int(round(ms[j] * fs)), int(round(peak[j] * fs))
        nxt = valley[j + 1] if j + 1 < len(valley) and valley[j + 1] - valley[j] <= MAX_CYCLE else None
        v1 = int(round(nxt * fs)) if nxt is not None else None
        amp = x[i_pk] - x[v0]
        rec = {"foot": foot[j], "amp": amp, "a1": None, "b1": None, "a": None, "b": None}
        if amp > 0:
            rec["a1"] = parabolic(vpg, i_ms)                                  # máximo de la VPG
            if v1 is not None:
                rec["b1"] = _extreme(vpg, i_pk, v1, "min")                    # bajada más rápida del ciclo
            rec["a"] = _extreme(apg, v0, i_ms + 1, "max")                     # onda a: antes de la máxima pendiente
            rec["b"] = _extreme(apg, i_ms, i_pk + int(B_AFTER_PEAK * fs) + 1, "min")   # onda b
        out.append(rec)
    return out


def _med(a) -> float:
    return float(np.median(a)) if len(a) else np.nan


def _iqr(a) -> float:
    return float(np.subtract(*np.percentile(a, [75, 25]))) if len(a) else np.nan


def segment_bc_features(ppg_raw: np.ndarray, fs: int = FS, band=None) -> dict:
    """Features VPG/APG de un segmento crudo: filtra (fase cero, `band` opcional), deriva y resume por mediana e IQR."""
    ppg_f = bandpass(ppg_raw, "ppg", band=band)
    pts = ppg_points(ppg_f, fs)
    rows = pulse_derivative_points(ppg_f, pts, fs)
    f = {k: [] for k in ("vpg_a1", "vpg_b1", "vpg_b1_a1", "t_b1", "apg_a", "apg_b", "apg_b_a")}
    n_ab = n_b1 = 0
    for r in rows:
        if r["a1"] is None:
            continue
        a1 = r["a1"][1]
        f["vpg_a1"].append(a1 / r["amp"])
        if r["b1"] is not None and a1 > 0:
            n_b1 += 1
            f["vpg_b1"].append(r["b1"][1] / r["amp"]); f["vpg_b1_a1"].append(r["b1"][1] / a1)
            f["t_b1"].append(r["b1"][0] / fs - r["foot"])
        if r["a"] is not None and r["b"] is not None and r["a"][1] > 0 and r["b"][1] < 0:
            n_ab += 1
            f["apg_a"].append(r["a"][1] / r["amp"]); f["apg_b"].append(r["b"][1] / r["amp"])
            f["apg_b_a"].append(r["b"][1] / r["a"][1])
    n = len(rows)
    res = {k: _med(v) for k, v in f.items()}
    res.update({"apg_b_a_iqr": _iqr(f["apg_b_a"]), "vpg_b1_a1_iqr": _iqr(f["vpg_b1_a1"]), "n_pulses_bc": n,
                "frac_ab_detected": n_ab / n if n else 0.0, "frac_b1_detected": n_b1 / n if n else 0.0})
    return res
