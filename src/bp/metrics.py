"""Métricas de error en mmHg: formato del artículo de MIMIC-BP, por paciente, criterio ISO y error por rango de presión.

Error = predicción - real (positivo = sobreestima).
- Formato del artículo (Sanches et al. 2024, tabla 6), sobre todos los segmentos juntos:
  MAE ± STD (STD del error absoluto) y ME ± STD (STD del error con signo).
- Por paciente (definición del anteproyecto): MAE, ME y DE de cada paciente, promediados sobre pacientes.
- ISO 81060-2:2018: |ME| <= 5 mmHg y STD del error <= 8 mmHg.
"""
import numpy as np

TARGETS = ("pas", "pad")
ISO_ME, ISO_STD = 5.0, 8.0


def _err(pred, y) -> np.ndarray:
    return np.asarray(pred, np.float64) - np.asarray(y, np.float64)


def paper_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    """pred, y: (n, 2) en mmHg (PAS, PAD). Métricas agrupadas sobre todos los segmentos, como en el artículo."""
    e = _err(pred, y)
    out = {"n_segments": int(len(e))}
    for j, t in enumerate(TARGETS):
        a = np.abs(e[:, j])
        out[f"mae_{t}"], out[f"mae_std_{t}"] = float(a.mean()), float(a.std())
        out[f"me_{t}"], out[f"me_std_{t}"] = float(e[:, j].mean()), float(e[:, j].std())
        out[f"iso_{t}"] = bool(abs(out[f"me_{t}"]) <= ISO_ME and out[f"me_std_{t}"] <= ISO_STD)
    return out


def per_patient_metrics(pred: np.ndarray, y: np.ndarray, patient: np.ndarray) -> dict:
    """MAE, ME y DE de cada paciente, promediados sobre pacientes (la DE por paciente descuenta el sesgo de cada uno,
    así que es optimista; para el criterio ISO se usa la STD agrupada de `paper_metrics`)."""
    e = _err(pred, y)
    patient = np.asarray(patient)
    ids = np.unique(patient)
    mae = np.empty((len(ids), 2)); me = np.empty_like(mae); de = np.empty_like(mae)
    for i, p in enumerate(ids):
        ep = e[patient == p]
        mae[i], me[i], de[i] = np.abs(ep).mean(0), ep.mean(0), ep.std(0)
    out = {"n_patients": int(len(ids))}
    for j, t in enumerate(TARGETS):
        out[f"mae_{t}"], out[f"me_{t}"], out[f"de_{t}"] = float(mae[:, j].mean()), float(me[:, j].mean()), float(de[:, j].mean())
    return out


def mae_by_range(pred: np.ndarray, y: np.ndarray, target: str, width: float = 10.0) -> list[dict]:
    """MAE por tramo de presión real de `width` mmHg, como las tablas 7 y 8 del artículo. Tramos (a, b]."""
    j = TARGETS.index(target)
    real, a = np.asarray(y, np.float64)[:, j], np.abs(_err(pred, y)[:, j])
    lo = np.floor((real.min() - 1e-9) / width) * width
    hi = np.ceil(real.max() / width) * width
    rows = []
    for b0 in np.arange(lo, hi, width):
        m = (real > b0) & (real <= b0 + width)
        if m.any():
            rows.append({"rango": f"({b0:.0f}, {b0 + width:.0f}]", "segmentos": int(m.sum()),
                         "% segmentos": 100 * float(m.mean()), "MAE": float(a[m].mean()),
                         "ME": float(_err(pred, y)[m, j].mean())})
    return rows
