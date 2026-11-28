"""Vector de features seleccionado en `Seleccion_features.ipynb`, tabla por partición, control de calidad y escalado.

Features (una fila por segmento de 30 s, PPG + ECG):
- pat_max_slope: PAT del pico R a la máxima pendiente del PPG (Parte 2).
- ppg_k: índice K del pulso (Parte 3).
- vpg_a1: máximo de la 1.ª derivada / amplitud del pulso (Parte 4).
- hr_fft: FC espectral del PPG (Parte 5).
- r21: A2/A1 del espectro del PPG (Parte 5).
Además se guarda hr_ecg (FC del ECG por RR), solo para el control de calidad.
"""
import json
from pathlib import Path

import numpy as np

from .derivatives import segment_bc_features
from .fiducials import segment_d_features, segment_e_features
from .paths import CACHE, SPLITS
from .signals import MANIFEST, SPLIT_NAMES, load_split_signals
from .spectral import segment_a_features

FEATURES = ("pat_max_slope", "ppg_k", "vpg_a1", "hr_fft", "r21")
FEATURE_VERSION = "1"          # subir si cambia cómo se calcula alguna feature: invalida la caché
FEATURES_DIR = CACHE / "features"
QC_HR_DIFF = 5.0               # lpm: |hr_fft - hr_ecg| máximo para aceptar el segmento


def segment_features(ppg_raw: np.ndarray, ecg_raw: np.ndarray) -> dict:
    """Las 5 features + hr_ecg de un segmento crudo (cada grupo filtra la señal como se decidió en su parte)."""
    e = segment_e_features(ppg_raw, ecg_raw)
    a = segment_a_features(ppg_raw)
    return {
        "pat_max_slope": e["pat_max_slope"],
        "ppg_k": segment_d_features(ppg_raw)["ppg_k"],
        "vpg_a1": segment_bc_features(ppg_raw)["vpg_a1"],
        "hr_fft": a["hr_fft"],
        "r21": a["r21"],
        "hr_ecg": e["hr_ecg"],
    }


def _chunk(split_name: str, start: int, stop: int, splits_dir: str) -> np.ndarray:
    """Calcula un bloque de filas (se ejecuta en paralelo; cada proceso abre las señales por su cuenta)."""
    s = load_split_signals(split_name, out_dir=Path(splits_dir))
    cols = FEATURES + ("hr_ecg",)
    return np.array([[segment_features(s["ppg"][i], s["ecg"][i])[c] for c in cols] for i in range(start, stop)],
                    dtype=np.float64)


def _fingerprint(splits_dir: Path) -> str:
    m = Path(splits_dir) / MANIFEST
    fp = json.loads(m.read_text(encoding="utf-8"))["fingerprint"] if m.exists() else "sin-manifest"
    return f"{fp}:v{FEATURE_VERSION}"


def build_feature_table(split_name: str, splits_dir: Path = SPLITS, out_dir: Path = FEATURES_DIR,
                        n_jobs: int = -1, chunk: int = 500, overwrite: bool = False) -> dict:
    """Tabla de features de una partición, guardada en out_dir/{split}.npz.

    Si ya existe para las mismas señales particionadas y la misma versión de features, solo se carga.
    Devuelve el dict de `load_feature_table` más 'built' (True si se calculó ahora).
    """
    from joblib import Parallel, delayed

    path = Path(out_dir) / f"{split_name}.npz"
    fp = _fingerprint(splits_dir)
    if path.exists() and not overwrite:
        t = load_feature_table(split_name, out_dir)
        if t["fingerprint"] == fp:
            return {**t, "built": False}
    s = load_split_signals(split_name, modalities=(), out_dir=splits_dir)
    n = len(s["seg"])
    blocks = Parallel(n_jobs=n_jobs)(delayed(_chunk)(split_name, a, min(a + chunk, n), str(splits_dir))
                                     for a in range(0, n, chunk))
    vals = np.concatenate(blocks) if blocks else np.empty((0, len(FEATURES) + 1))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(path, X=vals[:, :len(FEATURES)], hr_ecg=vals[:, -1], labels=s["labels"], subject=s["subject"],
             seg=s["seg"], feature_names=np.array(FEATURES), fingerprint=np.array(fp))
    return {**load_feature_table(split_name, out_dir), "built": True}


def load_feature_table(split_name: str, out_dir: Path = FEATURES_DIR) -> dict:
    """{'X': (n,5), 'hr_ecg', 'labels': (n,2) mmHg, 'subject', 'seg', 'feature_names', 'fingerprint'}."""
    d = np.load(Path(out_dir) / f"{split_name}.npz")
    out = {k: d[k] for k in ("X", "hr_ecg", "labels", "subject", "seg")}
    out["feature_names"] = tuple(str(v) for v in d["feature_names"])
    out["fingerprint"] = str(d["fingerprint"])
    return out


def quality_mask(t: dict, max_hr_diff: float = QC_HR_DIFF) -> np.ndarray:
    """True = segmento aceptado: todas las features finitas y FC espectral del PPG a <= max_hr_diff lpm de la del ECG.

    Usa solo las señales (nunca la etiqueta), así que se aplica igual a train, val y test.
    """
    finite = np.isfinite(t["X"]).all(axis=1) & np.isfinite(t["hr_ecg"])
    hr_fft = t["X"][:, t["feature_names"].index("hr_fft")]
    return finite & (np.abs(np.nan_to_num(hr_fft) - np.nan_to_num(t["hr_ecg"])) <= max_hr_diff)


class Standardizer:
    """z-score por columna con media y DE de train (equivale a sklearn StandardScaler: DE poblacional, ddof=0)."""

    def __init__(self, mean=None, std=None, names=None):
        self.mean = None if mean is None else np.asarray(mean, np.float64)
        self.std = None if std is None else np.asarray(std, np.float64)
        self.names = None if names is None else list(names)

    def fit(self, X: np.ndarray, names=None) -> "Standardizer":
        X = np.asarray(X, np.float64)
        self.mean, self.std = X.mean(0), X.std(0)
        self.std = np.where(self.std > 0, self.std, 1.0)
        self.names = list(names) if names is not None else None
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, np.float64) - self.mean) / self.std).astype(np.float32)

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, np.float64) * self.std + self.mean

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "names": self.names, "fit_on": "train"}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(d["mean"], d["std"], d.get("names"))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Standardizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["FEATURES", "FEATURE_VERSION", "FEATURES_DIR", "QC_HR_DIFF", "SPLIT_NAMES", "segment_features",
           "build_feature_table", "load_feature_table", "quality_mask", "Standardizer"]
