"""Filtro Butterworth pasa-banda de fase cero (sin z-score) para extraer features."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .paths import FILTERS, FS


def _sos(modality: str, filters: dict = FILTERS, fs: int = FS):
    band = filters[f"{modality}_band"]
    return butter(filters["order"], band, btype="band", fs=fs, output="sos")


def bandpass(x: np.ndarray, modality: str, filters: dict = FILTERS, fs: int = FS) -> np.ndarray:
    """x: (3750,) o (n, 3750) crudo -> misma forma, filtrado en float64.

    Fase cero (sosfiltfilt): no desplaza la señal en el tiempo, así los tiempos entre ECG y PPG
    (PAT) no se sesgan. Se filtra el segmento de 30 s completo antes de cortar ventanas.
    """
    return sosfiltfilt(_sos(modality, filters, fs), np.asarray(x, dtype=np.float64), axis=-1)
