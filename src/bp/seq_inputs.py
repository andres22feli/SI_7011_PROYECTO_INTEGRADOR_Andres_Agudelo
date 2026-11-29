"""Entradas de señal para la GRU (propuesta 2): PPG y ECG de 30 s filtrados y con z-score por segmento y canal.

- Filtro: el mismo Butterworth de fase cero que usan las features (`preprocess.bandpass`: PPG 0.5–8 Hz, ECG 0.5–40 Hz).
- z-score por segmento y canal: a cada PPG (y a cada ECG) de 30 s se le resta su media y se divide por su DE. Quita la
  amplitud absoluta, que depende del sensor y del paciente, y deja la forma de la onda. La información de amplitud que
  sí importa ya va en las features.
- Se guardan TODAS las filas de cada partición, en el mismo orden que `cache/splits` y que la tabla de features; el
  control de calidad (`features.quality_mask`) se aplica después con la misma máscara que a las features.
- Caché en cache/seq_inputs/{split}.npy, (n, 2, 3750) float16 (los valores z quedan en ±10, así que float16 basta y ocupa
  la mitad). Se recalcula sola si cambian las señales particionadas, el filtro o SEQ_VERSION.
"""
import json
import os
from pathlib import Path

import numpy as np

from .paths import CACHE, FILTERS, N_SAMPLES, SPLITS
from .preprocess import bandpass
from .signals import MANIFEST, MODALITIES, load_split_signals

SEQ_VERSION = "1"              # subir si cambia cómo se preparan las señales: invalida la caché
SEQ_DIR = CACHE / "seq_inputs"
CHANNELS = MODALITIES          # ("ppg", "ecg"): canal 0 = PPG, canal 1 = ECG
EPS = 1e-6


def prepare_segments(ppg: np.ndarray, ecg: np.ndarray, filters: dict = FILTERS) -> np.ndarray:
    """ppg, ecg: (n, T) crudos -> (n, 2, T) float32 filtrados y con z-score por segmento y canal."""
    out = np.empty((len(ppg), len(CHANNELS), ppg.shape[-1]), np.float32)
    for c, (mod, x) in enumerate(zip(CHANNELS, (ppg, ecg))):
        f = bandpass(np.asarray(x), mod, filters)
        mu, sd = f.mean(axis=-1, keepdims=True), f.std(axis=-1, keepdims=True)
        out[:, c] = (f - mu) / (sd + EPS)      # un segmento plano queda en 0 (no NaN)
    return out


def _fingerprint(splits_dir: Path, filters: dict = FILTERS) -> str:
    m = Path(splits_dir) / MANIFEST
    fp = json.loads(m.read_text(encoding="utf-8"))["fingerprint"] if m.exists() else "sin-manifest"
    return f"{fp}:v{SEQ_VERSION}:{json.dumps(filters, sort_keys=True)}"


def _meta_path(split_name: str, out_dir: Path) -> Path:
    return Path(out_dir) / f"{split_name}.json"


def build_seq_inputs(split_name: str, splits_dir: Path = SPLITS, out_dir: Path = SEQ_DIR, chunk: int = 1000,
                     overwrite: bool = False, filters: dict = FILTERS) -> dict:
    """Prepara y guarda las señales de una partición; si ya están para las mismas señales y versión, no recalcula.

    Devuelve {'path', 'n', 'built'}. Se escribe en un .tmp y al final se reemplaza (Windows no deja reemplazar un
    archivo abierto como memoria mapeada).
    """
    out_dir = Path(out_dir)
    path, meta = out_dir / f"{split_name}.npy", _meta_path(split_name, out_dir)
    fp = _fingerprint(splits_dir, filters)
    if path.exists() and meta.exists() and not overwrite:
        if json.loads(meta.read_text(encoding="utf-8")).get("fingerprint") == fp:
            return {"path": path, "n": int(json.loads(meta.read_text(encoding="utf-8"))["n"]), "built": False}
    s = load_split_signals(split_name, out_dir=splits_dir)
    n = len(s["seg"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{split_name}.npy.tmp"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, len(CHANNELS), N_SAMPLES))
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        arr[a:b] = prepare_segments(s["ppg"][a:b], s["ecg"][a:b], filters)
    arr.flush()
    subject, seg = s["subject"], s["seg"]
    del arr, s                                  # cierra los archivos mapeados antes de reemplazar
    os.replace(tmp, path)
    np.savez(out_dir / f"{split_name}_index.npz", subject=subject, seg=seg)
    meta.write_text(json.dumps({"fingerprint": fp, "n": n, "channels": list(CHANNELS), "dtype": "float16"}),
                    encoding="utf-8")
    return {"path": path, "n": n, "built": True}


def load_seq_inputs(split_name: str, out_dir: Path = SEQ_DIR, mask: np.ndarray | None = None) -> dict:
    """{'X': (n, 2, T) float32, 'subject', 'seg'}; con `mask` (la de calidad de las features) solo esas filas."""
    out_dir = Path(out_dir)
    X = np.load(out_dir / f"{split_name}.npy", mmap_mode="r")
    idx = np.load(out_dir / f"{split_name}_index.npz")
    subject, seg = idx["subject"], idx["seg"]
    if mask is not None:
        mask = np.asarray(mask, bool)
        assert len(mask) == len(X), "la máscara no corresponde a esta partición"
        X, subject, seg = X[mask], subject[mask], seg[mask]
    return {"X": np.asarray(X, dtype=np.float32), "subject": subject, "seg": seg}
