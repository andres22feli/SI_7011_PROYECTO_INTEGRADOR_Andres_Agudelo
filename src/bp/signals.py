"""Señales crudas ya particionadas por paciente: cache/splits/{train,val,test}/.

Por partición se guardan solo los segmentos válidos y sin duplicados:
- ppg.npy, ecg.npy: (n, 3750) float32 crudos (sin filtro ni z-score).
- labels.npy: (n, 2) PAS, PAD en mmHg.
- index.npz: subject (id del paciente, str) y seg (n.º de segmento 0-29 dentro del paciente).
ABP no se guarda: las etiquetas ya vienen en data/labels.
"""
from pathlib import Path

import numpy as np

from .paths import DATA, N_SAMPLES, SPLITS

MODALITIES = ("ppg", "ecg")
SPLIT_NAMES = ("train", "val", "test")
FILES = ("ppg.npy", "ecg.npy", "labels.npy", "index.npz")


def _split_dir(split_name: str, out_dir: Path = SPLITS) -> Path:
    return Path(out_dir) / split_name


def splits_ready(out_dir: Path = SPLITS) -> bool:
    return all((_split_dir(k, out_dir) / f).exists() for k in SPLIT_NAMES for f in FILES)


def build_split_signals(split: dict[str, list[str]], masks: dict[str, np.ndarray], data_dir: Path = DATA,
                        out_dir: Path = SPLITS, overwrite: bool = False) -> dict:
    """Escribe las señales de cada partición. Si ya existen y overwrite=False, no recalcula."""
    if splits_ready(out_dir) and not overwrite:
        return {"built": False, **summary(out_dir)}
    for name in SPLIT_NAMES:
        ids = split[name]
        n = sum(int(masks[s].sum()) for s in ids)
        d = _split_dir(name, out_dir)
        d.mkdir(parents=True, exist_ok=True)
        arrs = {m: np.lib.format.open_memmap(d / f"{m}.npy", mode="w+", dtype=np.float32, shape=(n, N_SAMPLES))
                for m in MODALITIES}
        labels = np.empty((n, 2), np.float32)
        subject = np.empty(n, dtype="<U16")
        seg = np.empty(n, np.int16)
        pos = 0
        for sid in ids:
            m = np.asarray(masks[sid], bool)
            k = int(m.sum())
            sl = slice(pos, pos + k)
            for mod in MODALITIES:
                arrs[mod][sl] = np.load(Path(data_dir) / mod / f"{sid}_{mod}.npy")[m]
            labels[sl] = np.load(Path(data_dir) / "labels" / f"{sid}_labels.npy")[m]
            subject[sl], seg[sl] = sid, np.flatnonzero(m)
            pos += k
        for a in arrs.values():
            a.flush()
        del arrs
        np.save(d / "labels.npy", labels)
        np.savez(d / "index.npz", subject=subject, seg=seg)
    return {"built": True, **summary(out_dir)}


def load_split_signals(split_name: str, modalities=MODALITIES, out_dir: Path = SPLITS, mmap: bool = True) -> dict:
    """{'ppg': (n,3750), 'ecg': (n,3750), 'labels': (n,2), 'subject': (n,), 'seg': (n,)} de una partición."""
    d = _split_dir(split_name, out_dir)
    out = {m: np.load(d / f"{m}.npy", mmap_mode="r" if mmap else None) for m in modalities}
    idx = np.load(d / "index.npz")
    out.update(labels=np.load(d / "labels.npy"), subject=idx["subject"], seg=idx["seg"])
    return out


def summary(out_dir: Path = SPLITS) -> dict:
    res = {}
    for name in SPLIT_NAMES:
        idx = np.load(_split_dir(name, out_dir) / "index.npz")
        res[name] = {"n_subjects": int(len(np.unique(idx["subject"]))), "n_segments": int(len(idx["seg"]))}
    return res
