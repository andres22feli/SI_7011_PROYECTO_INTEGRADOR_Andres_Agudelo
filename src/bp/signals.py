"""Señales crudas ya particionadas por paciente: cache/splits/{train,val,test}/.

Por partición se guardan solo los segmentos válidos y sin duplicados:
- ppg.npy, ecg.npy: (n, 3750) float32 crudos (sin filtro ni z-score).
- labels.npy: (n, 2) PAS, PAD en mmHg.
- index.npz: subject (id del paciente, str) y seg (n.º de segmento 0-29 dentro del paciente).
ABP no se guarda: las etiquetas ya vienen en data/labels.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .paths import DATA, N_SAMPLES, SPLITS

MODALITIES = ("ppg", "ecg")
SPLIT_NAMES = ("train", "val", "test")
FILES = ("ppg.npy", "ecg.npy", "labels.npy", "index.npz")
MANIFEST = "manifest.json"


def _split_dir(split_name: str, out_dir: Path = SPLITS) -> Path:
    return Path(out_dir) / split_name


def fingerprint(split: dict[str, list[str]], masks: dict[str, np.ndarray]) -> str:
    """Huella de la partición y de los segmentos válidos: si cambia algo (p. ej. un criterio del contrato), cambia."""
    h = hashlib.sha1()
    for name in SPLIT_NAMES:
        for sid in split[name]:
            h.update(f"{name}:{sid}:".encode())
            h.update(np.asarray(masks[sid], bool).tobytes())
    return h.hexdigest()


def splits_ready(out_dir: Path = SPLITS, fp: str | None = None) -> bool:
    files_ok = all((_split_dir(k, out_dir) / f).exists() for k in SPLIT_NAMES for f in FILES)
    if not files_ok or fp is None:
        return files_ok
    m = Path(out_dir) / MANIFEST
    return m.exists() and json.loads(m.read_text(encoding="utf-8")).get("fingerprint") == fp


def build_split_signals(split: dict[str, list[str]], masks: dict[str, np.ndarray], data_dir: Path = DATA,
                        out_dir: Path = SPLITS, overwrite: bool = False) -> dict:
    """Escribe las señales de cada partición.

    Si ya existen para la misma partición y los mismos segmentos válidos, no recalcula. Si cambió algo
    (otro criterio del contrato, otra semilla), las regenera solas.
    """
    fp = fingerprint(split, masks)
    if splits_ready(out_dir, fp) and not overwrite:
        return {"built": False, **summary(out_dir)}
    for name in SPLIT_NAMES:
        ids = split[name]
        n = sum(int(masks[s].sum()) for s in ids)
        d = _split_dir(name, out_dir)
        d.mkdir(parents=True, exist_ok=True)
        # Se escribe en archivos .tmp y al final se reemplazan: en Linux (Colab) las señales que ya estén
        # cargadas en la sesión siguen leyendo la versión anterior sin romperse.
        tmp = {f: d / f"{f}.tmp" for f in FILES}
        arrs = {m: np.lib.format.open_memmap(tmp[f"{m}.npy"], mode="w+", dtype=np.float32, shape=(n, N_SAMPLES))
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
        for m in MODALITIES:
            arrs[m].flush()
        del arrs                           # cierra los archivos mapeados antes de reemplazarlos
        with open(tmp["labels.npy"], "wb") as fh:
            np.save(fh, labels)
        with open(tmp["index.npz"], "wb") as fh:
            np.savez(fh, subject=subject, seg=seg)
        for f, t in tmp.items():
            try:
                os.replace(t, d / f)
            except PermissionError as e:   # Windows no deja reemplazar un archivo abierto (memoria mapeada)
                raise PermissionError(f"{d / f} está abierto en la sesión: borra las variables que lo usan "
                                      "(p. ej. `del tr`) o reinicia el kernel, y vuelve a ejecutar") from e
    (Path(out_dir) / MANIFEST).write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")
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
