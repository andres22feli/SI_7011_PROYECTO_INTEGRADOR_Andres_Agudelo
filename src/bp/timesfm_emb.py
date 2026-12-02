"""Embeddings de TimesFM 2.5 (propuesta 3, paso 1: backbone congelado) para cada segmento de 30 s.

- Entrada: las mismas señales de la GRU (`cache/seq_inputs`: PPG y ECG filtrados con z-score por segmento y canal), así
  que entre la Parte 4 y la 5 solo cambia el codificador.
- Cada canal pasa por separado por el backbone (TimesFM es univariado). Las 3750 muestras se rellenan por la izquierda
  con 26 ceros marcados como relleno hasta 3776 = 118 parches de 32.
- De los estados ocultos de la última capa (118 × 1280) se guardan dos resúmenes: la media sobre los parches ("mean") y
  el del último parche ("last"; la atención de TimesFM es causal, así que es el único que ve todo el segmento).
- Inferencia en fp32: en bf16 los embeddings cambian ≈ 1 % y dependen del tamaño de lote, y no se podrían reproducir.
- Caché en cache/timesfm_emb/{split}.npy, (n, 2 canales, 2 resúmenes, 1280) float16, con TODAS las filas de la partición
  en el orden de `cache/seq_inputs`; el control de calidad se aplica al cargar. Se recalcula sola si cambian las señales
  de entrada, la revisión del modelo o EMB_VERSION.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .paths import CACHE
from .seq_inputs import SEQ_DIR

TIMESFM_ID = "google/timesfm-2.5-200m-transformers"
TIMESFM_REVISION = "5a9806b9b291fad9233b5249d88263f1846304d3"   # revisión fija del checkpoint (reproducibilidad)
TIMESFM_PATCH = 32
TIMESFM_DIM = 1280
POOLINGS = ("mean", "last")
EMB_VERSION = "1"              # subir si cambia cómo se calculan los embeddings: invalida la caché
EMB_DIR = CACHE / "timesfm_emb"


def load_backbone(device=None, revision: str = TIMESFM_REVISION):
    """TimesFM 2.5 congelado y en eval(). Las cabezas de pronóstico del checkpoint no se usan (el aviso se silencia)."""
    from transformers import TimesFm2_5Model
    from transformers.utils import logging as hf_logging
    nivel = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        m = TimesFm2_5Model.from_pretrained(TIMESFM_ID, revision=revision)
    finally:
        hf_logging.set_verbosity(nivel)
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device or "cpu").eval()


def pad_left(x: torch.Tensor, patch: int = TIMESFM_PATCH) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, T) -> (N, T') con T' múltiplo de `patch`, relleno de ceros a la izquierda, y su máscara (1 = relleno)."""
    n, t = x.shape
    pad = (-t) % patch
    mask = torch.cat([torch.ones(n, pad, dtype=torch.long, device=x.device),
                      torch.zeros(n, t, dtype=torch.long, device=x.device)], 1)
    return torch.cat([x.new_zeros(n, pad), x], 1), mask


@torch.no_grad()
def embed_batch(backbone, x: torch.Tensor) -> torch.Tensor:
    """(B, C, T) -> (B, C, 2, 1280) float32: [media sobre parches, último parche] de cada canal."""
    b, c, t = x.shape
    xp, mask = pad_left(x.reshape(b * c, t).float())
    h = backbone(xp, mask).last_hidden_state.float()           # (B·C, parches, 1280)
    return torch.stack([h.mean(1), h[:, -1]], 1).reshape(b, c, len(POOLINGS), -1)


def _fingerprint(split_name: str, seq_dir: Path, encoder_id: str) -> str:
    m = Path(seq_dir) / f"{split_name}.json"
    fp = json.loads(m.read_text(encoding="utf-8"))["fingerprint"] if m.exists() else "sin-seq-inputs"
    return f"{fp}|{encoder_id}|v{EMB_VERSION}|{','.join(POOLINGS)}"


def embeddings_al_dia(split_name: str, seq_dir: Path = SEQ_DIR, out_dir: Path = EMB_DIR,
                      encoder_id: str = f"{TIMESFM_ID}@{TIMESFM_REVISION}") -> bool:
    """True si la caché de `split_name` en `out_dir` corresponde a las mismas señales, modelo y versión del cálculo."""
    out_dir = Path(out_dir)
    path, meta = out_dir / f"{split_name}.npy", out_dir / f"{split_name}.json"
    if not (path.exists() and meta.exists()):
        return False
    return json.loads(meta.read_text(encoding="utf-8")).get("fingerprint") == _fingerprint(split_name, seq_dir,
                                                                                           encoder_id)


def build_timesfm_embeddings(split_name: str, seq_dir: Path = SEQ_DIR, out_dir: Path = EMB_DIR, batch: int = 32,
                             device=None, overwrite: bool = False, encoder=None,
                             encoder_id: str = f"{TIMESFM_ID}@{TIMESFM_REVISION}", log_every: int = 2000) -> dict:
    """Calcula y guarda los embeddings de una partición; si ya están para las mismas entradas y modelo, no recalcula.

    `encoder`: función (B, C, T) -> (B, C, 2, D); por defecto TimesFM (se carga solo si hay que calcular). Las pruebas
    y TimesFM 3 (`timesfm3_emb`) pasan su propio codificador. Devuelve {'path', 'n', 'built', 'seconds'}.
    """
    out_dir = Path(out_dir)
    path, meta = out_dir / f"{split_name}.npy", out_dir / f"{split_name}.json"
    fp = _fingerprint(split_name, seq_dir, encoder_id)
    if not overwrite and embeddings_al_dia(split_name, seq_dir, out_dir, encoder_id):
        m = json.loads(meta.read_text(encoding="utf-8"))
        return {"path": path, "n": int(m["n"]), "built": False, "seconds": 0.0}
    t0 = time.time()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    propio = encoder is None
    if propio:
        backbone = load_backbone(dev)
        encoder = lambda x: embed_batch(backbone, x)
    S = np.load(Path(seq_dir) / f"{split_name}.npy", mmap_mode="r")
    n = len(S)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{split_name}.npy.tmp"
    arr = None
    for a in range(0, n, batch):
        e = encoder(torch.from_numpy(np.asarray(S[a:a + batch], dtype=np.float32)).to(dev)).cpu().numpy()
        if arr is None:
            arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, *e.shape[1:]))
        assert np.isfinite(e).all(), f"embedding no finito en las filas {a}-{a + len(e)}"
        arr[a:a + len(e)] = e
        if log_every and (a + len(e)) // log_every > a // log_every:
            print(f"  {split_name}: {a + len(e)}/{n} segmentos · {time.time() - t0:.0f}s", flush=True)
    arr.flush()
    shape = arr.shape
    del arr, S                                  # cierra los archivos mapeados antes de reemplazar (Windows)
    os.replace(tmp, path)
    meta.write_text(json.dumps({"fingerprint": fp, "n": n, "shape": list(shape), "poolings": list(POOLINGS),
                                "encoder": encoder_id, "dtype": "float16"}), encoding="utf-8")
    if propio:
        del backbone, encoder
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return {"path": path, "n": n, "built": True, "seconds": time.time() - t0}


def load_timesfm_embeddings(split_name: str, out_dir: Path = EMB_DIR, seq_dir: Path = SEQ_DIR,
                            mask: np.ndarray | None = None, pooling: str = "mean") -> dict:
    """{'E': (n, 2·D) float32 (PPG y luego ECG), 'subject', 'seg'}; con `mask` (la de calidad) solo esas filas."""
    assert pooling in POOLINGS, f"pooling debe ser uno de {POOLINGS}"
    E = np.load(Path(out_dir) / f"{split_name}.npy", mmap_mode="r")
    idx = np.load(Path(seq_dir) / f"{split_name}_index.npz")
    subject, seg = idx["subject"], idx["seg"]
    assert len(subject) == len(E), "los embeddings no corresponden a las señales de esta partición"
    if mask is not None:
        mask = np.asarray(mask, bool)
        assert len(mask) == len(E), "la máscara no corresponde a esta partición"
        E, subject, seg = E[mask], subject[mask], seg[mask]
    E = np.asarray(E[:, :, POOLINGS.index(pooling)], dtype=np.float32)
    return {"E": E.reshape(len(E), -1), "subject": subject, "seg": seg}
