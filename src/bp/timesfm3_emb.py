"""Embeddings de TimesFM 3 (Parte 6: backbone congelado) para cada segmento de 30 s, con PPG y ECG juntos o por separado.

Diferencias con TimesFM 2.5 (`timesfm_emb`):
- Paquete `timesfm` (código en `timesfm3.torch`, fijado a un commit en requirements.txt) en vez de `transformers`.
  Checkpoint `google/timesfm-3.0-pytorch` (330.7 M parámetros, F32, licencia no comercial: uso académico).
- TimesFM 3 es multivariado: cada capa tiene atención temporal causal por variable y atención entre variables en cada
  parche. Dos modos:
    "conjunto": PPG y ECG entran en la misma llamada como dos variables objetivo (b, 2, T): cada canal "ve" al otro.
    "separado": cada canal solo, (b·2, 1, T): mismo modelo, sin atención entre canales (ablación).
- Los estados ocultos salen de `decode(..., return_aux_outputs=True)["__call__:transformer_output"]`, forma
  (b, v, parches de contexto + parches del horizonte, 1280). `decode` exige horizonte > 0; se usa el mínimo (1) y se
  descartan los parches del horizonte. Como la atención temporal es causal y la de variables mezcla solo el mismo
  parche, los 118 parches de contexto no dependen del horizonte (lo comprueba `chequeo_rapido3`).

Lo demás es igual que en la Parte 5: entrada = `cache/seq_inputs` (PPG y ECG filtrados, z-score por segmento y canal);
3750 muestras + 26 de relleno a la izquierda (decode las marca como relleno) = 118 parches de 32; resúmenes "mean"
(media de los 118 parches) y "last" (último parche); fp32; caché (n, 2 canales, 2 resúmenes, 1280) float16 por modo
en cache/timesfm3_emb/{modo}/{split}.npy, que se lee con `timesfm_emb.load_timesfm_embeddings(..., out_dir=...)`.
"""
import time
from pathlib import Path

import numpy as np
import torch

from .paths import CACHE
from .seq_inputs import SEQ_DIR
from .timesfm_emb import POOLINGS, build_timesfm_embeddings, embeddings_al_dia

TF3_ID = "google/timesfm-3.0-pytorch"
TF3_REVISION = "297aa8f81ab7e152fa70c00de64e2da596d50572"   # revisión fija del checkpoint (reproducibilidad)
TF3_DIM = 1280
TF3_PATCH = 32
TF3_HORIZON = 1                # decode exige horizonte > 0; los parches del horizonte se descartan
TF3_VERSION = "1"              # subir si cambia cómo se calculan los embeddings: invalida la caché
MODOS = ("conjunto", "separado")
EMB3_DIR = CACHE / "timesfm3_emb"


def load_backbone3(device=None, revision: str = TF3_REVISION):
    """TimesFM 3 congelado y en eval(). La cabeza de pronóstico del checkpoint no se usa."""
    from timesfm3.torch import TimesFM3Torch
    m = TimesFM3Torch.from_pretrained(TF3_ID, revision=revision)
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device or "cpu").eval()


@torch.no_grad()
def embed_batch3(model, x: torch.Tensor, modo: str = "conjunto", horizon: int = TF3_HORIZON) -> torch.Tensor:
    """(B, C, T) -> (B, C, 2, 1280) float32: [media sobre los parches de contexto, último parche] de cada canal."""
    assert modo in MODOS, f"modo debe ser uno de {MODOS}"
    b, c, t = x.shape
    tgt = x.float() if modo == "conjunto" else x.float().reshape(b * c, 1, t)
    _, aux = model.decode(tgt, horizon=horizon, return_aux_outputs=True)
    h = aux["__call__:transformer_output"].float()                    # (b', v, n_ctx + n_hor, D)
    h = h[:, :, :-(-t // TF3_PATCH)]                                   # solo los parches de contexto (118)
    return torch.stack([h.mean(2), h[:, :, -1]], 2).reshape(b, c, len(POOLINGS), -1)


def _dif_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def chequeo_rapido3(model, x: torch.Tensor) -> dict:
    """Comprobaciones con unos pocos segmentos antes del cálculo completo. Devuelve {nombre: bool} y las diferencias."""
    e_c, e_s = embed_batch3(model, x, "conjunto"), embed_batch3(model, x, "separado")
    d_h = _dif_rel(embed_batch3(model, x, "conjunto", horizon=4 * TF3_PATCH), e_c)
    d_b = _dif_rel(embed_batch3(model, x[:1], "conjunto"), e_c[:1])
    d_cs = _dif_rel(e_s, e_c)
    pasa = {"forma (B, 2, 2, D)": tuple(e_c.shape[:3]) == (len(x), x.shape[1], len(POOLINGS)),
            "finitos": bool(torch.isfinite(e_c).all() and torch.isfinite(e_s).all()),
            "no depende del horizonte": d_h < 1e-4,
            "no depende del tamaño de lote": d_b < 1e-3,
            "conjunto distinto de separado": d_cs > 1e-3}
    return {"pasa": pasa, "dif_horizonte": d_h, "dif_lote": d_b, "dif_conjunto_separado": d_cs}


def encoder_id3(modo: str, revision: str = TF3_REVISION) -> str:
    return f"{TF3_ID}@{revision}|{modo}|h{TF3_HORIZON}|v{TF3_VERSION}"


def build_timesfm3_embeddings(splits=("train", "val"), modos=MODOS, seq_dir: Path = SEQ_DIR, out_dir: Path = EMB3_DIR,
                              batch: int = 32, device=None, revision: str = TF3_REVISION, chequeo: bool = True,
                              n_chequeo: int = 4, log_every: int = 2000) -> dict:
    """Calcula (o deja en caché) los embeddings de cada modo y partición. El modelo se carga una sola vez y solo si
    alguna caché no está al día; en ese caso, antes de calcular, corre `chequeo_rapido3` con `n_chequeo` segmentos de
    la primera partición y se detiene si algo no pasa. Devuelve {'info': {(modo, split): ...}, 'chequeo': ... o None}.
    """
    out_dir = Path(out_dir)
    pendientes = [(m, s) for m in modos for s in splits
                  if not embeddings_al_dia(s, seq_dir, out_dir / m, encoder_id3(m, revision))]
    res = {"info": {}, "chequeo": None}
    model = None
    if pendientes:
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        model = load_backbone3(dev, revision)
        print(f"TimesFM 3 cargado en {time.time() - t0:.0f}s · {sum(p.numel() for p in model.parameters()):,} parámetros"
              f" · {dev}", flush=True)
        if chequeo:
            S = np.load(Path(seq_dir) / f"{splits[0]}.npy", mmap_mode="r")
            x = torch.from_numpy(np.asarray(S[:n_chequeo], dtype=np.float32)).to(dev)
            del S
            res["chequeo"] = chequeo_rapido3(model, x)
            fallan = [k for k, ok in res["chequeo"]["pasa"].items() if not ok]
            assert not fallan, f"el chequeo rápido de TimesFM 3 no pasa: {fallan} · {res['chequeo']}"
    for m in modos:
        for s in splits:
            enc = (lambda xb, m=m: embed_batch3(model, xb, m)) if model is not None else None
            res["info"][(m, s)] = build_timesfm_embeddings(
                s, seq_dir=seq_dir, out_dir=out_dir / m, batch=batch, device=device, encoder=enc or _no_cargado,
                encoder_id=encoder_id3(m, revision), log_every=log_every)
    if model is not None:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res


def _no_cargado(x):
    raise RuntimeError("la caché no está al día y el modelo no se cargó")
