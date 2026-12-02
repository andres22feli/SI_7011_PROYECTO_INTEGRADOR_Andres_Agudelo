"""Paquete del modelo final y `predict_raw` (Parte 7): PPG y ECG crudos de 30 s -> PAS y PAD en mmHg.

El paquete guarda todo lo necesario para reconstruir el modelo sin el notebook: pesos, nombre de la arquitectura y sus
argumentos, el contrato de entrada, el control de calidad, los escaladores ajustados con train (features, etiquetas y,
si hay, embeddings), el preprocesamiento de la señal y el codificador preentrenado (id, revisión, modo y resumen).

`predict_raw` repite exactamente el camino del entrenamiento:
contrato -> features (`segment_features`) -> control de calidad -> z-score de features con train -> [señal filtrada con
z-score por segmento (`prepare_segments`), redondeada a float16 como la caché] -> [embeddings del backbone congelado,
float16 como la caché, z-score con train] -> modelo en eval() -> desnormalizar con la media y DE de train.
Los segmentos que no pasan el contrato o el control de calidad no se predicen (NaN) y se informa el motivo.

Tipos: "mlp" (solo features), "gru" (señal + features), "timesfm2.5" y "timesfm3" (embeddings + features).
"""
from pathlib import Path

import numpy as np
import torch

from .contract import CONTRACT_SPECS, ContractError, check_signals
from .features import FEATURE_VERSION, FEATURES, QC_HR_DIFF, Standardizer, segment_features
from .models import GRUFeatures, MLPFeatures
from .paths import FILTERS, FS, N_SAMPLES
from .seq_inputs import SEQ_VERSION, prepare_segments
from .timesfm_emb import POOLINGS

FORMATO = "bp-bundle-1"
TIPOS = ("mlp", "gru", "timesfm2.5", "timesfm3")
_CLASES = {"MLPFeatures": MLPFeatures, "GRUFeatures": GRUFeatures}
_BACKBONES: dict = {}          # backbones ya cargados: (tipo, id, revisión, dispositivo) -> modelo


def make_bundle(tipo: str, state: dict, clase: str, kwargs: dict, scaler_X: Standardizer, scaler_y: Standardizer,
                encoder: dict | None = None, scaler_emb: Standardizer | None = None, usa_features: bool = True,
                extra: dict | None = None) -> dict:
    """Arma el paquete. `encoder` (solo TimesFM): {'id', 'revision', 'pooling', ['modo'], ...}."""
    assert tipo in TIPOS, f"tipo debe ser uno de {TIPOS}"
    assert clase in _CLASES, f"clase debe ser una de {tuple(_CLASES)}"
    if tipo.startswith("timesfm"):
        assert encoder is not None and scaler_emb is not None, "TimesFM necesita encoder y scaler_emb"
        assert encoder["pooling"] in POOLINGS and (tipo != "timesfm3" or encoder.get("modo") in ("conjunto", "separado"))
    return {
        "formato": FORMATO, "tipo": tipo,
        "state": {k: v.detach().cpu() for k, v in state.items()},
        "arquitectura": {"clase": clase, "kwargs": dict(kwargs)},
        "usa_features": bool(usa_features),
        "features": {"nombres": list(FEATURES), "version": FEATURE_VERSION, "qc_hr_diff": QC_HR_DIFF,
                     "scaler": scaler_X.to_dict()},
        "etiquetas": {"nombres": ["pas", "pad"], "unidad": "mmHg", "scaler": scaler_y.to_dict()},
        "senal": {"fs": FS, "n_muestras": N_SAMPLES, "canales": ["ppg", "ecg"], "filtros": FILTERS,
                  "seq_version": SEQ_VERSION, "zscore": "por segmento y canal", "redondeo": "float16"},
        "encoder": dict(encoder) if encoder else None,
        "scaler_emb": scaler_emb.to_dict() if scaler_emb is not None else None,
        "contrato": {**CONTRACT_SPECS, "entrada": f"ppg y ecg crudos, (n, {N_SAMPLES}) o ({N_SAMPLES},), {FS} Hz, 30 s,"
                                                  " float y finitos, no planos"},
        **(extra or {}),
    }


def save_bundle(bundle: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, path)


def load_bundle(path: Path) -> dict:
    b = torch.load(path, map_location="cpu", weights_only=False)
    assert b.get("formato") == FORMATO, f"{path} no es un paquete {FORMATO}"
    return b


def model_from_bundle(bundle: dict, device=None) -> torch.nn.Module:
    arq = bundle["arquitectura"]
    m = _CLASES[arq["clase"]](**arq["kwargs"])
    m.load_state_dict(bundle["state"], strict=True)
    return m.to(device or "cpu").eval()


def _validar(ppg, ecg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contrato de entrada: mismas formas (n, 3750), float. Devuelve (ppg, ecg, filas válidas: finitas y no planas)."""
    if ppg is None or ecg is None:
        raise ContractError("el modelo necesita PPG y ECG")
    ppg, ecg = np.asarray(ppg), np.asarray(ecg)
    ppg, ecg = (x[None] if x.ndim == 1 else x for x in (ppg, ecg))
    if ppg.shape != ecg.shape:
        raise ContractError(f"PPG {ppg.shape} y ECG {ecg.shape} deben tener la misma forma")
    problemas, ok = [], np.ones(len(ppg), bool)
    for x, nombre in ((ppg, "ppg"), (ecg, "ecg")):
        bien, prob = check_signals(x, nombre)
        problemas += prob
        ok &= bien
    if problemas:
        raise ContractError("; ".join(problemas))
    return ppg, ecg, ok


def _senal(ppg: np.ndarray, ecg: np.ndarray, bundle: dict) -> np.ndarray:
    """(n, 2, T) como `cache/seq_inputs`: filtro de fase cero, z-score por segmento y canal, guardado en float16."""
    return prepare_segments(ppg, ecg, bundle["senal"]["filtros"]).astype(np.float16).astype(np.float32)


def _backbone(bundle: dict, device):
    enc, tipo = bundle["encoder"], bundle["tipo"]
    key = (tipo, enc["id"], enc["revision"], str(device))
    if key not in _BACKBONES:
        if tipo == "timesfm3":
            from .timesfm3_emb import load_backbone3
            _BACKBONES[key] = load_backbone3(device, enc["revision"])
        else:
            from .timesfm_emb import load_backbone
            _BACKBONES[key] = load_backbone(device, enc["revision"])
    return _BACKBONES[key]


def _embeddings(S: np.ndarray, bundle: dict, device, batch: int, encoder_fn=None) -> np.ndarray:
    """(n, 2, T) -> (n, 2·D) con el resumen del paquete, redondeado a float16 como la caché."""
    enc = bundle["encoder"]
    if encoder_fn is None:
        m = _backbone(bundle, device)
        if bundle["tipo"] == "timesfm3":
            from .timesfm3_emb import embed_batch3
            encoder_fn = lambda x: embed_batch3(m, x, enc["modo"])
        else:
            from .timesfm_emb import embed_batch
            encoder_fn = lambda x: embed_batch(m, x)
    outs = [encoder_fn(torch.from_numpy(S[a:a + batch]).to(device)).cpu().numpy().astype(np.float16)
            for a in range(0, len(S), batch)]
    E = np.concatenate(outs).astype(np.float32)[:, :, POOLINGS.index(enc["pooling"])]
    return E.reshape(len(E), -1)


def predict_raw(ppg, ecg, bundle, device=None, batch: int = 32, encoder_fn=None) -> dict:
    """PPG y ECG crudos, (n, 3750) o (3750,) -> {'pred': (n, 2) mmHg [PAS, PAD] (NaN si no se predice),
    'acepta': (n,) bool, 'motivo': (n,) str, 'features': (n, 5)}.

    `bundle`: el paquete o la ruta al .pt. `encoder_fn` (opcional, pruebas): (B, C, T) -> (B, C, 2, D) en lugar de
    cargar el backbone. Lanza ContractError si la forma o el tipo de las señales no cumplen el contrato.
    """
    from .train import predict
    if isinstance(bundle, (str, Path)):
        bundle = load_bundle(bundle)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ppg, ecg, ok = _validar(ppg, ecg)
    n, nombres = len(ppg), bundle["features"]["nombres"]

    X, hr_ecg = np.full((n, len(nombres)), np.nan), np.full(n, np.nan)
    for i in np.flatnonzero(ok):
        f = segment_features(ppg[i], ecg[i])
        X[i], hr_ecg[i] = [f[c] for c in nombres], f["hr_ecg"]
    finitas = np.isfinite(X).all(1) & np.isfinite(hr_ecg)
    hr_fft = X[:, nombres.index("hr_fft")]
    calidad = finitas & (np.abs(np.nan_to_num(hr_fft) - np.nan_to_num(hr_ecg)) <= bundle["features"]["qc_hr_diff"])
    acepta = ok & calidad
    motivo = np.where(~ok, "contrato: señal no finita o plana",
                      np.where(~finitas, "calidad: alguna feature no se pudo calcular",
                               np.where(~calidad, "calidad: FC del PPG y del ECG difieren más de "
                                                  f"{bundle['features']['qc_hr_diff']:.0f} lpm", "")))

    pred = np.full((n, 2), np.nan)
    idx = np.flatnonzero(acepta)
    if len(idx):
        Xz = Standardizer.from_dict(bundle["features"]["scaler"]).transform(X[idx])
        tipo = bundle["tipo"]
        if tipo == "mlp":
            entrada = Xz
        else:
            S = _senal(ppg[idx], ecg[idx], bundle)
            if tipo == "gru":
                entrada = (S, Xz)
            else:
                Ez = Standardizer.from_dict(bundle["scaler_emb"]).transform(_embeddings(S, bundle, dev, batch, encoder_fn))
                entrada = np.hstack([Ez, Xz]) if bundle["usa_features"] else Ez
        zp = predict(model_from_bundle(bundle, dev), entrada)
        pred[idx] = Standardizer.from_dict(bundle["etiquetas"]["scaler"]).inverse(zp)
    return {"pred": pred, "acepta": acepta, "motivo": motivo, "features": X}
