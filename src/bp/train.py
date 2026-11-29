"""Ciclo de entrenamiento del curso: AdamW + warmup/coseno por lote, [clipping], early stopping por val_loss y MLflow.

Ciclo por lote: zero_grad -> forward -> loss -> backward -> [clip] -> step -> scheduler.step.
Por época: model.train() para entrenar; model.eval() + no_grad para evaluar.
Usa la GPU si hay (Colab); los datos de train se suben una sola vez al dispositivo y cada lote se toma por índices.
X puede ser un arreglo (MLP: features) o una tupla de arreglos con las mismas filas (GRU: (señal, features)); el
modelo recibe cada lote como model(*xb).
La selección (early stopping) usa siempre el MSE de validación en escala normalizada, aunque se entrene con RMSE:
como RMSE = sqrt(MSE), ambos eligen la misma época.
"""
import copy
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

from .paths import MLFLOW_EXPERIMENT, MLFLOW_URI

DEFAULT_CFG = {
    "lr": 3e-4,            # artículo de MIMIC-BP
    "batch_size": 64,      # artículo de MIMIC-BP
    "epochs": 100,         # artículo de MIMIC-BP (tope)
    "patience": 15,        # early stopping por val_loss (curso), amplio para no cortar antes de tiempo
    "weight_decay": 1e-2,  # AdamW (curso; el artículo no lo indica)
    "warmup_epochs": 1,    # warmup lineal + coseno por lote (curso; el artículo no lo indica)
    "clip": None,          # clip_grad_norm_ (el curso lo usa en RNN y Transformers; en el MLP no hace falta)
    "seed": 0,
    "device": None,        # None = "cuda" si hay GPU, si no "cpu"
}


def get_device(device: str | None = None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def rmse_loss(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """RMSE del lote (la pérdida del artículo). Mismo mínimo que el MSE; con Adam el resultado es casi igual."""
    return torch.sqrt(nn.functional.mse_loss(out, y) + 1e-12)


def warmup_cosine(opt, steps_per_epoch: int, epochs: int, warmup_epochs: int = 1):
    """LambdaLR: sube lineal durante `warmup_epochs` y luego baja en coseno hasta 0; scheduler.step() por lote."""
    total, warm = steps_per_epoch * epochs, max(1, steps_per_epoch * warmup_epochs)
    f = lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def as_inputs(X) -> tuple:
    """Un arreglo o una tupla/lista de arreglos -> tupla de entradas del modelo."""
    return tuple(X) if isinstance(X, (tuple, list)) else (X,)


def to_tensors(X, device=None) -> tuple:
    """Entradas -> tupla de tensores float32 en `device` (si ya lo son, no copia)."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    return tuple(torch.as_tensor(x, dtype=torch.float32, device=dev) for x in as_inputs(X))


def make_loader(X, y: np.ndarray, batch_size: int, seed: int, device=None) -> DataLoader:
    """Train mezclado en cada época con un generador de semilla fija. drop_last: BatchNorm necesita lotes de > 1.

    Mismo orden que DataLoader(shuffle=True), pero cada lote se toma de una vez por índices (no muestra a muestra),
    y los tensores pueden vivir ya en la GPU: mucho más rápido para una red pequeña.
    Cada lote es (x1, [x2, ...], y): una entrada por arreglo de X.
    """
    dev = get_device(device) if device is not None else torch.device("cpu")
    ds = TensorDataset(*to_tensors(X, dev), torch.as_tensor(y, dtype=torch.float32, device=dev))
    g = torch.Generator().manual_seed(seed)       # el mismo generador en sampler y loader, como hace shuffle=True:
    sampler = RandomSampler(ds, generator=g)      # así no se consume el RNG global (que usa Dropout) y se reproducen
    return DataLoader(ds, batch_size=None, sampler=BatchSampler(sampler, batch_size, drop_last=True),  # las corridas
                      generator=g)                                                                    # anteriores


@torch.no_grad()
def predict(model: nn.Module, X, batch_size: int = 4096) -> np.ndarray:
    """Predicción en escala normalizada, en modo eval (BatchNorm con sus promedios, Dropout apagado).
    Se calcula en el dispositivo del modelo, por lotes (cada lote se sube a la GPU aparte), y se devuelve en CPU."""
    model.eval()
    dev = next(model.parameters()).device
    Xs = as_inputs(X)
    out = [model(*(torch.as_tensor(x[i:i + batch_size], dtype=torch.float32, device=dev) for x in Xs))
           for i in range(0, len(Xs[0]), batch_size)]
    return torch.cat(out).cpu().numpy()


def sanity_checks(build, X, y: np.ndarray, cfg: dict | None = None, n_overfit: int = 64,
                  steps: int = 500) -> dict:
    """Chequeos antes de entrenar (curso): MSE inicial ≈ 1, sobreajustar n_overfit ejemplos, gradientes finitos y no
    nulos (en todas las capas, incluida la GRU), eval() determinista. `build()` debe devolver un modelo nuevo; X, y ya
    normalizados. Se hacen en el dispositivo de `cfg` (GPU si hay)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    device = get_device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    model = build().to(device)
    yt = torch.as_tensor(y, dtype=torch.float32)
    res = {"mse_inicial": float(((torch.as_tensor(predict(model, X)) - yt) ** 2).mean())}
    xb = to_tensors(tuple(x[:n_overfit] for x in as_inputs(X)), device)
    yb = yt[:n_overfit].to(device)
    model.train()
    for m in model.modules():                      # el chequeo de sobreajuste se hace sin Dropout
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    for step in range(steps):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(*xb), yb)
        loss.backward()
        if step == 2:                              # con la cabeza en 0, el gradiente llega a todas las capas desde el 2.º paso
            norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
            res["gradientes_finitos"] = all(math.isfinite(v) for v in norms)
            res["capas_sin_gradiente"] = sum(v == 0.0 for v in norms)
        opt.step()
    res["perdida_sobreajuste"] = float(loss.item())
    sub = tuple(x[:n_overfit] for x in as_inputs(X))
    a, b = predict(model, sub), predict(model, sub)
    res["eval_determinista"] = bool(np.array_equal(a, b))
    res["pasa"] = {"MSE inicial ≈ 1 (0.8-1.2)": 0.8 <= res["mse_inicial"] <= 1.2,
                   f"sobreajusta {n_overfit} ejemplos (pérdida < 0.05)": res["perdida_sobreajuste"] < 0.05,
                   "gradientes finitos y no nulos": res["gradientes_finitos"] and res["capas_sin_gradiente"] == 0,
                   "eval() determinista": res["eval_determinista"]}
    return res


def fit(build, Xtr, ytr, Xva, yva, cfg: dict | None = None, loss_fn=None, y_std=None, run_name: str = "modelo",
        mlflow_log: bool = True, params: dict | None = None, verbose: bool = True) -> dict:
    """Entrena con el ciclo del curso y devuelve el modelo con el mejor estado por val_loss y el historial.

    X e y ya normalizados con train. `y_std` (DE de PAS/PAD de train) sirve para reportar MAE y RMSE de val en mmHg.
    `loss_fn` por defecto MSE; para el artículo, `rmse_loss`. X puede ser una tupla de entradas (señal, features).
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    loss_fn = loss_fn or nn.MSELoss()
    y_std = np.ones(ytr.shape[1]) if y_std is None else np.asarray(y_std)
    device = get_device(cfg["device"])
    torch.manual_seed(cfg["seed"])                 # mismo θ0 para todas las variantes con la misma semilla
    model = build().to(device)                     # θ0 se crea en CPU (igual en CPU y GPU) y luego se mueve
    loader = make_loader(Xtr, ytr, cfg["batch_size"], cfg["seed"], device)
    Xva_d = to_tensors(Xva, device)                # validación en el dispositivo una sola vez, no en cada época
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = warmup_cosine(opt, len(loader), cfg["epochs"], cfg["warmup_epochs"])

    run = None
    if mlflow_log:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")      # sin el aviso informativo de MLflow en el notebook
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        run = mlflow.start_run(run_name=run_name)
        mlflow.log_params({**cfg, "device": str(device), "loss": getattr(loss_fn, "__name__", type(loss_fn).__name__),
                           "n_params": sum(p.numel() for p in model.parameters()), **(params or {})})
    hist, best, best_state, best_epoch, bad = [], float("inf"), None, -1, 0
    t0 = time.time()
    try:
        for epoch in range(cfg["epochs"]):
            model.train()
            tot, n, norms = 0.0, 0, []
            for *xb, yb in loader:
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(*xb), yb)
                loss.backward()
                if cfg["clip"]:
                    norms.append(nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]).detach())
                else:
                    norms.append(torch.norm(torch.stack([p.grad.norm() for p in model.parameters()
                                                         if p.grad is not None])))
                opt.step()
                sched.step()
                tot += loss.detach() * len(yb); n += len(yb)      # sin .item() por lote: no sincroniza con la GPU
            pv = predict(model, Xva_d)
            err_mmhg = (pv - yva) * y_std
            rec = {"epoch": epoch, "train_loss": float(tot) / n, "val_loss": float(((pv - yva) ** 2).mean()),
                   "val_mae_pas": float(np.abs(err_mmhg[:, 0]).mean()), "val_mae_pad": float(np.abs(err_mmhg[:, 1]).mean()),
                   "val_rmse_pas": float(np.sqrt((err_mmhg[:, 0] ** 2).mean())),
                   "val_rmse_pad": float(np.sqrt((err_mmhg[:, 1] ** 2).mean())),
                   "grad_norm": float(torch.stack(norms).mean()), "lr": opt.param_groups[0]["lr"]}
            hist.append(rec)
            if run is not None:
                mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
            if rec["val_loss"] < best:
                best, best_epoch, bad = rec["val_loss"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if verbose and (epoch % 10 == 0 or bad == 0):
                print(f"[{run_name}] ép {epoch:3d} train {rec['train_loss']:.4f} val {rec['val_loss']:.4f} "
                      f"MAE val PAS/PAD {rec['val_mae_pas']:.2f}/{rec['val_mae_pad']:.2f}{' *' if bad == 0 else ''}")
            if bad >= cfg["patience"]:
                break
        model.load_state_dict(best_state)
        model.cpu()                                # se devuelve en CPU: guardar y predecir no dependen de la GPU
        if run is not None:
            mlflow.log_metrics({"best_val_loss": best, "best_epoch": best_epoch})
    finally:
        if run is not None:
            mlflow.end_run()
    if verbose:
        print(f"[{run_name}] mejor época {best_epoch} · val_loss {best:.4f} · {len(hist)} épocas · {time.time() - t0:.0f}s")
    return {"model": model, "history": hist, "best_epoch": best_epoch, "best_val_loss": best, "cfg": cfg,
            "run_name": run_name, "seconds": time.time() - t0, "device": str(device)}


def config_hash(obj) -> str:
    """Firma corta (8 hex) de una configuración: si cambia algo (cfg, pérdida, modelo, datos), cambia el archivo."""
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def fit_or_load(path, build, Xtr, ytr, Xva, yva, retrain: bool = False, **fit_kwargs) -> dict:
    """Como `fit`, pero guarda el resultado en `path` (.pt) y, si ya existe, lo carga en vez de entrenar.

    Sirve para reanudar en Colab: si la sesión se cae, las corridas terminadas no se repiten. El nombre del archivo
    debe incluir la firma de la configuración (`config_hash`) para no cargar una corrida de otra configuración.
    """
    from pathlib import Path
    path = Path(path)
    if path.exists() and not retrain:
        g = torch.load(path, map_location="cpu", weights_only=False)
        model = build()
        model.load_state_dict(g["state"])
        return {**g["res"], "model": model, "loaded": True}
    r = fit(build, Xtr, ytr, Xva, yva, **fit_kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": r["model"].state_dict(), "res": {k: v for k, v in r.items() if k != "model"}}, tmp)
    tmp.replace(path)                              # si se corta a mitad de guardar, no queda un .pt roto
    return {**r, "loaded": False}
