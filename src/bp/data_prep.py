"""Preparación de datos por pasos: contrato → duplicados → partición por paciente → señales particionadas → data_card.

Es lo mismo que la Parte 1 de `Seleccion_features.ipynb`, empaquetado en funciones para que cualquier notebook pueda
preparar los datos sin depender de haber ejecutado otro, mostrando cada paso por separado. Cada paso usa caché:
- contrato: `cache/reports_cache.pkl`, válido mientras no cambien los criterios (`contract_specs`) ni los pacientes;
- señales: `cache/splits/`, válidas mientras no cambien la partición ni los segmentos válidos.

Uso paso a paso (notebook) o todo junto con `prepare_data`.
"""
import pickle
import time
from pathlib import Path

import numpy as np

from .contract import (CRITERIA, MIN_VALID_SEGMENTS, SAT_SAMPLES, build_data_card, check_patient, contract_specs,
                       duplicate_report, read_subject_ids, save_data_card)
from .paths import CACHE, DATA, DATA_CARD, SPLIT_JSON, SPLITS
from .signals import build_split_signals, load_split_signals, summary
from .split import assert_no_leak, make_split, save_split


def _contract_reports(ids, data_dir: Path, cache_file: Path, sat_samples: int, n_jobs: int) -> tuple[list, bool]:
    """Informe del contrato por paciente, en paralelo; se reutiliza la caché si los criterios no cambiaron."""
    specs = contract_specs(sat_samples)
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and cached.get("specs") == specs and cached.get("ids") == list(ids):
            return cached["reports"], False
    from joblib import Parallel, delayed
    reports = Parallel(n_jobs=n_jobs)(delayed(check_patient)(s, data_dir, sat_samples) for s in ids)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump({"specs": specs, "ids": list(ids), "reports": reports}, f)
    return reports, True


def run_contract(sat_samples: int = SAT_SAMPLES, data_dir: Path = DATA, cache_dir: Path = CACHE,
                 n_jobs: int = -1) -> dict:
    """Paso 1. Contrato por paciente con los criterios de exclusión (ver `contract.py`).

    Devuelve el estado inicial: ids, reports, masks (segmentos válidos por paciente), excluded, kept,
    fails_by_criterion (segmentos que falla cada criterio), computed (False si vino de la caché).
    """
    data_dir = Path(data_dir)
    ids_path = data_dir / "subject_ids.txt"
    ids = read_subject_ids(ids_path)
    reports, computed = _contract_reports(ids, data_dir, Path(cache_dir) / "reports_cache.pkl", sat_samples, n_jobs)
    masks = {r["subject_id"]: np.asarray(r["valid_mask"], bool) for r in reports}
    excluded = [{"subject_id": r["subject_id"], "reason": "; ".join(r["issues"]) or f"{r['n_valid']} segmentos válidos"}
                for r in reports if r["issues"] or r["n_valid"] < MIN_VALID_SEGMENTS]
    excl = {e["subject_id"] for e in excluded}
    kept = [s for s in ids if s not in excl]
    fails = {c: sum(r.get("fails", {}).get(c, 0) for r in reports) for c in CRITERIA}
    n_readable = sum(1 for r in reports if not r["issues"])
    return {"sat_samples": sat_samples, "data_dir": data_dir, "ids_path": ids_path, "ids": ids, "reports": reports,
            "masks": masks, "excluded": excluded, "kept": kept, "fails_by_criterion": fails,
            "n_segments_checked": 30 * n_readable, "computed": computed}


def drop_duplicates(state: dict) -> dict:
    """Paso 2. Duplicados SHA-1 (PPG+ECG) antes de partir: el primer paciente conserva el segmento, la réplica se
    descarta; luego se vuelve a aplicar el mínimo de segmentos válidos por paciente."""
    masks, kept = state["masks"], state["kept"]
    dup = duplicate_report(kept, state["data_dir"], mask_by_id=masks)
    for sid, segs in dup["drop_segments"].items():
        masks[sid] = masks[sid].copy()
        masks[sid][segs] = False
    assert duplicate_report(kept, state["data_dir"], mask_by_id=masks)["n_segments_dropped"] == 0
    state["kept"] = [s for s in kept if masks[s].sum() >= MIN_VALID_SEGMENTS]
    state["dup"] = dup
    return state


def make_partition(state: dict, seed: int = 0, split_json: Path = SPLIT_JSON) -> dict:
    """Paso 3. Partición 60/20/20 por paciente (semilla fija) y comprobación de que no hay pacientes compartidos."""
    split = make_split(state["kept"], seed=seed)
    assert_no_leak(split)
    save_split(split, split_json)
    state["split"], state["seed"] = split, seed
    return state


def build_signals(state: dict, splits_dir: Path = SPLITS) -> dict:
    """Paso 4. Señales crudas particionadas en `splits_dir` (se regeneran solas si cambian partición o segmentos)."""
    res = build_split_signals(state["split"], state["masks"], data_dir=state["data_dir"], out_dir=splits_dir)
    state["signals_built"] = res.pop("built")
    state["signals"], state["splits_dir"] = res, Path(splits_dir)
    return state


def write_data_card(state: dict, data_card: Path = DATA_CARD) -> dict:
    """Paso 5. data_card.json: pacientes, exclusiones, criterios, duplicados, partición y estadísticas de etiquetas."""
    labels_all = np.concatenate([load_split_signals(k, modalities=(), out_dir=state["splits_dir"])["labels"]
                                 for k in state["split"]])
    card = build_data_card(state["ids"], state["kept"], state["masks"], state["excluded"], state["dup"], labels_all,
                           sat_samples=state["sat_samples"], fails_by_criterion=state["fails_by_criterion"],
                           ids_path=state["ids_path"])
    card.update(split=summary(state["splits_dir"]), split_seed=state["seed"])
    save_data_card(card, data_card)
    state["card"] = card
    return state


def prepare_data(sat_samples: int = SAT_SAMPLES, seed: int = 0, data_dir: Path = DATA, cache_dir: Path = CACHE,
                 splits_dir: Path = SPLITS, split_json: Path = SPLIT_JSON, data_card: Path = DATA_CARD,
                 n_jobs: int = -1, verbose: bool = True) -> dict:
    """Los 5 pasos seguidos. Devuelve el estado (ids, kept, excluded, masks, dup, split, signals, card...)."""
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    s = run_contract(sat_samples, data_dir, cache_dir, n_jobs)
    log(f"1. contrato ({'calculado' if s['computed'] else 'caché'}, SAT_SAMPLES={sat_samples}): "
        f"{len(s['kept'])}/{len(s['ids'])} pacientes")
    s = drop_duplicates(s)
    log(f"2. duplicados: {s['dup']['n_segments_dropped']} segmentos descartados")
    s = make_partition(s, seed, split_json)
    log("3. partición:", {k: len(v) for k, v in s["split"].items()}, "pacientes")
    s = build_signals(s, splits_dir)
    log(f"4. señales ({'generadas' if s['signals_built'] else 'caché'}):",
        {k: v["n_segments"] for k, v in s["signals"].items()}, "segmentos")
    s = write_data_card(s, data_card)
    log(f"5. data_card guardado · listo en {time.time() - t0:.0f}s")
    return s
