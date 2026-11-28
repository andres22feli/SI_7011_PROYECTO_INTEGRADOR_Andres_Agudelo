"""Rutas del proyecto resueltas desde la raíz, sin depender del cwd del notebook."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
SPLITS = CACHE / "splits"          # señales crudas ya particionadas (train/, val/, test/)
ARTIFACTS = ROOT / "artifacts"
SPLIT_JSON = CACHE / "split.json"
DATA_CARD = ARTIFACTS / "data_card.json"

FS = 125
N_SEG = 30
N_SAMPLES = 3750
# Solo PPG y ECG se usan como entrada. ABP no se usa: las etiquetas ya vienen en data/labels.
FILTERS = {"order": 4, "ppg_band": [0.5, 8.0], "ecg_band": [0.5, 40.0]}

for _d in (CACHE, ARTIFACTS):
    _d.mkdir(parents=True, exist_ok=True)

# MLflow: base SQLite en la raíz del proyecto (en .gitignore). Ver las corridas con:
#   mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
MLFLOW_EXPERIMENT = "mimic_bp_features"
