[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andres22feli/SI_7011_PROYECTO_INTEGRADOR_Andres_Agudelo/blob/main/notebooks/Seleccion_features.ipynb)

# Estimación de PAS/PAD desde PPG y ECG (MIMIC-BP) — SI7011

**En rediseño.** Con la señal cruda como entrada, MLP, GRU y TimesFM apenas superaron a la línea base (ver
[Resultados del enfoque anterior](#resultados-del-enfoque-anterior-señal-cruda)). El proyecto pasa a tres propuestas que
comparten un mismo vector de **features** extraídas de PPG y ECG:

1. MLP sobre features.
2. GRU desde cero sobre la señal + features en la cabeza.
3. TimesFM preentrenado + features en la cabeza.

Se construye por partes. El notebook [`Seleccion_features.ipynb`](notebooks/Seleccion_features.ipynb) prepara los datos
(contrato, partición por paciente, señales particionadas) y explora cada grupo de features. Vector seleccionado:
`pat_max_slope`, `ppg_k`, `vpg_a1`, `hr_fft` y `r21`. Plan original: [PLAN_PROYECTO_DL.md](PLAN_PROYECTO_DL.md);
anteproyecto: [Anteproyecto_DL_Presion_Arterial_Andres_Agudelo.pdf](Anteproyecto_DL_Presion_Arterial_Andres_Agudelo.pdf).

## Reproducir

Con el `.venv` del proyecto (Python 3.12), en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# GPU NVIDIA: torch de PyPI en Windows es solo CPU; se reemplaza por la versión con CUDA
python -m pip install --no-deps --force-reinstall "torch==2.15.0+cu134" --index-url https://download.pytorch.org/whl/cu134
pytest tests -q
jupyter nbconvert --to notebook --execute --inplace notebooks/Seleccion_features.ipynb
```

`requirements.txt` cubre los dos notebooks hasta la Parte 6 (incluye torch, mlflow, transformers para TimesFM 2.5 y
el paquete `timesfm` fijado a un commit para TimesFM 3, cuyos pesos tienen licencia no comercial). `environment.yml` (conda) conserva las versiones del enfoque anterior, con peft, para el paso 2 (LoRA). Las corridas se registran en
MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

El entrenamiento usa la GPU automáticamente si `torch.cuda.is_available()` (en local con torch+CUDA o en Colab con
entorno GPU); si no, CPU. La celda de configuración de la Parte 3 imprime el dispositivo.

**En Google Colab:** pulsa el botón de arriba y ejecuta las partes en orden (para la GRU y TimesFM, entorno con GPU). Los datos y el caché se
leen de `Mi unidad/dl_bp/{data,cache}` en Drive (la Parte 0 clona el repo, monta Drive y enlaza esas carpetas).

Los datos van en `data/{ppg,ecg,abp,labels}/` (DOI 10.7910/DVN/DBM1NF). ABP nunca es entrada: solo se usa en el contrato
para los criterios de exclusión. Las etiquetas PAS/PAD (mediana de cada segmento de 30 s) vienen en `data/labels`.

## Estructura

| Ruta | Contenido |
|---|---|
| `src/bp/contract.py` | Contrato de datos (incluye los criterios de exclusión de MIMIC-BP sobre ABP), duplicados (SHA-1), `data_card` |
| `src/bp/split.py` | Partición por paciente 60/20/20 (seed 0) y verificación de no fuga |
| `src/bp/signals.py` | Señales crudas ya particionadas en `cache/splits/{train,val,test}/` (PPG, ECG, labels, índice) |
| `src/bp/preprocess.py` | Butterworth pasa-banda de fase cero (PPG 0.5–8 Hz, ECG 0.5–40 Hz), sin z-score |
| `src/bp/fiducials.py` | Picos R, puntos del pulso PPG (pie, máxima pendiente, pico, valle); features E (PAT, RR, FC) y D (tiempos del PPG, PPG-K) |
| `src/bp/derivatives.py` | VPG y APG: ondas a1, b1, a, b y sus razones |
| `src/bp/spectral.py` | Espectro del PPG: FC espectral, razones de armónicos, fracción armónica, entropía y fase relativa |
| `src/bp/explore.py` | `corr_table`: Spearman con PAS/PAD entre todos los segmentos y dentro de cada paciente |
| `src/bp/features.py` | Vector de 5 features por segmento, tabla en `cache/features/`, control de calidad y estandarización con train |
| `src/bp/data_prep.py` | `prepare_data`: contrato → duplicados → partición → señales particionadas en un paso, con caché |
| `src/bp/seq_inputs.py` | Entradas de la GRU: PPG y ECG filtrados con z-score por segmento y canal, en `cache/seq_inputs/` |
| `src/bp/timesfm_emb.py` | Embeddings de TimesFM 2.5 congelado (revisión fija, fp32): cada canal por separado, media y último parche, en `cache/timesfm_emb/` |
| `src/bp/timesfm3_emb.py` | Embeddings de TimesFM 3 congelado (revisión fija, fp32): PPG y ECG juntos (`conjunto`, con atención entre canales) o por separado, con chequeo rápido antes del cálculo, en `cache/timesfm3_emb/` |
| `src/bp/predict.py` | Paquete del modelo final (pesos, arquitectura, contrato, control de calidad, escaladores de train, preprocesamiento y codificador) y `predict_raw`: PPG y ECG crudos de 30 s → PAS/PAD en mmHg |
| `src/bp/models.py` | `MLPFeatures` (Linear sin sesgo → BatchNorm → ReLU → [Dropout], He, cabeza en 0) y `GRUFeatures` (parches de 25 muestras → GRU → h_T ‖ features → cabeza) |
| `src/bp/train.py` | Ciclo del curso: AdamW, warmup + coseno por lote, [clipping], early stopping por `val_loss`, chequeos previos, MLflow, GPU si hay; varias entradas (señal, features) y `fit_or_load` para reanudar corridas |
| `src/bp/metrics.py` | Métricas en mmHg: formato del artículo de MIMIC-BP (MAE ± STD, ME ± STD, ISO), por paciente y por rango de presión |
| `notebooks/Entrenamiento_modelos.ipynb` | Independiente del notebook de selección. En construcción: Parte 1 datos, features y normalización; Parte 2 línea base Avg. Guessing; Parte 3 MLP con features; Parte 4 GRU + features (con GPU); Parte 5 TimesFM 2.5 congelado + features (paso 1); Parte 6 TimesFM 3 multivariado congelado + features (solo requiere las Partes 0–2); Parte 7 cierre: selección por validación, test una sola vez de los 4 modelos, paquete `artifacts/resultados_features/bundle_final.pt` y `predict_raw` (solo requiere las Partes 0–2) |
| `notebooks/Seleccion_features.ipynb` | Parte 0 configuración · Parte 1 datos y partición · Partes 2–5 exploración y selección de features (E, D, derivadas, espectro) |
| `tests/` | Contrato, partición, señales particionadas, filtro, cada grupo de features, entradas de la GRU, embeddings de TimesFM 2.5 y 3, paquete y `predict_raw`, modelos y ciclo de entrenamiento (con datos sintéticos de valor conocido) |

## Decisiones

- **Criterios de exclusión del artículo de MIMIC-BP** (Sanches et al., *Scientific Data* 11:1233, 2024), aplicados por segmento en el contrato: ABP entre 30 y 200 mmHg con PAS ≥ 60 y PAD ≤ 120; presión de pulso ≤ 100 mmHg y ≥ PAS/4; saturación = racha de `SAT_SAMPLES` muestras de ABP idénticas o más (configurable en la celda del contrato; 10 por defecto). El artículo dice 5 muestras, pero aplicado literal a los datos publicados descarta ~40–51 % de los segmentos.
- **Resultado del contrato con `SAT_SAMPLES = 10`:** fallan 4 segmentos por rango de ABP, 1 215 por presión de pulso y 5 958 por saturación (un segmento puede fallar varios). Se excluyen 158 pacientes por quedar con menos de 15 segmentos válidos: quedan 1 366 pacientes y 37 199 segmentos válidos.
- **Duplicados:** el control SHA-1 encontró 30 segmentos repetidos (1 entre dos pacientes —`p083120` y `p072885`—, el resto dentro de un mismo paciente). Se descartan las réplicas antes de partir: quedan 37 169 segmentos (train 820 pacientes / 22 280 segmentos, val 273 / 7 473, test 273 / 7 416).
- **Señales particionadas crudas:** se guardan sin filtro ni z-score; cada feature decide su filtrado. Para features se usa siempre filtro de **fase cero** y **sin z-score** (el z-score borra amplitudes; un filtro con desfase sesgaría el PAT).
- **Retardo R → pulso en MIMIC-BP:** el retardo del pico R a la máxima pendiente del PPG es ≈ 0.57 s (p10–p90 0.51–0.63 s en una muestra de 60 pacientes), mayor que el PAT fisiológico típico y a veces mayor que el RR. Puede incluir un retardo del equipo entre canales; no se puede confirmar con estos datos. Cada R se empareja con el primer pulso entre 0.35 y 1.0 s después.

## Resultados del enfoque anterior (señal cruda)

El código de este enfoque (MLP / GRU / TimesFM sobre la señal cruda, `predict_raw`) se retiró del repositorio; está en el
historial de git (commit `1347495`). Sus artefactos siguen en `artifacts/`.

MAE / ME / DE por paciente en test (305 pacientes), en mmHg:

| Entrada | Modelo | Paso | MAE PAS | ME PAS | DE PAS | MAE PAD | ME PAD | DE PAD |
|---|---|---|---|---|---|---|---|---|
| — | Línea base (media) | | 13.82 | -0.15 | 11.86 | 9.28 | 0.47 | 6.58 |
| PPG | MLP | | 13.76 | 0.29 | 12.26 | 8.99 | 0.84 | 6.94 |
| PPG | GRU | | 13.10 | 0.49 | 11.65 | 8.20 | 1.11 | 6.55 |
| PPG | TimesFM 2.5 | LoRA | **12.70** | 0.13 | 11.47 | **7.92** | 0.36 | 6.52 |
| ECG | MLP | | 13.87 | -0.52 | 12.10 | 9.24 | 0.27 | 6.95 |
| ECG | GRU | | 13.74 | -0.52 | 11.85 | 8.99 | -0.37 | 6.64 |
| ECG | TimesFM 2.5 | probe | 13.66 | -0.07 | 11.93 | 8.75 | 0.50 | 6.75 |
| PPG + ECG | MLP | | 13.74 | -0.86 | 12.00 | 8.93 | -0.17 | 6.78 |
| PPG + ECG | GRU | | 13.27 | -1.61 | 11.64 | 8.29 | -0.82 | 6.69 |
| PPG + ECG | TimesFM 2.5 | LoRA | 12.72 | 1.38 | 11.56 | 7.97 | 0.01 | 6.60 |

- El mejor (TimesFM-LoRA con PPG) mejora a la línea base de la media en solo ≈ 1.1 mmHg (PAS) y ≈ 1.4 mmHg (PAD); ninguno cumple AAMI con las métricas agrupadas (DE agrupada ≈ 16 mmHg en PAS y ≈ 10 en PAD frente al límite de 8).
- El MLP sobre la forma de onda cruda queda prácticamente en la línea base; el PPG aporta casi toda la señal.
