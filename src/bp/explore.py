"""Utilidades de exploración de features (solo sobre train)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def corr_table(df: pd.DataFrame, features, targets=("pas", "pad"), min_seg: int = 10) -> pd.DataFrame:
    """Spearman de cada feature con PAS/PAD en dos niveles.

    - '<y> todos': sobre todos los segmentos (mezcla diferencias entre pacientes y dentro de cada uno).
    - '<y> dentro paciente': mediana de la correlación calculada dentro de cada paciente
      (pacientes con al menos `min_seg` segmentos y variación en la feature y en la etiqueta).
    """
    out = []
    for f in features:
        row = {"feature": f}
        for y in targets:
            d = df[[f, y, "subject"]].dropna()
            row[f"{y} todos"] = spearmanr(d[f], d[y]).statistic
            per = [spearmanr(g[f], g[y]).statistic for _, g in d.groupby("subject")
                   if len(g) >= min_seg and g[y].std() > 0 and g[f].std() > 0]
            row[f"{y} dentro paciente"] = np.nanmedian(per) if per else np.nan
        out.append(row)
    return pd.DataFrame(out).set_index("feature").round(3)
