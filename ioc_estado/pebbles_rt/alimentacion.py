from __future__ import annotations
import numpy as np
import pandas as pd
Z_MAX, PISO_TH, MAX_MIN = 4.0, 25.0, 3
COLUMNAS = ["vaiven", "cortes60", "pila_baja", "deficit_kt", "pos_ext"]
def pico_causal(t: pd.Series):
    ant = t.shift(1)
    med = ant.rolling(11, min_periods=6).median()
    mad = (ant - med).abs().rolling(61, min_periods=20).median() * 1.4826
    fuera = (((t - med) / mad.clip(lower=PISO_TH)).abs() > Z_MAX).fillna(False)
    g = (fuera != fuera.shift()).cumsum()
    racha = fuera.astype(int).groupby(g).cumsum()
    pico = fuera & (racha <= MAX_MIN)
    return pico, t.mask(pico, med)
def estabilidad(tf: pd.Series):
    tf = tf.where(tf > 0)
    corte = tf < 0.85 * tf.rolling(120, min_periods=30).median()
    gc = (corte != corte.shift()).cumsum()
    largo = corte.astype(int).groupby(gc).cumsum()
    corte = corte & (largo >= 5)
    cortes60 = corte.astype(float).rolling(60, min_periods=30).mean()
    vaiven = (tf.where(~corte).diff().abs().rolling(60, min_periods=30).median() * 1.4826
              / tf.rolling(60, min_periods=30).median()).clip(0, 0.5)
    return vaiven, cortes60
def variables(crudo: pd.DataFrame) -> pd.DataFrame:
    vaiven, cortes60 = estabilidad(crudo.TPH)
    A = pd.DataFrame(index=crudo.index)
    A["vaiven"], A["cortes60"] = vaiven, cortes60
    A["pila_baja"] = np.clip(80 - crudo.nivel_pila, 0, None) / 10
    A["deficit_kt"] = crudo["deficit"] / 1000 if "deficit" in crudo else np.nan
    run = [((crudo[f"runstop{i}"] == 1) & (crudo[f"feeder{i}"] > 5)) for i in (1, 2, 3, 4)]
    vel = [crudo[f"feeder{i}"].where(r, 0).fillna(0) for i, r in zip((1, 2, 3, 4), run)]
    tot = sum(vel).replace(0, np.nan)
    A["pos_ext"] = (vel[0] + vel[3]) / tot
    return A
def filtrar(crudo: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    pico, tf = pico_causal(crudo.TPH)
    c = crudo.copy()
    c["TPH"] = tf
    return c, pico