from __future__ import annotations
import numpy as np
import pandas as pd
CAM = {"SAG1": "PCS.P.ML1_ALIMENTACION.3140AI124AH", "SAG2": "PCS.P.ML2_ALIMENTACION.3140AI341AH"}
NUM = {"fin": 20, "i1": 21, "i2": 22, "g6": 23, "p80": 24, "top": 25, "mm12": 26, "i24": 27}
RANGO = {"fin": (2.0, 90.0), "i1": (0.0, 80.0), "i2": (0.0, 70.0), "g6": (0.0, 40.0),
         "p80": (10.0, 300.0), "top": (20.0, 450.0), "mm12": (0.5, 80.0), "i24": (0.0, 80.0)}
CLAVE = ["fin", "i1", "i2", "g6", "p80"]
SUMA_TOL = 5.0
CONGELADO_MIN = 30
MAX_HOLD = 60
HL = {"pebbles": 15, "potencia": 60, "ce": 240}
def tags(L: str) -> dict:
    return {k: f"{CAM[L]}{n}.PV.VALUE" for k, n in NUM.items()}
def validez(g: pd.DataFrame) -> pd.Series:
    ok = pd.Series(True, index=g.index)
    for k in CLAVE:
        if k in g:
            lo, hi = RANGO[k]
            ok &= g[k].between(lo, hi)
    if all(k in g for k in ("fin", "i1", "i2", "g6")):
        ok &= (g[["fin", "i1", "i2", "g6"]].sum(axis=1, min_count=4) - 100.0).abs() <= SUMA_TOL
    if "fin" in g and "p80" in g:
        quieto = (g["fin"].diff().abs() < 1e-6) & (g["p80"].diff().abs() < 1e-6)
        grupo = (quieto != quieto.shift()).cumsum()
        largo = quieto.groupby(grupo).cumsum()
        ok &= ~(quieto & (largo >= CONGELADO_MIN))
    return ok
def limpiar(g: pd.DataFrame, max_hold: int = MAX_HOLD) -> tuple[pd.DataFrame, pd.Series]:
    ok = validez(g)
    c = g.where(ok, np.nan)
    for k in c.columns:
        if k in RANGO and k not in CLAVE:
            lo, hi = RANGO[k]
            c[k] = c[k].where(c[k].between(lo, hi))
    c = c.ffill(limit=max_hold)
    return c, ok
def suavizar(c: pd.DataFrame, hl: float) -> pd.DataFrame:
    if not hl:
        return c.copy()
    s = c.ewm(halflife=float(hl), ignore_na=True).mean()
    return s.where(c.notna().rolling(MAX_HOLD, min_periods=1).max().astype(bool))
def derivadas(s: pd.DataFrame) -> pd.DataFrame:
    d = s.copy()
    if "i2" in d and "g6" in d:
        d["mas3"] = d["i2"] + d["g6"]
        d["ratio36"] = (d["i2"] + 0.5) / (d["g6"] + 0.5)
        d["lratio36"] = np.log(d["ratio36"])
    if "fin" in d and "i1" in d:
        d["fin_int"] = d["fin"] / (d["i1"] + 0.5)
    if "mas3" in d and "fin" in d:
        d["grueso_fino"] = d["mas3"] / (d["fin"] + 0.5)
    return d
def procesar(g: pd.DataFrame, hl: float) -> pd.DataFrame:
    c, ok = limpiar(g)
    d = derivadas(suavizar(c, hl))
    d["cam_ok"] = ok.astype("float32")
    return d