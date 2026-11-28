from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/correccion_bolas.py'
from pathlib import Path
import numpy as np
import pandas as pd
TZ = "America/Lima"
TOT = {"SAG1": "PCS.P.ML1_ALIMENTACION.3210QFQIC961.TOT.PV.VALUE",
       "SAG2": "PCS.P.ML2_ALIMENTACION.3210QFQIC971.TOT.PV.VALUE"}
RETARDO_MIN = {"SAG1": 4, "SAG2": 10}
VENTANAS = (("0_1h", 0, 60), ("1_3h", 60, 180), ("3_6h", 180, 360))
COEF = {("SAG1", "peb"): (2.26, 2.15, 1.17),
        ("SAG2", "pot"): (18.37, 5.76, 6.20)}
COL = {"peb": ("IOC.PEB.{L}.ESPERADO_TH", "IOC.PEB.{L}.ESPERADO_BOLAS_TH", "pebbles_local.parquet"),
       "pot": ("IOC.POT.{L}.ESPERADO_KW", "IOC.POT.{L}.ESPERADO_BOLAS_KW", "potencia_local.parquet")}
def entrada_bolas(spy, buscar, ini, fin) -> pd.DataFrame:
    it = buscar(spy, TOT.values(), "QVC-PHD-MES")
    d = spy.pull(it, start=ini.tz_localize(TZ), end=fin.tz_localize(TZ), grid="1min", header="Name", quiet=True)
    d.index = d.index.tz_convert(TZ).tz_localize(None)
    out = {}
    for L, tag in TOT.items():
        s = pd.to_numeric(d[tag], errors="coerce") if tag in d else pd.Series(np.nan, index=d.index)
        inc = s.diff()
        out[L] = inc.where((inc > 50) & (inc < 3000), 0.0).fillna(0.0) / 1000.0
    return pd.DataFrame(out)
def terminos(kg: pd.Series, L: str) -> pd.DataFrame:
    k = kg.shift(RETARDO_MIN[L]).fillna(0.0)
    acum = {m: k.rolling(m, min_periods=1).sum() for m in (60, 180, 360)}
    return pd.DataFrame({"0_1h": acum[60], "1_3h": acum[180] - acum[60], "3_6h": acum[360] - acum[180]})
def ciclo(spy, buscar, dir_estado: Path, ahora: pd.Timestamp, horas: int = 26) -> pd.DataFrame:
    ini = ahora - pd.Timedelta(hours=horas) - pd.Timedelta(hours=7)
    E = entrada_bolas(spy, buscar, ini, ahora + pd.Timedelta("1min"))
    cols = {}
    for L in TOT:
        Tm = terminos(E[L], L)
        for v in Tm:
            cols[f"IOC.BOL.{L}.T_{v.upper()}"] = Tm[v]
        cols[f"IOC.BOL.{L}.ENTRADA_T_MIN"] = E[L]
        for (LL, var), c in COEF.items():
            if LL != L:
                continue
            base, nueva, archivo = COL[var]
            f = Path(dir_estado) / archivo
            if not f.exists():
                continue
            H = pd.read_parquet(f)
            b = base.format(L=L)
            if b not in H:
                continue
            corr = sum(ci * Tm[v] for ci, (v, _, _) in zip(c, VENTANAS))
            cols[f"IOC.BOL.{L}.CORR_{var.upper()}"] = corr
            cols[nueva.format(L=L)] = pd.to_numeric(H[b], errors="coerce") + corr.reindex(H.index)
    T = pd.DataFrame(cols)
    return T.loc[ahora - pd.Timedelta(hours=horas):]