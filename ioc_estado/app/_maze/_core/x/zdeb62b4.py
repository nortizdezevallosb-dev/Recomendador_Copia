from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/morrell_mon.py'
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import morrell_c as m
_VG = np.linspace(780, 900, 121)
_DG = np.array([brentq(lambda D: m.volumen(D, 6.55, 2.95, 15)[0] - v, 10.5, 13.5) for v in _VG])
def _hora(E):
    E = E.apply(pd.to_numeric, errors="coerce").resample("1h").mean()
    E = E[(E.TPH > 2500) & (E.RPM > 7) & (E.POT_KW > 10000)].dropna(subset=["J", "BOLAS_T", "V_LIBRE_M3", "POT_KW", "RPM"])
    if E.empty:
        return E
    jb = E.BOLAS_T / (E.V_LIBRE_M3 * (1 - m.DENS["E"]) * m.DENS["rb"])
    D = np.interp(E.V_LIBRE_M3, _VG, _DG)
    E["Jb"] = jb
    E["Pm"] = [m.potencia(j, b, r, D=d)["bruta"] for j, b, r, d in zip(E.J, jb, E.RPM, D)]
    E["res"] = 100 * (E.POT_KW / E.Pm - 1)
    return E
def _estado(r24):
    if r24 is None or not np.isfinite(r24):
        return "sin datos", "sin horas válidas en las últimas 24 h"
    if r24 < -7:
        return "alerta", "potencia bajo Morrell: posible taponamiento de parrillas / pozo de pulpa (o Jb del balance sobre lo real)"
    if r24 < -4:
        return "vigilar", "potencia algo bajo Morrell: vigilar parrillas y balance de bolas"
    if r24 > 5:
        return "alerta", "potencia sobre Morrell: balance de bolas bajo lo real o desfase de balanza"
    return "ok", "consistente: Jc del estado y Jb del balance explican la potencia"
def monitor(J, DIR, BASE) -> dict:
    out = {}
    f = DIR / "morrell_res_1h.parquet"
    Lg = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    nuevas = []
    for L in ("SAG1", "SAG2"):
        ln = (J.get("lineas") or {}).get(L)
        if ln is None:
            continue
        try:
            E = _hora(pd.read_parquet(DIR / f"estado_1min_{L}.parquet"))
            if not E.empty:
                nuevas.append(E[["POT_KW", "Pm", "res", "J", "Jb", "RPM"]].assign(L=L).reset_index().rename(columns={E.index.name or "index": "t"}))
            h = pd.concat([Lg[Lg.L == L].set_index("t")[["res"]], E[["res"]]]) if len(Lg) else E[["res"]]
            h = h[~h.index.duplicated(keep="last")].sort_index()
            u = h[h.index > h.index.max() - pd.Timedelta("24h")] if len(h) else h
            r24 = float(u.res.median()) if len(u) >= 12 else None
            est, txt = _estado(r24)
            w = h[h.index > h.index.max() - pd.Timedelta("200D")] if len(h) else h
            out[L] = {"res24": None if r24 is None else round(r24, 1), "estado": est, "texto": txt, "horas24": int(len(u)),
                      "t": [f"{x:%Y-%m-%d %H:%M}" for x in w.index], "res": [round(float(v), 1) for v in w.res],
                      "ultimo": {"P": round(float(E.POT_KW.iloc[-1])), "Pm": round(float(E.Pm.iloc[-1])),
                                 "Jc": round(100 * float(E.J.iloc[-1]), 1), "Jb": round(100 * float(E.Jb.iloc[-1]), 1)} if len(E) else None}
        except Exception as e:
            out[L] = {"estado": "error", "texto": str(e)[:200]}
        ln["morrell"] = out[L]
    if nuevas:
        N = pd.concat(nuevas)
        Lg = pd.concat([Lg, N]) if len(Lg) else N
        Lg = Lg.drop_duplicates(["L", "t"], keep="last")
        Lg = Lg[Lg.t > Lg.t.max() - pd.Timedelta(days=200)]
        Lg.to_parquet(f)
    return out