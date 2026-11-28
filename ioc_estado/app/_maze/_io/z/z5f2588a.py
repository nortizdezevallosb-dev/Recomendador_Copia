from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/pronostico.py'
import logging
import numpy as np
import pandas as pd
log = logging.getLogger("pronostico")
H = ("P60", "P120")
PRE = "IOC.PILE31."
def _m(M: pd.Series, k: str):
    v = M.get(PRE + k)
    return None if v is None or pd.isna(v) else float(v)
def _f(v, d=1):
    return None if v is None or not np.isfinite(v) else round(float(v), d)
def potencia(Tpot: pd.DataFrame, L: str) -> dict:
    T = Tpot.tail(15)
    real = T.get(f"IOC.POT.{L}.REAL_KW")
    p0 = T.get(f"IOC.POT.{L}.PRONOSTICO_KW")
    if real is None or p0 is None or real.dropna().empty or p0.dropna().empty:
        return {}
    r, b = float(real.mean()), float(p0.mean())
    out = {"ahora": r}
    for h in H:
        c = T.get(f"IOC.POT.{L}.PRONOSTICO_{h}_KW")
        out[h] = r * float(c.mean()) / b if c is not None and c.notna().any() and b > 0 else None
    return out
def ce(punteador, df: pd.DataFrame, M: pd.Series, Hce: pd.DataFrame, n: int) -> dict:
    from ce_sag.features import construir
    mt = Hce[f"CE_SAG{n}_Mt"].dropna()
    esp = Hce[f"CE_SAG{n}_CE_esperado"].dropna()
    if mt.empty or esp.empty or df is None or df.empty:
        return {}
    d = construir(df, punteador.cfg, n, Mt=pd.Series(float(mt.iloc[-1]), index=df.index))
    ok = d[d.ok]
    if ok.empty:
        return {}
    fila = ok.iloc[[-1]].copy()
    pro = punteador.modelos[(n, "pronostico")]
    cero = pd.Series(0.0, index=fila.index)
    base = float(pro.predecir(fila, anc=cero, con_ml=False).CE_esperado.iloc[0])
    out = {"ahora": float(esp.tail(15).mean())}
    for h in H:
        x = fila.copy()
        for col, k in (("Axb", f"AXB_{h}"), ("BWI", f"BWI_{h}"), ("g_fino", f"FINOS_SAG{n}_{h}")):
            v = _m(M, k)
            if v is not None:
                x[col] = v
        sec = [_m(M, f"{s}_{h}") for s in ("CC", "BN", "CV")]
        if all(v is not None for v in sec):
            x["sec"] = sum(sec)
        v = float(pro.predecir(x, anc=cero, con_ml=False).CE_esperado.iloc[0])
        out[h] = out["ahora"] * v / base if base > 0 and np.isfinite(v) else None
    return out
def pebbles(spb, fuente, L: str, ahora: pd.Timestamp, M: pd.Series) -> dict:
    import nucleo
    cfg = spb.CFG
    fin = pd.Timestamp(ahora).floor("min")
    ini = fin - pd.Timedelta(minutes=cfg["ventana_min"])
    crudo = fuente.leer(L, ini, fin)
    c7 = spb._leer7(fuente, L, ini, fin)
    fut = pd.date_range(fin + pd.Timedelta("1min"), fin + pd.Timedelta("120min"), freq="1min")
    sost = crudo.tail(15).median(numeric_only=True)
    F = pd.DataFrame({c: sost.get(c, np.nan) for c in crudo.columns}, index=fut)
    t = np.arange(1, len(fut) + 1, dtype=float)
    for col, suf in cfg["mineral_sufijos"].items():
        if not col.endswith("_al") or not suf.endswith("_ALINEADO") or col not in crudo:
            continue
        b = suf[: -len("_ALINEADO")]
        x0 = crudo[col].dropna()
        p60, p120 = _m(M, f"{b}_P60"), _m(M, f"{b}_P120")
        if x0.empty or p60 is None:
            continue
        x0 = float(x0.iloc[-1])
        p120 = p60 if p120 is None else p120
        F[col] = np.where(t <= 60, x0 + (p60 - x0) * t / 60, p60 + (p120 - p60) * (t - 60) / 60)
    for c in ("ZV", "recarga_kg"):
        if c in F:
            F[c] = np.nan if c == "ZV" else 0.0
    if "min_desde_recarga" in F:
        F["min_desde_recarga"] = float(sost.get("min_desde_recarga", np.nan)) + t
    C = pd.concat([crudo, F[crudo.columns]])
    C7 = pd.concat([c7, pd.DataFrame({"recarga_kg": 0.0, "TPH": float(sost.get("TPH", np.nan))}, index=fut)])
    m = nucleo.Motor(L, cfg, spb.DIR_ESTADO)
    o = m.puntuar(C, crudo7=C7)
    e = o["ESPERADO_TH"]
    ah = e.loc[:fin].dropna().tail(15)
    return {"ahora": float(ah.mean()) if len(ah) else None,
            "P60": float(e.loc[fin + pd.Timedelta("55min"): fin + pd.Timedelta("65min")].mean()),
            "P120": float(e.loc[fin + pd.Timedelta("110min"):].mean())}
def armar(pot: dict, ce_: dict, peb: dict) -> dict:
    out = {}
    for k in ("ahora",) + H:
        p, c, b = pot.get(k), ce_.get(k), peb.get(k)
        out[k] = {"pot_kw": _f(p, 0), "ce": _f(c, 2), "peb": _f(b, 0),
                  "tph_sost": _f(p / c, 0) if p and c else None}
    return out