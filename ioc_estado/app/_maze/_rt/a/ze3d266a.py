from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/piso.py'
import numpy as np
import pandas as pd
TZ = "America/Lima"
BASE = "PCS.P.CPE_ALIMENTACION.3220WQI018X.TOT."
CONT = ("CH", "CS", "CD", "CW", "CM", "CY")
_IDS = {}
def _items(spy):
    if not _IDS:
        nm = [BASE + k for k in CONT]
        q = spy.search(pd.DataFrame({"Name": nm}), quiet=True, all_properties=False)
        q = q[q.Name.isin(nm)].drop_duplicates("Name")
        for _, r in q.iterrows():
            _IDS[r.Name.split(".")[-1]] = r.ID
    return pd.DataFrame([{"ID": i, "Type": "Signal"} for i in _IDS.values()]), {v: k for k, v in _IDS.items()}
def _r(v, d=1):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, d)
    except Exception:
        return None
def leer(spy, ahora, dias=7) -> dict:
    fin = pd.Timestamp(ahora)
    fin = fin.tz_localize(TZ) if fin.tzinfo is None else fin.tz_convert(TZ)
    it, inv = _items(spy)
    if not len(it):
        return {"error": "no se encontró 3220WQI018X"}
    R = spy.pull(it, start=fin - pd.Timedelta(days=dias), end=fin, grid=None, header="ID", quiet=True)
    R = R.rename(columns=inv).apply(pd.to_numeric, errors="coerce")
    R.index = R.index.tz_convert(TZ)
    out = {"ts": f"{fin:%Y-%m-%d %H:%M}", "tag": "3220WQI018X", "actual": {}}
    for k in CONT:
        if k in R and R[k].notna().any():
            out["actual"][k] = _r(R[k].dropna().iloc[-1])
    if "CY" not in R or R["CY"].notna().sum() < 2:
        return out
    cy = R["CY"].dropna()
    cy = cy[~cy.index.duplicated(keep="last")]
    m1 = cy.resample("1min").last().ffill()
    m1 = m1.reindex(pd.date_range(m1.index[0], fin.floor("min"), freq="1min", tz=TZ)).ffill()
    tph = m1.diff().clip(lower=0) * 60
    tph[tph > 3000] = np.nan
    g = tph.loc[fin - pd.Timedelta("24h"):].resample("5min", label="right", closed="right").mean()
    out["t"] = [f"{t:%Y-%m-%d %H:%M}" for t in g.index]
    out["tph"] = [None if not np.isfinite(v) else round(float(v), 0) for v in g.values]
    acu = m1.loc[fin - pd.Timedelta("24h"):]
    acu = (acu - acu.iloc[0]).resample("5min", label="right", closed="right").last()
    out["acum24"] = [None if not np.isfinite(v) else round(float(v), 1) for v in acu.reindex(g.index).ffill().values]
    dd = m1.resample("1D", offset="7h").agg(["first", "last"])
    out["dias"] = [{"dia": f"{i:%d-%b}", "t": _r(r["last"] - r["first"], 0)} for i, r in dd.iterrows()]
    on = (tph > 50).astype(int)
    ep, ini, ult = [], None, None
    for t, v in on.items():
        if v:
            if ini is None or (ult is not None and (t - ult) > pd.Timedelta("3min")):
                if ini is not None:
                    ep.append((ini, ult))
                ini = t
            ult = t
    if ini is not None:
        ep.append((ini, ult))
    out["episodios"] = [{"ini": f"{a:%d-%b %H:%M}", "fin": f"{b:%H:%M}", "min": int((b - a).total_seconds() / 60) + 1,
                         "t": _r(m1.loc[b] - m1.loc[a - pd.Timedelta("1min")] if (a - pd.Timedelta("1min")) in m1.index else m1.loc[b] - m1.loc[a], 0)}
                        for a, b in ep][-12:][::-1]
    u = tph.loc[fin - pd.Timedelta("5min"):]
    out["tph_5min"] = _r(u.mean(), 0) if len(u) else None
    return out