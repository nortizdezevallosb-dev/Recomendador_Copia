from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/equipos.py'
import json
from pathlib import Path
import numpy as np
import pandas as pd
AQUI = Path(__file__).resolve().parent
TAGS = json.loads((AQUI / "equipos_tags.json").read_text(encoding="utf-8"))
ANALOG = [k for k in TAGS if k.endswith((".i", ".kw", ".vel")) or k.startswith(("WIT", "LIT"))]
ESTADO = [k for k in TAGS if k not in ANALOG]
_CACHE = {"val": {}, "ts": None}
EQUIPOS = {"CV-001": "CV001", "CV-009": "CV009", "CV-010": "CV010", "CV-011": "CV011", "FE-001": "FE001", "FE-002": "FE002",
           "CR-001": "CR001", "CR-002": "CR002", "CV-003": "CV003", "CV-014": "CV014", "CV-015": "CV015"}
def _items(keys):
    return pd.DataFrame([{"ID": TAGS[k]["ID"], "Name": TAGS[k]["Name"], "Type": "Signal"} for k in keys]).reset_index(drop=True)
def _pull(spy, keys, ini, fin):
    D = spy.pull(_items(keys), start=ini, end=fin, grid=None, header="ID", quiet=True)
    inv = {TAGS[k]["ID"]: k for k in keys}
    return D.rename(columns=inv)
def _f(v, d=1):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, d)
    except Exception:
        return None
def leer(spy, ahora) -> dict:
    fin = pd.Timestamp(ahora).tz_localize("America/Lima") if pd.Timestamp(ahora).tzinfo is None else pd.Timestamp(ahora)
    largo = _CACHE["ts"] is None or (fin - _CACHE["ts"]) > pd.Timedelta("6h")
    E = _pull(spy, ESTADO, fin - (pd.Timedelta(days=10) if largo else pd.Timedelta("30min")), fin)
    for k in ESTADO:
        if k in E and E[k].notna().any():
            _CACHE["val"][k] = float(E[k].dropna().iloc[-1])
    if largo:
        _CACHE["ts"] = fin
    V = _CACHE["val"]
    A = _pull(spy, ANALOG, fin - pd.Timedelta("20min"), fin)
    ult = {k: A[k].dropna().loc[fin - pd.Timedelta("5min"):].mean() if k in A and A[k].notna().any() else np.nan for k in ANALOG}
    out = {"ts": str(fin.tz_localize(None).floor("min"))}
    for nom, k in EQUIPOS.items():
        i = ult.get(k + ".i", np.nan)
        run = V.get(k + ".run")
        run = bool(run == 1) if run is not None else (bool(i > 5) if np.isfinite(i) else None)
        out[nom] = {"run": run, "i_pct": _f(i), "kw": _f(ult.get(k + ".kw"), 0), "vel_pct": _f(ult.get(k + ".vel"))}
    for m in ("MA001", "MA002", "MA003"):
        out[m.replace("MA", "MA-")] = {"run": bool(V.get(m + ".run") == 1) if (m + ".run") in V else None}
    pos = [n for i, n in ((1, "CV-009"), (2, "CV-010"), (3, "CV-009 y CV-010")) if V.get("HV051.p%d" % i) == 1]
    out["HV051"] = {"pos": pos[-1] if pos else None}
    cv11 = V.get("HV041.cv11") == 1 or V.get("HV041.cv11b") == 1
    ch5 = V.get("HV041.ch5") == 1 or V.get("HV041.ch5b") == 1
    out["HV041"] = {"cv11": bool(cv11 and not ch5), "ch5": bool(ch5)}
    out["HV061"] = {"abierta": bool(V.get("HV061.abierta") == 1) if "HV061.abierta" in V else None}
    out["balanzas"] = {w: _f(ult.get(w), 0) for w in ("WIT018", "WIT148", "WIT149", "WIT178", "WIT_FE001", "WIT_FE002")}
    s = A["LIT045"].dropna().loc[fin - pd.Timedelta("15min"):] if "LIT045" in A else pd.Series(dtype=float)
    pend = np.nan
    if len(s) >= 4:
        t = (s.index - s.index[0]).total_seconds() / 3600
        pend = float(np.polyfit(t, s.values, 1)[0]) * 700 / 100
    out["silo"] = {"nivel": _f(ult.get("LIT045")), "acum_tph": _f(pend, 0)}
    return out