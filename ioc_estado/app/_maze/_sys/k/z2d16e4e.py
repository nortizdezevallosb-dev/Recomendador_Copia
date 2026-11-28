from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/sintonia.py'
from pathlib import Path
import numpy as np
import pandas as pd
DIR_MOD = Path("/home/datalab/.ioc_estado/modelos")
LOG = DIR_MOD / "sintonia_log.csv"
KLOG = DIR_MOD / "k_hol_hist.csv"
LINEAS = ("SAG1", "SAG2")
PARAMS = [
    ("gm_tph", "GMULT TPH → peso", "", 2),
    ("gm_rpm", "GMULT RPM → peso", "", 2),
    ("gm_agua", "GMULT agua → peso", "", 2),
    ("gm_ret", "GMULT retorno → peso", "", 2),
    ("g0_tph", "Ganancia original TPH → peso", "t/min por t/h", 4),
    ("w_tau", "τ del peso", "min", 0),
    ("w_slot", "Límite de peso APC (SLOT)", "t", 1),
    ("w_delta", "Margen DELTA del peso", "t", 1),
    ("peso_hi_dcs", "Límite de peso DCS", "t", 0),
    ("rpm_hi", "RPM máxima APC", "rpm", 2),
    ("p_slot", "Límite de pebbles (SLOT)", "t/h", 0),
]
NOMBRE = {p: (n, u, d) for p, n, u, d in PARAMS}
PUEDE_CERO = {"w_delta"}
AUTO = {"gm_rpm", "w_delta"}
def _cambio(a, b) -> bool:
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
        return False
    return abs(b - a) > max(1e-4, 0.005 * abs(a))
def _leer_log() -> pd.DataFrame:
    if LOG.exists():
        L = pd.read_csv(LOG, parse_dates=["ts"])
        return L.sort_values("ts").reset_index(drop=True)
    return pd.DataFrame(columns=["ts", "linea", "parametro", "valor"])
def backfill(X5: pd.DataFrame, minutos_persistencia: int = 60) -> pd.DataFrame:
    filas = []
    for L in LINEAS:
        run = X5[f"{L}.tph"] > 500
        for p, *_ in PARAMS:
            c = f"{L}.{p}"
            if c not in X5:
                continue
            s = X5[c].where(run)
            if p not in PUEDE_CERO:
                s = s.where(s > 0)
            s = s.resample("30min").median().dropna()
            if s.empty:
                continue
            s = s.round(4)
            n = max(1, minutos_persistencia // 30)
            ult = s.iloc[0]
            filas.append((s.index[0], L, p, float(ult)))
            for i in range(1, len(s)):
                v = s.iloc[i]
                if _cambio(ult, v) and (s.iloc[i:i + n] .sub(v).abs() <= max(1e-4, 0.005 * abs(v))).all():
                    filas.append((s.index[i], L, p, float(v)))
                    ult = v
    out = pd.DataFrame(filas, columns=["ts", "linea", "parametro", "valor"]).sort_values("ts")
    DIR_MOD.mkdir(parents=True, exist_ok=True)
    out.to_csv(LOG, index=False)
    return out
def registrar_k(k: dict, ts) -> None:
    fila = pd.DataFrame([{"ts": pd.Timestamp(ts), **{L: k.get(L) for L in LINEAS}}])
    if KLOG.exists():
        h = pd.read_csv(KLOG, parse_dates=["ts"])
        fila = pd.concat([h, fila]).drop_duplicates("ts", keep="last")
    fila.sort_values("ts").to_csv(KLOG, index=False)
def actualizar(actual: dict, ts) -> dict:
    ts = pd.Timestamp(ts)
    log = _leer_log()
    ult = log.groupby(["linea", "parametro"]).valor.last().to_dict() if len(log) else {}
    nuevas = []
    for L, d in actual.items():
        for p, *_ in PARAMS:
            v = d.get(p)
            if v is None or not np.isfinite(v) or (p not in PUEDE_CERO and v <= 0):
                continue
            a = ult.get((L, p))
            if a is None or _cambio(a, v):
                nuevas.append({"ts": ts, "linea": L, "parametro": p, "valor": round(float(v), 4)})
    if nuevas:
        log = pd.concat([log, pd.DataFrame(nuevas)], ignore_index=True)
        log.to_csv(LOG, index=False)
    return resumen(actual, log, ts)
def _f(v, d=2):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, d)
    except (TypeError, ValueError):
        return None
def resumen(actual: dict, log: pd.DataFrame | None = None, ts=None, dias: int = 240) -> dict:
    log = _leer_log() if log is None else log
    ts = pd.Timestamp(ts) if ts is not None else pd.Timestamp.now()
    tabla = []
    for p, n, u, d in PARAMS:
        fila = {"parametro": p, "nombre": n, "unidad": u}
        for L in LINEAS:
            g = log[(log.linea == L) & (log.parametro == p)]
            fila[L] = _f((actual.get(L) or {}).get(p), d)
            if p in AUTO:
                n7 = int((g.ts > ts - pd.Timedelta(days=7)).sum())
                fila[f"{L}_desde"] = f"automático · {n7} cambios en 7 d"
            else:
                fila[f"{L}_desde"] = f"{g.ts.iloc[-1]:%Y-%m-%d}" if len(g) > 1 else None
        tabla.append(fila)
    k_act = {L: _f((actual.get(L) or {}).get("k_hol"), 1) for L in LINEAS}
    cambios = []
    for (L, p), g in log.groupby(["linea", "parametro"]):
        if p in AUTO:
            continue
        g = g.sort_values("ts")
        for i in range(1, len(g)):
            n, u, d = NOMBRE.get(p, (p, "", 2))
            cambios.append({"ts": f"{g.ts.iloc[i]:%Y-%m-%d %H:%M}", "linea": L, "parametro": p, "nombre": n,
                            "antes": _f(g.valor.iloc[i - 1], d), "despues": _f(g.valor.iloc[i], d)})
    cambios.sort(key=lambda c: c["ts"], reverse=True)
    dias_idx = pd.date_range((ts - pd.Timedelta(days=dias)).normalize(), ts.normalize(), freq="D")
    serie = {"t": [f"{t:%Y-%m-%d} 23:59" for t in dias_idx]}
    for L in LINEAS:
        S = {}
        for p in ("gm_tph", "gm_rpm", "w_tau", "w_slot", "w_delta", "rpm_hi"):
            g = log[(log.linea == L) & (log.parametro == p)].set_index("ts").valor.sort_index()
            g = g[~g.index.duplicated(keep="last")]
            hr = pd.date_range(dias_idx[0], dias_idx[-1] + pd.Timedelta("23h"), freq="1h")
            S[p] = g.reindex(g.index.union(hr)).ffill().reindex(hr).resample("D").median().reindex(dias_idx).set_axis(dias_idx + pd.Timedelta("23h59min"))
        lim = S["w_slot"] - S["w_delta"].fillna(0)
        k = pd.Series(np.nan, index=dias_idx)
        if KLOG.exists():
            kh = pd.read_csv(KLOG, parse_dates=["ts"]).set_index("ts")[L].sort_index()
            k = kh.reindex(kh.index.union(dias_idx + pd.Timedelta("23h59min"))).ffill().reindex(dias_idx + pd.Timedelta("23h59min"))
        serie[L] = {"gm_tph": [_f(v) for v in S["gm_tph"]], "gm_rpm": [_f(v) for v in S["gm_rpm"]],
                    "tau": [_f(v, 0) for v in S["w_tau"]], "lim_peso": [_f(v, 1) for v in lim],
                    "rpm_max": [_f(v) for v in S["rpm_hi"]], "k_hol": [_f(v, 1) for v in k]}
    return {"tabla": tabla, "k_hol": k_act, "cambios": cambios[:40], "serie": serie,
            "desde": f"{log.ts.min():%Y-%m-%d}" if len(log) else None}