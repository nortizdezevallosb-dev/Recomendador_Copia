import os
import numpy as np
import pandas as pd
from .setting import _periodo
def axb_serie(df, cfg):
    ruta = os.path.join(cfg["_raiz"], cfg["sensibilidad"]["axb_historico"])
    partes = []
    if os.path.exists(ruta):
        h = pd.read_csv(ruta, parse_dates=["ts"]).set_index("ts")["axb"]
        h.index = h.index.tz_localize(cfg["zona_horaria"], ambiguous="NaT", nonexistent="NaT") if h.index.tz is None else h.index.tz_convert(cfg["zona_horaria"])
        partes.append(h[h.index.notna()])
    if "axb" in df:
        partes.append(df["axb"].dropna().resample("1h").mean().dropna())
    if not partes:
        return None
    s = pd.concat(partes).sort_index()
    return s[~s.index.duplicated(keep="last")]
def preparar(df, E, cfg):
    V = E[E.valido].copy()
    idx = pd.DatetimeIndex(V.t)
    ax = axb_serie(df, cfg)
    V["axb"] = ax.reindex(ax.index.union(idx)).interpolate(limit=3).reindex(idx).values if ax is not None else np.nan
    cam = df[[c for c in ["m1_1", "c13_1", "c36_1", "c6_1", "m1_2", "c13_2", "c36_2", "c6_2"] if c in df]].copy()
    for ln in "12":
        if f"c36_{ln}" in cam:
            bad = (cam[f"m1_{ln}"] <= 0) | (cam[f"m1_{ln}"] >= 100) | (cam[f"c6_{ln}"] >= 100) | (cam[f"c13_{ln}"] <= 0)
            cam.loc[bad, [c for c in cam if c.endswith(ln)]] = np.nan
            cam[f"g3_{ln}"] = cam[f"c36_{ln}"] + cam[f"c6_{ln}"]
    cam = cam.rolling("30min", min_periods=5).mean()
    for c in cam:
        V[c] = cam[c].reindex(idx, method="nearest", tolerance=pd.Timedelta("10min")).values
    V["periodo"] = [_periodo(t, cfg) for t in V.t]
    return V
def _fe(V, y, x, nb=300, seed=0):
    d = V.dropna(subset=[y, x])
    d = d[d[y].between(-0.5, 1.2)]
    if len(d) < 40:
        return None
    D = pd.get_dummies(d.periodo).astype(float).values
    A = np.column_stack([d[x].values, D]); yy = d[y].values
    b = np.linalg.lstsq(A, yy, rcond=None)[0][0]
    rng = np.random.default_rng(seed); B = []
    for _ in range(nb):
        s = rng.integers(0, len(yy), len(yy)); B.append(np.linalg.lstsq(A[s], yy[s], rcond=None)[0][0])
    rango = d[x].quantile(.9) - d[x].quantile(.1)
    ter = d.groupby(pd.qcut(d[x], 3, duplicates="drop"), observed=True)[y].median().round(3).tolist()
    return dict(y=y, x=x, n=int(len(d)), P10=float(d[x].quantile(.1)), P90=float(d[x].quantile(.9)),
                dr=float(b * rango), lo=float(np.percentile(B, 5) * rango), hi=float(np.percentile(B, 95) * rango),
                terciles=ter, r_mediana=float(d[y].median()))
def evaluar(df, E, cfg):
    V = preparar(df, E, cfg)
    mn = cfg["sensibilidad"]["min_d_retorno_linea"]
    V1 = V[V.d_r1.abs() > mn]; V2 = V[V.d_r2.abs() > mn]
    pruebas = [(V, "r", "axb"), (V1, "r_SAG1", "axb"), (V2, "r_SAG2", "axb")]
    for ln, W in [("1", V1), ("2", V2)]:
        for c in [f"m1_{ln}", f"c13_{ln}", f"g3_{ln}"]:
            if c in W:
                pruebas.append((W, f"r_SAG{ln}", c))
    res = [r for r in (_fe(W, y, x) for W, y, x in pruebas) if r]
    T = pd.DataFrame(res)
    if not T.empty:
        T["significativo"] = (T.lo > 0) | (T.hi < 0)
    return T, V