from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import LinearRegression
B = "/home/datalab/.ioc_estado/"
sys.path.insert(0, B + "granulometria")
import filtro_gran as fg
GR = ["fin", "i1", "i2", "g6", "p80", "top", "mm12", "i24"]
MESES_TEST = ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10"]
RAW = pd.read_parquet(B + "granulometria/base_1min_feb-oct.parquet").astype("float64")
PI = pd.read_parquet(B + "pile_v31/salida/historico/pile31_20260101_20261023.parquet",
                     columns=["Axb alineado", "BWI alineado"]).reindex(RAW.index)
REL = yaml.safe_load(open(B + "geometria_sag/relineos.yaml"))
def campana(L, idx):
    arr = sorted((pd.Timestamp(v["arranque"]), k) for k, v in REL[L].items() if v.get("arranque"))
    c = pd.Series(None, index=idx, dtype=object); d1 = pd.Series(np.nan, index=idx)
    for t, k in arr:
        m = idx >= t
        c[m] = k; d1[m] = (idx[m] - t).total_seconds() / 86400
    return c, d1
def base(L):
    d = pd.DataFrame({k: RAW[f"{L}.{k}"] for k in ["TPH", "RPM", "Peso", "Potencia", "Agua", "Impactos", "ZV", "Retorno"]})
    d["Axb"], d["BWI"] = PI["Axb alineado"], PI["BWI alineado"]
    d["camp"], d["d1"] = campana(L, d.index)
    pmed = d.Potencia[d.TPH > 2500].median()
    op = (d.TPH > 2500) & (d.RPM > 6) & (d.Potencia > 0.4 * pmed) & d.Axb.notna()
    op &= op.rolling(60, min_periods=60).min().fillna(0).astype(bool)
    return d, op
def gran(L, modo, hl):
    g = pd.DataFrame({k: RAW[f"{L}.{k}"] for k in GR})
    if modo == "crudo":
        return fg.derivadas(g)
    c, _ = fg.limpiar(g)
    return fg.derivadas(fg.suavizar(c, hl) if hl else c)
def X_peb(d, g, extra):
    X = pd.DataFrame(index=d.index)
    X["lTPH"] = np.log(d.TPH.clip(lower=1)); X["lRPM"] = np.log(d.RPM.clip(lower=0.1))
    X["Finos"] = g.fin; X["lAguaTPH"] = np.log((d.Agua / d.TPH).clip(lower=1e-3))
    X["lImp"] = np.log(d.Impactos.clip(lower=0.1)); X["Peso"] = d.Peso; X["P80"] = g.p80
    for c in ["lTPH", "lRPM", "Finos", "lAguaTPH", "lImp", "Peso"]:
        s = X[c]; X[f"{c}_m15"] = s.rolling(15, min_periods=5).mean(); X[f"{c}_m60"] = s.rolling(60, min_periods=20).mean()
        X[f"{c}_d15"] = s - X[f"{c}_m15"]
    X["lAxb"] = np.log(d.Axb.clip(lower=1)); X["lBWI"] = np.log(d.BWI.clip(lower=0.5))
    r = d.Retorno.clip(lower=0); X["Ret"] = r; X["Ret_m15"] = r.rolling(15, min_periods=5).mean(); X["Ret_m60"] = r.rolling(60, min_periods=20).mean()
    for k in extra:
        X[k] = g[k]
    return X.replace([np.inf, -np.inf], np.nan)
def gbm():
    return HGB(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, early_stopping=False)
def wf_pebbles(L, modo, hl, extra):
    d, op = base(L); g = gran(L, modo, hl); X = X_peb(d, g, extra)
    y = np.log(d.ZV.where(op & (d.ZV > 50)))
    ok = y.notna() & X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1)
    per = X.index.to_period("M").astype(str)
    pred = pd.Series(np.nan, index=X.index)
    for m in MESES_TEST:
        tr = ok & (per < m); te = ok & (per == m)
        mdl = gbm().fit(X[tr].iloc[::3], y[tr].iloc[::3])
        pred[te] = mdl.predict(X[te])
    return metr(d.ZV, np.exp(pred), per), mdl, X[ok], y[ok]
def tabla5(L, modo, hl):
    d, op = base(L); g = gran(L, modo, hl)
    D = pd.concat([d.drop(columns=["camp"]), g.add_prefix("g_")], axis=1)[op]
    D5 = D.resample("5min").mean().dropna(subset=["TPH", "Potencia"])
    D5["camp"] = d.camp.reindex(D5.index)
    D5 = D5[D5.camp.notna()]
    return D5
def wf_lineal(D5, y, cols, logy):
    per = D5.index.to_period("M").astype(str)
    Z = pd.concat([D5[cols], pd.get_dummies(D5.camp, prefix="c", dtype=float)], axis=1)
    ok = Z[cols].notna().all(axis=1) & y.notna() & np.isfinite(Z[cols]).all(axis=1)
    pred = pd.Series(np.nan, index=D5.index); coef = None
    for m in MESES_TEST:
        tr = ok & (per < m); te = ok & (per == m)
        Zt = Z[tr].loc[:, Z[tr].std() > 0]
        lr = LinearRegression().fit(Zt, y[tr]); pred[te] = lr.predict(Z[te][Zt.columns])
        coef = pd.Series(lr.coef_, index=Zt.columns)[cols]
    return (np.exp(pred) if logy else pred), coef
def X_ce(D5, extra):
    X = pd.DataFrame(index=D5.index)
    X["lAxb"] = np.log(D5.Axb); X["lBWI"] = np.log(D5.BWI); X["lF80"] = np.log(D5.g_p80); X["lfin"] = np.log(D5.g_fin)
    X["lg6"] = np.log(1 + D5.g_g6); X["lrpm"] = np.log(D5.RPM); X["lW"] = np.log(D5.Peso); X["d1"] = D5.d1
    for k in extra:
        X[k] = D5[f"g_{k}"]
    return X
def X_pot(D5, extra):
    X = pd.DataFrame(index=D5.index)
    X["NM"] = D5.RPM * D5.Peso / 1e3; X["NM2"] = D5.RPM * D5.Peso ** 2 / 1e6; X["Axb"] = D5.Axb; X["P80"] = D5.g_p80
    X["d1"] = D5.d1; X["d1_2"] = D5.d1 ** 2
    for k in extra:
        X[k] = D5[f"g_{k}"]
    return X
def metr(real, pred, per):
    H = pd.DataFrame({"r": real, "p": pred}).dropna().resample("1h").mean().dropna()
    return dict(MAE_h=float((H.p - H.r).abs().mean()), MAPE_h=float(100 * (H.p / H.r - 1).abs().mean()), n_h=len(H))
def wf_ce_pot(L, modo, hl, extra):
    D5 = tabla5(L, modo, hl)
    ce = D5.Potencia / D5.TPH
    Xc = X_ce(D5, extra)
    pc, cc = wf_lineal(pd.concat([Xc, D5[["camp"]]], axis=1), np.log(ce), list(Xc.columns), True)
    Xp = X_pot(D5, extra)
    pp, cp = wf_lineal(pd.concat([Xp, D5[["camp"]]], axis=1), D5.Potencia, list(Xp.columns), False)
    per = D5.index.to_period("M").astype(str)
    return metr(ce, pc, per), cc, metr(D5.Potencia, pp, per), cp