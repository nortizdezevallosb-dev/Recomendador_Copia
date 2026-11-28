import json
import warnings
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.simplefilter("ignore")
F = os.environ.get("PEBBLES_PARQUET", str(Path(__file__).resolve().parent / "mina_planta_parrillas_1min.parquet"))
OUT = Path(os.environ.get("PEBBLES_OUT", str(Path(__file__).resolve().parents[1] / "salida_modelo")))
try:
    OUT.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
MINS = ["Cu", "CuS", "CuCN", "Cpy", "Cc", "Cao", "Mont", "Py"]
OPER = ["TPH", "RPM", "Finos", "Agua", "Intensidad_Impactos", "Peso", "Presion_A", "P80"]
GEN = {"SAG1": "ZV1_Pebbles", "SAG2": "ZV2_Pebbles"}
VARIANTE = "A"
CONFIG = {
    "SAG1": dict(pila=False),
    "SAG2": dict(pila=True),
}
KALMAN_Q = [1e-4, 3e-4, 1e-3, 3e-3]
def cargar(m):
    cols = [f"{m}_{c}" for c in OPER + ["Pebbles"]] + [GEN[m]] + \
           ["MIN_Axb alineado", "MIN_BWI alineado", "Nivel Stock Pile", f"MIN_edad salida {m} p50 (min)",
            f"{m}_w_campana", f"{m}_w_giro"] + [f"MIN_{x} alineado" for x in MINS]
    d = pd.read_parquet(F, columns=cols)
    d.columns = [c.replace(f"{m}_w_", "w_").replace(f"{m}_", "").replace(f" {m} ", " ")
                 .replace("MIN_", "").replace(" alineado", "_al") for c in d.columns]
    d = d.rename(columns={GEN[m].replace(f"{m}_", ""): "Gen", "Pebbles": "Retorno"})
    d["w_campana"] = d["w_campana"].astype(str)
    return d
def features(d, pila, retorno=None):
    retorno = (VARIANTE == "B") if retorno is None else retorno
    X = pd.DataFrame(index=d.index)
    X["lTPH"] = np.log(d.TPH.clip(lower=1))
    X["lRPM"] = np.log(d.RPM.clip(lower=0.1))
    X["Finos"] = d.Finos
    X["lAguaTPH"] = np.log((d.Agua / d.TPH).clip(lower=1e-3))
    X["lImp"] = np.log(d.Intensidad_Impactos.clip(lower=0.1))
    X["Peso"] = d.Peso
    X["Presion"] = d.Presion_A
    X["P80"] = d.P80
    X["giro"] = d.w_giro
    for c in ["lTPH", "lRPM", "Finos", "lAguaTPH", "lImp", "Peso"]:
        s = X[c]
        X[f"{c}_m15"] = s.rolling(15, min_periods=5).mean()
        X[f"{c}_m60"] = s.rolling(60, min_periods=20).mean()
        X[f"{c}_d15"] = s - X[f"{c}_m15"]
    X["lAxb"] = np.log(d.Axb_al.clip(lower=1))
    X["lBWI"] = np.log(d.BWI_al.clip(lower=0.5))
    for x in MINS:
        X[x] = d[f"{x}_al"]
    if retorno:
        r = d.Retorno.clip(lower=0)
        X["Ret"] = r
        X["Ret_m15"] = r.rolling(15, min_periods=5).mean()
        X["Ret_m60"] = r.rolling(60, min_periods=20).mean()
    if pila:
        X["edad_pila"] = d["edad salida p50 (min)"].clip(upper=1500)
        X["nivel_pila"] = d["Nivel Stock Pile"]
    return X.replace([np.inf, -np.inf], np.nan)
def mascara_op(d):
    return ((d.TPH > 1500) & (d.RPM > 6) & (d.Gen > 50)).values
def gbm():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=200, l2_regularization=1.0,
                                         early_stopping=False)
def entrenar(X, y, paso=3):
    return gbm().fit(X.iloc[::paso], y.iloc[::paso])
def kalman_nivel(res_h, q, r):
    b, P, out = 0.0, 1.0, np.empty(len(res_h))
    for i, z in enumerate(res_h.values):
        P += q
        if not np.isnan(z):
            K = P / (P + r)
            b += K * (z - b)
            P *= (1 - K)
        out[i] = b
    return pd.Series(out, index=res_h.index)
def deriva(res_min, q, r, retraso_h):
    rh = res_min.resample("1h").mean()
    b = kalman_nivel(rh, q, r)
    b = b.shift(retraso_h + 1)
    return b.reindex(res_min.index, method="ffill").fillna(0.0)
def metricas(y, p, peb, tph_idx=None):
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p, peb = y[ok], p[ok], peb[ok]
    r2 = 1 - np.mean((y - p) ** 2) / np.var(y)
    pr = np.exp(p)
    H = pd.DataFrame({"r": peb, "p": pr}).resample("1h").mean().dropna()
    D = pd.DataFrame({"r": peb, "p": pr}).resample("D").mean().dropna()
    return dict(R2_log_min=r2,
                MAPE_min=float(np.median(np.abs(pr / peb - 1))) * 100,
                MAPE_hora=float(np.mean(np.abs(H.p / H.r - 1))) * 100,
                MAPE_dia=float(np.mean(np.abs(D.p / D.r - 1))) * 100)
def validar(m, desde=5):
    d = cargar(m)
    X = features(d, CONFIG[m]["pila"])
    y = np.log(d.Gen.where(mascara_op(d)))
    ok = y.notna() & X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1)
    meses = sorted(X.index[ok].to_period("M").unique().astype(str))
    pred = pd.Series(np.nan, index=X.index)
    for k in range(desde, len(meses)):
        per = X.index.to_period("M").astype(str)
        tr = ok & per.isin(meses[:k])
        te = ok & (per == meses[k])
        mdl = entrenar(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
        print(f"  {m} {meses[k]}  train={tr.sum():>7}  test={te.sum():>6}")
    ev = pred.notna()
    res = (y - pred).where(ev)
    rh = res.resample("1h").mean()
    r_obs = float((rh - rh.rolling("7D").mean()).var())
    filas = [dict(molino=m, variante="GBM bruto", **metricas(y[ev].values, pred[ev].values, d.Gen[ev]))]
    for ret in [1, 24]:
        best = None
        for q in KALMAN_Q:
            b = deriva(res, q, r_obs, ret)
            mt = metricas(y[ev].values, (pred + b)[ev].values, d.Gen[ev])
            if best is None or mt["MAPE_dia"] < best[1]["MAPE_dia"]:
                best = (q, mt)
        filas.append(dict(molino=m, variante=f"GBM + Kalman (retraso {ret} h, q={best[0]:g})", **best[1]))
    peb = d.Gen.where(ev)
    for ret in [1, 24]:
        per_ = np.log(peb.resample("1h").mean().shift(ret).reindex(peb.index, method="ffill"))
        filas.append(dict(molino=m, variante=f"Persistencia {ret} h", **metricas(y[ev].values, per_[ev].values, d.Gen[ev])))
    return pd.DataFrame(filas), d, X, y, pred, res, r_obs
def final(m, d, X, y, r_obs, q, retraso=24):
    ok = y.notna() & X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1)
    mdl = entrenar(X[ok], y[ok])
    p = pd.Series(mdl.predict(X.fillna(np.nan)), index=X.index).where(X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1))
    p = p.where((d.TPH > 1500) & (d.RPM > 6))
    res = (y - p)
    b = deriva(res, q, r_obs, retraso)
    pa = p + b
    rq = (y - pa).dropna()
    lo, hi = np.percentile(rq, [5, 95])
    S = pd.DataFrame({
        f"{m}_Pebbles_real": d.Gen,
        f"{m}_Pebbles_esperado": np.exp(p),
        f"{m}_Pebbles_esperado_anclado": np.exp(pa),
        f"{m}_Pebbles_p05": np.exp(pa + lo),
        f"{m}_Pebbles_p95": np.exp(pa + hi),
        f"{m}_Pebbles_deriva_log": b,
        f"{m}_Pebbles_residuo_log": y - pa,
    }).astype("float32")
    joblib.dump(dict(model=mdl, features=list(X.columns), q=q, r=r_obs, retraso_h=retraso,
                     banda_log=(float(lo), float(hi))), OUT / f"pebbles_{m}.joblib")
    return S, mdl
def importancias(mdl, X, y, n=15):
    from sklearn.inspection import permutation_importance
    s = X[y.notna()].dropna(subset=["lTPH"]).sample(20000, random_state=0)
    ys = y.loc[s.index]
    pi = permutation_importance(mdl, s, ys, n_repeats=3, random_state=0)
    return pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).head(n)
def paso_validar(m, v):
    global VARIANTE
    VARIANTE = v
    R, *_ = validar(m)
    R.insert(1, "entradas", "operación + mineral" if v == "A" else "operación + mineral + retorno")
    R.to_csv(OUT / f"_val_{m}_{v}.csv", index=False)
    print(R.round(3).to_string(index=False))
def paso_final(m, v="A"):
    global VARIANTE
    VARIANTE = v
    R, d, X, y, pred, res, r_obs = validar(m)
    fila = R[R.variante.str.contains("retraso 24")].iloc[0]
    q = float(fila.variante.split("q=")[1].rstrip(")"))
    S, mdl = final(m, d, X, y, r_obs, q)
    S.to_parquet(OUT / f"_serie_{m}.parquet", compression="zstd")
    pd.DataFrame({"y": y, "pred": pred}).dropna().resample("1h").mean().to_pickle(f"/home/claude/wf_{m}.pkl")
    imp = importancias(mdl, X, y)
    json.dump(dict(variante=v, q=q, r_obs=r_obs, importancia=imp.round(4).to_dict()),
              open(OUT / f"_meta_{m}.json", "w"), indent=2)
    print(imp.round(4).to_string())
def ensamblar():
    V = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("_val_*.csv"))])
    V.to_csv(OUT / "validacion_walkforward.csv", index=False)
    S = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("_serie_*.parquet"))], axis=1)
    S.to_parquet(OUT / "pebbles_esperado_1min.parquet", compression="zstd")
    meta = {f.stem.split("_")[-1]: json.load(open(f)) for f in OUT.glob("_meta_*.json")}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=2)
    for f in list(OUT.glob("_val_*.csv")) + list(OUT.glob("_serie_*.parquet")) + list(OUT.glob("_meta_*.json")):
        f.unlink()
if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 220)
    cmd = sys.argv[1]
    if cmd == "validar":
        paso_validar(sys.argv[2], sys.argv[3])
    elif cmd == "final":
        paso_final(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "A")
    else:
        ensamblar()