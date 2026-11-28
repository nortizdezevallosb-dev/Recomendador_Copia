from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
B = Path("/home/datalab/.ioc_estado")
sys.path[:0] = [str(B / "app")]
TZ = "America/Lima"
LOGF = open(B / "analisis" / "riesgo_1min.log", "a")
F1 = B / "analisis" / "riesgo_1min_365d.parquet"
def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOGF, flush=True)
ALIAS = ["tph", "status", "modo", "w_slot", "w_delta", "w_ss", "g0_tph", "gm_tph", "w_tau", "p_slot", "p_delta", "p_pv", "rpm", "rpm_hi", "lim_oper"]
CR = {"cr1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "cr2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE"}
def bajar():
    if F1.exists():
        return pd.read_parquet(F1)
    from sesion import Sesion
    if len(sys.argv) > 1:
        Sesion(sys.argv[1]).asegurar()
    from seeq import spy
    import apc
    N = apc.nombres()
    sub = {k: v for k, v in N.items() if k in ("hopper", "axb_al") or any(k == f"{L}.{a}" for L in ("SAG1", "SAG2") for a in ALIAS)}
    log("tags APC", len(sub), "de", len(N))
    it = apc._buscar(spy, sub)
    inv = {v: k for k, v in sub.items()}
    ic = []
    for k, n in CR.items():
        r = spy.search({"Name": "/^" + n.replace(".", r"\.") + "$/", "Datasource Name": "QVC-PHD-MES"}, quiet=True)
        if len(r):
            ic.append({"ID": r.ID.iloc[0], "Type": r.Type.iloc[0], "Name": n}); inv[n] = k
    it = pd.concat([it, pd.DataFrame(ic)], ignore_index=True)
    fin = pd.Timestamp("2026-10-27 00:00").tz_localize(TZ); ini = fin - pd.Timedelta(days=365)
    partes = []
    a = ini
    while a < fin:
        b = min(a + pd.Timedelta(days=10), fin)
        for i in range(4):
            try:
                R = spy.pull(it, start=a, end=b, grid="1min", header="Name", quiet=True); break
            except Exception as e:
                log("reintento", a, str(e)[:200]); time.sleep(30)
                if len(sys.argv) > 1:
                    Sesion(sys.argv[1]).asegurar()
        R = R.loc[:, ~R.columns.duplicated()]
        R.index = R.index.tz_convert(TZ).tz_localize(None)
        R = R.apply(pd.to_numeric, errors="coerce").rename(columns=inv).astype("float32")
        partes.append(R); log("bajado", a.date(), R.shape)
        a = b
    X = pd.concat(partes).sort_index()
    X = X[~X.index.duplicated()]
    X.to_parquet(F1)
    return X
def preparar(X):
    import apc
    kh = apc._k_hol(); out = {}
    for L in ("SAG1", "SAG2"):
        s = lambda k: X[f"{L}.{k}"].astype(float).ffill(limit=60) if f"{L}.{k}" in X else pd.Series(np.nan, index=X.index)
        tph = s("tph")
        g = (s("g0_tph") * s("gm_tph").fillna(1.0)).where(lambda v: v > 0)
        tau = s("w_tau").where(s("w_tau") > 0).fillna(40.0)
        hi = s("w_slot") - s("w_delta").fillna(0)
        cap_w = tph + (kh[L] * (hi - s("w_ss")) / (g * tau)).clip(-300, 300)
        plim = s("p_slot") - s("p_delta").fillna(0)
        cap_p = tph + ((plim - s("p_pv")) / apc.S_PEB).clip(-300, 300)
        hw = (cap_w - tph).rolling(15, min_periods=5).median()
        hp = (cap_p - tph).rolling(15, min_periods=5).median()
        t5 = tph.rolling(5, min_periods=3).mean()
        fut = tph.rolling(15, min_periods=10).mean().shift(-30)
        run = (tph > 500) & (tph.shift(-30) > 500)
        out[L] = pd.DataFrame({"tph": t5, "fut": fut, "run": run, "hw": hw, "hp": hp, "mr": s("rpm_hi") - s("rpm"),
                               "on": (s("modo").round() == 1) & (s("status").round() == 1)})
    hop = X["hopper"].astype(float).ffill(limit=60) if "hopper" in X else pd.Series(np.nan, index=X.index)
    ax = X["axb_al"].astype(float).ffill(limit=180) if "axb_al" in X else pd.Series(np.nan, index=X.index)
    ok_cr = X["cr1"].notna() & X["cr2"].notna() if "cr2" in X else pd.Series(False, index=X.index)
    nc = ((X.get("cr1", 0) > 450).astype(int) + (X.get("cr2", 0) > 450).astype(int)).where(ok_cr)
    return out, hop, ax, nc
def reglas(L, d, hop, ax, nc):
    hw, hp, mr = d.hw, d.hp, d.mr
    if L == "SAG1":
        R = {"R1": (hw <= 0) & (hp <= 225), "R2": (hw <= 0) & (mr <= 0.2), "R3": (mr <= 0.1) & ((nc == 0) | (hop > 48)),
             "R4": (hw > 0) & (hp <= 233) & (hw <= 130)}
    else:
        r1 = (hp <= 250) & (hop > 71)
        R = {"R1": r1, "R2": (hp <= 250) & (hw <= 61), "R3": (mr <= 0.1) & (ax <= 51), "R4": (hop > 79.5) & ~r1}
    return {k: v.fillna(False) & d.run for k, v in R.items()}
def metricas(y, m, run, base):
    n = int(m.sum())
    if n == 0:
        return None
    p = float(y[m].mean())
    return {"pct_tiempo": round(100 * n / int(run.sum()), 1), "prob_caida": round(100 * p, 1), "veces_base": round(p / base, 2),
            "cubre_caidas": round(100 * float((y & m).sum()) / max(1, int((y & run).sum())), 1)}
def anticipacion(y, nivel, run):
    ini = y & ~y.shift(1, fill_value=False) & run
    res = {"MEDIO+": [], "ALTO": []}
    idx = np.where(ini.values)[0]
    for k, umb in (("MEDIO+", 1), ("ALTO", 2)):
        act = (nivel >= umb).values
        for i in idx:
            j = i
            while j > 0 and act[j] and i - j < 120:
                j -= 1
            res[k].append(i - j)
    out = {}
    for k, v in res.items():
        v = np.array(v)
        out[k] = {"caidas": int(len(v)), "con_aviso_pct": round(100 * float((v > 0).mean()), 1) if len(v) else None,
                  "aviso_mediana_min": float(np.median(v[v > 0])) if (v > 0).any() else None,
                  "aviso_ge_10min_pct": round(100 * float((v >= 10).mean()), 1) if len(v) else None}
    out["inicios_caida"] = int(len(idx))
    return out
def walk_forward(L, d, hop, ax, nc, y):
    from sklearn.tree import DecisionTreeClassifier
    Xm = pd.DataFrame({"hw": d.hw, "hp": d.hp, "mr": d.mr, "hop": hop, "ax": ax, "nc": nc.fillna(-1)})
    m = d.run & Xm[["hw", "hp", "mr", "hop"]].notna().all(axis=1) & d.fut.notna()
    Xm = Xm.fillna(-1)
    mes = Xm.index.to_period("M"); meses = sorted(mes[m].unique())
    filas = []
    for k, mt in enumerate(meses):
        if k < 3:
            continue
        tr = m & (mes < mt) & (mes >= meses[max(0, k - 6)]); te = m & (mes == mt)
        if te.sum() < 3000 or tr.sum() < 20000:
            continue
        idx_tr = np.where(tr.values)[0][::5]
        clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=400, class_weight="balanced", random_state=0)
        clf.fit(Xm.iloc[idx_tr], y.iloc[idx_tr])
        pr = pd.Series(clf.predict(Xm[te]).astype(bool), index=Xm[te].index)
        yt = y[te]; base = float(yt.mean())
        p = float(yt[pr].mean()) if pr.any() else np.nan
        filas.append({"mes": str(mt), "base": round(100 * base, 1), "pct_tiempo_alerta": round(100 * float(pr.mean()), 1),
                      "prob_caida_alerta": round(100 * p, 1) if p == p else None, "veces_base": round(p / base, 2) if base and p == p else None,
                      "cubre_caidas": round(100 * float((yt & pr).sum()) / max(1, int(yt.sum())), 1)})
    return filas
def main():
    X = bajar(); log("datos", X.shape, X.index[0], X.index[-1])
    D, hop, ax, nc = preparar(X)
    out = {"resolucion": "1 min", "periodo": f"{X.index[0]:%d-%b-%Y} – {X.index[-1]:%d-%b-%Y}",
           "definicion": "caída = TPH media 5 min − TPH media 15 min entre +16 y +30 min ≥ 150 t/h, línea en marcha",
           "generado": f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}", "lineas": {}}
    for L in ("SAG1", "SAG2"):
        d = D[L]; run = d.run & d.fut.notna() & d.tph.notna()
        y = ((d.tph - d.fut) >= 150) & run
        base = float(y[run].mean())
        R = reglas(L, d, hop, ax, nc)
        n = sum(r.astype(int) for r in R.values())
        res = {"n_min": int(run.sum()), "base_pct": round(100 * base, 2), "caida_media_th": round(float((d.tph - d.fut)[y].mean())),
               "reglas": {k: metricas(y, r & run, run, base) for k, r in R.items()},
               "niveles": {lv: metricas(y, mm & run, run, base) for lv, mm in (("BAJO", n == 0), ("MEDIO", n == 1), ("ALTO", n >= 2))},
               "por_mes_medio_alto": {}, "anticipacion": anticipacion(y, n.where(run, 0), run)}
        mes = d.index.strftime("%Y-%m")
        for mm in sorted(set(mes)):
            s = (mes == mm) & run
            if s.sum() < 3000:
                continue
            b = float(y[s].mean()); a = s & (n >= 1)
            res["por_mes_medio_alto"][mm] = {"base": round(100 * b, 1), "prob": round(100 * float(y[a].mean()), 1) if a.any() else None,
                                             "veces_base": round(float(y[a].mean()) / b, 2) if a.any() and b else None}
        try:
            res["fuera_de_muestra"] = walk_forward(L, d, hop, ax, nc, y)
        except Exception as e:
            res["fuera_de_muestra"] = {"error": str(e)}
        out["lineas"][L] = res
        log(L, "ok")
    json.dump(out, open(B / "app" / "riesgo_1min_validacion.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("fin")
if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log("ERROR", traceback.format_exc()); raise