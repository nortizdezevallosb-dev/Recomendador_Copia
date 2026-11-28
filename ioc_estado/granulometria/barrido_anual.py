from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
B = Path("/home/datalab/.ioc_estado")
OUT_PQ = B / "granulometria" / "barrido_anual_10min.parquet"
OUT_JS = B / "app" / "regimenes_circuito.json"
TZ = "America/Lima"
NOMBRES = {
    "TPH1": "PCS.P.ML1_ALIMENTACION.3140WIT118.PV.PV_OUT.VALUE",
    "TPH2": "PCS.P.ML2_ALIMENTACION.3140WIT318.PV.PV_OUT.VALUE",
    "PESO1": "PCS.P.ML1_SM.3210WI200.PV.PV_OUT.VALUE",
    "PESO2": "PCS.P.ML2_SM.3210WI363.PV.PV_OUT.VALUE",
    "PESO1_HI": "PCS.P.ML1_SM.3210WI200.MVC_CV.PV_HICTRLOUT.VALUE",
    "PESO2_HI": "PCS.P.ML2_SM.3210WI363.MVC_CV.PV_HICTRLOUT.VALUE",
    "PEB1": "PCS.P.ML1_ALIMENTACION.3220WIT018S1.PV.PV_OUT.VALUE",
    "PEB2": "PCS.P.ML2_ALIMENTACION.3220WIT018S2.PV.PV_OUT.VALUE",
    "W018": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE",
    "W018_HH": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_LIM1.VALUE",
    "W018_HI": "PCS.P.CPE_ALIMENTACION.3220WIT018.MVC_CV.PV_HICTRLOUT.VALUE",
    "W148": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
    "W149": "PCS.P.CPE_RETORNO.3220WIT149.PV.PV_OUT.VALUE",
    "W178": "PCS.P.CPE_RETORNO.3220WIT178.PV.PV_OUT.VALUE",
    "JI1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE",
    "JI2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
    "SILO": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE",
}
EQ = ["CV001.run", "CV003.run", "CV009.run", "CV010.run", "CV011.run", "CV014.run", "CV015.run",
      "FE001.run", "FE002.run", "CR001.run", "CR002.run",
      "HV051.p1", "HV051.p2", "HV051.p3", "HV041.cv11", "HV041.ch5", "HV061.abierta"]
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)
def items(spy):
    T = json.load(open(B / "app" / "equipos_tags.json"))
    rows = [{"ID": T[k]["ID"], "Name": T[k]["Name"], "Type": "StoredSignal", "k": k} for k in EQ if k in T]
    r = spy.search([{"Name": "/^" + n.replace(".", r"\.") + "$/"} for n in NOMBRES.values()], quiet=True)
    r = r[r["Type"].astype(str).str.contains("Signal")]
    if "Datasource Name" in r:
        log("datasources:", r["Datasource Name"].value_counts().to_dict())
        r = r.assign(_p=r["Datasource Name"] != "QVC-PHD-MES").sort_values(["_p", "Datasource Name"])
    r = r.drop_duplicates("Name")
    inv = {v: k for k, v in NOMBRES.items()}
    for _, x in r.iterrows():
        rows.append({"ID": x["ID"], "Name": x["Name"], "Type": x["Type"], "k": inv[x["Name"]]})
    falt = [k for k in NOMBRES if k not in {z["k"] for z in rows}]
    log("items", len(rows), "faltan", falt)
    return pd.DataFrame(rows)
def bajar(spy, it, ini, fin, trozo=15):
    partes = []
    t = ini
    while t < fin:
        t2 = min(t + pd.Timedelta(days=trozo), fin)
        for intento in range(3):
            try:
                d = spy.pull(it[["ID", "Name", "Type"]].reset_index(drop=True), start=t, end=t2, grid="10min",
                             header="ID", quiet=True, tz_convert=TZ)
                break
            except Exception as e:
                log("reintento", t, e); time.sleep(10); d = None
        if d is not None and len(d):
            d = d.rename(columns=dict(zip(it["ID"], it["k"])))
            d = d.apply(pd.to_numeric, errors="coerce")
            partes.append(d)
        log("trozo", t.date(), "->", t2.date(), None if d is None else d.shape)
        t = t2
    X = pd.concat(partes)
    X = X[~X.index.duplicated()].sort_index()
    return X
def _on(s, umbral=0.5):
    return (s.fillna(0) > umbral).astype(int)
PASO = EQ + ["PESO1_HI", "PESO2_HI", "W018_HH", "W018_HI"]
def clasificar(X):
    X = X.copy()
    inst2 = X["CR002.run"].notna().cummax() if "CR002.run" in X else pd.Series(False, index=X.index)
    for c in PASO:
        if c in X:
            X[c] = X[c].ffill()
    R = pd.DataFrame(index=X.index)
    R["inst_cr2"] = inst2.astype(int)
    R["SAG1_on"] = (X["TPH1"] > 1000).astype(int)
    R["SAG2_on"] = (X["TPH2"] > 1000).astype(int)
    cr1 = _on(X.get("CR001.run", pd.Series(0, index=X.index))) | (X.get("JI1", 0) > 30)
    cr2 = _on(X.get("CR002.run", pd.Series(0, index=X.index))) | (X.get("JI2", 0) > 30)
    R["n_chanc"] = cr1.astype(int) + cr2.astype(int)
    a9, a10 = _on(X.get("CV009.run", 0)), _on(X.get("CV010.run", 0))
    R["altap"] = np.select([(a9 == 1) & (a10 == 1), a9 == 1, a10 == 1], ["ambas", "CV-009", "CV-010"], "ninguna")
    R.loc[(R.altap == "ninguna") & (X["W018"] > 300), "altap"] = "sin dato"
    ch5 = _on(X.get("HV041.ch5", 0)); cv11 = _on(X.get("HV041.cv11", 0))
    R["bypass"] = ((ch5 == 1) & (cv11 == 0)).astype(int)
    R["silo"] = X.get("SILO")
    hh = X["W018_HH"].where(X["W018_HH"] > 100).ffill()
    R["peb_hh"] = (X["W018"] > 0.9 * hh).astype(int)
    R["peso_lim1"] = (X["PESO1"] > X["PESO1_HI"] - 20).astype(int) & R["SAG1_on"]
    R["peso_lim2"] = (X["PESO2"] > X["PESO2_HI"] - 20).astype(int) & R["SAG2_on"]
    R["silo_alto"] = (R["silo"] > 85).astype(int)
    on = R.SAG1_on + R.SAG2_on
    reg = np.select(
        [on == 0, on == 1,
         (R.n_chanc == 0) & (R.bypass == 1), R.n_chanc == 0,
         R.bypass == 1,
         (R.n_chanc == 1),
         R.peb_hh == 1, R.silo_alto == 1, (R.peso_lim1 | R.peso_lim2) == 1],
        ["planta parada", "una línea SAG",
         "sin chancado · pebbles a CV-003", "sin chancado · silo acumulando",
         "bypass parcial HV041",
         "una chancadora",
         "pebbles en HH", "silo alto", "peso en límite"], "normal (2 chancadoras)")
    R["regimen"] = reg
    pre = (R.inst_cr2 == 0) & (R.regimen == "una chancadora")
    R.loc[pre, "regimen"] = "normal (1 chancadora instalada)"
    R.loc[(on == 1) & (R.SAG1_on == 1), "regimen"] = "solo SAG1"
    R.loc[(on == 1) & (R.SAG2_on == 1), "regimen"] = "solo SAG2"
    R["TPH"] = X["TPH1"].fillna(0).clip(lower=0) + X["TPH2"].fillna(0).clip(lower=0)
    R["PEB"] = X["W018"]
    R["RET"] = X["W148"]
    return R
def episodios(R, min_pasos=2):
    g = (R.regimen != R.regimen.shift()).cumsum()
    E = R.groupby(g).agg(regimen=("regimen", "first"), ini=("regimen", lambda s: s.index[0]),
                         n=("regimen", "size"), TPH=("TPH", "mean"), PEB=("PEB", "mean"),
                         silo0=("silo", "first"), silo1=("silo", "last"))
    E["min"] = E.n * 10
    E["prev"] = E.regimen.shift(); E["sig"] = E.regimen.shift(-1)
    return E[E.n >= min_pasos].reset_index(drop=True)
def resumen(X, R, E):
    dias = (R.index[-1] - R.index[0]).total_seconds() / 86400
    base = R.loc[R.regimen == "normal (2 chancadoras)", "TPH"].median()
    out = {"periodo": f"{R.index[0]:%d-%b-%Y} – {R.index[-1]:%d-%b-%Y}", "dias": round(dias),
           "resolucion": "10 min", "tph_normal_p50": round(float(base)), "regimenes": {}}
    for k, s in R.groupby("regimen"):
        e = E[E.regimen == k]
        out["regimenes"][k] = {
            "pct_tiempo": round(100 * len(s) / len(R), 1),
            "episodios": int(len(e)), "por_mes": round(len(e) / dias * 30.4, 1),
            "dur_min_p50": float(e["min"].median()) if len(e) else None,
            "dur_min_p90": float(e["min"].quantile(.9)) if len(e) else None,
            "tph_p50": round(float(s.TPH.median())), "efecto_tph_pct": round(100 * (s.TPH.median() / base - 1), 1),
            "pebbles_p50": None if s.PEB.isna().all() else round(float(s.PEB.median())),
            "silo_p50": None if s.silo.isna().all() else round(float(s.silo.median())),
            "silo_pend_tph": None,
        }
        if len(e):
            d = (e.silo1 - e.silo0) * 7.0 / (e["min"] / 60)
            out["regimenes"][k]["silo_pend_tph"] = round(float(d.median()), 0) if d.notna().any() else None
    out["altapendiente_pct"] = (R.altap.value_counts(normalize=True) * 100).round(1).to_dict()
    out["chancadoras_pct_post_CR002"] = (R.n_chanc[R.inst_cr2 == 1].value_counts(normalize=True) * 100).round(1).sort_index().rename(str).to_dict()
    out["bypass_pct"] = round(100 * R.bypass.mean(), 1)
    i2 = R.index[R.inst_cr2 == 1]
    out["puesta_en_marcha_CR002"] = f"{i2[0]:%d-%b-%Y}" if len(i2) else None
    out["eras"] = {}
    for nom, m in (("1 chancadora instalada", R.inst_cr2 == 0), ("2 chancadoras instaladas", R.inst_cr2 == 1)):
        q = R[m & (R.SAG1_on + R.SAG2_on == 2)]
        if len(q):
            out["eras"][nom] = {"dias": round(len(R[m]) / 144), "tph_p50": round(float(q.TPH.median())),
                                "pebbles_p50": round(float(q.PEB.median())), "silo_p50": round(float(q.silo.median())),
                                "pct_sin_chancado": round(100 * (q.n_chanc == 0).mean(), 1),
                                "pct_bypass": round(100 * q.bypass.mean(), 1), "pct_peb_hh": round(100 * q.peb_hh.mean(), 1)}
    out["altapendiente_pct_post_CR002"] = (R.altap[R.inst_cr2 == 1].value_counts(normalize=True) * 100).round(1).to_dict()
    M = R.assign(mes=R.index.strftime("%Y-%m"))
    pm = M.groupby("mes").agg(TPH=("TPH", "median"), PEB=("PEB", "median"),
                              una_chanc=("n_chanc", lambda s: round(100 * (s == 1).mean(), 1)),
                              sin_chanc=("n_chanc", lambda s: round(100 * (s == 0).mean(), 1)),
                              bypass=("bypass", lambda s: round(100 * s.mean(), 1)),
                              peb_hh=("peb_hh", lambda s: round(100 * s.mean(), 1)))
    out["por_mes"] = json.loads(pm.round(1).to_json(orient="index"))
    S = []
    for (a, b), g in E.groupby(["prev", "regimen"]):
        if len(g) < 5:
            continue
        dt = []
        for t in g.ini:
            pre = R.TPH.loc[t - pd.Timedelta("60min"):t - pd.Timedelta("10min")].mean()
            pos = R.TPH.loc[t:t + pd.Timedelta("60min")].mean()
            dt.append(pos - pre)
        S.append({"de": a, "a": b, "n": int(len(g)), "por_mes": round(len(g) / dias * 30.4, 1),
                  "dur_min_p50": float(g["min"].median()), "dTPH_1h_p50": round(float(np.nanmedian(dt))),
                  "vuelve_a": g.sig.value_counts().index[0] if g.sig.notna().any() else None})
    out["situaciones"] = sorted(S, key=lambda z: -z["n"])[:25]
    return out
def reglas(out):
    r = out["regimenes"]; g = []
    def v(k, c):
        return (r.get(k) or {}).get(c)
    if "una chancadora" in r:
        g.append(f"Una chancadora: {v('una chancadora','pct_tiempo')} % del año, {v('una chancadora','por_mes')} episodios/mes, "
                 f"p50 {v('una chancadora','dur_min_p50'):.0f} min; silo {v('una chancadora','silo_pend_tph')} t/h. "
                 f"TPH {v('una chancadora','efecto_tph_pct')} % vs normal. Acción: confirmar descarga a CV-011, bajar setpoint de pebbles "
                 f"del APC antes de que el silo pase 80 % y priorizar la línea con más peso.")
    for k in ["sin chancado · silo acumulando", "sin chancado · pebbles a CV-003"]:
        if k in r:
            g.append(f"{k}: {v(k,'pct_tiempo')} % del año, p50 {v(k,'dur_min_p50'):.0f} min, TPH {v(k,'efecto_tph_pct')} % vs normal; "
                     f"el silo (700 t) da ~{700 / max(1, (v(k,'silo_pend_tph') or 400)):.1f} h de autonomía al ritmo típico.")
    if "pebbles en HH" in r:
        g.append(f"Pebbles en HH (>90 % del límite de corte): {v('pebbles en HH','pct_tiempo')} % del año; TPH {v('pebbles en HH','efecto_tph_pct')} %. "
                 f"Cerca del HH se corta la alimentación de ambos SAG: actuar con el límite APC de pebbles, no esperar el corte.")
    if "peso en límite" in r:
        g.append(f"Peso en límite: {v('peso en límite','pct_tiempo')} % del año, TPH {v('peso en límite','efecto_tph_pct')} % vs normal.")
    return g
def main(dias=365):
    from seeq import spy
    fin = pd.Timestamp.now(tz=TZ).floor("10min")
    ini = fin - pd.Timedelta(days=dias)
    it = items(spy)
    if OUT_PQ.exists() and "--rehacer" not in sys.argv:
        X = pd.read_parquet(OUT_PQ)
        if X.index[0] > ini + pd.Timedelta(days=2):
            X = bajar(spy, it, ini, fin)
    else:
        X = bajar(spy, it, ini, fin)
    X.to_parquet(OUT_PQ)
    log("X", X.shape, X.notna().mean().round(2).to_dict())
    R = clasificar(X)
    E = episodios(R)
    out = resumen(X, R, E)
    out["reglas"] = reglas(out)
    out["aprendido"] = f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}"
    json.dump(out, open(OUT_JS, "w"), ensure_ascii=False, indent=1, default=str)
    E.to_parquet(B / "granulometria" / "barrido_episodios.parquet")
    log("listo", OUT_JS)
if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 365)