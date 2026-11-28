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
LOGF = open(B / "analisis" / "reglas_anual.log", "a")
def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOGF, flush=True)
TAGS = {
    "cr1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE",
    "cr2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
    "hop": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE",
    "hop_hi": "PCS.P.CPE_CHANCADORAS.3220LIT045.MVC_CV.PV_HICTRLOUT.VALUE",
    "ret1": "PCS.P.CPE_RETORNO.3220WIT149.PV.PV_OUT.VALUE",
    "ret2": "PCS.P.CPE_RETORNO.3220WIT178.PV.PV_OUT.VALUE",
    "f3": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
    "har1": "PCS.P.ML1_DESCARGA.3210II070.PV.PV_OUT.VALUE",
    "har2": "PCS.P.ML2_DESCARGA.3210II170.PV.PV_OUT.VALUE",
    "har1_hi": "PCS.P.ML1_DESCARGA.3210II070.MVC_CV.PV_HICTRLOUT.VALUE",
    "har2_hi": "PCS.P.ML2_DESCARGA.3210II170.MVC_CV.PV_HICTRLOUT.VALUE",
    "hv041": "PCS.P.CPE_ALIMENTACION.3220HV041.VLV.RBKOUT.VALUE",
}
NOMBRE = {
    "parada": "Línea detenida", "apc_fuera": "APC fuera de línea",
    "cr_una": "Hopper subiendo con una sola chancadora cargada", "hopper": "Hopper de pebbles en su límite APC",
    "faja": "Faja CV-001 cerca de su HI (1,400 t/h)", "f3": "Faja de retorno CV-014 cerca de 1,350 t/h",
    "retorno": "Retorno a la línea cerca de su HH (1,325 t/h)", "harnero": "Corriente del harnero en su límite",
    "peso": "Peso del SAG en su límite APC", "pebbles": "Pebbles de la línea en su límite APC",
    "potencia": "Potencia del motor al máximo", "velocidad": "Velocidad al máximo (rpm HI)",
    "pila": "Stockpile bajo (< 20 %)", "duro": "Mineral duro (Axb tercil bajo) sin otra restricción",
    "optimizador": "Optimizador de planta fija el TPH", "target": "Target del operador bajo sin restricción física",
    "sin_regla": "Brecha sin regla identificada",
}
ORDEN = ["parada", "apc_fuera", "cr_una", "hopper", "faja", "f3", "retorno", "harnero", "peso", "pebbles",
         "potencia", "velocidad", "pila", "optimizador", "duro", "target", "sin_regla"]
def circuito(ini, fin):
    f = B / "analisis" / "circuito_5min_365d.parquet"
    if f.exists():
        C = pd.read_parquet(f)
        if C.index.min() <= ini + pd.Timedelta("2D") and C.index.max() >= fin - pd.Timedelta("2D"):
            return C
    from sesion import Sesion
    Sesion(sys.argv[1]).asegurar() if len(sys.argv) > 1 else None
    from seeq import spy
    it = []
    for k, n in TAGS.items():
        r = spy.search({"Name": "/^" + n.replace(".", r"\.") + "$/", "Datasource Name": "QVC-PHD-MES"}, quiet=True)
        if len(r):
            it.append({"ID": r.ID.iloc[0], "Type": r.Type.iloc[0], "Name": k})
        else:
            log("sin tag", k, n)
    it = pd.DataFrame(it)
    partes = []
    for a in pd.date_range(ini.normalize(), fin, freq="14D"):
        b = min(a + pd.Timedelta("14D"), fin)
        for i in range(3):
            try:
                d = spy.pull(it, start=a.tz_localize(TZ), end=b.tz_localize(TZ), grid="5min", header="Name", quiet=True)
                break
            except Exception as e:
                log("reintento", a, e); time.sleep(20)
        d.index = d.index.tz_convert(TZ).tz_localize(None)
        partes.append(d.apply(pd.to_numeric, errors="coerce"))
        log("circuito", a.date(), len(d))
    C = pd.concat(partes)
    C = C[~C.index.duplicated()].sort_index()
    C.to_parquet(f)
    return C
def banderas(T, C, P):
    idx = T.index
    C = C.reindex(idx)
    hop_hi = C.get("hop_hi", pd.Series(84.0, index=idx)).ffill().fillna(84.0)
    hop = C["hop"] if "hop" in C else T[("C", "hopper")]
    ncr = (C["cr1"] > 450).astype(int) + (C["cr2"] > 450).astype(int)
    hop_sube = hop.diff(3) > 0.5
    pila = P.reindex(idx, method="nearest", tolerance=pd.Timedelta("10min")) if P is not None else pd.Series(np.nan, index=idx)
    ax = T[("C", "axb")]
    ax_lo = ax.quantile(1 / 3)
    out = {}
    for j, L in ((1, "SAG1"), (2, "SAG2")):
        t = T[L]
        run = t.tph > 500
        on = t.on == 1
        har, hh = C.get(f"har{j}"), C.get(f"har{j}_hi")
        if har is not None and hh is not None and hh.notna().mean() > .3:
            f_har = har >= hh.ffill() - 2
        elif har is not None:
            f_har = har >= har.quantile(.98)
        else:
            f_har = pd.Series(False, index=idx)
        F = pd.DataFrame({
            "parada": ~run,
            "apc_fuera": run & ~on,
            "cr_una": C["cr1"].notna() & C["cr2"].notna() & (ncr < 2) & (hop >= 70) & hop_sube,
            "hopper": hop >= hop_hi - 3,
            "faja": T[("C", "faja")] >= 1300,
            "f3": C.get("f3", pd.Series(np.nan, index=idx)) >= 1250,
            "retorno": C.get(f"ret{j}", pd.Series(np.nan, index=idx)) >= 1225,
            "harnero": f_har.fillna(False),
            "peso": (t.hol_peso <= 30) | (t.peso >= t.peso_hi - 5),
            "pebbles": t.peb >= t.peb_lim - 25,
            "potencia": (t.cap_pot - t.tph) <= 50,
            "velocidad": t.rpm >= t.rpm_hi - 0.05,
            "pila": pila < 20,
            "optimizador": t.estado == "optimizador",
            "duro": ax < ax_lo,
            "target": on & ((t.lim - t.tph).abs() <= 60),
        }, index=idx).fillna(False).astype(bool)
        out[L] = F
    return out, ncr, hop, hop_hi
def atribuir(T, F):
    R = {}
    for L in ("SAG1", "SAG2"):
        t = T[L]; Fl = F[L]
        run = t.tph > 500
        mes = t.index.to_period("M")
        ref = t.tph.where(run & (t.on == 1)).groupby(mes).transform(lambda s: s.quantile(.9))
        gap = (ref - t.tph).clip(lower=0).where(run, ref)
        prim = pd.Series("sin_regla", index=t.index)
        for k in reversed([o for o in ORDEN if o != "sin_regla"]):
            prim = prim.where(~Fl[k], k)
        R[L] = pd.DataFrame({"tph": t.tph, "ref": ref, "brecha": gap, "causa": prim, "lim": t.lim, "on": t.on})
    return R
def eventos(T, A, F):
    ev = []
    for L in ("SAG1", "SAG2"):
        t = T[L]; a = A[L]; Fl = F[L]
        run = (t.tph > 500)
        m15 = t.tph.rolling(3).mean(); m30a = t.tph.shift(3).rolling(6).mean()
        caida = run & run.shift(9).fillna(False).astype(bool) & ((m30a - m15) >= 150)
        bajo_lim = run & (t.lim.diff() <= -50) & (t.on == 1)
        for tipo, s in (("caída TPH", caida), ("bajada target", bajo_lim)):
            ts = s[s].index
            ult = None
            for e in ts:
                if ult is not None and e - ult < pd.Timedelta("45min"):
                    continue
                ult = e
                pre = Fl.loc[e - pd.Timedelta("30min"):e]
                act = [k for k in ORDEN if k in pre and pre[k].sum() >= 2]
                causa = next((k for k in ORDEN if k in act and k not in ("target",)), "sin_regla")
                if causa == "sin_regla" and tipo == "bajada target":
                    causa = "target"
                p0 = t.tph.loc[e - pd.Timedelta("30min"):e - pd.Timedelta("5min")].mean()
                pos = t.tph.loc[e:e + pd.Timedelta("2h")]
                perd = float((p0 - pos).clip(lower=0).sum() / 12)
                ev.append({"linea": L, "t": e, "tipo": tipo, "causa": causa, "activas": ",".join(act),
                           "tph_antes": round(float(p0)), "tph_min": round(float(pos.min())), "t_perdidas_2h": round(perd)})
    return pd.DataFrame(ev)
def lift(T, F):
    out = {}
    for L in ("SAG1", "SAG2"):
        t = T[L]; Fl = F[L]
        run = t.tph > 500
        fut = t.tph.rolling(3).mean().shift(-6)
        cae = ((t.tph - fut) >= 150) & run
        base = float(cae[run].mean())
        out[L] = {}
        for k in ORDEN:
            if k in Fl and k not in ("parada",):
                m = Fl[k] & run
                if m.sum() > 200 and base > 0:
                    out[L][k] = {"p_caida_30min": round(100 * float(cae[m].mean()), 2), "lift": round(float(cae[m].mean()) / base, 2),
                                 "n": int(m.sum())}
        out[L]["_base_pct"] = round(100 * base, 2)
    return out
def arbol(T, F, C):
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
    except Exception as e:
        return {"error": str(e)}
    res = {}
    for L in ("SAG1", "SAG2"):
        t = T[L]; Fl = F[L]
        run = t.tph > 500
        fut = t.tph.rolling(3).mean().shift(-6)
        y = ((t.tph - fut) >= 150) & run
        Xm = pd.DataFrame({"hopper": T[("C", "hopper")], "faja_cv001": T[("C", "faja")], "hol_peso": t.hol_peso,
                           "hol_peb": t.hol_peb, "rpm_margen": t.rpm_hi - t.rpm, "axb": T[("C", "axb")],
                           "chancadoras_cargadas": ((C["cr1"] > 450).astype(int) + (C["cr2"] > 450).astype(int)).reindex(t.index) if "cr1" in C else np.nan,
                           "f3": C.get("f3", pd.Series(np.nan, index=C.index)).reindex(t.index)})
        m = run & Xm.notna().all(axis=1) & fut.notna()
        if m.sum() < 5000:
            res[L] = {"n": int(m.sum())}; continue
        clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=400, class_weight="balanced", random_state=0).fit(Xm[m], y[m])
        res[L] = {"n": int(m.sum()), "reglas": export_text(clf, feature_names=list(Xm.columns), decimals=1),
                  "importancia": {c: round(float(v), 3) for c, v in zip(Xm.columns, clf.feature_importances_) if v > 0.01}}
    return res
def umbrales(T, C):
    tot = T[("SAG1", "tph")] + T[("SAG2", "tph")]
    ok = (T[("SAG1", "tph")] > 2500) & (T[("SAG2", "tph")] > 2500)
    U = {}
    for nom, s, bb in (("retorno_SAG1", C.get("ret1"), [0, 900, 1000, 1100, 1200, 1250, 1300, 1350, 2000]),
                       ("retorno_SAG2", C.get("ret2"), [0, 900, 1000, 1100, 1200, 1250, 1300, 1350, 2000]),
                       ("faja_retorno_CV014", C.get("f3"), [0, 900, 1000, 1100, 1200, 1250, 1300, 1350, 2000])):
        if s is None:
            continue
        D = pd.DataFrame({"x": s.reindex(T.index), "tph": tot})[ok].dropna()
        g = D.groupby(pd.cut(D.x, bb), observed=True).tph.agg(["median", "size"])
        U[nom] = {str(k): [round(float(v["median"])), int(v["size"])] for k, v in g.iterrows() if v["size"] > 50}
    if "cr1" in C:
        n = ((C["cr1"] > 450).astype(int) + (C["cr2"] > 450).astype(int)).reindex(T.index)
        D = pd.DataFrame({"n": n, "tph": tot, "h": T[("C", "hopper")]})[ok].dropna()
        U["chancadoras_cargadas"] = {str(int(k)): {"tph_p50": round(float(v.tph.median())), "hopper_p50": round(float(v.h.median()), 1),
                                                   "pct_tiempo": round(100 * len(v) / len(D), 1)} for k, v in D.groupby("n")}
    return U
def main():
    T = pd.read_parquet(B / "analisis" / "restricciones_5min_365d.parquet")
    log("inicio", T.index[0], T.index[-1])
    C = circuito(T.index[0], T.index[-1])
    try:
        P = pd.read_parquet(B / "analisis" / "planta_pile_1min_2026.parquet", columns=["Nivel Stock Pile"])["Nivel Stock Pile"].resample("5min").mean()
    except Exception:
        P = None
    F, ncr, hop, hop_hi = banderas(T, C, P)
    A = atribuir(T, F)
    E = eventos(T, A, F)
    LI = lift(T, F)
    AR = arbol(T, F, C)
    U = umbrales(T, C)
    meses = max(1, (T.index[-1] - T.index[0]).days / 30.4)
    out = {"periodo": f"{T.index[0]:%d-%b-%Y} – {T.index[-1]:%d-%b-%Y}", "resolucion": "5 min", "nombres": NOMBRE, "orden": ORDEN,
           "metodo": "ref = P90 mensual del TPH con APC en línea; brecha = ref − TPH asignada a la primera regla activa según jerarquía física",
           "lineas": {}, "umbrales": U, "lift": LI, "arbol": AR,
           "generado": f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}"}
    for L in ("SAG1", "SAG2"):
        a = A[L]; Fl = F[L]
        t_perd = (a.brecha / 12).groupby(a.causa).sum()
        tot = float(t_perd.sum())
        ev = E[E.linea == L] if len(E) else E
        reg = {}
        for k in ORDEN:
            reg[k] = {"pct_tiempo_activa": round(100 * float(Fl[k].mean()), 1) if k in Fl else None,
                      "pct_tiempo_causa": round(100 * float((a.causa == k).mean()), 1),
                      "kt_perdidas": round(float(t_perd.get(k, 0)) / 1000, 1),
                      "pct_perdida": round(100 * float(t_perd.get(k, 0)) / tot, 1) if tot else 0,
                      "eventos": int((ev.causa == k).sum()) if len(ev) else 0,
                      "kt_eventos_2h": round(float(ev[ev.causa == k].t_perdidas_2h.sum()) / 1000, 1) if len(ev) else 0}
        pm = (a.brecha / 12).groupby([a.index.strftime("%Y-%m"), a.causa]).sum().unstack().fillna(0).div(1000).round(1)
        out["lineas"][L] = {"kt_brecha_total": round(tot / 1000), "kt_mes": round(tot / 1000 / meses, 1),
                            "ref_p90_mes": {k: round(float(v)) for k, v in a.ref.groupby(a.index.strftime("%Y-%m")).first().items()},
                            "reglas": reg, "kt_por_mes": json.loads(pm.to_json(orient="index")),
                            "eventos_top": json.loads(ev.sort_values("t_perdidas_2h", ascending=False).head(15).to_json(orient="records", date_format="iso")) if len(ev) else []}
    out["eventos_resumen"] = json.loads(E.groupby(["linea", "tipo", "causa"]).t_perdidas_2h.agg(["size", "sum"]).reset_index().to_json(orient="records")) if len(E) else []
    pd.concat({L: pd.concat([A[L], F[L].add_prefix("f_")], axis=1) for L in A}, axis=1).to_parquet(B / "analisis" / "reglas_restriccion_5min.parquet")
    E.to_parquet(B / "analisis" / "reglas_eventos_365d.parquet")
    json.dump(out, open(B / "app" / "reglas_restriccion_anual.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("fin", len(E), "eventos")
    return out
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        log("ERROR", traceback.format_exc())
        raise