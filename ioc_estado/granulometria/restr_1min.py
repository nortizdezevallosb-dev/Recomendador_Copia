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
LOGF = open(B / "analisis" / "restr_1min.log", "a")
FB = B / "analisis" / "restr_1min_base.parquet"
INI, FIN = pd.Timestamp("2024-07-01"), pd.Timestamp("2026-10-27")
def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOGF, flush=True)
ALIAS = ["tph", "status", "modo", "w_slot", "w_delta", "w_ss", "g0_tph", "gm_tph", "w_tau", "p_slot", "p_delta", "p_pv",
         "rpm", "rpm_hi", "lim_oper", "peso", "peso_hi_dcs", "peso_lo_dcs", "peso_tg", "k_pv", "k_slot", "k_delta", "opt"]
EXTRA = {
    "cr1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "cr2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
    "hop_hi": "PCS.P.CPE_CHANCADORAS.3220LIT045.MVC_CV.PV_HICTRLOUT.VALUE",
    "ret1": "PCS.P.CPE_RETORNO.3220WIT149.PV.PV_OUT.VALUE", "ret2": "PCS.P.CPE_RETORNO.3220WIT178.PV.PV_OUT.VALUE",
    "f3": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
    "har1": "PCS.P.ML1_DESCARGA.3210II070.PV.PV_OUT.VALUE", "har2": "PCS.P.ML2_DESCARGA.3210II170.PV.PV_OUT.VALUE",
}
NOMBRE = {
    "parada": "Línea detenida", "apc_fuera": "APC fuera de línea", "cr_una": "Hopper subiendo con una sola chancadora cargada",
    "hopper": "Hopper en su límite APC", "faja": "Faja CV-001 ≥ 1,300 t/h", "f3": "Faja de retorno CV-014 ≥ 1,250 t/h",
    "retorno": "Retorno a la línea ≥ 1,225 t/h", "harnero": "Corriente del harnero ≥ p98", "peso_dcs": "Peso en el HI del DCS (metalurgia)",
    "peso_apc": "Peso en el límite del APC (bajo el HI del DCS)", "pebbles": "Pebbles de la línea en su límite APC",
    "potencia": "Potencia del motor al máximo", "velocidad": "Velocidad al máximo", "optimizador": "Optimizador de planta",
    "duro": "Mineral duro (Axb alineado, tercio bajo)", "target": "Target del operador sin restricción física", "sin_regla": "Sin regla identificada"}
ORDEN = ["parada", "apc_fuera", "cr_una", "hopper", "faja", "f3", "retorno", "harnero", "peso_dcs", "peso_apc", "pebbles",
         "potencia", "velocidad", "optimizador", "duro", "target", "sin_regla"]
def bajar():
    if FB.exists():
        return pd.read_parquet(FB)
    from sesion import Sesion
    if len(sys.argv) > 1:
        Sesion(sys.argv[1]).asegurar()
    from seeq import spy
    import apc
    N = apc.nombres()
    sub = {k: v for k, v in N.items() if k in ("hopper", "faja") or any(k == f"{L}.{a}" for L in ("SAG1", "SAG2") for a in ALIAS)}
    it = apc._buscar(spy, sub)
    inv = {v: k for k, v in sub.items()}
    ic = []
    for k, n in EXTRA.items():
        r = spy.search({"Name": "/^" + n.replace(".", r"\.") + "$/", "Datasource Name": "QVC-PHD-MES"}, quiet=True)
        if len(r):
            ic.append({"ID": r.ID.iloc[0], "Type": r.Type.iloc[0], "Name": n}); inv[n] = k
        else:
            log("sin tag", k)
    it = pd.concat([it, pd.DataFrame(ic)], ignore_index=True)
    log("items", len(it))
    partes, a = [], INI.tz_localize(TZ)
    fin = FIN.tz_localize(TZ)
    while a < fin:
        b = min(a + pd.Timedelta(days=10), fin)
        R = None
        for i in range(4):
            try:
                R = spy.pull(it, start=a, end=b, grid="1min", header="Name", quiet=True); break
            except Exception as e:
                log("reintento", a, str(e)[:200]); time.sleep(30)
                if len(sys.argv) > 1:
                    Sesion(sys.argv[1]).asegurar()
        if R is not None and len(R):
            R = R.loc[:, ~R.columns.duplicated()]
            R.index = R.index.tz_convert(TZ).tz_localize(None)
            partes.append(R.apply(pd.to_numeric, errors="coerce").rename(columns=inv).astype("float32"))
            log("bajado", a.date(), R.shape)
        a = b
    X = pd.concat(partes).sort_index()
    X = X[~X.index.duplicated()]
    X.to_parquet(FB)
    return X
def mineral(idx):
    try:
        P = pd.read_parquet(B / "analisis" / "pile31_local_2024-2026.parquet", columns=["Axb alineado"])["Axb alineado"]
        P = P[~P.index.duplicated()].sort_index()
        return P.reindex(idx, method="nearest", tolerance=pd.Timedelta("5min"))
    except Exception as e:
        log("sin mineral", e)
        return pd.Series(np.nan, index=idx)
def preparar(X):
    import apc
    kh = apc._k_hol(); pmx = apc._pot_max()
    idx = X.index
    f = lambda c, lim=60: X[c].astype(float).ffill(limit=lim) if c in X else pd.Series(np.nan, index=idx)
    hop, hop_hi = f("hopper"), f("hop_hi", 100000).fillna(84.0)
    ok_cr = X["cr1"].notna() & X["cr2"].notna() if "cr2" in X else pd.Series(False, index=idx)
    nc = ((f("cr1") > 450).astype(int) + (f("cr2") > 450).astype(int)).where(ok_cr)
    ax = mineral(idx)
    D = {}
    for j, L in ((1, "SAG1"), (2, "SAG2")):
        s = lambda k, lim=60: f(f"{L}.{k}", lim)
        tph = s("tph"); g = (s("g0_tph") * s("gm_tph").fillna(1.0)).where(lambda v: v > 0)
        tau = s("w_tau").where(s("w_tau") > 0).fillna(40.0)
        hi_apc = s("w_slot") - s("w_delta").fillna(0)
        cap_w = tph + (kh[L] * (hi_apc - s("w_ss")) / (g * tau)).clip(-300, 300)
        plim = s("p_slot") - s("p_delta").fillna(0)
        cap_p = tph + ((plim - s("p_pv")) / apc.S_PEB).clip(-300, 300)
        pmax = np.minimum(pmx.get(L, 99.0), (s("k_slot") - s("k_delta").fillna(0)).fillna(99.0))
        cap_k = (tph * pmax / s("k_pv").where(s("k_pv") > 5)).clip(upper=tph + 300)
        med = lambda v: v.rolling(15, min_periods=5).median()
        D[L] = pd.DataFrame({"tph": tph.rolling(5, min_periods=3).mean(), "tph_raw": tph,
                             "fut": tph.rolling(15, min_periods=10).mean().shift(-30),
                             "on": (s("modo").round() == 1) & (s("status").round() == 1),
                             "hw": med(cap_w - tph), "hp": med(cap_p - tph), "hk": med(cap_k - tph),
                             "lim": s("lim_oper"), "opt": s("opt"), "peso": s("peso"), "hi_apc": hi_apc,
                             "hi_dcs": s("peso_hi_dcs", 100000), "lo_dcs": s("peso_lo_dcs", 100000),
                             "peb": s("p_pv"), "peb_lim": plim, "rpm": s("rpm"), "rpm_hi": s("rpm_hi"),
                             "ret": f(f"ret{j}"), "har": f(f"har{j}")})
    C = pd.DataFrame({"hop": hop, "hop_hi": hop_hi, "nc": nc, "faja": f("faja"), "f3": f("f3"), "ax": ax})
    return D, C
def banderas(D, C):
    ax_lo = C.ax.quantile(1 / 3)
    F = {}
    for L, d in D.items():
        run = d.tph_raw > 500
        on = d.on
        hop_sube = C.hop.diff(15) > 0.5
        F[L] = pd.DataFrame({
            "parada": ~run, "apc_fuera": run & ~on,
            "cr_una": C.nc.notna() & (C.nc < 2) & (C.hop >= 70) & hop_sube,
            "hopper": C.hop >= C.hop_hi - 3, "faja": C.faja >= 1300, "f3": C.f3 >= 1250, "retorno": d.ret >= 1225,
            "harnero": d.har >= d.har.quantile(.98),
            "peso_dcs": d.peso >= d.hi_dcs - 5,
            "peso_apc": (d.hw <= 30) | (d.peso >= d.hi_apc - 5),
            "pebbles": d.peb >= d.peb_lim - 25, "potencia": d.hk <= 50, "velocidad": (d.rpm_hi - d.rpm) <= 0.05,
            "optimizador": (d.opt < d.lim - 30) & ((d.tph - d.opt).abs() <= 60),
            "duro": C.ax < ax_lo, "target": on & ((d.lim - d.tph).abs() <= 60),
        }, index=d.index).fillna(False).astype(bool)
    return F, float(ax_lo)
def periodo(ix):
    return np.where(ix < pd.Timestamp("2025-01-01"), "2024-S2", np.where(ix < pd.Timestamp("2026-01-01"), "2025", "2026"))
def atribucion(D, F):
    out = {}
    for L, d in D.items():
        Fl = F[L]; run = d.tph_raw > 500
        mes = d.index.to_period("M")
        ref = d.tph_raw.where(run & d.on).groupby(mes).transform(lambda s: s.quantile(.9))
        gap = (ref - d.tph_raw).clip(lower=0).where(run, ref)
        prim = pd.Series("sin_regla", index=d.index)
        for k in reversed(ORDEN[:-1]):
            prim = prim.where(~Fl[k], k)
        per = pd.Series(periodo(d.index), index=d.index)
        dias = per.groupby(per).size() / 1440
        kt = (gap / 60).groupby([per, prim]).sum().div(1000)
        tabla = {}
        for p in dias.index:
            q = kt.loc[p] if p in kt.index.get_level_values(0) else pd.Series(dtype=float)
            tot_op = float(q.drop("parada", errors="ignore").sum())
            tabla[p] = {"dias": round(float(dias[p])),
                        "kt_dia": {k: round(float(q.get(k, 0)) / float(dias[p]), 2) for k in ORDEN},
                        "pct_perdida_operando": {k: round(100 * float(q.get(k, 0)) / tot_op, 1) if tot_op else 0 for k in ORDEN if k != "parada"},
                        "pct_tiempo_activa": {k: round(100 * float(Fl[k][per == p].mean()), 1) for k in ORDEN[:-1]}}
        band = run & d.on & (d.peso >= d.hi_apc - 5) & (d.peso < d.hi_dcs - 5)
        tabla["margen_apc"] = {"delta_t_p50": round(float((d.hi_dcs - d.hi_apc)[run].median()), 1),
                               "pct_tiempo_peso_en_banda_apc_dcs": round(100 * float(band.sum() / run.sum()), 1),
                               "pct_tiempo_peso_en_hi_dcs": round(100 * float((run & (d.peso >= d.hi_dcs - 5)).sum() / run.sum()), 1),
                               "kt_brecha_en_banda": round(float((gap[band] / 60).sum()) / 1000),
                               "tph_brecha_p50_en_banda": round(float(gap[band].median()))}
        out[L] = tabla
    return out
def reglas_riesgo(L, d, C):
    hw, hp, mr, hop = d.hw, d.hp, d.rpm_hi - d.rpm, C.hop
    if L == "SAG1":
        R = {"R1": (hw <= 0) & (hp <= 225), "R2": (hw <= 0) & (mr <= 0.2), "R3": (mr <= 0.1) & ((C.nc == 0) | (hop > 48)),
             "R4": (hw > 0) & (hp <= 233) & (hw <= 130)}
    else:
        r1 = (hp <= 250) & (hop > 71)
        R = {"R1": r1, "R2": (hp <= 250) & (hw <= 61), "R3": (mr <= 0.1) & (C.ax <= 51), "R4": (hop > 79.5) & ~r1}
    return {k: v.fillna(False) for k, v in R.items()}
def met(y, m, run, base):
    m = m & run
    if m.sum() < 500 or not base:
        return None
    p = float(y[m].mean())
    return {"pct_tiempo": round(100 * float(m.sum() / run.sum()), 1), "prob": round(100 * p, 1), "veces_base": round(p / base, 2),
            "cubre": round(100 * float((y & m).sum() / max(1, (y & run).sum())), 1)}
def riesgo(D, C, F):
    out = {}
    for L, d in D.items():
        run = (d.tph_raw > 500) & (d.tph_raw.shift(-30) > 500) & d.fut.notna() & d.tph.notna()
        y = ((d.tph - d.fut) >= 150) & run
        R = reglas_riesgo(L, d, C)
        n = sum(r.astype(int) for r in R.values())
        per = pd.Series(periodo(d.index), index=d.index)
        res = {}
        for p in ["todo", "2024-S2", "2025", "2026"]:
            msk = run if p == "todo" else run & (per == p)
            base = float(y[msk].mean()) if msk.any() else 0
            res[p] = {"base": round(100 * base, 2), "min": int(msk.sum()),
                      "reglas": {k: met(y, r, msk, base) for k, r in R.items()},
                      "niveles": {lv: met(y, mm, msk, base) for lv, mm in (("BAJO", n == 0), ("MEDIO", n == 1), ("ALTO", n >= 2))},
                      "SAG1_sin_R4": met(y, (sum(R[k].astype(int) for k in R if k != "R4") >= 2), msk, base) if L == "SAG1" else None}
        base = float(y[run].mean())
        res["restricciones_lift"] = {k: met(y, F[L][k], run, base) for k in ORDEN[1:-1]}
        out[L] = res
    return out
def main():
    X = bajar(); log("datos", X.shape, X.index[0], X.index[-1])
    cov = X.notna().groupby(periodo(X.index)).mean().round(2)
    D, C = preparar(X)
    F, ax_lo = banderas(D, C)
    out = {"resolucion": "1 min", "periodo": f"{X.index[0]:%d-%b-%Y} – {X.index[-1]:%d-%b-%Y}", "nombres": NOMBRE, "orden": ORDEN,
           "axb_tercio_bajo": round(ax_lo, 1),
           "cobertura": {"axb_alineado": {p: round(float(v), 2) for p, v in C.ax.notna().groupby(periodo(C.index)).mean().items()},
                         "tags": json.loads(cov.to_json())},
           "atribucion": atribucion(D, F), "riesgo": riesgo(D, C, F),
           "generado": f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M}"}
    json.dump(out, open(B / "app" / "restricciones_1min.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("fin")
if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        log("ERROR", traceback.format_exc()); raise