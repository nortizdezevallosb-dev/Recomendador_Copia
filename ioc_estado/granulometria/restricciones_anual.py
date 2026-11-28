from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
B = Path("/home/datalab/.ioc_estado")
sys.path[:0] = [str(B / "app")]
import apc
LIN = ("SAG1", "SAG2")
BANDA = apc.BANDA
CAUSAS = ("lim", "peso", "pebbles", "potencia")
NOMBRE = {"lim": "límite del operador (target DCS)", "peso": "peso del SAG (APC)", "pebbles": "pebbles de la línea (APC)",
          "potencia": "potencia del motor", "optimizador": "optimizador de planta", "bajo": "bajo el techo sin restricción",
          "sobre": "sobre el techo calculado", "apc_fuera": "APC fuera", "parada": "parada"}
def techo(X):
    kh = apc._k_hol(); pmx = apc._pot_max()
    out = {}
    for L in LIN:
        s = lambda k: X[f"{L}.{k}"] if f"{L}.{k}" in X else pd.Series(np.nan, index=X.index)
        tph = s("tph"); g = (s("g0_tph") * s("gm_tph").fillna(1.0)).where(lambda v: v > 0)
        tau = s("w_tau").where(s("w_tau") > 0).fillna(40.0)
        hi = s("w_slot") - s("w_delta").fillna(0)
        cap_w = tph + (kh[L] * (hi - s("w_ss")) / (g * tau)).clip(-300, 300)
        plim = s("p_slot") - s("p_delta").fillna(0)
        cap_p = tph + ((plim - s("p_pv")) / apc.S_PEB).clip(-300, 300)
        pmax = np.minimum(pmx.get(L, 99.0), (s("k_slot") - s("k_delta").fillna(0)).fillna(99.0))
        cap_k = (tph * pmax / s("k_pv").where(s("k_pv") > 5)).clip(upper=tph + 300)
        C = pd.DataFrame({"lim": s("lim_oper"), "peso": cap_w, "pebbles": cap_p, "potencia": cap_k}).rolling(3, min_periods=1).median()
        te = C.min(axis=1)
        causa = C.fillna(np.inf).idxmin(axis=1).where(te.notna(), "bajo")
        run = tph > 500
        on = run & (s("modo").round() == 1) & (s("status").round() == 1)
        d = tph - te
        est = causa.where(d.abs() <= BANDA, np.where(d > BANDA, "sobre", "bajo"))
        opt = s("opt")
        opt_m = (opt < s("lim_oper") - 30) & ((tph - opt).abs() <= BANDA)
        est = est.where(~((est == "bajo") & opt_m), "optimizador").where(on, "apc_fuera").where(run, "parada")
        hol = C.sub(tph, axis=0)
        out[L] = pd.DataFrame({"tph": tph, "techo": te, "causa": causa, "estado": est, "on": on.astype(int),
                               "lim": C["lim"], "cap_peso": C["peso"], "cap_peb": C["pebbles"], "cap_pot": C["potencia"],
                               "hol_peso": hol["peso"], "hol_peb": hol["pebbles"], "hol_lim": hol["lim"],
                               "w_lo": s("w_lo"), "p_lo": s("p_lo"), "peso": s("peso"), "peso_hi": hi, "peso_ss": s("w_ss"),
                               "peb": s("p_pv"), "peb_lim": plim, "rpm": s("rpm"), "rpm_hi": s("rpm_hi"),
                               "fin": s("gr_fin"), "p80": s("gr_p80")})
    T = pd.concat(out, axis=1)
    T[("C", "hopper")] = X.get("hopper"); T[("C", "faja")] = X.get("faja"); T[("C", "axb")] = X.get("axb_al")
    return T
def _pct(s):
    return (s.value_counts(normalize=True) * 100).round(1).to_dict()
def aprender(T, Bz=None):
    R = {"lineas": {}}
    hop = T[("C", "hopper")]
    for L in LIN:
        t = T[L]; run = t.estado != "parada"; q = t[run]
        perd = (q.lim - q.tph).clip(lower=0)
        costo = perd.groupby(q.estado).sum() / 12 / max(1, (q.index[-1] - q.index[0]).days / 30.4)
        R["lineas"][L] = {
            "pct_estado": _pct(q.estado),
            "t_mes_bajo_target": {k: round(float(v)) for k, v in costo.sort_values(ascending=False).items()},
            "por_mes": json.loads(q.estado.groupby(q.index.strftime("%Y-%m")).apply(_pct).unstack().fillna(0).round(1).to_json(orient="index")),
        }
        mg = (t.peso_hi - t.peso_ss)
        D = pd.DataFrame({"m": mg, "gap": (t.lim - t.tph)})[t.on == 1].dropna()
        bb = [-60, -10, -5, 0, 3, 6, 10, 15, 20, 30, 50, 200]
        g = D.groupby(pd.cut(D.m, bb), observed=True).gap.agg(["median", "size"])
        R["lineas"][L]["umbral_peso"] = {str(k): [round(float(v["median"])), int(v["size"])] for k, v in g.iterrows() if v["size"] > 100}
        ax = T[("C", "axb")]
        for nom, z in (("axb", ax), ("finos", t.fin)):
            zz = z[run]
            if zz.notna().sum() > 2000:
                cut = pd.qcut(zz, 3, labels=["bajo", "medio", "alto"])
                tab = pd.crosstab(cut, q.estado, normalize="index").mul(100).round(1)
                R["lineas"][L][f"estado_por_{nom}"] = {"cortes": [round(float(v), 1) for v in zz.quantile([1 / 3, 2 / 3])],
                                                         "tabla": json.loads(tab.to_json(orient="index")),
                                                         "tph_p50": {str(k): round(float(v)) for k, v in q.tph.groupby(cut).median().items()}}
        dl = t.lim.diff()
        ev = t.index[(dl >= 40) & (t.on == 1)]
        rows = []
        for e in ev:
            a = t.loc[e - pd.Timedelta("30min"):e - pd.Timedelta("5min")]
            b = t.loc[e + pd.Timedelta("45min"):e + pd.Timedelta("75min")]
            if len(a) < 4 or len(b) < 4 or (b.on == 0).any():
                continue
            hol = float(min(a.hol_peso.median(), a.hol_peb.median()))
            rows.append({"t": e, "dlim": float(dl[e]), "dtph": float(b.tph.mean() - a.tph.mean()), "hol": hol,
                         "toca_peso": bool((b.estado == "peso").mean() > .3)})
        E = pd.DataFrame(rows)
        if len(E):
            E["real"] = (E.dtph / E.dlim).clip(-1, 1.5)
            gq = E.groupby(pd.cut(E.hol, [-1e9, 50, 100, 200, 1e9]), observed=True).agg(n=("real", "size"), realizado=("real", "median"), toca_peso=("toca_peso", "mean"))
            R["lineas"][L]["subir_limite"] = {"n": int(len(E)), "realizado_p50": round(float(E.real.median()), 2),
                                              "por_holgura": {str(k): {"n": int(v.n), "realizado": round(float(v.realizado), 2), "toca_peso_pct": round(100 * float(v.toca_peso))} for k, v in gq.iterrows()}}
    tot = T[("SAG1", "tph")] + T[("SAG2", "tph")]
    ok = (T[("SAG1", "tph")] > 2500) & (T[("SAG2", "tph")] > 2500)
    D = pd.DataFrame({"h": hop, "tph": tot})[ok].dropna()
    g = D.groupby(pd.cut(D.h, [0, 50, 60, 70, 75, 78, 80, 82, 84, 86, 88, 90, 100]), observed=True).tph.agg(["median", "size"])
    ref = float(g.loc[g.index[:3], "median"].median())
    R["silo"] = {str(k): [round(float(v["median"])), round(100 * (v["median"] / ref - 1), 1), int(v["size"])] for k, v in g.iterrows() if v["size"] > 50}
    um = [k for k, v in g.iterrows() if v["size"] > 50 and v["median"] < ref * 0.98]
    R["silo_umbral"] = str(um[0]) if um else None
    D = pd.DataFrame({"f": T[("C", "faja")], "tph": tot})[ok].dropna()
    g = D.groupby(pd.cut(D.f, [0, 600, 800, 900, 1000, 1100, 1200, 1300, 1400, 2000]), observed=True).tph.agg(["median", "size"])
    R["faja"] = {str(k): [round(float(v["median"])), int(v["size"])] for k, v in g.iterrows() if v["size"] > 50}
    return R
def validar(T):
    V = {"lineas": {}}
    for L in LIN:
        t = T[L]
        fut = t.tph.shift(-6).rolling(7, min_periods=4).mean().shift(-3)
        m = (t.on == 1) & (t.on.shift(-12) == 1) & t.techo.notna() & fut.notna()
        e = (fut - t.techo)[m]
        per = e.index.strftime("%Y-%m")
        V["lineas"][L] = {
            "n": int(m.sum()), "mae_th": round(float(e.abs().median()), 0), "sesgo_th": round(float(e.median()), 0),
            "dentro_60_pct": round(100 * float((e.abs() <= 60).mean()), 1), "dentro_120_pct": round(100 * float((e.abs() <= 120).mean()), 1),
            "mae_naive_th": round(float((fut - t.tph)[m].abs().median()), 0),
            "por_mes": {k: {"mae": round(float(v.abs().median())), "sesgo": round(float(v.median())), "n": int(len(v))} for k, v in e.groupby(per)},
        }
        on = t[t.on == 1]
        for k, fl in (("peso", "w_lo"), ("pebbles", "p_lo")):
            f = on[fl] > 0.5
            if f.sum() > 50:
                mod = on.estado == k
                V["lineas"][L][f"acierto_{k}"] = {"apc_marca_pct": round(100 * float(f.mean()), 1),
                                                   "modelo_dice_pct": round(100 * float(mod.mean()), 1),
                                                   "precision_pct": round(100 * float((mod & f).sum() / max(1, mod.sum())), 1),
                                                   "cobertura_pct": round(100 * float((mod & f).sum() / max(1, f.sum())), 1)}
    return V
def oportunidades(T, R):
    O = {}
    for L in LIN:
        t = T[L]; meses = max(1, (t.index[-1] - t.index[0]).days / 30.4)
        sl = R["lineas"][L].get("subir_limite", {})
        k = sl.get("realizado_p50", 0.5) or 0.5
        a = t[(t.estado == "lim") & (t[["hol_peso", "hol_peb"]].min(axis=1) >= 100)]
        ga = (a[["hol_peso", "hol_peb"]].min(axis=1).clip(upper=200) * k).sum() / 12 / meses
        b = t[t.estado == "bajo"]; gb = (b.techo - b.tph).clip(0, 300).sum() / 12 / meses
        c = t[(t.estado == "apc_fuera") & (t.tph > 500)]; gc = (c.techo - c.tph).clip(0, 300).sum() / 12 / meses
        O[L] = {"subir_limite_operador": {"t_mes": round(float(ga)), "horas_mes": round(len(a) / 12 / meses), "factor_realizable": k},
                "bajo_techo_con_apc": {"t_mes": round(float(gb)), "horas_mes": round(len(b) / 12 / meses)},
                "apc_fuera": {"t_mes": round(float(gc)), "horas_mes": round(len(c) / 12 / meses)}}
    return O
def main(X=None):
    X = X if X is not None else pd.read_parquet(B / "analisis" / "apc_5min_365d.parquet")
    T = techo(X)
    T.to_parquet(B / "analisis" / "restricciones_5min_365d.parquet")
    R = aprender(T); V = validar(T); O = oportunidades(T, R)
    out = {"periodo": f"{T.index[0]:%d-%b-%Y} – {T.index[-1]:%d-%b-%Y}", "resolucion": "5 min", "nombres": NOMBRE,
           "aprendido": R, "validacion": V, "oportunidades": O, "generado": f"{pd.Timestamp.now(tz='America/Lima'):%Y-%m-%d %H:%M}"}
    json.dump(out, open(B / "app" / "restricciones_aprendidas.json", "w"), ensure_ascii=False, indent=1, default=str)
    return out
if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, default=str)[:3000])