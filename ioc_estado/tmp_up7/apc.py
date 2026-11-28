from __future__ import annotations
import numpy as np
import pandas as pd
TZ = "America/Lima"
LINEA = {
    "SAG1": dict(c="118C", mv="3140WIC118", hic="3210HIC200", wi="3210WI200", pb="3220WI018_1", agua="3210FFIC071",
                 tph="PCS.P.ML1_ALIMENTACION.3140WIT118.PV.PV_OUT.VALUE", peso="PCS.P.ML1_SM.3210WI200"),
    "SAG2": dict(c="318C", mv="3140WIC318", hic="3210HIC300", wi="3210WI363", pb="3220WI018_2", agua="3210FFIC171",
                 tph="PCS.P.ML2_ALIMENTACION.3140WIT318.PV.PV_OUT.VALUE", peso="PCS.P.ML2_SM.3210WI363"),
}
HOPPER = "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE"
FAJA = "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE"
PRESUPUESTO = ((80.0, 1270.0), (85.0, 1120.0), (999.0, 1000.0))
CURVA_H = [0.0, 80.0, 81.0, 83.0, 86.0, 100.0]
CURVA_V = [1270.0, 1270.0, 1225.0, 1060.0, 1000.0, 1000.0]
DIAS_PESO = 180
REPARTO = (0.10, 0.81)
K_HOL = {"SAG1": 3.1, "SAG2": 2.3}
S_PEB = 0.30
DIR_MOD = "/home/datalab/.ioc_estado/modelos"
F_PESO = ["ss_w", "fut_w", "sl15", "sl30", "sl60", "dtph30", "dtph60", "drpm15", "drpm60", "dag30",
          "w_hi", "w_tg", "tph_lim", "peb", "dpeb30", "rpm", "tph"]
_MP = {}
def feats_peso(L, X5):
    g = lambda k: X5[f"{L}.{k}"] if f"{L}.{k}" in X5 else pd.Series(np.nan, index=X5.index)
    w, tph, rpm, ag = g("peso"), g("tph"), g("rpm"), g("agua")
    hi = g("w_slot") - g("w_delta").fillna(0)
    return pd.DataFrame({"ss_w": g("w_ss") - w, "fut_w": g("w_fut") - w, "sl15": w - w.shift(3), "sl30": w - w.shift(6),
                         "sl60": w - w.shift(12), "dtph30": tph - tph.shift(6), "dtph60": tph - tph.shift(12),
                         "drpm15": rpm - rpm.shift(3), "drpm60": rpm - rpm.shift(12), "dag30": ag - ag.shift(6),
                         "w_hi": w - hi, "w_tg": w - g("peso_tg"), "tph_lim": tph - g("lim_oper"), "peb": g("p_pv"),
                         "dpeb30": g("p_pv") - g("p_pv").shift(6), "rpm": rpm, "tph": tph})[F_PESO]
def entrenar_peso(X5, ruta=None):
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    out, cut = {}, X5.index[int(len(X5) * 0.7)]
    for L in LINEA:
        F = feats_peso(L, X5); w = X5[f"{L}.peso"]; on = X5[f"{L}.tph"] > 2500
        for hz in (6, 12):
            y = w.shift(-hz) - w
            m = on & on.shift(-hz, fill_value=False) & y.notna() & F.ss_w.notna()
            par = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)
            te = m & (F.index >= cut)
            mt = HGB(**par).fit(F[m & (F.index < cut)], y[m & (F.index < cut)])
            p = mt.predict(F[te]); yt = y[te]; big = (yt.abs() > 8).values
            mae = float(np.mean(np.abs(yt.values - p)))
            sig = float(np.mean(np.sign(p[big]) == np.sign(yt.values[big])))
            out[(L, hz * 5)] = {"m": HGB(**par).fit(F[m], y[m]), "mae": mae, "signo": sig, "n": int(m.sum()),
                                "desde": str(X5.index[0]), "hasta": str(X5.index[-1])}
    joblib.dump(out, ruta or f"{DIR_MOD}/peso_apc.joblib")
    return {f"{k[0]}_{k[1]}": {kk: v for kk, v in d.items() if kk != "m"} for k, d in out.items()}
def historia(spy, fin=None, dias=DIAS_PESO):
    N = nombres(); inv = {v: k for k, v in N.items()}; it = _buscar(spy, N)
    fin = (fin or pd.Timestamp.now(tz=TZ).tz_localize(None)).floor("5min")
    fin = fin.tz_localize(TZ) if fin.tzinfo is None else fin
    partes, k = [], 0
    while k * 30 < dias:
        b = fin - pd.Timedelta(days=30 * k); a = max(b - pd.Timedelta(days=30), fin - pd.Timedelta(days=dias))
        R = spy.pull(it, start=a, end=b, grid="5min", header="Name", quiet=True)
        R = R.loc[:, ~R.columns.duplicated()]
        R.index = R.index.tz_convert(TZ).tz_localize(None)
        partes.append(R.apply(pd.to_numeric, errors="coerce").rename(columns=inv)); k += 1
    X = pd.concat(partes[::-1]).sort_index()
    return X[~X.index.duplicated()].ffill(limit=288)
def calibrar_presupuesto(X5, dias=60):
    import json
    X = X5[X5.index >= X5.index[-1] - pd.Timedelta(days=dias)]
    lim = sum(X[f"{L}.p_slot"] - X[f"{L}.p_delta"].fillna(0) for L in LINEA)
    D = pd.DataFrame({"h": X["hopper"], "v": lim})[(X["SAG1.tph"] > 2500) & (X["SAG2.tph"] > 2500)].dropna()
    bb = [0, 60, 70, 75, 78, 80, 81, 82, 83, 84, 85, 86, 88, 100]
    g = D.groupby(pd.cut(D.h, bb)).agg(n=("v", "size"), h=("h", "median"), v=("v", "median"))
    g = g[g.n >= 30]
    if len(g) < 4:
        return None
    v = np.minimum.accumulate(g.v.values)
    c = {"h": [0.0] + [float(x) for x in g.h] + [100.0], "v": [float(v[0])] + [float(x) for x in v] + [float(v[-1])],
         "dias": dias, "hasta": str(X.index[-1])}
    json.dump(c, open(f"{DIR_MOD}/pebbles_hopper_apc.json", "w"))
    _MP.pop("curva", None)
    return c
def reentrenar(spy, fin=None, dias=DIAS_PESO):
    import os
    X5 = historia(spy, fin, dias)
    tmp = f"{DIR_MOD}/peso_apc_nuevo.joblib"
    res = entrenar_peso(X5, tmp)
    ok = all(v["signo"] >= 0.65 and v["mae"] <= 25 for v in res.values())
    if ok:
        os.replace(tmp, f"{DIR_MOD}/peso_apc.joblib")
        _MP.pop("m", None)
    curva = calibrar_presupuesto(X5)
    return {"peso": res, "aceptado": ok, "curva_pebbles": curva, "dias": dias}
def _modelo_peso():
    if "m" not in _MP:
        try:
            import joblib
            _MP["m"] = joblib.load(f"{DIR_MOD}/peso_apc.joblib")
        except Exception:
            _MP["m"] = {}
    return _MP["m"]
def _apc(c, v, t, a):
    return f"QVC.MOLIENDA.APC-3140-WIC-{c}.PROFIT_{v}.{t}.{a}"
def nombres() -> dict:
    N = {"hopper": HOPPER, "faja": FAJA}
    for L, g in LINEA.items():
        c = g["c"]
        N.update({
            f"{L}.tph": g["tph"], f"{L}.peso": g["peso"] + ".PV.PV_OUT.VALUE",
            f"{L}.peso_tg": g["peso"] + ".MVC_CV.PV_TGOUT.VALUE", f"{L}.peso_hi_dcs": g["peso"] + ".MVC_CV.PV_HICTRLOUT.VALUE",
            f"{L}.peso_lo_dcs": g["peso"] + ".MVC_CV.PV_LOCTRLOUT.VALUE",
            f"{L}.sp": _apc(c, g["mv"], "SP", "PV"), f"{L}.lim_oper": _apc(c, g["mv"], "SP", "HIGH-LIMIT"),
            f"{L}.ss_tph": _apc(c, g["mv"], "SP", "SS-VALUE"), f"{L}.status": _apc(c, g["mv"], "SP", "STATUS"),
            f"{L}.modo": f"QVC.MOLIENDA.APC-3140-WIC-{c}.PROFIT_CTRL-MODE",
            f"{L}.opt": f"QVC.CHANCADO-PEBBLES.PWO-MILL-OPT-QVC.PROFIT_{g['mv']}.SP.DQP-SS",
            f"{L}.rpm": _apc(c, g["hic"], "OP", "PV"), f"{L}.rpm_hi": _apc(c, g["hic"], "OP", "HIGH-LIMIT"),
            f"{L}.agua": _apc(c, g["agua"], "SP", "PV"),
            f"{L}.w_ss": _apc(c, g["wi"], "PV", "SS-VALUE"), f"{L}.w_fut": _apc(c, g["wi"], "PV", "FUTURE-VALUE"),
            f"{L}.w_slot": _apc(c, g["wi"], "PV", "HIGH-LIMIT-SLOT"), f"{L}.w_delta": _apc(c, g["wi"], "PV", "HIGH-LIMIT-DELTA"),
            f"{L}.w_lslot": _apc(c, g["wi"], "PV", "LOW-LIMIT-SLOT"), f"{L}.w_ldelta": _apc(c, g["wi"], "PV", "LOW-LIMIT-DELTA"),
            f"{L}.w_tau": _apc(c, g["wi"], "PV", "CLOSED-LOOP-RESP-TIME"),
            f"{L}.w_lo": _apc(c, g["wi"], "PV", "LOST-OPPORTUNITY"),
            f"{L}.p_pv": _apc(c, g["pb"], "PV", "PV"), f"{L}.p_slot": _apc(c, g["pb"], "PV", "HIGH-LIMIT-SLOT"),
            f"{L}.p_delta": _apc(c, g["pb"], "PV", "HIGH-LIMIT-DELTA"), f"{L}.p_lo": _apc(c, g["pb"], "PV", "LOST-OPPORTUNITY"),
        })
        for mv, k in (("MV1", "tph"), ("MV2", "agua"), ("MV3", "rpm"), ("DV1", "ret")):
            N[f"{L}.g0_{k}"] = _apc(c, g["wi"], "PV", f"{mv}.ORIGINAL-MODEL-GAIN")
            N[f"{L}.gm_{k}"] = _apc(c, g["wi"], "PV", f"{mv}.GMULT")
    return N
def _curva():
    if "curva" not in _MP:
        try:
            import json
            c = json.load(open(f"{DIR_MOD}/pebbles_hopper_apc.json"))
            _MP["curva"] = (c["h"], c["v"])
        except Exception:
            _MP["curva"] = (CURVA_H, CURVA_V)
    return _MP["curva"]
def presupuesto(h):
    hh, vv = _curva()
    return np.interp(np.asarray(h, float), hh, vv)
def reparto(z1, z2, h):
    tot = max(float(z1) + float(z2), 1.0)
    P = float(presupuesto(h))
    s1 = float(np.clip(REPARTO[0] + REPARTO[1] * np.clip(z1 / tot, 0.3, 0.7), 0.2, 0.8))
    return {"SAG1": P * s1, "SAG2": P * (1 - s1), "presupuesto": P}
_ITEMS = None
def _buscar(spy, N):
    global _ITEMS
    if _ITEMS is None:
        q = spy.search(pd.DataFrame({"Name": list(N.values())}), quiet=True, all_properties=False)
        q = q[q["Name"].isin(N.values())]
        planta = q["Name"].str.startswith(("PCS.", "DOM."))
        q = q[~planta | (q.get("Datasource Name", "") == "QVC-PHD-MES")].drop_duplicates("Name")
        _ITEMS = q.reset_index(drop=True)
    return _ITEMS
def _f(v, d=0):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, d)
    except (TypeError, ValueError):
        return None
def leer(spy, fin: pd.Timestamp | None = None) -> dict:
    N = nombres(); inv = {v: k for k, v in N.items()}
    fin = (fin or pd.Timestamp.now(tz=TZ).tz_localize(None)).floor("min")
    it = _buscar(spy, N)
    a, b = (fin - pd.Timedelta("26h")).tz_localize(TZ), (fin + pd.Timedelta("1min")).tz_localize(TZ)
    R = spy.pull(it, start=a, end=b, grid=None, header="Name", quiet=True)
    R = R.loc[:, ~R.columns.duplicated()]
    vac = it[~it["Name"].isin([c for c in R.columns if R[c].notna().any()])]
    if len(vac):
        V = spy.pull(vac, start=(fin - pd.Timedelta("120D")).tz_localize(TZ), end=b, grid=None, header="Name", quiet=True)
        R = pd.concat([R.drop(columns=[c for c in V.columns if c in R.columns]), V], axis=1)
    R.index = R.index.tz_convert(TZ).tz_localize(None)
    R = R.apply(pd.to_numeric, errors="coerce").rename(columns=inv)
    X = R.resample("1min").last().ffill()
    X = X[X.index <= fin]
    u = lambda k: _f(X[k].dropna().iloc[-1], 3) if k in X and X[k].notna().any() else None
    out = {"ts": f"{fin:%Y-%m-%d %H:%M}", "hopper": _f(u("hopper"), 1), "faja": _f(u("faja")), "lineas": {}}
    X5 = X.resample("5min").last()
    X5 = X5[X5.index >= fin - pd.Timedelta("24h")] if len(X5) > 300 else X5
    out["serie"] = {"t": [f"{t:%Y-%m-%d %H:%M}" for t in X5.index],
                    "hopper": [_f(v, 1) for v in (X5["hopper"] if "hopper" in X5 else pd.Series(np.nan, index=X5.index))]}
    MP = _modelo_peso()
    zs = {}
    for L in LINEA:
        g = lambda k: u(f"{L}.{k}")
        gain = {k: (g(f"g0_{k}") or 0.0) * (g(f"gm_{k}") if g(f"gm_{k}") is not None else 1.0) for k in ("tph", "agua", "rpm", "ret")}
        tau = g("w_tau") or 40.0
        hi = (g("w_slot") - (g("w_delta") or 0)) if g("w_slot") is not None else g("peso_hi_dcs")
        lo = (g("w_lslot") + (g("w_ldelta") or 0)) if g("w_lslot") is not None else g("peso_lo_dcs")
        w = g("peso"); ss = g("w_ss"); tph = g("tph")
        pend = None
        if f"{L}.peso" in X:
            s = X[f"{L}.peso"].dropna().tail(16)
            if len(s) >= 10:
                pend = float(np.polyfit(np.arange(len(s)), s.values, 1)[0])
        margen = (hi - ss) if (hi is not None and ss is not None) else None
        hol_peso = (margen / (gain["tph"] * tau)) if (margen is not None and gain["tph"] > 0) else None
        eq_rpm = (abs(gain["rpm"]) / gain["tph"]) if gain["tph"] > 0 else None
        rpm, rpm_hi = g("rpm"), g("rpm_hi")
        conect = None
        if f"{L}.opt" in R:
            o = R[f"{L}.opt"].dropna()
            conect = bool((o.diff().abs() > 0.5).sum() > 50)
        on = (round(g("modo") or 0) == 1) and (round(g("status") or 0) == 1)
        lim = g("lim_oper"); sp = g("sp"); opt = g("opt")
        p_lim = (g("p_slot") - (g("p_delta") or 0)) if g("p_slot") is not None else None
        zs[L] = g("p_pv") or 0.0
        if tph is None or tph < 500:
            act = "parada"
        elif not on:
            act = "APC fuera (manual)"
        elif conect and opt is not None and lim is not None and opt < lim - 30 and sp is not None and sp >= opt - 40:
            act = "optimizador de planta"
        elif sp is not None and lim is not None and sp >= lim - 30:
            act = "límite del operador"
        elif (g("w_lo") or 0) > 0.5 or (margen is not None and margen <= 1.5):
            act = "peso (proyección en su límite)"
        elif rpm is not None and rpm_hi is not None and rpm >= rpm_hi - 0.02:
            act = "RPM en su límite alto"
        elif (g("p_lo") or 0) > 0.5:
            act = "pebbles de la línea (APC)"
        else:
            act = "APC subiendo (sin restricción)"
        s5 = lambda k: X5[f"{L}.{k}"] if f"{L}.{k}" in X5 else pd.Series(np.nan, index=X5.index)
        hi5 = s5("w_slot") - s5("w_delta").fillna(0); lo5 = s5("w_lslot") + s5("w_ldelta").fillna(0)
        cap_w = s5("tph") + (K_HOL[L] * (hi5 - s5("w_ss")) / (gain["tph"] * tau)).clip(-300, 300) if gain["tph"] > 0 else s5("tph") * np.nan
        plim5 = s5("p_slot") - s5("p_delta").fillna(0)
        cap_p = s5("tph") + ((plim5 - s5("p_pv")) / S_PEB).clip(-300, 300)
        LL = lambda z, d=0: [_f(v, d) for v in z]
        serie = {"tph": LL(s5("tph")), "lim_oper": LL(s5("lim_oper")), "cap_peso": LL(cap_w), "cap_peb": LL(cap_p),
                 "opt": LL(s5("opt")), "peso": LL(s5("peso"), 1), "peso_ss": LL(s5("w_ss"), 1), "peso_hi": LL(hi5, 1),
                 "peso_lo": LL(lo5, 1), "peso_hi_dcs": LL(s5("peso_hi_dcs")), "peb": LL(s5("p_pv")), "peb_lim": LL(plim5),
                 "rpm": LL(s5("rpm"), 2)}
        pred = {}
        try:
            F = feats_peso(L, X.resample("5min").last()).iloc[[-1]]
            for hz in (30, 60):
                d = MP.get((L, hz))
                if d and F.notna().sum(axis=1).iloc[0] >= len(F_PESO) - 3 and w is not None:
                    dv = float(d["m"].predict(F)[0])
                    pred[hz] = {"delta": round(dv, 1), "peso": round(w + dv, 1), "mae": round(d["mae"], 1), "signo": round(d["signo"], 2)}
        except Exception as e:
            pred["error"] = f"{type(e).__name__}: {e}"[:120]
        p60 = (pred.get(60) or pred.get(30) or {}).get("delta")
        tend = None
        if p60 is not None:
            tend = "sube" if p60 > 8 else "baja" if p60 < -8 else "estable"
        toca = bool(hi is not None and any((pred.get(h) or {}).get("peso", -1e9) >= hi for h in (30, 60)))
        out["lineas"][L] = {
            "tph": _f(tph), "sp": _f(sp), "lim_oper": _f(lim), "apc_on": on,
            "optimizador": {"objetivo": _f(opt), "conectado": conect},
            "rpm": _f(rpm, 2), "rpm_hi": _f(rpm_hi, 2), "agua": _f(g("agua"), 1),
            "peso": {"pv": _f(w, 1), "target": _f(g("peso_tg")), "hi_dcs": _f(g("peso_hi_dcs")), "lo_dcs": _f(g("peso_lo_dcs")),
                     "hi_apc": _f(hi, 1), "lo_apc": _f(lo, 1), "ss": _f(ss, 1), "futuro": _f(g("w_fut"), 1),
                     "margen_ss_t": _f(margen, 1), "pendiente_t_h": _f(pend * 60, 1) if pend is not None else None,
                     "min_a_limite": _f((hi - w) / pend) if (pend and pend > 0.02 and hi is not None and w is not None) else None,
                     "holgura_tph": _f(hol_peso), "tau_min": _f(tau),
                     "ganancias_t_min": {k: _f(v, 4) for k, v in gain.items()}, "rpm_equiv_th_por_0p1": _f(eq_rpm * 0.1) if eq_rpm else None},
            "pebbles": {"pv": _f(g("p_pv")), "lim_apc": _f(p_lim), "activo": (g("p_lo") or 0) > 0.5},
            "restriccion": act, "serie": serie,
            "peso_modelo": {"pred": {str(k): v for k, v in pred.items()}, "tendencia": tend, "toca_limite_apc": toca},
        }
    m = reparto(zs["SAG1"], zs["SAG2"], out["hopper"] or 0.0)
    out["pebbles_modelo"] = {"presupuesto": _f(m["presupuesto"]), "SAG1": _f(m["SAG1"]), "SAG2": _f(m["SAG2"]),
                             "real_SAG1": out["lineas"]["SAG1"]["pebbles"]["lim_apc"], "real_SAG2": out["lineas"]["SAG2"]["pebbles"]["lim_apc"]}
    return out