from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/secuencia.py'
import numpy as np
import pandas as pd
import apc
TZ = "America/Lima"
LIN = ("SAG1", "SAG2")
CR = {"cr1_kw": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "cr2_kw": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE"}
ALIAS = ("tph", "sp", "lim_oper", "opt", "modo", "status", "peso", "w_slot", "w_delta", "w_ss", "w_lo",
         "p_pv", "p_slot", "p_delta", "p_lo", "rpm", "rpm_hi", "k_pv", "k_slot", "k_delta", "gr_fin", "gr_p80", "agua")
FLAGS = ("peso", "pebbles", "optimizador", "limite", "potencia")
NOM = {"peso": "peso", "pebbles": "límite de pebbles", "optimizador": "optimizador de planta", "limite": "límite del operador",
       "potencia": "potencia", "silo": "silo alto", "operador": "el operador bajó el límite", "apc_fuera": "APC fuera",
       "corte": "corte de alimentación", "corte_dcs": "corte del DCS (retención de la alimentación)",
       "sobrecarga": "sobrecarga del molino (peso ↑, potencia ↓, velocidad sin subir)"}
SILO_ZONA, SILO_APC = 78.0, 84.0
EXTRA = {}
for _L, _ml, _fes, _wi in (("SAG1", "ML1", (1, 2, 3, 4), "3210WI200"), ("SAG2", "ML2", (5, 6, 7, 8), "3210WI363")):
    for _i, _n in enumerate(_fes, 1):
        EXTRA[f"{_L}.fe{_i}"] = f"PCS.P.{_ml}_ALIMENTACION.3140FE00{_n}.DRV.FBKFWDOUT.VALUE"
        EXTRA[f"{_L}.fe{_i}_ls"] = f"PCS.P.{_ml}_ALIMENTACION.3140FE00{_n}.DRV.LASTSTOP.VALUE"
    EXTRA[f"{_L}.hold"] = f"PCS.P.{_ml}_ALIMENTACION.3140{_ml}_ALM_UN.HOLD.STATUS1"
    EXTRA[f"{_L}.peso_hh"] = f"PCS.P.{_ml}_SM.{_wi}.PV.PV_LIM1.VALUE"
    EXTRA[f"{_L}.peso_hi_dcs"] = f"PCS.P.{_ml}_SM.{_wi}.MVC_CV.PV_HICTRLOUT.VALUE"
EXTRA["axb"] = "IOC.PILE31.AXB_ALINEADO"; EXTRA["bwi"] = "IOC.PILE31.BWI_ALINEADO"
for _L in ("SAG1", "SAG2"):
    for _k, _v in (("m_axb", "AXB"), ("m_bwi", "BWI"), ("m_ucs", "UCS"), ("m_hya", "FRAC_HYA"), ("m_hyb", "FRAC_HYB")):
        EXTRA[f"{_L}.{_k}"] = f"IOC.PILECAM.{_L}.{_v}"
def _coef_mineral():
    import json, os
    try:
        return json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "causa_mineral.json")))["lineas"]
    except Exception:
        return {}
def efecto_mineral(L, a0, a1):
    cf = _coef_mineral().get(L)
    if not cf:
        return None
    out = {}
    for y in ("ce", "tph"):
        c = cf[y]; parte = {}
        for v, k, tk in (("axb", "ln_axb", "t_axb"), ("bwi", "ln_bwi", "t_bwi"), ("ucs", "ucs_por_10mpa", "t_ucs")):
            x0, x1 = a0.get(v), a1.get(v)
            if x0 is None or x1 is None or pd.isna(x0) or pd.isna(x1) or x0 <= 0 or x1 <= 0:
                continue
            if y == "tph" and abs(c.get(tk, 0)) < 2:
                continue
            d = c[k] * ((x1 - x0) / 10.0 if v == "ucs" else np.log(x1 / x0))
            parte[v] = 100 * (np.exp(d) - 1)
        out[y] = {"total": 100 * (np.exp(sum(np.log1p(np.array(list(parte.values())) / 100))) - 1) if parte else 0.0, **parte}
    return out
AXB_DURO = 38.5
SOB = {"dw_min": 1.0, "dk_15": -0.3, "dr_15": 0.02, "cerca_t": 25.0}
NIVELES = ((1, 60.0, 30.0), (2, 30.0, 20.0))
PASO = ("lim_oper", "modo", "status", "w_slot", "w_delta", "p_slot", "p_delta", "rpm_hi", "k_slot", "k_delta",
        "fe1", "fe2", "fe3", "fe4", "fe1_ls", "fe2_ls", "fe3_ls", "fe4_ls", "hold", "peso_hh", "peso_hi_dcs")
_IT = {}
def _items(spy):
    if "it" not in _IT:
        N = apc.nombres()
        keep = {k: v for k, v in N.items() if k in ("hopper", "faja") or k.split(".", 1)[-1] in ALIAS}
        it = apc._buscar(spy, N)
        it = it[it["Name"].isin(keep.values())]
        nx = list(CR.values()) + list(EXTRA.values())
        q = spy.search(pd.DataFrame({"Name": nx}), quiet=True, all_properties=False)
        q = q[q["Name"].isin(nx)]
        q = q.assign(_p=q.get("Datasource Name", "") != "QVC-PHD-MES").sort_values("_p").drop_duplicates("Name")
        inv = {v: k for k, v in keep.items()}; inv.update({v: k for k, v in CR.items()}); inv.update({v: k for k, v in EXTRA.items()})
        _IT["it"] = pd.concat([it, q], ignore_index=True)[["ID", "Name", "Type"]].reset_index(drop=True)
        _IT["inv"] = inv
    return _IT["it"], _IT["inv"]
def leer(spy, fin=None, horas=6) -> pd.DataFrame:
    it, inv = _items(spy)
    fin = (fin or pd.Timestamp.now(tz=TZ)).floor("min")
    fin = fin.tz_localize(TZ) if fin.tzinfo is None else fin
    a = fin - pd.Timedelta(hours=horas)
    R = spy.pull(it, start=a - pd.Timedelta("30min"), end=fin + pd.Timedelta("1min"), grid=None, header="Name", quiet=True)
    R = R.loc[:, ~R.columns.duplicated()]
    vac = it[~it["Name"].isin([c for c in R.columns if R[c].notna().any()])]
    if len(vac):
        V = spy.pull(vac, start=fin - pd.Timedelta("120D"), end=fin, grid=None, header="Name", quiet=True)
        V = V[V.index >= V.index.max() - pd.Timedelta("1s")] if len(V) else V
        R = pd.concat([R.drop(columns=[c for c in V.columns if c in R.columns]), V], axis=1)
    paso = it[it["Name"].isin([n for n, k in inv.items() if k.split(".", 1)[-1] in PASO])]
    if len(paso):
        P = spy.pull(paso, start=a - pd.Timedelta("7D"), end=a, grid=None, header="Name", quiet=True)
        if len(P):
            P = P.loc[:, ~P.columns.duplicated()].ffill().iloc[[-1]]
            R = pd.concat([P[[c for c in P.columns]], R]).sort_index()
            R = R[~R.index.duplicated(keep="last")]
    R.index = R.index.tz_convert(TZ).tz_localize(None)
    R = R.apply(pd.to_numeric, errors="coerce").rename(columns=inv)
    X = R.resample("1min").last().ffill()
    return X[(X.index >= a.tz_localize(None)) & (X.index <= fin.tz_localize(None))]
def clasificar(X: pd.DataFrame) -> dict:
    pmx = apc._pot_max()
    hop = X.get("hopper", pd.Series(np.nan, index=X.index))
    c1 = X.get("cr1_kw", pd.Series(np.nan, index=X.index)); c2 = X.get("cr2_kw", pd.Series(np.nan, index=X.index))
    C = pd.DataFrame({"hopper": hop, "cr1_kw": c1, "cr2_kw": c2}, index=X.index)
    C["silo"] = (hop >= SILO_ZONA).astype(int)
    C["axb"] = X.get("axb", pd.Series(np.nan, index=X.index)); C["bwi"] = X.get("bwi", pd.Series(np.nan, index=X.index))
    C["cr1_vacio"] = ((c1 < 400) & (c2 > 700) & (c1 > 50)).astype(int)
    C["cr2_vacio"] = ((c2 < 400) & (c1 > 700) & (c2 > 50)).astype(int)
    C["cr1_parada"] = (c1 <= 50).astype(int); C["cr2_parada"] = (c2 <= 50).astype(int)
    out = {"C": C}
    for L in LIN:
        s = lambda k: X[f"{L}.{k}"] if f"{L}.{k}" in X else pd.Series(np.nan, index=X.index)
        tph, sp, lim, opt = s("tph"), s("sp"), s("lim_oper"), s("opt")
        run = tph > 500
        on = run & (s("modo").round() == 1) & (s("status").round() == 1)
        hi = s("w_slot") - s("w_delta").fillna(0)
        plim = s("p_slot") - s("p_delta").fillna(0)
        pmax = np.minimum(pmx.get(L, 99.0), (s("k_slot") - s("k_delta").fillna(0)).fillna(99.0))
        conect = (opt.diff().abs() > 0.5).rolling(240, min_periods=30).sum() > 12
        F = pd.DataFrame(index=X.index)
        F["peso"] = on & ((s("w_lo") > 0.5) | ((hi - s("w_ss")) <= 1.5) | (s("peso") > hi))
        F["pebbles"] = on & ((s("p_lo") > 0.5) | (s("p_pv") >= plim - 10))
        F["optimizador"] = on & conect & (opt < lim - 30) & ((sp - opt).abs() <= 40)
        F["limite"] = on & (sp >= lim - 30)
        F["potencia"] = on & (s("k_pv") >= pmax - 0.2)
        F = F.astype(int).rolling(3, min_periods=1, center=True).median().astype(int)
        F["apc_fuera"] = (run & ~on).astype(int); F["parada"] = (~run).astype(int)
        F["tph"] = tph; F["lim"] = lim; F["opt"] = opt.where(conect); F["sp"] = sp
        for _k in ("m_axb", "m_bwi", "m_ucs", "m_hya", "m_hyb"):
            F[_k] = s(_k).where(s(_k) > 0)
        F["m_hip"] = F.m_hya.fillna(0) + F.m_hyb.fillna(0)
        fe = pd.concat([s(f"fe{i}") for i in (1, 2, 3, 4)], axis=1)
        F["n_fe"] = (fe > 0.5).sum(axis=1).where(fe.notna().any(axis=1))
        ls = pd.concat([s(f"fe{i}_ls") for i in (1, 2, 3, 4)], axis=1)
        ls11 = ((ls == 11) & (ls.shift() != 11)).any(axis=1)
        hold_ev = s("hold").diff().fillna(0).ne(0)
        evt = (ls11 | hold_ev).astype(int)
        cae = (tph < 500) & (tph.shift(3) > 1500)
        F["corte_dcs"] = (cae & (evt.rolling(8, min_periods=1).max().shift(-2).fillna(0) > 0)).astype(int)
        hh = s("peso_hh").where(s("peso_hh") > 500).ffill().fillna(1140.0)
        w = s("peso"); dw = (w - w.shift(10)) / 10.0
        dk = s("k_pv") - s("k_pv").shift(15); dr = s("rpm") - s("rpm").shift(15)
        base = run & (dw >= SOB["dw_min"]) & (dk <= SOB["dk_15"]) & (dr <= SOB["dr_15"]) & (w >= hi - SOB["cerca_t"])
        eta = ((hh - w) / dw).where(base)
        niv = pd.Series(0, index=X.index)
        for n_, cerca, emax in NIVELES:
            niv = niv.where(~(base & (w >= hh - cerca) & (eta <= emax)), n_)
        F["sobrecarga"] = niv.rolling(5, min_periods=1).max().astype(int)
        F["eta_hh"] = eta; F["peso_hh"] = hh; F["peso_hi_dcs"] = s("peso_hi_dcs")
        F["dw"] = dw; F["dk"] = dk; F["dr"] = dr; F["rpm"] = s("rpm"); F["rpm_hi"] = s("rpm_hi"); F["k_pv"] = s("k_pv")
        F["fin_g"] = s("gr_fin").where(s("gr_fin") > 0); F["p80_g"] = s("gr_p80").where(s("gr_p80") > 0)
        F["peso_v"] = s("peso"); F["peso_hi"] = hi; F["peb_v"] = s("p_pv"); F["peb_lim"] = plim
        out[L] = F
    return out
def _etiqueta(r, silo):
    k = [n for n in ("peso", "pebbles", "optimizador", "potencia") if r[n]]
    if r.get("apc_fuera"):
        k = ["apc_fuera"]
    if not k:
        k = ["limite"] if r["limite"] else ["libre"]
    return "+".join(k) + ("|silo" if silo else "")
def _fases(E, CC, min_len=4):
    lab = pd.Series([_etiqueta(r, s) for (_, r), s in zip(E.iterrows(), CC.silo)], index=E.index)
    g = (lab != lab.shift()).cumsum()
    tr = [(x.index[0], x.index[-1], x.iloc[0]) for _, x in lab.groupby(g)]
    out = []
    for a, b, l in tr:
        n = int((b - a).total_seconds() / 60) + 1
        if out and (n < min_len or out[-1]["etq"] == l):
            out[-1]["fin"] = b; continue
        out.append({"ini": a, "fin": b, "etq": l})
    res = []
    for f in out:
        x = E.loc[f["ini"]:f["fin"]]; c = CC.loc[f["ini"]:f["fin"]]
        k, si = f["etq"].split("|")[0], "|silo" in f["etq"]
        res.append({"ini": f"{f['ini']:%H:%M}", "fin": f"{f['fin']:%H:%M}", "min": int((f["fin"] - f["ini"]).total_seconds() / 60) + 1,
                    "restricciones": k.split("+"), "silo_alto": si,
                    "tph": [round(float(x.tph.iloc[0])), round(float(x.tph.iloc[-1]))],
                    "peso_sobre_lim": round(float((x.peso_v - x.peso_hi).max()), 1) if x.peso_v.notna().any() else None,
                    "peb_vs_lim": round(float((x.peb_v - x.peb_lim).max())) if x.peb_v.notna().any() else None,
                    "silo": [round(float(c.hopper.min()), 1), round(float(c.hopper.max()), 1)]})
    return res
def _txt_min(t):
    return f"{t:%H:%M}"
def _paradas(B: dict, min_dur=10) -> list:
    C = B["C"]; res = []
    for L in LIN:
        F = B[L]; otra = B[[x for x in LIN if x != L][0]]
        st = (F.tph < 500).astype(int)
        grp = (st != st.shift()).cumsum()
        for _, g in st[st == 1].groupby(grp[st == 1]):
            if len(g) < min_dur:
                continue
            ini, fin = g.index[0], g.index[-1]
            dur = int((fin - ini).total_seconds() / 60) + 1
            prev = F.loc[ini - pd.Timedelta("40min"):ini - pd.Timedelta("1min")]
            lim0 = float(prev.lim.median()) if prev.lim.notna().any() else float(F.lim.loc[ini:fin].median()) if F.lim.loc[ini:fin].notna().any() else np.nan
            antes = float(prev.tph.quantile(0.75)) if len(prev) else np.nan
            ref = lim0 if pd.notna(lim0) else antes
            perd = float(ref * dur / 60) if pd.notna(ref) else 0.0
            E = F.loc[ini:fin]; CC = C.loc[ini:fin]; W = F.loc[ini - pd.Timedelta("10min"):ini + pd.Timedelta("5min")]
            raiz = []
            if (otra.tph.loc[ini:fin] < 500).mean() >= 0.5:
                raiz.append("parada de ambas líneas: causa común (planta, energía, faja o alimentación)")
            if ((CC.cr1_parada == 1) & (CC.cr2_parada == 1)).mean() >= 0.5:
                raiz.append("chancadoras primarias detenidas")
            if W.corte_dcs.any():
                raiz.append("corte del DCS (retención de la alimentación)")
            if F.sobrecarga.loc[ini - pd.Timedelta("45min"):ini].gt(0).any():
                raiz.append("sobrecarga del molino antes de la detención")
            pw = F.peso_v.loc[ini - pd.Timedelta("10min"):ini]; hh = F.peso_hh.loc[ini - pd.Timedelta("10min"):ini].median()
            if len(pw) and pd.notna(hh) and (pw > hh).sum() >= 3:
                raiz.append(f"peso sobre el límite del DCS ({pw.max():,.0f} t vs {hh:,.0f} t)")
            if W.apc_fuera.any() and not raiz:
                raiz.append("APC fuera de servicio al detenerse")
            if dur >= 180 and not raiz:
                raiz.append("detención larga (≥ 3 h): mantenimiento o parada programada")
            txt = (f"{L} detenido desde {_txt_min(ini)} ({dur} min): "
                   + (", ".join(raiz) if raiz else "sin señal de causa en el DCS ni en el circuito; revisar el registro de eventos"))
            res.append({"mineral": None, "fases": [], "linea": L, "ini": f"{ini:%Y-%m-%d %H:%M}", "fin": f"{fin:%Y-%m-%d %H:%M}", "min": dur,
                        "abierto": bool(fin >= F.index[-1] - pd.Timedelta("1min")), "antes": None if pd.isna(antes) else round(antes),
                        "minimo": round(float(E.tph.min())) if len(E) else 0, "caida": None if pd.isna(antes) else round(antes - float(E.tph.min())),
                        "perdida_t": round(perd), "disparo": ["parada"], "sostiene": [], "raiz": raiz, "texto": txt, "tipo": "parada"})
    return res
def episodios(B: dict, umbral=150, min_dur=5) -> list:
    C = B["C"]; res = _paradas(B)
    for L in LIN:
        F = B[L]; tph = F.tph
        base = tph.rolling(10, min_periods=5).median().rolling(60, min_periods=20).max().shift(1)
        caida = (base - tph)
        m = (caida >= umbral) & (tph > 500)
        grp = (m != m.shift()).cumsum()
        usados = pd.Timestamp.min
        for _, g in m[m].groupby(grp[m]):
            if len(g) < min_dur or g.index[0] <= usados:
                continue
            t_hit = g.index[0]
            w = caida.loc[t_hit - pd.Timedelta("20min"):t_hit]
            ini = w[w < 80].index[-1] if (w < 80).any() else w.index[0]
            antes = float(base.loc[ini]) if pd.notna(base.loc[ini]) else float(tph.loc[ini - pd.Timedelta("30min"):ini].median())
            if pd.notna(F.lim.loc[ini]):
                antes = min(antes, float(F.lim.loc[ini]) + 10)
            post = tph.loc[ini:]
            rec = (antes - post).rolling(10).max() <= 60
            fin = rec[rec].index[0] if rec.any() else post.index[-1]
            fin = min(fin, ini + pd.Timedelta("6h"))
            usados = fin
            E = F.loc[ini:fin]; CC = C.loc[ini:fin]
            win = F.loc[ini - pd.Timedelta("10min"):ini + pd.Timedelta("5min")]
            onset = {}
            for k in FLAGS:
                z = win[k]
                if z.any():
                    onset[k] = z[z == 1].index[0]
            lw = F.lim.loc[ini - pd.Timedelta("10min"):ini + pd.Timedelta("10min")]
            if len(lw) and (lw.max() - lw.min()) >= 50 and lw.iloc[-1] < lw.iloc[0]:
                onset["operador"] = lw.diff().idxmin()
            if win.apc_fuera.any():
                onset["apc_fuera"] = win.apc_fuera[win.apc_fuera == 1].index[0]
            if (E.tph < 500).any():
                onset["corte"] = E.tph[E.tph < 500].index[0]
                if E.corte_dcs.any():
                    onset["corte_dcs"] = onset.pop("corte")
            sob = (F.sobrecarga.loc[ini - pd.Timedelta("45min"):fin] > 0).astype(int)
            if sob.any():
                onset["sobrecarga"] = sob[sob == 1].index[0]
            if C.silo.loc[ini - pd.Timedelta("10min"):ini + pd.Timedelta("5min")].any() and ("optimizador" in onset or "pebbles" in onset):
                zs = C.silo.loc[ini - pd.Timedelta("10min"):ini + pd.Timedelta("5min")]
                onset.setdefault("silo", zs[zs == 1].index[0])
            orden = ["sobrecarga", "corte_dcs", "corte", "operador", "apc_fuera", "peso", "pebbles", "potencia", "optimizador", "silo", "limite"]
            disp = sorted(onset, key=lambda k: (onset[k], orden.index(k) if k in orden else 99))
            disp = [k for k in disp if k != "limite"] or disp
            seg = E.iloc[len(E) // 2:]
            frac = {k: float(seg[k].mean()) for k in FLAGS if k != "limite"}
            sost = [k for k, v in sorted(frac.items(), key=lambda kv: -kv[1]) if v >= 0.3]
            silo_frac = float(CC.silo.mean())
            raiz = []
            if "sobrecarga" in onset or "corte_dcs" in onset:
                a0 = (onset.get("sobrecarga") or ini) - pd.Timedelta("60min")
                b0 = onset.get("corte_dcs") or onset.get("sobrecarga") or ini
                P = F.loc[a0:b0]
                if len(P) > 10:
                    d_rpm = P.rpm.iloc[-5:].mean() - P.rpm.iloc[:10].mean()
                    kwt0 = (P.k_pv * 1000 / P.peso_v).iloc[:10].mean(); kwt1 = (P.k_pv * 1000 / P.peso_v).iloc[-5:].mean()
                    d_fin = P.fin_g.iloc[-15:].mean() - P.fin_g.iloc[:15].mean()
                    firma = (pd.notna(d_rpm) and d_rpm <= 0.02) and (kwt0 and pd.notna(kwt1) and kwt1 / kwt0 - 1 <= -0.05)
                    if firma: raiz.append("sobrecarga del molino: " + ", ".join(x for x in (
                        f"velocidad {d_rpm:+.2f} rpm" if pd.notna(d_rpm) else "",
                        f"potencia por tonelada {100 * (kwt1 / kwt0 - 1):+.0f} %" if kwt0 and pd.notna(kwt1) else "",
                        f"finos {d_fin:+.1f} %" if pd.notna(d_fin) else "") if x))
                    elif "sobrecarga" in onset and "corte_dcs" not in onset:
                        onset.pop("sobrecarga", None); disp = [k for k in disp if k != "sobrecarga"]
                if "corte_dcs" in onset:
                    tc = onset["corte_dcs"]
                    pw = F.peso_v.loc[tc - pd.Timedelta("10min"):tc]; hh = float(F.peso_hh.loc[tc])
                    sobre = int((pw > hh).sum())
                    otra = B[[x for x in LIN if x != L][0]].tph.loc[tc - pd.Timedelta("3min"):tc + pd.Timedelta("3min")]
                    if sobre >= 3:
                        raiz.append(f"el DCS cortó la alimentación por peso: {sobre} min sobre {hh:,.0f} t (máx {pw.max():,.0f} t), retención del procedimiento y alimentadores con LASTSTOP 11")
                    elif (otra < 500).any():
                        raiz.append("corte simultáneo en ambas líneas: causa común (circuito de pebbles o aguas arriba), no el peso de esta línea")
                    else:
                        raiz.append(f"corte del DCS sin peso sobre el límite (máx {pw.max() - hh:+,.0f} t vs {hh:,.0f}): revisar el código de paro de los alimentadores")
                if "sobrecarga" in onset:
                    tc = onset.get("corte_dcs") or onset.get("corte")
                    if tc is not None:
                        raiz.append(f"la alerta de sobrecarga avisó {int((tc - onset['sobrecarga']).total_seconds() / 60)} min antes del corte")
            circ = float(((E.pebbles == 1) | (E.optimizador == 1)).mean())
            if raiz:
                pass
            elif silo_frac >= 0.5 and circ >= 0.2:
                raiz.append(f"silo {CC.hopper.min():.0f}–{CC.hopper.max():.0f} %")
                for i in (1, 2):
                    if CC[f"cr{i}_vacio"].mean() >= 0.5:
                        raiz.append(f"CR-00{i} en vacío ({CC[f'cr{i}_kw'].median():,.0f} kW)")
                    elif CC[f"cr{i}_parada"].mean() >= 0.5:
                        raiz.append(f"CR-00{i} detenida")
                if float(E.peso.mean()) >= 0.3:
                    raiz.append("peso sobre el límite del APC")
            elif disp and disp[0] == "peso":
                raiz.append("carga del molino (peso sobre el límite del APC)")
            elif disp and disp[0] == "operador":
                raiz.append("decisión del operador")
            elif disp and disp[0] == "optimizador":
                hmx = CC.hopper.max()
                raiz.append("el optimizador de planta bajó el objetivo de TPH"
                            + (f" (hopper de pebbles hasta {hmx:.0f} %: protege el circuito de pebbles)" if pd.notna(hmx) and hmx >= 75 else ""))
            min_info = None
            P0 = F.loc[ini - pd.Timedelta("4h"):ini - pd.Timedelta("2h")]; P1 = F.loc[E.index]
            usa_cam = P1.m_ucs.notna().mean() > 0.5 and P0.m_ucs.notna().mean() > 0.5
            if usa_cam:
                a0 = {"axb": P0.m_axb.mean(), "bwi": P0.m_bwi.mean(), "ucs": P0.m_ucs.mean()}
                a1 = {"axb": P1.m_axb.mean(), "bwi": P1.m_bwi.mean(), "ucs": P1.m_ucs.quantile(0.75)}
                h0, h1 = 100 * P0.m_hip.mean(), 100 * P1.m_hip.mean()
            else:
                a0 = {"axb": C.axb.loc[P0.index].mean(), "bwi": C.bwi.loc[P0.index].mean()}
                a1 = {"axb": CC.axb.mean(), "bwi": CC.bwi.mean()}
                h0 = h1 = None
            ef = efecto_mineral(L, a0, a1)
            limita = ("peso" in disp[:2] or any(k in sost for k in ("peso", "pebbles", "potencia")))
            if ef and limita and (ef["tph"]["total"] <= -1.5 or ef["ce"]["total"] >= 3.0):
                t_h = ef["tph"]["total"] / 100 * antes
                partes = []
                if "ucs" in ef["ce"]:
                    partes.append(f"UCS {a0['ucs']:.0f} → {a1['ucs']:.0f} MPa ({ef['ce']['ucs']:+.1f} % CE)")
                if h0 is not None and h1 - h0 >= 5:
                    partes.append(f"hipógeno {h0:.0f} → {h1:.0f} %")
                if "bwi" in ef["ce"] and abs(ef["ce"]["bwi"]) >= 0.5:
                    partes.append(f"BWI {a0['bwi']:.1f} → {a1['bwi']:.1f} kWh/t ({ef['ce']['bwi']:+.1f} % CE)")
                if "axb" in ef["ce"] and abs(ef["ce"]["axb"]) >= 0.5:
                    partes.append(f"Axb {a0['axb']:.1f} → {a1['axb']:.1f} ({ef['ce']['axb']:+.1f} % CE)"
                                  + (" — tercil duro" if a1["axb"] <= AXB_DURO else ""))
                raiz.insert(0, "mineral más competente: " + ", ".join(partes)
                            + f"; según el efecto estimado del mineral: CE {ef['ce']['total']:+.1f} %, TPH {t_h:+,.0f} t/h de los −{antes - E.tph.quantile(0.1):,.0f} t/h")
                min_info = {"fuente": "camiones" if usa_cam else "AMPS", "antes": {k: None if pd.isna(v) else round(float(v), 1) for k, v in a0.items()},
                            "durante": {k: None if pd.isna(v) else round(float(v), 1) for k, v in a1.items()},
                            "hip_antes": None if h0 is None else round(h0), "hip_durante": None if h1 is None else round(h1),
                            "efecto_ce_pct": round(ef["ce"]["total"], 1), "efecto_tph": round(t_h)}
            rh = (P1.rpm >= P1.rpm_hi - 0.05).mean() if P1.rpm_hi.notna().any() else 0
            if rh >= 0.8 and limita:
                raiz.append(f"velocidad en el máximo ({P1.rpm_hi.median():.1f} rpm) el {100 * rh:.0f} % del tiempo: sin margen para compensar el mineral")
            perd = float(((antes - E.tph).clip(lower=0)).sum() / 60)
            d0 = disp[0] if disp else None
            det = ""
            if d0 == "peso":
                e15 = E.iloc[:15]; exc = (e15.peso_v - e15.peso_hi).max()
                det = f" ({exc:+,.0f} t sobre el límite APC {E.peso_hi.median():,.0f} t)" if pd.notna(exc) else ""
            dur = int((fin - ini).total_seconds() / 60)
            abierto = fin >= F.index[-1] - pd.Timedelta("1min")
            p10 = float(E.tph.quantile(0.1))
            txt = (f"{L} −{antes - p10:,.0f} t/h desde {_txt_min(ini)} ({dur} min{', sigue' if abierto else ''}): "
                   f"disparó {NOM.get(d0, '—')}{det}"
                   + (f"; lo sostiene {', '.join(NOM[k] for k in sost[:2])}" if sost else "")
                   + (f"; raíz: {', '.join(raiz)}" if raiz else ""))
            fases = _fases(E, CC)
            res.append({"mineral": min_info, "fases": fases, "linea": L, "ini": f"{ini:%Y-%m-%d %H:%M}", "fin": f"{fin:%Y-%m-%d %H:%M}", "min": dur, "abierto": bool(abierto),
                        "antes": round(antes), "minimo": round(p10), "caida": round(antes - p10),
                        "perdida_t": round(perd), "disparo": disp[:3], "sostiene": sost[:3], "raiz": raiz, "texto": txt})
    return sorted(res, key=lambda e: e["ini"])
def _l(z, d=0):
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), d) for v in z]
def calcular(spy, ahora=None, horas=6) -> dict:
    X = leer(spy, ahora, horas)
    B = clasificar(X)
    ep = episodios(B)
    C = B["C"]
    out = {"ts": f"{X.index[-1]:%Y-%m-%d %H:%M}", "t": [f"{t:%H:%M}" for t in X.index], "hopper": _l(C.hopper, 1),
           "cr_kw": {"CR-001": _l(C.cr1_kw), "CR-002": _l(C.cr2_kw)}, "silo_zona": SILO_ZONA, "silo_apc": SILO_APC,
           "lineas": {}, "episodios": ep}
    for L in LIN:
        F = B[L]
        act = [k for k in FLAGS if F[k].iloc[-1] == 1]
        u = F.iloc[-1]
        al = None
        if u.sobrecarga >= 1:
            al = {"nivel": "alerta" if u.sobrecarga == 2 else "aviso", "confianza": "media" if L == "SAG1" else "baja","eta_min": None if pd.isna(u.eta_hh) else round(float(u.eta_hh)), "peso": round(float(u.peso_v), 1),
                  "peso_hh": round(float(u.peso_hh)), "peso_hi_apc": None if pd.isna(u.peso_hi) else round(float(u.peso_hi), 1),
                  "dw_t_min": round(float(u.dw), 2), "dk_mw_15": round(float(u.dk), 2), "dr_rpm_15": round(float(u.dr), 2),
                  "rpm": round(float(u.rpm), 2), "rpm_hi": None if pd.isna(u.rpm_hi) else round(float(u.rpm_hi), 2)}
        out["lineas"][L] = {"tph": _l(F.tph), "lim": _l(F.lim), "opt": _l(F.opt), "sp": _l(F.sp),
                            "flags": {k: [int(v) for v in F[k]] for k in FLAGS + ("apc_fuera",)},
                            "peso": _l(F.peso_v, 1), "peso_hi": _l(F.peso_hi, 1), "peb": _l(F.peb_v), "peb_lim": _l(F.peb_lim),
                            "activas": act, "alerta_sobrecarga": al,
                            "flags_extra": {"sobrecarga": [int(v) for v in F.sobrecarga], "corte_dcs": [int(v) for v in F.corte_dcs]},
                            "n_fe": None if pd.isna(u.n_fe) else int(u.n_fe), "n_fe_serie": _l(F.n_fe),
                            "peso_hh": None if pd.isna(u.peso_hh) else round(float(u.peso_hh)),
                            "peso_hi_dcs": None if pd.isna(u.peso_hi_dcs) else round(float(u.peso_hi_dcs))}
    for L in LIN:
        F = B[L]; u = F.iloc[-1]; h = F.loc[F.index[-1] - pd.Timedelta("2h"):]
        u2 = h.m_ucs.dropna()
        out["lineas"][L]["mineral"] = {
            "ucs": None if pd.isna(u.m_ucs) else round(float(u.m_ucs), 1),
            "ucs_2h": None if len(u2) < 30 else round(float(u2.iloc[-1] - u2.iloc[0]), 1),
            "axb": None if pd.isna(u.m_axb) else round(float(u.m_axb), 1),
            "bwi": None if pd.isna(u.m_bwi) else round(float(u.m_bwi), 2),
            "hip_pct": None if pd.isna(u.m_ucs) else round(100 * float(u.m_hip)),
            "hya_pct": None if pd.isna(u.m_hya) else round(100 * float(u.m_hya)),
            "rpm_margen": None if pd.isna(u.rpm_hi) or pd.isna(u.rpm) else round(float(u.rpm_hi - u.rpm), 2)}
    out["flags_silo"] = [int(v) for v in C.silo]
    ab = [e for e in ep if e["abierto"]]
    out["ahora"] = [e["texto"] for e in ab] or ["Sin caída de TPH en curso"]
    return out