from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/eventos.py'
import numpy as np
import pandas as pd
TZ = "America/Lima"
A1, A2 = "QVC.MOLIENDA.APC-3140-WIC-118C.PROFIT_", "QVC.MOLIENDA.APC-3140-WIC-318C.PROFIT_"
TAGS = {
    "hopper": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE", "faja": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE",
    "retorno": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
    "cr1_kw": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "cr2_kw": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
    "taza1": "PCS.P.CPE_CHANCADORAS.3220LIT505.PV.PV_OUT.VALUE", "taza2": "PCS.P.CPE_CHANCADORAS.3220LIT705.PV.PV_OUT.VALUE",
    "tph1": "PCS.P.ML1_ALIMENTACION.3140WIT118.PV.PV_OUT.VALUE", "tph2": "PCS.P.ML2_ALIMENTACION.3140WIT318.PV.PV_OUT.VALUE",
    "peso1": "PCS.P.ML1_SM.3210WI200.PV.PV_OUT.VALUE", "peso2": "PCS.P.ML2_SM.3210WI363.PV.PV_OUT.VALUE",
    "peb1": A1 + "3220WI018_1.PV.PV", "peb2": A2 + "3220WI018_2.PV.PV",
    "modo1": "QVC.MOLIENDA.APC-3140-WIC-118C.PROFIT_CTRL-MODE", "modo2": "QVC.MOLIENDA.APC-3140-WIC-318C.PROFIT_CTRL-MODE",
    "sp1": A1 + "3140WIC118.SP.PV", "sp2": A2 + "3140WIC318.SP.PV",
    "lin1": A1 + "3140WIC118.SP.LINEAR-COEFF", "lin2": A2 + "3140WIC318.SP.LINEAR-COEFF",
    "tg1": "PCS.P.ML1_ALIMENTACION.3140WIC118A.MVC_MV.SP_TGOUT.VALUE", "tg2": "PCS.P.ML2_ALIMENTACION.3140WIC318A.MVC_MV.SP_TGOUT.VALUE",
    "pslot1": A1 + "3220WI018_1.PV.HIGH-LIMIT-SLOT", "pslot2": A2 + "3220WI018_2.PV.HIGH-LIMIT-SLOT",
    "wslot1": A1 + "3210WI200.PV.HIGH-LIMIT-SLOT", "wslot2": A2 + "3210WI363.PV.HIGH-LIMIT-SLOT",
    "rpmhi1": A1 + "3210HIC200.OP.HIGH-LIMIT", "rpmhi2": A2 + "3210HIC300.OP.HIGH-LIMIT",
    "hop_hi": "PCS.P.CPE_CHANCADORAS.3220LIT045.MVC_CV.PV_HICTRLOUT.VALUE",
}
CONTROL = {
    "pslot1": ("límite de pebbles", "SAG1", 5), "pslot2": ("límite de pebbles", "SAG2", 5),
    "lin1": ("maximización del TPH (coef. lineal)", "SAG1", 0.5), "lin2": ("maximización del TPH (coef. lineal)", "SAG2", 0.5),
    "tg1": ("target de TPH del DCS", "SAG1", 5), "tg2": ("target de TPH del DCS", "SAG2", 5),
    "modo1": ("modo del APC", "SAG1", 0.5), "modo2": ("modo del APC", "SAG2", 0.5),
    "wslot1": ("límite de peso del APC", "SAG1", 2), "wslot2": ("límite de peso del APC", "SAG2", 2),
    "rpmhi1": ("límite de velocidad", "SAG1", 0.05), "rpmhi2": ("límite de velocidad", "SAG2", 0.05),
    "hop_hi": ("límite alto del hopper", "planta", 0.5),
}
CR_CARGA, CR_VACIO, CR_PARADA = 450.0, 300.0, 150.0
_Q = {}
def senales(spy, ini, fin, trozo_dias=7):
    if "q" not in _Q:
        q = spy.search(pd.DataFrame({"Name": list(TAGS.values())}), quiet=True, all_properties=False)
        _Q["q"] = q[q.Name.isin(TAGS.values())].assign(_p=lambda d: d["Datasource Name"] != "QVC-PHD-MES").sort_values(["_p", "Datasource Name"]).drop_duplicates("Name").drop(columns="_p").reset_index(drop=True)
    loc = lambda t: (pd.Timestamp(t).tz_localize(TZ) if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t))
    ini, fin = loc(ini), loc(fin)
    partes, t = [], ini
    while t < fin:
        t2 = min(fin, t + pd.Timedelta(days=trozo_dias))
        P = spy.pull(_Q["q"], start=t, end=t2, grid="1min", header="Name", quiet=True)
        partes.append(P)
        t = t2
    D = pd.concat(partes)
    D = D[~D.index.duplicated()].apply(pd.to_numeric, errors="coerce").rename(columns={v: k for k, v in TAGS.items()})
    D.index = D.index.tz_convert(TZ).tz_localize(None)
    ctl = [c for c in CONTROL if c in D] + [c for c in ("sp1", "sp2") if c in D]
    D[ctl] = D[ctl].ffill()
    return D
def acciones(D, ini=None, fin=None):
    X = D.loc[ini:fin] if (ini is not None or fin is not None) else D
    out = []
    for c, (qué, L, thr) in CONTROL.items():
        if c not in X:
            continue
        s = X[c].dropna()
        if len(s) < 2:
            continue
        d = s.diff().abs() > thr
        for t in s.index[d]:
            i = s.index.get_loc(t)
            out.append({"t": t, "linea": L, "accion": qué, "de": float(s.iloc[i - 1]), "a": float(s.iloc[i])})
    return pd.DataFrame(out).sort_values("t").reset_index(drop=True) if out else pd.DataFrame(columns=["t", "linea", "accion", "de", "a"])
def episodios(D, min_dur=8, sep=20):
    eps = []
    for n, c in (("CR001", "cr1_kw"), ("CR002", "cr2_kw")):
        if c not in D:
            continue
        k = D[c]
        baja = (k < CR_PARADA).astype(int)
        grp = (baja.diff() != 0).cumsum()
        for _, g in baja.groupby(grp):
            if g.iloc[0] != 1 or len(g) < min_dur:
                continue
            t0, t1 = g.index[0], g.index[-1]
            antes = k.loc[t0 - pd.Timedelta("15min"):t0 - pd.Timedelta("1min")]
            if len(antes) and antes.max() > CR_CARGA:
                eps.append({"cr": n, "ini": t0, "fin": t1, "min": len(g)})
    E = pd.DataFrame(eps).sort_values("ini").reset_index(drop=True) if eps else pd.DataFrame(columns=["cr", "ini", "fin", "min"])
    if len(E) > 1:
        keep, last = [], None
        for r in E.itertuples():
            if last is not None and r.cr == last["cr"] and (r.ini - last["fin"]).total_seconds() / 60 <= sep:
                last["fin"] = r.fin; last["min"] = int((last["fin"] - last["ini"]).total_seconds() / 60) + 1
            else:
                if last is not None:
                    keep.append(last)
                last = r._asdict(); last.pop("Index", None)
        keep.append(last)
        E = pd.DataFrame(keep)
    return E
def resumir(D, ep, antes_min=30, despues_min=120):
    t0, t1 = pd.Timestamp(ep["ini"]), pd.Timestamp(ep["fin"])
    W = D.loc[t0 - pd.Timedelta(minutes=antes_min): t1 + pd.Timedelta(minutes=despues_min)]
    base = D.loc[t0 - pd.Timedelta(minutes=antes_min): t0 - pd.Timedelta("1min")]
    otra = "cr1_kw" if ep["cr"] == "CR002" else "cr2_kw"
    dur = W.loc[t0:t1]
    r = {"cr": ep["cr"], "ini": str(t0)[:16], "min_parada": int(ep["min"])}
    r["otra_cargada_pct"] = round(100 * float((dur[otra] > CR_CARGA).mean()), 0) if otra in dur else None
    r["hopper_max"] = round(float(W["hopper"].max()), 1) if "hopper" in W else None
    r["hopper_ini"] = round(float(base["hopper"].mean()), 1) if len(base) else None
    byp = (W["retorno"] > 600) & (W["cr1_kw"] < CR_VACIO) & (W["cr2_kw"] < CR_VACIO)
    r["bypass_min"] = int(byp.sum())
    for n in ("1", "2"):
        L = f"SAG{n}"
        r[f"peso_sube_{L}"] = round(float(W[f"peso{n}"].max() - base[f"peso{n}"].mean()), 0) if len(base) else None
        tb = base[f"tph{n}"].mean() if len(base) else np.nan
        perd = (tb - W.loc[t0:][f"tph{n}"]).clip(lower=0).sum() / 60 if np.isfinite(tb) else np.nan
        r[f"perdida_t_{L}"] = round(float(perd), 0) if np.isfinite(perd) else None
        r[f"tph_min_{L}"] = round(float(W.loc[t0:][f"tph{n}"].min()), 0)
    A = acciones(D, t0 - pd.Timedelta(minutes=antes_min), t1 + pd.Timedelta(minutes=despues_min))
    if len(A):
        A["min_desde_inicio"] = ((A.t - t0).dt.total_seconds() / 60).round(0).astype(int)
    r["acciones"] = A
    for n in ("1", "2"):
        L = f"SAG{n}"
        s = W[f"pslot{n}"]
        nominal = base[f"pslot{n}"].median() if len(base) else s.iloc[0]
        red = s < nominal - 50
        if red.any():
            ti = red.idxmax(); vuelta = s.loc[ti:][s.loc[ti:] >= nominal - 50]
            r[f"peb_reducido_{L}"] = {"a": float(s.loc[ti]), "min_desde_inicio": int((ti - t0).total_seconds() / 60),
                                      "vuelve_min_desde_fin_parada": (int((vuelta.index[0] - t1).total_seconds() / 60) if len(vuelta) else None)}
    for n in ("1", "2"):
        L = f"SAG{n}"
        r[f"sin_max_min_{L}"] = int((W[f"lin{n}"].abs() < 0.5).sum()) if f"lin{n}" in W else None
        m = (W.loc[t1:][f"modo{n}"].round() != 1) if f"modo{n}" in W else pd.Series(dtype=bool)
        r[f"apc_fuera_recup_{L}"] = int((m & ~m.shift(fill_value=False)).sum()) if len(m) else None
    return r
TIPOS = ["parada chancadora", "recirculación sin chancar", "corte de alimentación", "corte de alimentación (ambas líneas)",
         "peso sobre límite DCS", "hopper alto (≥ 88 %)", "APC fuera prolongado", "maximización apagada prolongada",
         "límite de pebbles reducido"]
def _tramos(mask, min_len, tipo, linea="planta"):
    m = mask.fillna(False).astype(int)
    g = (m.diff() != 0).cumsum()
    out = []
    for _, s in m.groupby(g):
        if s.iloc[0] == 1 and len(s) >= min_len:
            out.append({"tipo": tipo, "linea": linea, "ini": s.index[0], "fin": s.index[-1], "min": len(s)})
    return out
def catalogo(X):
    oper = {n: (X[f"tph{n}"].rolling(30, min_periods=20).mean().shift(1) > 2500) for n in "12"}
    ev = []
    E = episodios(X)
    E = E[E["min"] <= 360]
    for r in E.itertuples():
        ev.append({"tipo": "parada chancadora", "linea": r.cr, "ini": r.ini, "fin": r.fin, "min": r.min})
    ev += _tramos((X.retorno > 600) & (X.cr1_kw < CR_VACIO) & (X.cr2_kw < CR_VACIO), 5, "recirculación sin chancar")
    for n in "12":
        L = "SAG" + n
        ev += _tramos((X[f"tph{n}"] < 1000) & oper[n], 5, "corte de alimentación", L)
        ev += _tramos((X[f"peso{n}"] > X[f"wslot{n}"]) & (X[f"tph{n}"] > 1500), 3, "peso sobre límite DCS", L)
        ev += _tramos((X[f"modo{n}"].round() != 1) & (X[f"tph{n}"] > 2500), 30, "APC fuera prolongado", L)
        ev += _tramos((X[f"lin{n}"].abs() < 0.5) & (X[f"modo{n}"].round() == 1) & (X[f"tph{n}"] > 2500), 30, "maximización apagada prolongada", L)
        ev += _tramos(X[f"pslot{n}"] < 650, 5, "límite de pebbles reducido", L)
    ev += _tramos(X.hopper >= 88, 3, "hopper alto (≥ 88 %)")
    C = pd.DataFrame(ev).sort_values("ini").reset_index(drop=True)
    c = C[C.tipo == "corte de alimentación"]
    s2 = c[c.linea == "SAG2"].ini
    amb = [t for t in c[c.linea == "SAG1"].ini if ((s2 - t).abs() <= pd.Timedelta("3min")).any()]
    C.loc[(C.tipo == "corte de alimentación") & C.ini.isin(amb) & (C.linea == "SAG1"), "tipo"] = "corte de alimentación (ambas líneas)"
    def perdida(t0, t1):
        B = X.loc[t0 - pd.Timedelta("30min"): t0 - pd.Timedelta("1min")]
        W = X.loc[t0: min(t1 + pd.Timedelta("60min"), t0 + pd.Timedelta("4h"))]
        return sum(float((B[f"tph{n}"].mean() - W[f"tph{n}"]).clip(lower=0).sum() / 60) for n in "12") if len(B) else np.nan
    C["perdida_t"] = [perdida(a, b) for a, b in zip(C.ini, C.fin)]
    C["antecede"] = [", ".join(sorted(set(C[(C.ini < t) & (C.ini >= t - pd.Timedelta("30min"))].tipo))) for t in C.ini]
    return C
def respuestas(X, C):
    A = acciones(X)
    if not len(A):
        return {}
    modo = {"SAG1": X.modo1.round(), "SAG2": X.modo2.round()}
    A["apc_on"] = [(modo[l].asof(t) == 1) if l in modo else True for l, t in zip(A.linea, A.t)]
    A = A[~((A.accion == "target de TPH del DCS") & (~A.apc_on))].copy()
    nom = {("modo del APC", True): "desconectar APC", ("modo del APC", False): "conectar APC",
           ("maximización del TPH (coef. lineal)", True): "activar maximización", ("maximización del TPH (coef. lineal)", False): "apagar maximización"}
    A["acc"] = [nom.get((a, b > d), f"{a} {'↑' if b > d else '↓'}") for a, b, d in zip(A.accion, A.a, A.de)]
    out = {}
    for tipo, grp in C.groupby("tipo"):
        cnt, dly = {}, {}
        for r in grp.itertuples():
            m = (A.t >= r.ini - pd.Timedelta("2min")) & (A.t <= r.fin + pd.Timedelta("30min"))
            if r.linea in ("SAG1", "SAG2"):
                m &= A.linea.isin([r.linea, "planta"])
            for k, s in A[m].groupby("acc"):
                cnt[k] = cnt.get(k, 0) + 1
                dly.setdefault(k, []).append((s.t.iloc[0] - r.ini).total_seconds() / 60)
        out[tipo] = [{"accion": k, "pct_eventos": round(100 * v / len(grp)), "min_desde_inicio_p50": round(float(np.median(dly[k])))}
                     for k, v in sorted(cnt.items(), key=lambda x: -x[1])[:5]]
    return out
def recirculacion(X):
    rows = []
    for r in _tramos((X.retorno > 600) & (X.cr1_kw < CR_VACIO) & (X.cr2_kw < CR_VACIO), 5, "rec"):
        W = X.loc[r["ini"]:r["fin"]]
        B = X.loc[r["ini"] - pd.Timedelta("30min"): r["ini"] - pd.Timedelta("1min")]
        if len(B) < 20 or B.tph1.mean() < 2500 or B.tph2.mean() < 2500:
            continue
        d = {"min": r["min"]}
        for n in "12":
            t = np.arange(len(W)); ok = W[f"peso{n}"].notna()
            d[f"t_min_SAG{n}"] = float(np.polyfit(t[ok], W[f"peso{n}"][ok], 1)[0]) if ok.sum() > 4 else np.nan
        rows.append(d)
    Q = pd.DataFrame(rows)
    if not len(Q):
        return {}
    return {"n": int(len(Q)), "dur_min_p50": float(Q["min"].median()), "dur_min_p90": float(Q["min"].quantile(.9)),
            "peso_t_min_p50": {L: round(float(Q[f"t_min_{L}"].median()), 2) for L in ("SAG1", "SAG2")},
            "peso_t_min_p75": {L: round(float(Q[f"t_min_{L}"].quantile(.75)), 2) for L in ("SAG1", "SAG2")}}
def aprender(spy, dias=120, archivo=None, X=None):
    import json
    from pathlib import Path
    fin = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("h")
    if X is None:
        X = senales(spy, fin - pd.Timedelta(days=dias), fin, trozo_dias=10)
    C = catalogo(X)
    sem = max((X.index.max() - X.index.min()).days / 7, 1)
    cat = {}
    for tipo, g in C.groupby("tipo"):
        cat[tipo] = {"n": int(len(g)), "por_semana": round(len(g) / sem, 1), "dur_min_p50": float(g["min"].median()),
                     "dur_min_p90": float(g["min"].quantile(.9)), "perdida_t_p50": round(float(g.perdida_t.median()), 0)}
    cad = C[C.antecede != ""].groupby(["antecede", "tipo"]).size().sort_values(ascending=False).head(12)
    R = []
    E = episodios(X)
    for _, ep in E[E["min"] <= 360].iterrows():
        try:
            r = resumir(X, ep)
            r.pop("acciones", None)
            base = X.loc[pd.Timestamp(ep["ini"]) - pd.Timedelta("30min"): pd.Timestamp(ep["ini"]) - pd.Timedelta("1min")]
            if base.tph1.mean() > 2800 and base.tph2.mean() > 2800 and ((r["hopper_max"] or 0) >= 85 or r["bypass_min"] >= 5):
                R.append(r)
        except Exception:
            pass
    R = pd.DataFrame(R)
    f = Path(archivo) if archivo else Path(__file__).resolve().with_name("reglas_aprendidas.json")
    try:
        prev = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        prev = {}
    if len(R):
        R["perdida_t"] = R.perdida_t_SAG1.fillna(0) + R.perdida_t_SAG2.fillna(0)
        otra = R.otra_cargada_pct >= 60
        prev.update({"n_contingencias": int(len(R)), "por_semana": round(len(R) / sem, 1),
                     "parada_min_p50": float(R.min_parada.median()), "perdida_t_p50": float(R.perdida_t.median()),
                     "R1_otra_toma_carga_pct": round(100 * otra.mean()),
                     "R1_perdida_p50_si": float(R[otra].perdida_t.median()) if otra.any() else None,
                     "R1_perdida_p50_no": float(R[~otra].perdida_t.median()) if (~otra).any() else None,
                     "R2_bypass_pct": round(100 * (R.bypass_min >= 5).mean()), "R2_bypass_min_p50": float(R.bypass_min.median()),
                     "R3_peso_sube_t_p50": {"SAG1": float(R.peso_sube_SAG1.median()), "SAG2": float(R.peso_sube_SAG2.median())},
                     "R5_sin_max_pct": round(100 * (R.sin_max_min_SAG1.fillna(0) > 0).mean())})
    prev.update({"fuente": f"historia {X.index.min():%d-%b} – {X.index.max():%d-%b-%Y} (aprendizaje automático)",
                 "aprendido": str(fin), "catalogo": cat, "respuestas_sala": respuestas(X, C),
                 "cadenas": [{"antecede": a, "tipo": t, "n": int(v)} for (a, t), v in cad.items()],
                 "recirculacion": recirculacion(X)})
    f.write_text(json.dumps(prev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return prev