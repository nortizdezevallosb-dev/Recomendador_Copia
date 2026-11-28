from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/datos_seeq.py'
import math
from pathlib import Path
import pandas as pd
TZ = "America/Lima"
LINEAS = ("SAG1", "SAG2")
SEN = {"potencia": ("IOC.POT.{L}.REAL_KW", "IOC.POT.{L}.ESPERADO_KW", "IOC.POT.{L}.BANDA_INF_KW", "IOC.POT.{L}.BANDA_SUP_KW"),
       "ce": ("CE_{L}_CE_obs", "CE_{L}_CE_esperado", "CE_{L}_p5", "CE_{L}_p95"),
       "pebbles": ("IOC.PEB.{L}.REAL_TH", "IOC.PEB.{L}.ESPERADO_TH", "IOC.PEB.{L}.BANDA_INF_TH", "IOC.PEB.{L}.BANDA_SUP_TH")}
CACHE_ITEMS = Path(__file__).resolve().parents[1] / "estado_molino" / "estado" / "items_seeq.parquet"
def _buscar(spy, nombres, datasource):
    nombres = sorted(set(nombres))
    c = pd.read_parquet(CACHE_ITEMS) if CACHE_ITEMS.exists() else pd.DataFrame(columns=["ID", "Name", "Type", "Datasource Name"])
    hay = c[c["Name"].isin(nombres) & (c["Datasource Name"] == datasource)]
    falt = [n for n in nombres if n not in set(hay["Name"])]
    if falt:
        r = spy.search([{"Name": "/^" + n.replace(".", r"\.") + "$/"} for n in falt], quiet=True)
        r = r[r["Datasource Name"] == datasource].drop_duplicates("Name")[["ID", "Name", "Type", "Datasource Name"]]
        c = pd.concat([c, r], ignore_index=True).drop_duplicates(["Name", "Datasource Name"])
        try:
            c.to_parquet(CACHE_ITEMS)
        except Exception:
            pass
        hay = c[c["Name"].isin(nombres) & (c["Datasource Name"] == datasource)]
    return hay.reset_index(drop=True)
_PEB = None
P = "PCS.P.CPE_ALIMENTACION.3220WIT018."
PEB_TAGS = {"pv": P + "PV.PV_OUT.VALUE", "hh": P + "PV.PV_LIM1.VALUE", "apc_hi": P + "MVC_CV.PV_HICTRLOUT.VALUE"}
LIM_PESO = {L: {k: f"PCS.P.{m}_SM.{w}.{s}" for k, s in
                (("hi", "MVC_CV.PV_HICTRLOUT.VALUE"), ("lo", "MVC_CV.PV_LOCTRLOUT.VALUE"), ("tg", "MVC_CV.PV_TGOUT.VALUE"),
                 ("hh", "PV.PV_LIM1.VALUE"), ("hiopt", "PV.PV_LIM5.VALUE"), ("loopt", "PV.PV_LIM6.VALUE"))}
            for L, m, w in (("SAG1", "ML1", "3210WI200"), ("SAG2", "ML2", "3210WI363"))}
APC_PEB = {L: {k: f"QVC.MOLIENDA.APC-3140-WIC-{w}C.PROFIT_3220WI018_{n}.PV.{s}" for k, s in
               (("pv", "PV"), ("slot", "HIGH-LIMIT-SLOT"), ("delta", "HIGH-LIMIT-DELTA"))}
           for L, w, n in (("SAG1", "118", "1"), ("SAG2", "318", "2"))}
CIRC = {
    "silo": ("Silo de pebbles (nivel)", "%", "PCS.P.CPE_CHANCADORAS.3220LIT045.", True),
    "ch1": ("Chancadora 1 (corriente)", "A", "PCS.P.CPE_CHANCADORAS.3220II510.", True),
    "ch2": ("Chancadora 2 (corriente)", "A", "PCS.P.CPE_CHANCADORAS.3220II520.", True),
    "har1": ("Harnero SAG1 (corriente)", "%", "PCS.P.ML1_DESCARGA.3210II070.", True),
    "har2": ("Harnero SAG2 (corriente)", "%", "PCS.P.ML2_DESCARGA.3210II170.", True),
    "ret1": ("Retorno a SAG1", "t/h", "PCS.P.CPE_RETORNO.3220WIT149.", False),
    "ret2": ("Retorno a SAG2", "t/h", "PCS.P.CPE_RETORNO.3220WIT178.", False),
}
CIRC_POT = {"ch1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "ch2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE"}
CH_EN_CARGA_KW = 450
MARGEN_PICO = 190
def _locales(dir_estado: Path, idx) -> pd.DataFrame:
    partes = []
    for n in ("potencia", "ce", "pebbles", "bolas"):
        f = Path(dir_estado) / f"{n}_local.parquet"
        if f.exists():
            partes.append(pd.read_parquet(f))
    if not partes:
        return pd.DataFrame(index=idx)
    d = pd.concat(partes, axis=1)
    return d.apply(pd.to_numeric, errors="coerce").resample("5min").mean().reindex(idx)
def _peb(spy, fin):
    global _PEB
    if _PEB is None:
        _PEB = _buscar(spy, PEB_TAGS.values(), "QVC-PHD-MES")
    es_pv = _PEB.Name == PEB_TAGS["pv"]
    d = pd.concat([spy.pull(_PEB[~es_pv], start=(fin - pd.Timedelta("30D")).tz_localize(TZ), end=(fin + pd.Timedelta("5min")).tz_localize(TZ),
                            grid=None, header="Name", quiet=True),
                   spy.pull(_PEB[es_pv], start=(fin - pd.Timedelta("20min")).tz_localize(TZ), end=(fin + pd.Timedelta("1min")).tz_localize(TZ),
                            grid="1min", header="Name", quiet=True)], axis=1)
    d.index = d.index.tz_convert(TZ).tz_localize(None)
    d = d.apply(pd.to_numeric, errors="coerce")
    inv = {v: k for k, v in PEB_TAGS.items()}
    d = d.rename(columns=inv)
    pv = d["pv"].dropna() if "pv" in d else pd.Series(dtype=float)
    pv15 = pv[pv.index > fin - pd.Timedelta("15min")]
    ult = lambda k: float(d[k].dropna().iloc[-1]) if k in d and d[k].notna().any() else None
    return {"pv15": float(pv15.mean()) if len(pv15) else None, "pv_max15": float(pv15.max()) if len(pv15) else None,
            "hh": ult("hh"), "apc_hi": ult("apc_hi"), "margen": MARGEN_PICO}
_LIM = None
def _limites(spy, idx):
    global _LIM
    nombres = {f"{L}.{k}": v for L, dd in LIM_PESO.items() for k, v in dd.items()}
    nombres.update({f"faja.{k}": v for k, v in PEB_TAGS.items()})
    if _LIM is None:
        _LIM = _buscar(spy, nombres.values(), "QVC-PHD-MES")
    fin = (idx[-1] + pd.Timedelta("5min")).tz_localize(TZ)
    es_pv = _LIM.Name == PEB_TAGS["pv"]
    d = spy.pull(_LIM[~es_pv], start=(idx[0] - pd.Timedelta("2h")).tz_localize(TZ), end=fin, grid=None, header="Name", quiet=True)
    vacios = _LIM[~es_pv & ~_LIM.Name.isin([c for c in d.columns if d[c].notna().any()])]
    if len(vacios):
        v = spy.pull(vacios, start=(idx[0] - pd.Timedelta("30D")).tz_localize(TZ), end=fin, grid=None, header="Name", quiet=True)
        d = pd.concat([d.drop(columns=[c for c in v.columns if c in d.columns]), v], axis=1)
    fc = CACHE_ITEMS.with_name("faja_pv_5min.parquet")
    viejo = pd.read_parquet(fc)["pv"] if fc.exists() else pd.Series(dtype=float)
    desde = max(idx[0], viejo.index.max() - pd.Timedelta("10min")) if len(viejo) else idx[-1] - pd.Timedelta("2h")
    p = spy.pull(_LIM[es_pv], start=desde.tz_localize(TZ), end=fin, grid="1min", header="Name", quiet=True)
    p.index = p.index.tz_convert(TZ).tz_localize(None)
    nuevo = pd.to_numeric(p.iloc[:, 0], errors="coerce").resample("5min").mean() if len(p.columns) else pd.Series(dtype=float)
    pv5 = pd.concat([viejo[viejo.index < desde], nuevo]).sort_index()
    pv5 = pv5[pv5.index >= idx[0] - pd.Timedelta("2h")]
    try:
        pv5.rename("pv").to_frame().to_parquet(fc)
    except Exception:
        pass
    d.index = d.index.tz_convert(TZ).tz_localize(None)
    d = d.apply(pd.to_numeric, errors="coerce").rename(columns={v: k for k, v in nombres.items()})
    out = {"faja.pv": pv5.reindex(idx)}
    for c in d.columns:
        s = d[c].dropna()
        out[c] = s.reindex(s.index.union(idx)).ffill().reindex(idx)
    return out
_CIR = None
def _circuito(spy, idx):
    global _CIR
    pv = {f"{k}.pv": p + "PV.PV_OUT.VALUE" for k, (_, _, p, _) in CIRC.items()}
    pv.update({f"{k}.kw": v for k, v in CIRC_POT.items()})
    lim = {f"{k}.hh": p + "PV.PV_LIM1.VALUE" for k, (_, _, p, _) in CIRC.items()}
    for k, (_, _, p, apc) in CIRC.items():
        if apc:
            lim[f"{k}.hi"], lim[f"{k}.lo"] = p + "MVC_CV.PV_HICTRLOUT.VALUE", p + "MVC_CV.PV_LOCTRLOUT.VALUE"
    nombres = {**pv, **lim}
    if _CIR is None:
        _CIR = _buscar(spy, nombres.values(), "QVC-PHD-MES")
    inv = {v: k for k, v in nombres.items()}
    fin = (idx[-1] + pd.Timedelta("5min")).tz_localize(TZ)
    fc = CACHE_ITEMS.with_name("circuito_5min.parquet")
    viejo = pd.read_parquet(fc) if fc.exists() else pd.DataFrame()
    desde = max(idx[0], viejo.index.max() - pd.Timedelta("10min")) if len(viejo) else idx[0]
    it = _CIR[_CIR.Name.isin(pv.values())]
    p = spy.pull(it, start=desde.tz_localize(TZ), end=fin, grid="5min", header="Name", quiet=True)
    p.index = p.index.tz_convert(TZ).tz_localize(None)
    p = p.apply(pd.to_numeric, errors="coerce").rename(columns=inv)
    D = pd.concat([viejo[viejo.index < desde], p]).sort_index() if len(viejo) else p
    D = D[D.index >= idx[0] - pd.Timedelta("1h")]
    try:
        D.to_parquet(fc)
    except Exception:
        pass
    il = _CIR[_CIR.Name.isin(lim.values())]
    d = spy.pull(il, start=(idx[-1] - pd.Timedelta("2D")).tz_localize(TZ), end=fin, grid=None, header="Name", quiet=True)
    vac = il[~il.Name.isin([c for c in d.columns if d[c].notna().any()])]
    if len(vac):
        v = spy.pull(vac, start=(idx[-1] - pd.Timedelta("30D")).tz_localize(TZ), end=fin, grid=None, header="Name", quiet=True)
        d = pd.concat([d.drop(columns=[c for c in v.columns if c in d.columns]), v], axis=1)
    d = d.apply(pd.to_numeric, errors="coerce").rename(columns=inv)
    ultl = lambda c: float(d[c].dropna().iloc[-1]) if c in d and d[c].notna().any() else None
    D = D.reindex(idx)
    out = {}
    for k, (nom, un, _, apc) in CIRC.items():
        s = D.get(f"{k}.pv", pd.Series(float("nan"), index=idx))
        e = {"nombre": nom, "unidad": un, "pv": _l(s), "pv15": _ult(s, 3), "hh": ultl(f"{k}.hh"),
             "hi": ultl(f"{k}.hi") if apc else None, "lo": ultl(f"{k}.lo") if apc else None}
        if f"{k}.kw" in D:
            kw = _ult(D[f"{k}.kw"], 3)
            e["kw"], e["en_carga"] = kw, (kw is not None and kw > CH_EN_CARGA_KW)
        out[k] = e
    return out
MIN_VARS = [
    ("axb", "Axb", "", "AXB", 1, "CE · potencia · pebbles"),
    ("bwi", "BWI", "kWh/t", "BWI", 1, "CE · potencia"),
    ("ucs", "UCS", "MPa", "UCS", 0, "aún no entra a los modelos"),
    ("cu", "Cu", "%", "CU", 2, "pebbles"),
    ("sec", "Sulfuros sec. (Cc+Bn+Cv)", "%", None, 2, "CE · pebbles"),
    ("cpy", "Cpy", "%", "CPY", 2, "pebbles"),
    ("cao", "CaO", "%", "CAO", 2, "pebbles"),
    ("mont", "Montmorillonita", "%", "MONT", 2, "pebbles"),
]
GRAN_VARS = [("p80", "F80 (cámara)", "mm", "{L}_P80", 0, "CE · potencia"),
             ("fino", "% −1\"", "%", "Fracción pasante acumulada -1 SAG {n}", 1, "CE · potencia"),
             ("grueso", "% +6\"", "%", "Fracción pasante acumulada +6 SAG {n}", 1, "CE · potencia")]
PILECAM_MIN = ["UCS", "AXB", "BWI", "CPY", "CAO", "MONT", "CC", "BN", "CV"]
PILECAM_TIPOS = [("HYA", "Hipógeno alta ley"), ("HYB", "Hipógeno baja ley"), ("SSA", "Supérgeno alta ley"), ("SSB", "Supérgeno baja ley")]
_PCAM = None
_PCAM_T = 0.0
def _pilecam(spy, fin):
    global _PCAM, _PCAM_T
    import time as _t
    if _PCAM is not None and _t.time() - _PCAM_T > 3600:
        _PCAM = None
    num = ["CU_FINAL", "CU_P60", "CU_P120", "FUENTE_CODIGO"] + [f"SAG{n}.{v}" for n in (1, 2) for v in
                                                            ["CU", "EDAD_MIN"] + PILECAM_MIN + [f"FRAC_{t}" for t, _ in PILECAM_TIPOS] + [f"FRAC_{t}_P{H}" for t, _ in PILECAM_TIPOS for H in (60, 120)]] \
          + [f"{v}_P{H}" for v in PILECAM_MIN for H in (60, 120)]
    nombres = [f"IOC.PILECAM.{v}" for v in num] + [f"IOC.PILECAM.SAG{n}.POLIGONO" for n in (1, 2)]
    if _PCAM is None:
        q = spy.search(pd.DataFrame({"Name": nombres}), quiet=True, all_properties=False)
        _PCAM = q[q["Name"].isin(nombres) & (q["Datasource Name"] == "IOC Modelos")].drop_duplicates("Name")[["ID", "Name", "Type"]].reset_index(drop=True)
        _PCAM_T = _t.time()
    fin = pd.Timestamp(fin).floor("10min")
    qn = _PCAM[~_PCAM.Name.str.endswith("POLIGONO")]
    X = spy.pull(qn, start=(fin - pd.Timedelta("7D")).tz_localize(TZ), end=(fin + pd.Timedelta("10min")).tz_localize(TZ),
                 grid="10min", header="Name", quiet=True, tz_convert=TZ)
    X.index = X.index.tz_localize(None)
    X = X.apply(pd.to_numeric, errors="coerce")
    X.columns = [c.replace("IOC.PILECAM.", "") for c in X.columns]
    pol = {}
    qp = _PCAM[_PCAM.Name.str.endswith("POLIGONO")]
    if len(qp):
        try:
            P = spy.pull(qp, start=(fin - pd.Timedelta("6h")).tz_localize(TZ), end=(fin + pd.Timedelta("10min")).tz_localize(TZ),
                         grid=None, header="Name", quiet=True, tz_convert=TZ)
            for c in P:
                v = P[c].dropna()
                pol[c.replace("IOC.PILECAM.", "").split(".")[0]] = str(v.iloc[-1]) if len(v) else None
        except Exception:
            pass
    try:
        import tipo_mineral
        tipo_mineral.asegurar(spy)
    except Exception:
        pass
    return X, pol
def _mineral(base: Path, PC=None) -> dict:
    M = pd.read_parquet(base / "mineral_local" / "mineral_1min.parquet")
    C = pd.read_parquet(base / "potencia_rt" / "estado" / "cache_1min.parquet")
    pre = "IOC.PILE31."
    col = lambda k, h="ALINEADO": M.get(f"{pre}{k}_{h}")
    out = {}
    for L in LINEAS:
        n = L[-1]
        filas = []
        for k, nom, un, suf, d, usa in MIN_VARS:
            if suf:
                s, p60, p120 = col(suf), col(suf, "P60"), col(suf, "P120")
            else:
                parts = [[col(x, h) for x in ("CC", "BN", "CV")] for h in ("ALINEADO", "P60", "P120")]
                s, p60, p120 = [sum(p) if all(q is not None for q in p) else None for p in parts]
            if s is None:
                continue
            u = s.dropna()
            w = u.loc[u.index.max() - pd.Timedelta("7D"):] if len(u) else u
            filas.append({"k": k, "n": nom, "u": un, "d": d, "usa": usa, "ahora": _ult(u, 15),
                          "p60": _ult(p60, 1) if p60 is not None else None, "p120": _ult(p120, 1) if p120 is not None else None,
                          "p10": float(w.quantile(.1)) if len(w) else None, "p90": float(w.quantile(.9)) if len(w) else None, "h24": _h24(s, p120)})
        for k, nom, un, c, d, usa in GRAN_VARS:
            c = c.format(L=L, n=n)
            if c not in C:
                continue
            lo_hi = {"p80": (5, 300), "fino": (0, 100), "grueso": (0, 100)}.get(k, (-1e9, 1e9))
            u = C[c].where((C[c] > lo_hi[0]) & (C[c] < lo_hi[1])).dropna()
            w = u.loc[u.index.max() - pd.Timedelta("3D"):] if len(u) else u
            e = {"k": k, "n": nom, "u": un, "d": d, "usa": usa, "ahora": _ult(u, 15), "p60": None, "p120": None,
                 "p10": float(w.quantile(.1)) if len(w) else None, "p90": float(w.quantile(.9)) if len(w) else None, "gran": True}
            if k == "fino":
                f60, f120 = col(f"FINOS_SAG{n}", "P60"), col(f"FINOS_SAG{n}", "P120")
                e["p60"], e["p120"] = (_ult(f60, 1) if f60 is not None else None), (_ult(f120, 1) if f120 is not None else None)
            filas.append(e)
        ed = M.get(f"{pre}EDAD_SALIDA_SAG{n}_P50")
        out[L] = {"filas": filas, "edad_min": _ult(ed, 15) if ed is not None else None, "fuente": "stockpile v3.1 (IOC.PILE31)"}
        if PC is not None:
            try:
                _con_pilecam(out[L], PC, n, col)
            except Exception as e:
                out[L]["pilecam_error"] = str(e)[:200]
    return out
def _con_pilecam(o, PC, n, col):
    X, pol = PC
    S = lambda v: X.get(f"SAG{n}.{v}")
    ult = lambda s: _ult(s.loc[s.index.max() - pd.Timedelta("30min"):] if s is not None and len(s.dropna()) else s, 3) if s is not None else None
    rng = lambda s: (float(s.dropna().quantile(.1)), float(s.dropna().quantile(.9))) if s is not None and len(s.dropna()) > 20 else (None, None)
    delta = lambda suf, h: (_ult(col(suf, h), 1) - _ult(col(suf), 15)) if col(suf, h) is not None and col(suf) is not None and _ult(col(suf, h), 1) is not None and _ult(col(suf), 15) is not None else None
    cu0, cu60, cu120 = ult(X.get("CU_FINAL")), ult(X.get("CU_P60")), ult(X.get("CU_P120"))
    usados = []
    for f in o["filas"]:
        if f.get("gran"):
            continue
        k = f["k"]
        sig = {"axb": "AXB", "bwi": "BWI", "ucs": "UCS", "cu": "CU", "cpy": "CPY", "cao": "CAO", "mont": "MONT"}.get(k)
        if k == "sec":
            partes = [S(v) for v in ("CC", "BN", "CV")]
            serie = sum(partes) if all(q is not None for q in partes) else None
            planta = lambda H: (sum(X[f"{v}_P{H}"] for v in ("CC", "BN", "CV")) if all(f"{v}_P{H}" in X for v in ("CC", "BN", "CV")) else None)
        else:
            serie = S(sig) if sig else None
            planta = lambda H: X.get(f"{sig}_P{H}")
        if serie is None:
            continue
        a = ult(serie)
        if a is None:
            continue
        p10, p90 = rng(serie)
        if k == "cu":
            p60 = a + (cu60 - cu0) if None not in (cu0, cu60) else None
            p120 = a + (cu120 - cu0) if None not in (cu0, cu120) else None
        else:
            p60, p120 = ult(planta(60)), ult(planta(120))
        f.update(ahora=a, p60=p60, p120=p120, p10=p10, p90=p90, cam=True)
        if k != "cu":
            f["h24"] = _h24(serie, planta(120))
        usados.append(k)
    tipos = []
    for t, nom in PILECAM_TIPOS:
        s = S(f"FRAC_{t}")
        if s is None:
            continue
        a = ult(s)
        p10, p90 = rng(s)
        pr = {}
        for h in (60, 120):
            v = ult(S(f"FRAC_{t}_P{h}")) if S(f"FRAC_{t}_P{h}") is not None else None
            if v is None:
                try:
                    import tipo_mineral
                    v = tipo_mineral.proyectar_todos(X, n, h).get(t)
                except Exception:
                    v = None
            pr[h] = None if v is None else 100 * v
            if pr[h] is None and p90 is not None and p90 < 0.005:
                pr[h] = 0.0
        tipos.append({"k": "tipo_" + t.lower(), "n": f"{nom} ({t})", "u": "%", "d": 0, "usa": "solo informativo", "cam": True, "tipo": True,
                      "ahora": None if a is None else 100 * a, "p60": pr[60], "p120": pr[120],
                      "p10": None if p10 is None else 100 * p10, "p90": None if p90 is None else 100 * p90,
                      "h24": _h24(s, S(f"FRAC_{t}_P120"), 100)})
    if tipos:
        i = next((j for j, f in enumerate(o["filas"]) if f.get("gran")), len(o["filas"]))
        o["filas"][i:i] = tipos
    e = ult(S("EDAD_MIN"))
    if e is not None:
        o["edad_min"] = e
    o["poligono"] = pol.get(f"SAG{n}")
    fc = X.get("FUENTE_CODIGO")
    fc = None if fc is None or not len(fc.dropna()) else int(fc.dropna().iloc[-1])
    o["fuente_codigo"] = fc
    if usados:
        o["fuente"] = "stockpile por camiones (IOC.PILECAM)" + ({1: " · respaldo AMPS", 2: " · memoria de la pila", 3: " · sin camiones: analizador"}.get(fc, ""))
_APC = None
def _apc_pebbles(spy, idx):
    global _APC
    nombres = {f"{L}.{k}": v for L, dd in APC_PEB.items() for k, v in dd.items()}
    if _APC is None:
        _APC = _buscar(spy, nombres.values(), "QVC-ADX-APC")
    d = spy.pull(_APC, start=idx[0].tz_localize(TZ), end=(idx[-1] + pd.Timedelta("5min")).tz_localize(TZ),
                 grid="5min", header="Name", quiet=True)
    d.index = d.index.tz_convert(TZ).tz_localize(None)
    d = d.apply(pd.to_numeric, errors="coerce").rename(columns={v: k for k, v in nombres.items()}).reindex(idx)
    out = {}
    for L in APC_PEB:
        if all(f"{L}.{k}" in d for k in ("pv", "slot", "delta")):
            out[L] = {"pv": d[f"{L}.pv"], "lim": d[f"{L}.slot"].ffill() - d[f"{L}.delta"].ffill()}
    return out
def _l(s: pd.Series) -> list:
    return [None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v) for v in s]
def _h24(s, s120=None, k=1.0):
    try:
        if s is None:
            return None
        s = pd.to_numeric(s, errors="coerce").resample("10min").mean()
        fin = s.dropna().index.max()
        if pd.isna(fin):
            return None
        idx = pd.date_range(end=fin, periods=144, freq="10min")
        r = lambda z: [None if pd.isna(x) else round(float(x) * k, 3) for x in z]
        o = {"t": [f"{t:%Y-%m-%d %H:%M}" for t in idx], "v": r(s.reindex(idx))}
        if s120 is not None:
            f = pd.to_numeric(s120, errors="coerce").resample("10min").mean()
            f.index = f.index + pd.Timedelta("120min")
            o["f"] = r(f.reindex(idx))
        return o
    except Exception:
        return None
def _ult(s: pd.Series, n=6):
    s = s.dropna().iloc[-n:]
    return float(s.mean()) if len(s) else None
def ahora(spy, dir_estado: Path, arranques: dict, fin: pd.Timestamp | None = None) -> dict:
    fin = (fin or pd.Timestamp.now(tz=TZ).tz_localize(None)).floor("5min")
    idx = pd.date_range(end=fin, periods=288, freq="5min")
    d = _locales(dir_estado, idx)
    col = lambda n: d[n] if n in d else pd.Series(float("nan"), index=idx)
    out = {"ts": f"{fin:%Y-%m-%d %H:%M}", "lineas": {}, "pebbles": {}}
    tot = 0.0
    for L in LINEAS:
        f = Path(dir_estado) / f"estado_1min_{L}.parquet"
        E = pd.read_parquet(f).resample("5min").mean(numeric_only=True).reindex(idx) if f.exists() else pd.DataFrame(index=idx)
        X = {}
        for k, (r, e, lo, hi) in SEN.items():
            c = [n.format(L=L) for n in (r, e, lo, hi)]
            X[k] = {"serie": {"real": _l(col(c[0])), "esp": _l(col(c[1])), "lo": _l(col(c[2])), "hi": _l(col(c[3]))}}
        X["potencia"]["serie"]["esp_estado"] = _l(col(f"IOC.POT.{L}.ESPERADO_ESTADO_KW"))
        X["potencia"]["serie"]["esp_bolas"] = _l(col(f"IOC.POT.{L}.ESPERADO_BOLAS_KW"))
        X["pebbles"]["serie"]["esp_bolas"] = _l(col(f"IOC.PEB.{L}.ESPERADO_BOLAS_TH"))
        X["bolas_t_6h"] = _l(sum(col(f"IOC.BOL.{L}.T_{v}") for v in ("0_1H", "1_3H", "3_6H")))
        if "POT_KW" in E and E["POT_KW"].notna().any():
            pot = E["POT_KW"].where(E["RPM"] > 6) if "RPM" in E else E["POT_KW"]
            X["potencia"]["serie"]["real"] = _l(pot)
            if "TPH" in E:
                X["ce"]["serie"]["real"] = _l((pot / E["TPH"].where(E["TPH"] > 500)).where(lambda s: (s > 0) & (s < 20)))
        X["pebbles"].update(real=_ult(col(SEN["pebbles"][0].format(L=L))), esperado=_ult(col(SEN["pebbles"][1].format(L=L))))
        tot += X["pebbles"]["real"] or 0.0
        X["tph"] = {"real": _l(E["TPH"]) if "TPH" in E else [None] * len(idx)}
        arr = [(t, c) for t, c in arranques[L] if t <= fin]
        t0, camp = max(arr) if arr else (None, None)
        X["meta"] = {"campana": camp, "dia": (fin - t0).days if t0 is not None else None}
        out["lineas"][L] = X
    out["pebbles"]["total"] = tot
    try:
        ap = _apc_pebbles(spy, idx)
        for L, v in ap.items():
            out["lineas"][L]["apc_peb"] = {"pv": _l(v["pv"]), "lim": _l(v["lim"]), "pv_ult": _ult(v["pv"], 3), "lim_ult": _ult(v["lim"], 1)}
    except Exception as e:
        out["pebbles"]["apc_error"] = str(e)[:200]
    try:
        lm = _limites(spy, idx)
        for L in LINEAS:
            out["lineas"][L]["lim_peso"] = {k: _l(lm[f"{L}.{k}"]) for k in LIM_PESO[L] if f"{L}.{k}" in lm}
        out["pebbles"]["serie"] = {k: _l(lm[f"faja.{k}"]) for k in PEB_TAGS if f"faja.{k}" in lm}
    except Exception as e:
        out["pebbles"]["serie_error"] = str(e)[:200]
    try:
        out["circuito"] = _circuito(spy, idx)
    except Exception as e:
        out["circuito"] = {"error": str(e)[:200]}
    try:
        try:
            PC = _pilecam(spy, fin)
        except Exception as e:
            PC = None
            out["pebbles"]["pilecam_error"] = str(e)[:200]
        mi = _mineral(Path(dir_estado).parents[1], PC)
        for L in LINEAS:
            out["lineas"][L]["mineral"] = mi.get(L)
    except Exception as e:
        out["pebbles"]["mineral_error"] = str(e)[:200]
    fc_ = Path(dir_estado) / "chancado_peb.json"
    if fc_.exists():
        try:
            import json as _j
            out["chancado"] = _j.loads(fc_.read_text())
        except Exception:
            pass
    fp = Path(dir_estado) / "pronostico.json"
    if fp.exists():
        try:
            import json
            out["pronostico"] = json.loads(fp.read_text())
        except Exception:
            pass
    try:
        out["pebbles"]["faja"] = _peb(spy, fin)
    except Exception as e:
        out["pebbles"]["faja"] = {"error": str(e)[:200]}
    return out