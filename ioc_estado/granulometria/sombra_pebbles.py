from __future__ import annotations
import json, os, sys, warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import criterio_pebbles as CP
import filtro_gran as fg
TZ = "America/Lima"
TAGS = {"zv1": "PCS.P.ML1_ALIMENTACION.3220WIT018S1.PV.PV_OUT.VALUE", "zv2": "PCS.P.ML2_ALIMENTACION.3220WIT018S2.PV.PV_OUT.VALUE",
        "r1": "PCS.P.CPE_RETORNO.3220WIT149.PV.PV_OUT.VALUE", "r2": "PCS.P.CPE_RETORNO.3220WIT178.PV.PV_OUT.VALUE",
        "t1": "PCS.P.ML1_ALIMENTACION.3140WIT118.PV.PV_OUT.VALUE", "t2": "PCS.P.ML2_ALIMENTACION.3140WIT318.PV.PV_OUT.VALUE",
        "rpm1": "PCS.P.ML1_SM.3210MI001.MILLDRIVE.RBKOUT.VALUE", "rpm2": "PCS.P.ML2_SM.3210MI002.MILLDRIVE.RBKOUT.VALUE",
        "w1": "PCS.P.ML1_SM.3210WI200.PV.PV_OUT.VALUE", "w2": "PCS.P.ML2_SM.3210WI363.PV.PV_OUT.VALUE",
        "faja": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE", "ret_tot": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
        "hopper": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE", "kw1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE",
        "kw2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE", "taza1": "PCS.P.CPE_CHANCADORAS.3220LIT505.PV.PV_OUT.VALUE",
        "taza2": "PCS.P.CPE_CHANCADORAS.3220LIT705.PV.PV_OUT.VALUE",
        "f1": "PCS.P.ML1_ALIMENTACION.3140AI124AH20.PV.VALUE", "f2": "PCS.P.ML2_ALIMENTACION.3140AI341AH20.PV.VALUE",
        "tf1": "PCS.P.CPE_CHANCADORAS.3220WI001.PV.PV_OUT.VALUE", "tf2": "PCS.P.CPE_CHANCADORAS.3220WI101.PV.PV_OUT.VALUE"}
MINERAL = os.environ.get("IOC_MINERAL", "/home/datalab/.ioc_estado/mineral_local/mineral_1min.parquet")
_IT = {}
def leer(spy, fin=None, horas=4):
    fin = pd.Timestamp(fin or pd.Timestamp.now(tz=TZ).tz_localize(None)).floor("10min")
    ini = fin - pd.Timedelta(hours=horas)
    if "q" not in _IT:
        q = spy.search(pd.DataFrame({"Name": list(TAGS.values())}), quiet=True, all_properties=False)
        _IT["q"] = q[q.Name.isin(TAGS.values()) & (q["Datasource Name"] == "QVC-PHD-MES")].drop_duplicates("Name")
    R = spy.pull(_IT["q"], start=ini.tz_localize(TZ), end=fin.tz_localize(TZ), grid="1min", header="Name", quiet=True)
    R.index = R.index.tz_convert(TZ).tz_localize(None)
    d = R.apply(pd.to_numeric, errors="coerce").rename(columns={v: k for k, v in TAGS.items()})
    for L in "12":
        c, _ = fg.limpiar(pd.DataFrame({"fin": d[f"f{L}"]})); d[f"f{L}"] = c["fin"].ffill()
    d["Axb"], d["Cpy"] = _mineral(spy, ini, fin, d.index)
    return d
def _mineral(spy, ini, fin, idx):
    nombres = ["IOC.PILE31.AXB_ALINEADO", "IOC.PILE31.CPY_ALINEADO"]
    try:
        if "qm" not in _IT:
            q = spy.search({"Name": "/^IOC\\.PILE31\\.(AXB|CPY)_ALINEADO$/", "Datasource Name": "IOC Stockpile v3.1"}, quiet=True, all_properties=False)
            _IT["qm"] = q[q.Name.isin(nombres)].drop_duplicates("Name")
        R = spy.pull(_IT["qm"], start=(ini - pd.Timedelta(hours=6)).tz_localize(TZ), end=fin.tz_localize(TZ), grid=None, header="Name", quiet=True)
        R = R.apply(pd.to_numeric, errors="coerce"); R.index = R.index.tz_convert(TZ).tz_localize(None)
        M = R.reindex(R.index.union(idx)).sort_index().ffill().reindex(idx)
        if M[nombres].iloc[-1].notna().all():
            _IT["mineral_fuente"] = "Seeq"
            return M[nombres[0]], M[nombres[1]]
    except Exception:
        pass
    M = pd.read_parquet(MINERAL, columns=nombres)
    M = M.reindex(M.index.union(idx)).sort_index().ffill().reindex(idx)
    _IT["mineral_fuente"] = "parquet local"
    return M[nombres[0]], M[nombres[1]]
KW_CARGADA = 500.0
KW_MODELO = 250.0
def construir(d):
    A = pd.DataFrame({"A1": (d.kw1 > 20).astype(float), "A2": (d.kw2 > 20).astype(float), "L1": (d.kw1 > KW_MODELO).astype(float), "L2": (d.kw2 > KW_MODELO).astype(float)})
    H = d.join(A).resample("10min").mean()
    H["G1"], H["G2"], H["C"], H["F"] = H.zv1, H.zv2, H.ret_tot, H.faja
    H["R1"], H["R2"] = H.r1, H.r2; H["s1m"] = (H.r1 / (H.r1 + H.r2)).clip(0.2, 0.8).rolling(36, min_periods=1).mean()
    H["A1b"], H["A2b"] = (H.A1 > 0.5).astype(float), (H.A2 > 0.5).astype(float)
    for L in "12":
        H[f"G{L}_l1"], H[f"G{L}_l2"] = H[f"G{L}"].shift(1), H[f"G{L}"].shift(2)
        for k in range(7): H[f"drpm{L}_{k}"] = (H[f"rpm{L}"] - H[f"rpm{L}"].shift(1)).shift(k)
        for k in range(4): H[f"t{L}d_{k}"] = (H[f"t{L}"] - H[f"t{L}"].shift(1)).shift(k)
    return H.fillna(0.0) if False else H
LIM_TAGS = {"faja_hi": "PCS.P.CPE_ALIMENTACION.3220WIT018.MVC_CV.PV_HICTRLOUT.VALUE", "faja_hh": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_LIM1.VALUE",
            "hop_hi": "PCS.P.CPE_CHANCADORAS.3220LIT045.MVC_CV.PV_HICTRLOUT.VALUE", "ret_hh": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_LIM1.VALUE",
            "p1_slot": "QVC.MOLIENDA.APC-3140-WIC-118C.PROFIT_3220WI018_1.PV.HIGH-LIMIT-SLOT", "p1_delta": "QVC.MOLIENDA.APC-3140-WIC-118C.PROFIT_3220WI018_1.PV.HIGH-LIMIT-DELTA",
            "p2_slot": "QVC.MOLIENDA.APC-3140-WIC-318C.PROFIT_3220WI018_2.PV.HIGH-LIMIT-SLOT", "p2_delta": "QVC.MOLIENDA.APC-3140-WIC-318C.PROFIT_3220WI018_2.PV.HIGH-LIMIT-DELTA"}
def limites(spy, fin=None):
    fin = pd.Timestamp(fin or pd.Timestamp.now(tz=TZ).tz_localize(None))
    try:
        if "ql" not in _IT:
            q = spy.search(pd.DataFrame({"Name": list(LIM_TAGS.values())}), quiet=True, all_properties=False)
            _IT["ql"] = q[q.Name.isin(LIM_TAGS.values())].sort_values("Datasource Name").drop_duplicates("Name")
        R = spy.pull(_IT["ql"], start=(fin - pd.Timedelta(days=90)).tz_localize(TZ), end=fin.tz_localize(TZ), grid=None, header="Name", quiet=True)
        v = R.apply(pd.to_numeric, errors="coerce").ffill().iloc[-1].rename({b: a for a, b in LIM_TAGS.items()})
        if 900 < v.get("faja_hi", np.nan) < 1600: CP.FAJA_MAX = float(v["faja_hi"])
        elif 1000 < v.get("faja_hh", np.nan) < 1700: CP.FAJA_MAX = float(v["faja_hh"]) - 75
        if 70 < v.get("hop_hi", np.nan) <= 90: CP.HOP_MAX = float(v["hop_hi"])
        if 1100 < v.get("ret_hh", np.nan) < 1700: CP.RET3_MAX = float(v["ret_hh"]) - 75
        for n in ("1", "2"):
            s_, d_ = v.get(f"p{n}_slot", np.nan), v.get(f"p{n}_delta", 0.0)
            _IT[f"peb{n}"] = float(s_ - (0.0 if not np.isfinite(d_) else d_)) if np.isfinite(s_) and s_ > 100 else None
    except Exception:
        pass
    return {"FAJA_MAX": CP.FAJA_MAX, "HOP_MAX": CP.HOP_MAX, "HOP_ALERTA": CP.HOP_ALERTA, "RET3_MAX": CP.RET3_MAX, "PEB1": _IT.get("peb1"), "PEB2": _IT.get("peb2")}
ULT_F = os.path.join(AQUI, "criterio_pebbles_ultimo.json")
MANTTO_F = os.path.join(AQUI, "criterio_pebbles_mantto.json")
def _mantto():
    try:
        if os.path.exists(MANTTO_F):
            m = {k: int(v) for k, v in json.load(open(MANTTO_F)).items() if k in ("CR001", "CR002")}
            return m or None
    except Exception:
        pass
    return None
def _num(v, d=1):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, d)
    except Exception:
        return None
def _escribir(J):
    tmp = ULT_F + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(J, fh, ensure_ascii=False, default=str)
    os.replace(tmp, ULT_F)
def _estado_cr(H, i0, mantto):
    out = {}
    for n, k in (("1", "CR001"), ("2", "CR002")):
        if mantto and mantto.get(k) == 0:
            out[k] = "mantto"
        elif float(H[f"A{n}b"].iloc[i0]) < 0.5:
            out[k] = "fuera"
        else:
            t = H[f"tf{n}"].iloc[i0] if f"tf{n}" in H else np.nan; kw = float(H[f"kw{n}"].iloc[i0])
            if np.isfinite(t):
                out[k] = "en vacío" if t < 100 else ("carga parcial" if kw < KW_CARGADA else "cargada")
            else:
                out[k] = "cargada" if kw > KW_CARGADA else "en vacío"
    return out
_MC = {"P": None, "t": 0.0, "ultimo": None}
HIST_F = os.path.join(AQUI, "H_peb_30d.parquet")
def _mc(spy, H, i0, lim_faja):
    import time as _t
    import mc_pebbles as MC
    if _MC["P"] is None or _t.time() - _MC["t"] > 86400:
        if os.path.exists(HIST_F) and _t.time() - os.path.getmtime(HIST_F) < 86400:
            Hh = pd.read_parquet(HIST_F)
        else:
            Hh = construir(leer(spy, None, horas=24 * 30)).ffill()
            Hh.to_parquet(HIST_F)
        _MC["P"] = MC.preparar(Hh); _MC["t"] = _t.time()
    S = MC.simular(H, _MC["P"], i0, N=200, seed=int(_t.time()) // 600)
    return None if S is None else MC.resumen(S, lim_faja)
def guardar_ultimo(rec, H, i0, mantto=None):
    acc = dict(CP.ACCIONES).get(rec["recomendacion"], {})
    T0 = CP._sim(H, i0, {}, mantto)
    T1 = CP._sim(H, i0, acc, mantto) if acc else T0
    t = [str(H.index[i0] + pd.Timedelta(minutes=10 * int(p))) for p in T0.paso]
    h = H.iloc[max(0, i0 - 12):i0 + 1]
    A = rec["alternativas"]
    J = {"ts": rec["ts"], "nivel": rec["nivel"], "recomendacion": rec["recomendacion"], "limites": rec.get("limites"),
         "margen_faja": CP.MARGEN_FAJA, "mantto": mantto, "cr": _estado_cr(H, i0, mantto),
         "hopper_ahora": _num(rec["hopper_ahora"]), "faja_ahora": _num(H.F.iloc[i0], 0), "chancado_ahora": _num(H.C.iloc[i0], 0),
         "hopper_max_sin_accion": _num(rec["hopper_max_sin_accion"]), "faja_max_sin_accion": _num(rec["faja_max_sin_accion"], 0),
         "hopper_max_con_accion": _num(rec["hopper_max_con_accion"]), "min_a_78_sin_accion": rec.get("min_a_78_sin_accion"), "min_a_recirc_sin_accion": rec.get("min_a_recirc_sin_accion"),
         "historia": {"t": [str(x) for x in h.index], "hopper": [_num(v) for v in h.hopper], "faja": [_num(v, 0) for v in h.F]},
         "sin_accion": {"t": t, "hopper": [_num(v) for v in T0.hopper], "faja": [_num(v, 0) for v in T0.faja]},
         "con_accion": {"t": t, "hopper": [_num(v) for v in T1.hopper], "faja": [_num(v, 0) for v in T1.faja]},
         "alternativas": [{"accion": r.accion, "hopper_max": _num(r.hopper_max), "hopper_60": _num(r.hopper_60), "hopper_2h": _num(r.hopper_2h),
                           "faja_max": _num(r.faja_max, 0), "perdida_tph": _num(r.perdida_tph, 0), "factible": bool(r.factible)}
                          for r in A.itertuples()],
         "calculado": str(pd.Timestamp.now(tz=TZ).tz_localize(None).floor("s")), "mc": _MC.get("ultimo")}
    _escribir(J)
    return J
def correr(spy, fin=None, mantto=None, registrar=True):
    lim = limites(spy, fin)
    mantto = mantto if mantto is not None else _mantto()
    H = construir(leer(spy, fin))
    i0 = len(H) - 1
    if not ((H.t1.iloc[-1] > 2500) and (H.t2.iloc[-1] > 2500)):
        r = {"ts": str(H.index[-1]), "nivel": "sin evaluar", "motivo": "alguna línea no opera", "limites": lim,
             "calculado": str(pd.Timestamp.now(tz=TZ).tz_localize(None).floor("s"))}
        if registrar:
            _escribir(r)
        return r
    H = H.ffill()
    cols = sorted(set(CP.modelo()["G1"]["cols"]) | set(CP.modelo()["G2"]["cols"]) | {"hopper", "C", "F", "taza1", "taza2"})
    faltan = [c for c in cols if c in H and not np.isfinite(float(H[c].iloc[i0]))]
    if faltan:
        r = {"ts": str(H.index[-1]), "nivel": "sin evaluar", "motivo": "faltan entradas: " + ", ".join(faltan[:6]), "limites": lim,
             "calculado": str(pd.Timestamp.now(tz=TZ).tz_localize(None).floor("s"))}
        if registrar:
            _escribir(r)
        return r
    rec = CP.recomendar(H, i0, mantto, lim={"faja": lim["FAJA_MAX"], "hop": lim["HOP_MAX"], "alerta": lim["HOP_ALERTA"], "peb1": lim.get("PEB1"), "peb2": lim.get("PEB2")})
    if registrar:
        try:
            _MC["ultimo"] = _mc(spy, H, i0, lim["FAJA_MAX"])
        except Exception as e:
            _MC["ultimo"] = {"error": f"{type(e).__name__}: {e}"[:200]}
        CP.registrar(rec)
        guardar_ultimo(rec, H, i0, mantto)
    return rec