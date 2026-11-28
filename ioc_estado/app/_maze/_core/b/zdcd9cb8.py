from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/diagnostico.py'
import numpy as np
import pandas as pd
TZ = "America/Lima"
BANDA = 25.0
PEB_NORMAL = 700.0
CR_CARGA_KW = 450.0
CR_DISP_KW = 20.0
LINEA = {"SAG1": {"c": "118C", "mv": "3140WIC118", "dcs": "PCS.P.ML1_ALIMENTACION.3140WIC118A.MVC_MV."},
         "SAG2": {"c": "318C", "mv": "3140WIC318", "dcs": "PCS.P.ML2_ALIMENTACION.3140WIC318A.MVC_MV."}}
PLANTA = {"cr1_kw": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "cr2_kw": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
          "taza1": "PCS.P.CPE_CHANCADORAS.3220LIT505.PV.PV_OUT.VALUE", "taza2": "PCS.P.CPE_CHANCADORAS.3220LIT705.PV.PV_OUT.VALUE",
          "hopper": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE", "faja": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE",
          "retorno": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
          "hop_hi": "PCS.P.CPE_CHANCADORAS.3220LIT045.MVC_CV.PV_HICTRLOUT.VALUE", "hop_hh": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_LIM1.VALUE",
          "faja_hi": "PCS.P.CPE_ALIMENTACION.3220WIT018.MVC_CV.PV_HICTRLOUT.VALUE", "faja_hh": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_LIM1.VALUE",
          "hv041": "PCS.P.CPE_ALIMENTACION.3220HV041.VLV.RBKOUT.VALUE", "hv041_st": "PCS.P.CPE_ALIMENTACION.3220HV041.VLV.STATUS1",
          "lic_sp": "PCS.P.CPE_CHANCADORAS.3220LIC045.PID.SP.VALUE",
          "ret_hh": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_LIM1.VALUE",
          "ret1": "PCS.P.CPE_RETORNO.3220WIT149.PV.PV_OUT.VALUE", "ret1_hh": "PCS.P.CPE_RETORNO.3220WIT149.PV.PV_LIM1.VALUE",
          "ret2": "PCS.P.CPE_RETORNO.3220WIT178.PV.PV_OUT.VALUE", "ret2_hh": "PCS.P.CPE_RETORNO.3220WIT178.PV.PV_LIM1.VALUE"}
HV_CIERRA, HV_ABRE = 81.0, 69.0
HOP_ALERTA = 78.0
_Q = {}
def _tags():
    T = dict(PLANTA)
    for L, g in LINEA.items():
        a = f"QVC.MOLIENDA.APC-3140-WIC-{g['c']}.PROFIT_{g['mv']}.SP."
        T.update({f"{L}.lin": a + "LINEAR-COEFF", f"{L}.ahl": a + "ACTIVE-HIGH-LIMIT", f"{L}.ss": a + "SS-VALUE",
                  f"{L}.tg_dcs": g["dcs"] + "SP_TGOUT.VALUE", f"{L}.hi_dcs": g["dcs"] + "SP_HICTRLOUT.VALUE"})
    T.update({"SAG1.p_slot": "QVC.MOLIENDA.APC-3140-WIC-118C.PROFIT_3220WI018_1.PV.HIGH-LIMIT-SLOT",
              "SAG2.p_slot": "QVC.MOLIENDA.APC-3140-WIC-318C.PROFIT_3220WI018_2.PV.HIGH-LIMIT-SLOT"})
    return T
def leer(spy, fin, minutos=45):
    T = _tags()
    if "q" not in _Q:
        q = spy.search(pd.DataFrame({"Name": list(T.values())}), quiet=True, all_properties=False)
        _Q["q"] = q[q.Name.isin(T.values())].assign(_p=lambda d: d["Datasource Name"] != "QVC-PHD-MES").sort_values(["_p", "Datasource Name"]).drop_duplicates("Name").drop(columns="_p").reset_index(drop=True)
    fin = pd.Timestamp(fin)
    fin = fin.tz_localize(TZ) if fin.tzinfo is None else fin
    R = spy.pull(_Q["q"], start=fin - pd.Timedelta(minutes=minutos), end=fin, grid="1min", header="Name", quiet=True)
    R = R.apply(pd.to_numeric, errors="coerce").rename(columns={v: k for k, v in T.items()}).ffill()
    R.index = R.index.tz_convert(TZ).tz_localize(None)
    esc = _escalones(spy, fin, T)
    for k, v in esc.items():
        if k not in R or R[k].isna().all():
            R[k] = v
    return R
ESCALON = ["hop_hi", "hop_hh", "faja_hi", "faja_hh", "ret_hh", "ret1_hh", "ret2_hh", "lic_sp", "hv041_st", "SAG1.p_slot", "SAG2.p_slot", "SAG1.tg_dcs", "SAG2.tg_dcs",
           "SAG1.hi_dcs", "SAG2.hi_dcs", "SAG1.lin", "SAG2.lin", "SAG1.ahl", "SAG2.ahl"]
def _escalones(spy, fin, T, cada_min=15, dias=30):
    import time
    c = _Q.get("esc")
    if c and time.time() - c["t"] < cada_min * 60:
        return c["v"]
    nombres = [T[k] for k in ESCALON if k in T]
    q = _Q["q"][_Q["q"].Name.isin(nombres)].reset_index(drop=True)
    v = {}
    try:
        X = spy.pull(q, start=fin - pd.Timedelta(days=dias), end=fin, grid=None, header="Name", quiet=True)
        X = X.apply(pd.to_numeric, errors="coerce").ffill()
        inv = {T[k]: k for k in ESCALON if k in T}
        v = {inv[n]: float(X[n].dropna().iloc[-1]) for n in X if n in inv and X[n].notna().any()}
    except Exception:
        pass
    _Q["esc"] = {"t": time.time(), "v": v}
    return v
def _v(x, d=0):
    try:
        x = float(x)
        return None if not np.isfinite(x) else round(x, d)
    except Exception:
        return None
def _ult(R, c):
    return float(R[c].dropna().iloc[-1]) if (c in R and R[c].notna().any()) else None
def _redondea10(x):
    return int(np.floor(x / 10.0) * 10)
def planta(R, A):
    hop = _ult(R, "hopper"); hop_hi = _ult(R, "hop_hi") or 84.0; hop_hh = _ult(R, "hop_hh") or 90.0
    h15 = R["hopper"].dropna()
    d15 = float(h15.iloc[-1] - h15.iloc[-16]) if len(h15) > 16 else None
    faja = R["faja"].tail(15).mean() if "faja" in R else None
    ret = R["retorno"].tail(15).mean() if "retorno" in R else None
    kw = {k: R[c].tail(3).mean() for k, c in (("CR001", "cr1_kw"), ("CR002", "cr2_kw")) if c in R}
    est = {k: ("fuera" if v < CR_DISP_KW else "cargada" if v >= CR_CARGA_KW else "en vacío") for k, v in kw.items() if pd.notna(v)}
    faja_hi = _ult(R, "faja_hi"); faja_hh = _ult(R, "faja_hh")
    hallazgos, alertas = [], []
    d60 = float(h15.iloc[-1] - h15.iloc[-61]) if len(h15) > 61 else None
    sube = (d15 is not None and d15 > 3) or (d60 is not None and d60 > 4)
    if hop is not None:
        nivel = "sobre HH" if hop >= hop_hh else "sobre límite APC" if hop >= hop_hi else "en alerta" if hop >= HOP_ALERTA else "normal"
        hallazgos.append(f"Hopper {hop:.0f} % ({nivel}; límite APC {hop_hi:.0f} %, HH {hop_hh:.0f} %)"
                         + (f", {'sube' if d15 > 1 else 'baja' if d15 < -1 else 'estable'} {d15:+.0f} % en 15 min" if d15 is not None else ""))
        if sube and ret is not None and faja is not None and ret < faja - 30:
            hallazgos.append(f"El chancado NO alcanza: chanca ~{ret:,.0f} t/h contra {faja:,.0f} t/h de faja y el hopper sube")
        else:
            hallazgos.append("El chancado no restringe: el hopper no sube (> +3 % en 15 min ni > +4 % en 1 h)")
    disp_vacia = [k for k, s in est.items() if s == "en vacío"]
    if hop is not None and hop >= HOP_ALERTA and disp_vacia:
        alertas.append(f"{', '.join(disp_vacia)} disponible sin carga con el hopper en {hop:.0f} %: revisar alimentador, chute o taza")
    for L in ("SAG1", "SAG2"):
        s = _ult(R, f"{L}.p_slot")
        if s is not None and s < PEB_NORMAL - 50:
            alertas.append(f"Límite de pebbles del {L} reducido a {s:.0f} t/h (normal 700–750): si ya pasó la contingencia, devolverlo")
    if faja is not None and faja_hi:
        hallazgos.append(f"Faja {faja:,.0f} t/h (límite APC {faja_hi:,.0f}, trip {faja_hh:,.0f})" if faja_hh else f"Faja {faja:,.0f} t/h (límite APC {faja_hi:,.0f})")
    kwmax = {k: R[c].max() for k, c in (("CR001", "cr1_kw"), ("CR002", "cr2_kw")) if c in R}
    hv = _ult(R, "hv041"); hst = _ult(R, "hv041_st")
    if hv is not None:
        bypass = hv < 20
    else:
        bypass = bool(ret is not None and ret > 600 and kw and all((v or 0) < CR_CARGA_KW for v in kw.values()))
    causa = None
    if bypass:
        causa = ("enclavamiento (HV041 estado 1265)" if hst is not None and round(hst) == 1265 else
                 f"lazo de nivel del hopper (cierra ~{HV_CIERRA:.0f} %, abre ~{HV_ABRE:.0f} %)" if hst is not None and round(hst) == 1258 else "compuerta HV041 cerrada")
        hallazgos.append(f"RECIRCULANDO SIN CHANCAR: compuerta HV041 cerrada por {causa}; la faja va directo al retorno")
    elif hop is not None and hv is not None and hop >= HV_CIERRA - 5 and (d15 or 0) > 0:
        vac = [k for k, s in est.items() if s != "cargada"]
        txt = (f"Hopper {hop:.0f} % y subiendo, ya sobre el cierre típico de la HV041 (~{HV_CIERRA:.0f} %, p90 86 %): la recirculación sin chancar puede arrancar en cualquier momento"
               if hop >= HV_CIERRA else f"Hopper {hop:.0f} % y subiendo: a ~{HV_CIERRA:.0f} % la HV041 cierra (lazo de nivel) y los pebbles recirculan sin chancar")
        alertas.append(txt + (f" — cargar {', '.join(vac)} ahora" if vac else ""))
    rhh = _ult(R, "ret_hh") or 1375.0
    if ret is not None and ret >= rhh - 75:
        alertas.append(f"Faja 3 (retorno total) en {ret:,.0f} t/h, cerca de su trip de {rhh:,.0f} t/h")
    r12 = {}
    for n in ("1", "2"):
        v = R[f"ret{n}"].tail(5).mean() if f"ret{n}" in R else None
        hh = _ult(R, f"ret{n}_hh") or 1325.0
        r12[f"SAG{n}"] = _v(v)
        if v is not None and np.isfinite(v) and v >= hh - 75:
            alertas.append(f"Retorno al SAG{n} en {v:,.0f} t/h, sobre/cerca de su HH de {hh:,.0f} t/h (si una línea se corta, todo el retorno va a la otra)")
    return {"hopper": _v(hop, 1), "hopper_d15": _v(d15, 1), "hop_hi": _v(hop_hi), "hop_hh": _v(hop_hh), "faja": _v(faja), "faja_hi": _v(faja_hi),
            "faja_hh": _v(faja_hh), "chancado": _v(ret), "chancadoras": est, "hallazgos": hallazgos, "alertas": alertas,
            "cr_kw": {k: _v(v) for k, v in kw.items()}, "cr_kw_max45": {k: _v(v) for k, v in kwmax.items()}, "bypass": bool(bypass),
            "hv041": _v(hv), "hv041_estado": _v(hst), "recirc_causa": causa, "ret_hh": _v(rhh), "retorno_linea": r12}
def linea(L, R, x):
    tph = x.get("tph"); pasos = []
    if tph is None or tph < 500:
        return {"estado": "parada", "restriccion": "línea parada", "pasos": ["TPH < 500 t/h"], "recomendacion": None}
    est = (x.get("serie") or {}).get("estado") or []
    caidas = sum(1 for a, b in zip(est[-13:-1], est[-12:]) if b == "apc_fuera" and a != "apc_fuera")
    if not x.get("apc_on"):
        return {"estado": "apc_fuera", "restriccion": "APC desconectado", "tph": tph,
                "pasos": [f"1. APC desconectado: el TPH queda en la consigna manual ({x.get('sp') or 0:,.0f} t/h)",
                          f"   desconexiones en la última hora: {caidas + 1}"],
                "recomendacion": f"APC del {L} fuera: el TPH lo lleva el operador (rampa o estabilización). Reconectar cuando esté cerca del target y con los límites del APC normales (pebbles 700–750, maximización activa); si no, el APC recorta"}
    pasos.append("1. APC conectado" + (f" (se desconectó {caidas} vez/veces en la última hora)" if caidas else ""))
    lin = _ult(R, f"{L}.lin")
    if lin is not None and abs(lin) < 0.5:
        return {"estado": "sin_max", "restriccion": "maximización apagada", "tph": tph, "pasos": pasos + ["2. Coeficiente lineal del TPH = 0: el APC NO empuja el TPH hacia arriba"],
                "recomendacion": f"Reactivar la maximización del TPH del {L} (coeficiente lineal −1)"}
    pasos.append("2. El APC maximiza el TPH (coeficiente lineal −1)")
    ahl = _ult(R, f"{L}.ahl") or x.get("lim_oper"); tg = _ult(R, f"{L}.tg_dcs"); hi_dcs = _ult(R, f"{L}.hi_dcs") or 3500.0
    ss = _ult(R, f"{L}.ss")
    p = x.get("peso") or {}; pb = x.get("pebbles") or {}; te = (x.get("techo") or {}); hol = te.get("holgura") or {}
    pot = te.get("potencia") or {}
    sig = {"peso": p.get("holgura_tph"), "pebbles": hol.get("pebbles"), "potencia": hol.get("potencia")}
    sig = {k: v for k, v in sig.items() if v is not None}
    nxt = min(sig, key=sig.get) if sig else None
    en_techo = ahl is not None and (tph >= ahl - BANDA or (ss is not None and ss >= ahl - 5))
    if en_techo:
        pasos.append(f"3. En su techo: target de TPH del DCS {tg or ahl:,.0f} t/h (= límite alto del APC; tope duro DCS {hi_dcs:,.0f})")
        detalle = []
        if p.get("pv") is not None and p.get("hi_apc") is not None:
            detalle.append(f"peso {p['pv']:,.0f}/{p['hi_apc']:,.0f} t → ~{p.get('holgura_tph') or 0:,.0f} t/h")
        if pb.get("pv") is not None and pb.get("lim_apc") is not None:
            detalle.append(f"pebbles {pb['pv']:,.0f}/{pb['lim_apc']:,.0f} t/h → ~{hol.get('pebbles') or 0:,.0f} t/h")
        if pot.get("pv") is not None:
            detalle.append(f"potencia {pot['pv']:.1f}/{(pot.get('lim_apc') or pot.get('max') or 0):.1f} MW → ~{hol.get('potencia') or 0:,.0f} t/h")
        pasos.append("   siguiente restricción si se sube: " + (f"{nxt} a ~{sig[nxt]:,.0f} t/h" if nxt else "sin dato") + " · " + " · ".join(detalle))
        sube = min(sig[nxt] - 10, hi_dcs - (tg or ahl)) if nxt else 0
        if sube >= 20:
            nuevo = _redondea10((tg or ahl) + sube)
            rec = f"Se puede subir el target de TPH del {L} en el DCS de {tg or ahl:,.0f} a ~{nuevo:,.0f} t/h, vigilando el {nxt}"
        else:
            rec = f"Mantener el target del {L}: el {nxt or 'siguiente límite'} está a ~{max(sig.get(nxt, 0), 0):,.0f} t/h"
        return {"estado": "techo_dcs", "restriccion": "target de TPH del DCS (techo del APC)", "tph": tph, "techo": _v(tg or ahl),
                "siguiente": nxt, "holgura_siguiente": _v(sig.get(nxt)) if nxt else None, "pasos": pasos, "recomendacion": rec}
    pasos.append(f"3. Bajo su techo ({tph:,.0f} de {ahl:,.0f} t/h)")
    act, porque = None, ""
    if p.get("ss") is not None and p.get("hi_apc") is not None and p["ss"] >= p["hi_apc"] - 2:
        act, porque = "peso", f"peso proyectado {p['ss']:,.0f} t en el límite alto del APC ({p['hi_apc']:,.0f} t)"
    elif pb.get("pv") is not None and pb.get("lim_apc") is not None and (pb.get("activo") or pb["pv"] >= pb["lim_apc"] - 10):
        act, porque = "pebbles", f"pebbles {pb['pv']:,.0f} t/h en el límite efectivo del APC ({pb['lim_apc']:,.0f} t/h)"
    elif pot.get("pv") is not None and (pot.get("lim_apc") or pot.get("max")) and pot["pv"] >= (pot.get("lim_apc") or pot.get("max")) - 0.3:
        act, porque = "potencia", f"potencia {pot['pv']:.1f} MW en su límite"
    else:
        o = (x.get("optimizador") or {})
        if o.get("conectado") and o.get("objetivo") is not None and o["objetivo"] < (ahl or 0) - 30 and abs(tph - o["objetivo"]) <= BANDA:
            act, porque = "optimizador", f"el optimizador de planta pide {o['objetivo']:,.0f} t/h (reparte el presupuesto de pebbles)"
    if act:
        pasos.append(f"4. Restricción activa del APC: {porque}")
        recs = {"peso": f"No subir TPH en el {L}: el peso manda. Revisar alimentación gruesa (+3″) o velocidad",
                "pebbles": f"Pebbles del {L} en su límite: si el límite está reducido, devolverlo; si no, el TPH no sube sin más chancado",
                "potencia": f"Potencia del {L} en su límite",
                "optimizador": "El optimizador de planta limita: el circuito de pebbles no admite más"}
        return {"estado": act, "restriccion": act, "tph": tph, "techo": _v(ahl), "pasos": pasos, "recomendacion": recs[act]}
    pasos.append("4. Ninguna restricción del APC activa: está subiendo hacia su techo (transitorio)")
    return {"estado": "subiendo", "restriccion": "subiendo (sin restricción activa)", "tph": tph, "techo": _v(ahl), "pasos": pasos,
            "recomendacion": f"Dejar que el APC lleve el {L} a su techo; no hacer cambios manuales"}
def diagnosticar(spy, J, fin):
    A = J.get("apc") or {}
    R = leer(spy, fin)
    out = {"ts": str(pd.Timestamp(fin).floor("min"))[:16], "planta": planta(R, A), "lineas": {}}
    for L in ("SAG1", "SAG2"):
        x = (A.get("lineas") or {}).get(L) or {}
        try:
            out["lineas"][L] = linea(L, R, x)
            out["lineas"][L]["ctrl"] = {"apc_on": bool(x.get("apc_on")), "lin": _v(_ult(R, f"{L}.lin"), 1), "tg": _v(_ult(R, f"{L}.tg_dcs")),
                                        "ahl": _v(_ult(R, f"{L}.ahl")), "p_slot": _v(_ult(R, f"{L}.p_slot"))}
        except Exception as e:
            out["lineas"][L] = {"estado": "error", "restriccion": f"{type(e).__name__}: {e}"[:160], "pasos": [], "recomendacion": None}
    return out