from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/recomendacion.py'
import json
import re
from pathlib import Path
B = Path(__file__).resolve().parents[1]
_C = {}
AXB_DURO = 38.5
NOMBRE = {"lim": "Límite del operador", "peso": "Peso del SAG", "pebbles": "Pebbles de la línea", "potencia": "Potencia del motor",
          "optimizador": "Optimizador de planta", "bajo": "Bajo el techo", "sobre": "Sobre el techo", "apc_fuera": "APC fuera",
          "parada": "Parada"}
ZONA = {"lim": "{L}", "peso": "{L}", "potencia": "{L}", "pebbles": "ZAR{n}", "optimizador": "{L}",
        "bajo": "{L}", "sobre": "{L}", "apc_fuera": "{L}", "parada": "{L}"}
def _aprendido():
    f = B / "app" / "restricciones_aprendidas.json"
    if f.exists() and _C.get("mt") != f.stat().st_mtime:
        _C["A"] = json.loads(f.read_text(encoding="utf-8")); _C["mt"] = f.stat().st_mtime
    return _C.get("A") or {}
def _r(v, d=0):
    try:
        return None if v is None else round(float(v), d)
    except Exception:
        return None
def _realizable(A, L, hol):
    p = (((A.get("aprendido") or {}).get("lineas") or {}).get(L) or {}).get("subir_limite") or {}
    for k, v in (p.get("por_holgura") or {}).items():
        a, b = [float(x) for x in re.findall(r"-?[\d.]+(?:e[+-]?\d+)?", k)[:2]]
        if a < hol <= b:
            return min(1.0, max(0.3, v.get("realizado") or 0.8)), v.get("toca_peso_pct"), v.get("n")
    return 0.8, None, None
def _umbral_silo(A):
    u = (A.get("aprendido") or {}).get("silo_umbral")
    try:
        return float(re.findall(r"[\d.]+", u)[0]) if u else 72.0
    except Exception:
        return 72.0
def _costo(A, L, k):
    return ((((A.get("aprendido") or {}).get("lineas") or {}).get(L) or {}).get("t_mes_bajo_target") or {}).get(k)
def _pct(A, L, k):
    return ((((A.get("aprendido") or {}).get("lineas") or {}).get(L) or {}).get("pct_estado") or {}).get(k)
def calcular(J: dict) -> dict:
    A = _aprendido()
    AP = (J.get("apc") or {}); AL = AP.get("lineas") or {}
    E = J.get("equipos") or {}
    manda, mov, vig, circ = [], [], [], []
    _si = (E.get("silo") or {}); _us = _umbral_silo(A)
    _chr = ((J.get("chancado") or {}).get("rec") or {}) if isinstance(J.get("chancado"), dict) else {}
    silo_tenso = ((_si.get("nivel") or 0) >= _us) or (_chr.get("estado") == "critico")
    for n, L in ((1, "SAG1"), (2, "SAG2")):
        a = AL.get(L) or {}
        te = a.get("techo") or {}
        est = te.get("estado") or ("apc_fuera" if not a.get("apc_on") else te.get("causa"))
        hol = te.get("holgura") or {}
        tph, lim = a.get("tph"), a.get("lim_oper")
        if est is None or tph is None:
            continue
        zona = ZONA.get(est, "{L}").format(L=L, n=n)
        pz = a.get("peso") or {}; pb = a.get("pebbles") or {}
        _hf = {k: v for k, v in hol.items() if k in ("peso", "pebbles", "potencia") and v is not None}
        _hm = min(_hf, key=_hf.get) if _hf else None
        det = {"lim": (f"TPH {tph:,.0f} en su target {lim:,.0f} t/h" + (f" · el molino tiene holgura de ~{_hf[_hm]:,.0f} t/h (lo más cercano: {NOMBRE[_hm][0].lower() + NOMBRE[_hm][1:]})" if _hm and _hf[_hm] > 0 else "")) if lim else "",
               "peso": f"peso {(pz.get('pv') or 0):,.0f} t · proyección a {(pz.get('margen_ss_t') or 0):,.0f} t del límite APC {(pz.get('hi_apc') or 0):,.0f} t",
               "pebbles": f"pebbles {(pb.get('pv') or 0):,.0f} t/h vs límite APC {(pb.get('lim_apc') or 0):,.0f} t/h",
               "potencia": f"potencia {((te.get('potencia') or {}).get('pv') or 0):.1f} de {((te.get('potencia') or {}).get('max') or 0):.1f} MW",
               "apc_fuera": "el APC no está controlando la línea", "bajo": f"TPH {tph:,.0f} bajo un techo de {te.get('techo') or 0:,.0f} t/h",
               "optimizador": "el optimizador de planta fija un objetivo bajo el target"}.get(est, "")
        if est == "sobre":
            cand = {k: v for k, v in hol.items() if k in ("peso", "pebbles", "potencia") and v is not None}
            if cand:
                c = min(cand, key=cand.get)
                zona = ZONA.get(c, "{L}").format(L=L, n=n)
                det = f"TPH sobre el techo del modelo; la más cercana: {NOMBRE[c].lower()} ({cand[c]:+,.0f} t/h)"
                if cand[c] < 0:
                    est_sev = "media"
                    vig.append(f"{L}: {NOMBRE[c].lower()} {-cand[c]:,.0f} t/h sobre su capacidad: si se mantiene, el APC recorta TPH")
        sev = "alta" if est in ("peso", "pebbles", "potencia", "apc_fuera") else ("media" if est in ("lim", "bajo", "optimizador") else "baja")
        if est == "lim" and _hm and _hf[_hm] >= 50:
            sev = "baja"
        if est == "sobre" and locals().get("est_sev"):
            sev = est_sev; est_sev = None
        manda.append({"linea": L, "codigo": est, "texto": NOMBRE.get(est, est), "detalle": det, "zona": zona, "severidad": sev,
                      "holgura": {k: _r(v) for k, v in hol.items()}, "pct_anio": _pct(A, L, est), "t_mes_anio": _costo(A, L, est),
                      "pct_24h": (te.get("pct_24h") or {}).get(est)})
        if est == "lim" and lim:
            h = min(hol.get("peso") or 0, hol.get("pebbles") or 0, hol.get("potencia") or 999)
            mg = pz.get("margen_ss_t")
            if mg is not None and mg < 15:
                vig.append(f"{L}: proyección del peso a {mg:,.0f} t del límite APC; desde ~15 t el APC empieza a recortar (historia: −60 a −90 t/h)")
            if h >= 80 and (mg is None or mg >= 15) and not silo_tenso:
                d = int(min(h, 200) * 0.75 // 25 * 25)
                k, toca, nn = _realizable(A, L, h)
                if d >= 50:
                    mov.append({"linea": L, "variable": f"Límite TPH {L} (target DCS)", "actual": _r(lim), "propuesto": _r(lim + d), "unidad": "t/h",
                                "efecto_tph": _r(d * k), "prioridad": 2,
                                "por_que": f"peso y pebbles con {h:,.0f} t/h de holgura; en la historia se realizó {100 * k:.0f} % del aumento"
                                           + (f" y el peso pasó a mandar {toca} % de las veces (n={nn})" if toca is not None else "")})
        elif est == "peso":
            rpm, rpm_hi, eq = a.get("rpm"), a.get("rpm_hi"), (pz.get("rpm_equiv_th_por_0p1"))
            pot_h = hol.get("potencia") or 0
            if silo_tenso:
                vig.append(f"{L}: el peso manda, pero no subir velocidad: con el silo en {_si.get('nivel') or 0:.0f} % más rpm purga más pebbles")
            elif rpm and rpm_hi and rpm < rpm_hi - 0.1 and eq and pot_h > eq:
                mov.append({"linea": L, "variable": f"Velocidad {L}", "actual": _r(rpm, 2), "propuesto": _r(rpm + 0.1, 2), "unidad": "rpm",
                            "efecto_tph": _r(eq * 0.5), "prioridad": 1,
                            "por_que": f"el peso manda; +0.1 rpm libera ~{eq:,.0f} t/h en el modelo del APC (se asume la mitad); potencia con {pot_h:,.0f} t/h de holgura"})
            if (pz.get("pendiente_t_h") or 0) > 20:
                vig.append(f"{L}: peso subiendo {(pz.get('pendiente_t_h') or 0):,.0f} t/h; si la proyección pasa el límite, el APC recorta TPH")
        elif est == "pebbles":
            vig.append(f"{L}: pebbles en el límite del APC ({(pb.get('pv') or 0):,.0f}/{(pb.get('lim_apc') or 0):,.0f} t/h); el límite baja si sube el silo")
        elif est == "apc_fuera":
            mov.append({"linea": L, "variable": f"APC {L}", "actual": "fuera", "propuesto": "en línea", "unidad": "", "efecto_tph": None, "prioridad": 1,
                        "por_que": "con el APC fuera la línea no empuja al techo; reconectar cuando la línea esté estable"})
        elif est == "bajo" and te.get("techo"):
            vig.append(f"{L}: {te.get('techo') - tph:,.0f} t/h bajo el techo sin restricción activa: revisar el target del optimizador")
    SQL = ((J.get("secuencia") or {}).get("lineas") or {})
    for L in ("SAG1", "SAG2"):
        q = SQL.get(L) or {}
        al = q.get("alerta_sobrecarga")
        a = AL.get(L) or {}; pz = a.get("peso") or {}
        if al and al.get("nivel") == "aviso":
            vig.append(f"{L}: aviso de sobrecarga — peso {al['peso']:,.0f} t subiendo {al['dw_t_min']:.1f} t/min con la potencia bajando; " + (f"corte del DCS en ~{al['eta_min']} min si sigue" if al.get('eta_min') is not None else "vigilar el corte del DCS si sigue"))
            manda.insert(0, {"linea": L, "codigo": "sobrecarga", "texto": "Aviso de sobrecarga", "zona": L, "severidad": "media",
                             "detalle": f"peso {al['peso']:,.0f} t subiendo {al['dw_t_min']:.1f} t/min, potencia {al['dk_mw_15']:+.1f} MW en 15 min; {al['peso_hh']:,.0f} t" + (f" en ~{al['eta_min']} min" if al.get('eta_min') is not None else ""),
                             "holgura": None, "pct_anio": None, "t_mes_anio": None, "pct_24h": None, "eta_min": al.get("eta_min")})
        elif al:
            g = pz.get("ganancias_t_min") or {}
            g_rpm, g_tph = abs(g.get("rpm") or 10.87), (g.get("tph") or 0.0104)
            dw = max(0.0, al.get("dw_t_min") or 0.0)
            rpm, rpm_hi = al.get("rpm") or a.get("rpm"), al.get("rpm_hi") or a.get("rpm_hi")
            d_rpm = min(round(dw / g_rpm + 0.05, 2), 0.2, max(0.0, round((rpm_hi or 0) - (rpm or 0) - 0.05, 2))) if rpm and rpm_hi else 0.0
            resto = max(0.0, dw - d_rpm * g_rpm)
            d_tph = int(-(-resto / g_tph // 50) * 50) if resto > 0 else 0
            eta = al.get("eta_min")
            vig[:] = [v for v in vig if not v.startswith(f"{L}: el peso manda, pero no subir")]
            manda.insert(0, {"linea": L, "codigo": "sobrecarga", "texto": "Sobrecarga del molino", "zona": L, "severidad": "alta",
                             "detalle": f"peso {al['peso']:,.0f} t subiendo {dw:.1f} t/min, potencia {al['dk_mw_15']:+.1f} MW en 15 min, velocidad {al['dr_rpm_15']:+.2f} rpm"
                                        + (f": llega a {al['peso_hh']:,.0f} t (corte del DCS) en ~{eta} min" if eta is not None else ""),
                             "holgura": None, "pct_anio": None, "t_mes_anio": None, "pct_24h": None, "eta_min": eta})
            if d_rpm >= 0.05:
                mov.append({"linea": L, "variable": f"Velocidad {L}", "actual": rpm, "propuesto": round(rpm + d_rpm, 2), "unidad": "rpm",
                            "efecto_tph": None, "prioridad": -2,
                            "por_que": f"sobrecarga: +{d_rpm:.2f} rpm baja el peso ~{d_rpm * g_rpm:.1f} t/min (ganancia del APC); evita el corte del DCS en ~{eta} min"
                                       + (" — prima sobre el silo: un corte cuesta más que la purga de pebbles" if silo_tenso else "")})
            if d_tph >= 50 and a.get("lim_oper"):
                mov.append({"linea": L, "variable": f"Límite TPH {L} (target DCS)", "actual": a.get("lim_oper"), "propuesto": a.get("lim_oper") - d_tph, "unidad": "t/h",
                            "efecto_tph": -d_tph, "prioridad": -1,
                            "por_que": f"lo que la velocidad no alcanza a compensar ({resto:.1f} t/min); se devuelve al bajar el peso"})
        nfe = q.get("n_fe")
        if nfe is not None and nfe <= 2 and (a.get("tph") or 0) > 500:
            circ.append({"codigo": "alimentadores", "texto": f"{L} con {nfe} alimentadores", "zona": "acopio", "severidad": "media",
                         "detalle": f"{L} se alimenta con {nfe} de 4 alimentadores: sin respaldo y con riesgo de segregación del acopio"})
    margenes = {}
    for L in ("SAG1", "SAG2"):
        a_ = AL.get(L) or {}; te_ = a_.get("techo") or {}; po = te_.get("potencia") or {}
        rpm_, rhi = a_.get("rpm"), a_.get("rpm_hi")
        pv, pmx = po.get("pv"), po.get("max") or po.get("max_practico")
        axb = (a_.get("granulometria") or {}).get("axb")
        m = {"rpm": rpm_, "rpm_hi": rhi, "d_rpm": _r((rhi - rpm_), 2) if rpm_ and rhi else None,
             "pot_mw": pv, "pot_max_mw": pmx, "d_pot_mw": _r((pmx - pv), 1) if pv and pmx else None,
             "axb": axb, "duro": bool(axb is not None and axb <= AXB_DURO)}
        margenes[L] = m
        poco = (m["d_rpm"] is not None and m["d_rpm"] <= 0.4) or (m["d_pot_mw"] is not None and m["d_pot_mw"] <= 1.0)
        if m["duro"] and poco and (a_.get("tph") or 0) > 500:
            circ.append({"codigo": "margen", "texto": f"{L} sin margen para mineral duro", "zona": L,
                         "severidad": "alta" if ((m["d_pot_mw"] or 9) <= 0.5 or (m["d_rpm"] or 9) <= 0.2) else "media",
                         "detalle": f"Axb {axb:.1f} (tercil duro): quedan {m['d_rpm'] if m['d_rpm'] is not None else '—'} rpm y "
                                    f"{m['d_pot_mw'] if m['d_pot_mw'] is not None else '—'} MW; si el mineral sigue endureciendo ya no hay "
                                    f"velocidad ni potencia para compensar y el TPH cae por peso"})
    for L in ("SAG1", "SAG2"):
        mi = (((J.get("secuencia") or {}).get("lineas") or {}).get(L) or {}).get("mineral") or {}
        u, du, mg = mi.get("ucs"), mi.get("ucs_2h"), mi.get("rpm_margen")
        if u is None:
            continue
        sube = du is not None and du >= 5
        alto = u >= 80
        sin_v = mg is not None and mg <= 0.1
        if alto and (sube or u >= 85) and sin_v:
            try:
                import secuencia as _sq
                ef = _sq.efecto_mineral(L, {"ucs": u - (du or 0)}, {"ucs": u}) if sube else None
            except Exception:
                ef = None
            tph = (AL.get(L) or {}).get("tph") or 0
            dce = ef["ce"]["total"] if ef else None
            dt = ef["tph"]["total"] / 100 * tph if ef and tph else None
            txt = (f"UCS {u:.0f} MPa" + (f" (+{du:.0f} en 2 h)" if sube else "") + f", hipógeno {mi.get('hip_pct')} %, Axb {mi.get('axb')}"
                   + f"; velocidad a {mg:.2f} rpm del máximo"
                   + (f": se espera CE {dce:+.1f} % y TPH {dt:+,.0f} t/h" if dce is not None and dt is not None else ""))
            circ.append({"codigo": "mineral", "texto": f"{L}: mineral más competente sin margen de velocidad", "zona": L,
                         "severidad": "alta" if (u >= 85 or (du or 0) >= 10) else "media", "detalle": txt})
            vig.append(f"{L}: entra mineral más competente ({txt}). Con la velocidad al máximo el APC solo puede bajar TPH: "
                       f"{'mantener peso dentro del límite y no subir el límite de TPH' if L == 'SAG1' else 'evitar sobrecarga (peso bajo el límite) y operar con 3 alimentadores'}; "
                       "llevar más chancado fino y cargar las chancadoras de pebbles")
    si = (E.get("silo") or {}); niv, acum = si.get("nivel"), si.get("acum_tph")
    us = _umbral_silo(A)
    run = lambda k: bool((E.get(k) or {}).get("run")) and ((E.get(k) or {}).get("kw") or 0) > 150
    paradas = [c for c in ("CR-001", "CR-002") if E.get(c) and not run(c)]
    if niv is not None and niv >= us:
        t84 = ((84 - niv) * 7.0 / acum * 60) if (acum and acum > 0 and niv < 84) else None
        circ.append({"codigo": "silo", "texto": "Silo de pebbles", "zona": "silo", "severidad": "alta" if niv >= 80 else "media",
                     "detalle": f"silo {niv:.0f} % ({acum:+,.0f} t/h); desde {us:.0f} % el TPH empieza a caer (historia)" + (f"; 84 % en ~{t84:.0f} min" if t84 else "")})
    for c in paradas:
        circ.append({"codigo": "chancadora", "texto": f"{c} detenida", "zona": c.replace("-", ""), "severidad": "alta" if (acum or 0) > 0 else "media",
                     "detalle": f"una chancadora en servicio; silo {acum or 0:+,.0f} t/h"})
        if (acum or 0) > 0:
            mov.append({"linea": "circuito", "variable": f"Arrancar {c}", "actual": "detenida", "propuesto": "en marcha", "unidad": "", "efecto_tph": None, "prioridad": 0,
                        "por_que": f"el silo acumula {acum:,.0f} t/h con una chancadora; sin ella el límite de pebbles del APC baja al subir el silo"})
    kw = {c: ((E.get(c) or {}).get("kw") or 0) for c in ("CR-001", "CR-002")}
    for c, o in (("CR-001", "CR-002"), ("CR-002", "CR-001")):
        if c not in paradas and run(c) and kw[c] < 400 and kw[o] > 700 and (niv or 0) >= us:
            circ.append({"codigo": "chancadora_vacia", "texto": f"{c} en vacío", "zona": c.replace("-", ""), "severidad": "alta",
                         "detalle": f"{c} {kw[c]:,.0f} kW vs {o} {kw[o]:,.0f} kW con el silo en {niv:.0f} %"
                                    + (f"; falta chancado ~{(_chr.get('req') or 0) - (_chr.get('cap') or 0):,.0f} t/h" if _chr.get('req') and _chr.get('cap') else "")})
            mov.append({"linea": "circuito", "variable": f"Cargar {c} (feeder {c.replace('CR', 'FE')}, chute, taza)", "actual": f"{kw[c]:,.0f} kW",
                        "propuesto": "≥ 700 kW", "unidad": "", "efecto_tph": None, "prioridad": 0,
                        "por_que": f"el chancado es el cuello: {o} al máximo y el silo sube; en la historia desde {us:.0f} % el TPH cae 3–9 %"})
    ch = J.get("chancado") or {}
    chr_ = (ch.get("rec") or {}) if isinstance(ch, dict) else {}
    kw = {c: ((E.get(c) or {}).get("kw") or 0) for c in ("CR-001", "CR-002")}
    cargada = {c: kw[c] >= 600 for c in kw}
    marcha = {c: run(c) for c in kw}
    n_carg = sum(cargada.values())
    estado_ch = ("ambas cargadas" if n_carg == 2 else
                 "una cargada y otra en vacío" if n_carg == 1 and all(marcha.values()) else
                 "una sola en marcha" if sum(marcha.values()) == 1 else "sin chancado" if not any(marcha.values()) else "ambas en vacío")
    req, cap = chr_.get("req"), chr_.get("cap")
    deficit = (req - cap) if (req and cap) else None
    sube = (acum or 0) > 10
    faja = (E.get("balanzas") or {}).get("WIT018") or AP.get("faja")
    duro = any(((AL.get(L) or {}).get("granulometria") or {}).get("axb") is not None
               and ((AL.get(L) or {}).get("granulometria") or {}).get("axb") <= AXB_DURO for L in ("SAG1", "SAG2"))
    gatillo = (niv or 0) >= (65 if n_carg < 2 else 75) and sube or (faja or 0) > 1210
    if gatillo and not any(m["linea"] == "circuito" for m in mov):
        for c in ("CR-001", "CR-002"):
            if not cargada[c]:
                mov.append({"linea": "circuito", "variable": f"{'Arrancar' if not marcha[c] else 'Cargar'} {c}", "actual": f"{kw[c]:,.0f} kW",
                            "propuesto": "≥ 700 kW", "unidad": "", "efecto_tph": None, "prioridad": 0,
                            "por_que": f"el circuito está diseñado para operar con ambas chancadoras ({estado_ch}); "
                                       + (f"faltan ~{deficit:,.0f} t/h de chancado" if deficit and deficit > 0 else "recupera holgura de chancado")})
    if gatillo:
        mg = {L: ((AL.get(L) or {}).get("peso") or {}).get("margen_ss_t") for L in ("SAG1", "SAG2")}
        pb = {L: (((AL.get(L) or {}).get("pebbles") or {}).get("pv") or 0) for L in ("SAG1", "SAG2")}
        sobre = {m_["linea"] for m_ in manda if m_.get("codigo") == "sobrecarga"}
        if "SAG1" not in sobre and mg["SAG1"] is not None and mg["SAG1"] >= 15:
            rpm1 = (AL.get("SAG1") or {}).get("rpm")
            if rpm1:
                mov.append({"linea": "SAG1", "variable": "Velocidad SAG1", "actual": rpm1, "propuesto": round(rpm1 - 0.2, 2), "unidad": "rpm",
                            "efecto_tph": -23, "prioridad": 1,
                            "por_que": f"silo {niv or 0:.0f} % y subiendo con {estado_ch}: −0.2 rpm saca ~37 t/h de pebbles (SAG1 saca 1.7 t/h de pebbles por t/h de TPH, SAG2 1.1); "
                                       f"el peso tiene {mg['SAG1']:.0f} t de margen"})
        else:
            Lp = max(pb, key=pb.get)
            lim = (AL.get(Lp) or {}).get("lim_oper")
            if lim:
                mov.append({"linea": Lp, "variable": f"Límite TPH {Lp} (target DCS)", "actual": lim, "propuesto": lim - 100, "unidad": "t/h",
                            "efecto_tph": -100, "prioridad": 1,
                            "por_que": f"silo {niv or 0:.0f} % y subiendo con {estado_ch}; el peso está sin margen, así que bajar velocidad cargaría el molino: "
                                       f"se baja TPH en la línea con más pebbles ({pb[Lp]:,.0f} t/h)"})
        if duro and (niv or 0) >= 70:
            vig.insert(0, "Mineral duro con el silo alto: el retorno de pebbles sale más grueso y carga el molino (peso → velocidad → más pebbles). "
                       "En la campaña C8, con Axb ≤ 38.5, el TPH de SAG1 cae −6 % y el consumo sube +7 % con el silo > 70 % vs < 60 %: la palanca es el chancado, no la velocidad")
    out_ch = {"estado": estado_ch, "kw": kw, "deficit_tph": None if deficit is None else round(deficit), "silo": niv, "silo_sube": sube}
    hv = E.get("HV041") or {}
    if hv.get("ch5") and not hv.get("cv11"):
        circ.append({"codigo": "bypass", "texto": "HV041 desviando a CH-005", "zona": "HV041", "severidad": "media",
                     "detalle": "pebbles sin chancar van a CV-003 (bypass)"})
    faja = (E.get("balanzas") or {}).get("WIT018") or AP.get("faja")
    if faja and faja > 1260:
        circ.append({"codigo": "faja", "texto": "Faja CV-001 cerca del HH", "zona": "colectora", "severidad": "alta",
                     "detalle": f"WIT018 {faja:,.0f} t/h; sobre 1 400 se corta la alimentación de ambos SAG"})
    ch = J.get("chancado") or {}
    acc = (ch.get("rec") or {}).get("accion") if isinstance(ch, dict) else None
    if (niv or 0) >= us and acc:
        vig.append(f"Chancado: {acc}")
    mov = sorted(mov, key=lambda m: (m["prioridad"], -abs(m["efecto_tph"] or 0)))[:3]
    gan = sum(m["efecto_tph"] or 0 for m in mov)
    if mov:
        m = mov[0]
        tit = f"{m['variable']}: {m['actual']} → {m['propuesto']} {m['unidad']}".strip() + (f" ({m['efecto_tph']:+,.0f} t/h)" if m.get("efecto_tph") else "")
    elif circ:
        tit = f"{circ[0]['texto']}: {circ[0]['detalle']}"
    else:
        tit = "Mantener: sin movimiento con ganancia clara"
    V = (A.get("validacion") or {}).get("lineas") or {}
    val = {L: {k: (V.get(L) or {}).get(k) for k in ("mae_th", "mae_naive_th", "dentro_60_pct")} for L in ("SAG1", "SAG2")}
    AA = A.get("aprendido") or {}
    res = {"lineas": {L: {"pct": {k: v for k, v in ((AA.get("lineas") or {}).get(L) or {}).get("pct_estado", {}).items()},
                          "t_mes": ((AA.get("lineas") or {}).get(L) or {}).get("t_mes_bajo_target"),
                          "axb": (((AA.get("lineas") or {}).get(L) or {}).get("estado_por_axb") or {}).get("tph_p50"),
                          "axb_cortes": (((AA.get("lineas") or {}).get(L) or {}).get("estado_por_axb") or {}).get("cortes")} for L in ("SAG1", "SAG2")},
           "silo": AA.get("silo"), "silo_umbral": AA.get("silo_umbral"), "oportunidades": A.get("oportunidades"),
           "val_mes": {L: {k: v.get("mae") for k, v in (((A.get("validacion") or {}).get("lineas") or {}).get(L) or {}).get("por_mes", {}).items()} for L in ("SAG1", "SAG2")},
           "acierto": {L: {k: (((A.get("validacion") or {}).get("lineas") or {}).get(L) or {}).get(k) for k in ("acierto_peso", "acierto_pebbles", "dentro_60_pct", "dentro_120_pct", "sesgo_th")} for L in ("SAG1", "SAG2")}}
    SQ_ = J.get("secuencia") or {}
    causa = [t for t in (SQ_.get("ahora") or []) if not t.startswith("Sin ")]
    return {"chancado": out_ch, "margenes": margenes, "causa": causa, "aprendido": res, "ts": (AP.get("ts") or J.get("ts")), "titulo": tit, "manda": manda, "circuito": circ, "movimientos": mov,
            "ganancia_tph": _r(gan), "vigilar": vig[:3], "validacion": val, "aprendido_periodo": A.get("periodo")}