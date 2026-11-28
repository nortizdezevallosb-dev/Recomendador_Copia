from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/gestion.py'
import json
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path("/home/datalab/.ioc_estado")
REGLAS_F = BASE / "app" / "reglas_aprendidas.json"
CRIT_F = BASE / "granulometria" / "criterio_pebbles_ultimo.json"
MIN_F = BASE / "mineral_local" / "mineral_1min.parquet"
CR_PARADA, CR_CARGA = 150.0, 450.0
def _leer_json(f, defecto=None):
    try:
        return json.loads(Path(f).read_text(encoding="utf-8"))
    except Exception:
        return defecto if defecto is not None else {}
def _mineral():
    try:
        M = pd.read_parquet(MIN_F).iloc[-1]
        g = lambda k: (None if pd.isna(M.get(k)) else float(M.get(k)))
        return {"axb": g("IOC.PILE31.AXB_ALINEADO"), "axb60": g("IOC.PILE31.AXB_P60"), "axb120": g("IOC.PILE31.AXB_P120"),
                "cpy": g("IOC.PILE31.CPY_ALINEADO"), "cpy60": g("IOC.PILE31.CPY_P60"), "cpy120": g("IOC.PILE31.CPY_P120")}
    except Exception:
        return {}
def _acc(prio, regla, titulo, accion, porque, impacto=None):
    return {"prioridad": prio, "regla": regla, "titulo": titulo, "accion": accion, "porque": porque, "impacto": impacto}
def _recirculacion(J, RG):
    rc = RG.get("recirculacion") or {}
    dur90 = rc.get("dur_min_p90") or 45
    out = []
    for L in ("SAG1", "SAG2"):
        p = (((J.get("apc") or {}).get("lineas") or {}).get(L) or {}).get("peso") or {}
        pv, hi = p.get("pv"), p.get("hi_dcs")
        if pv is None or hi is None:
            continue
        v_real = (p.get("pendiente_t_h") or 0) / 60.0
        v75 = ((rc.get("peso_t_min_p75") or {}).get(L)) or 0.0
        v50 = ((rc.get("peso_t_min_p50") or {}).get(L)) or 0.0
        v = max(v_real, v75, 0.05)
        t_lim = (hi - pv) / v if hi > pv else 0.0
        g = ((p.get("ganancias_t_min") or {}).get("tph")) or 0.013
        baja = int(min(300, max(20, np.ceil((max(v_real, v50) / g) / 10.0) * 10))) if g > 0 else 150
        txt = f"peso {pv:,.0f} t, límite DCS {hi:,.0f} t, sube ~{v:.1f} t/min → llega en ~{t_lim:.0f} min (recirculación típica {rc.get('dur_min_p50') or 17:.0f}–{dur90:.0f} min)"
        if t_lim < dur90:
            out.append(_acc(1, "R3", f"{L}: el peso llega al límite antes de cerrar la recirculación",
                            f"Bajar el target de TPH del DCS del {L} ~{baja} t/h ahora (compensa la subida del peso), en vez de cortar a mínimo después",
                            txt + ". Regla de proceso con la ganancia del APC; no validada con la historia"))
        else:
            out.append(_acc(3, "R3", f"{L}: peso con margen", "Mantener; vigilar el peso mientras dure la recirculación", txt))
    return out
def gestionar(J, dir_estado, ahora):
    D = J.get("diagnostico") or {}
    if not D or D.get("error"):
        return {"modo": "sin dato", "acciones": [], "error": "sin diagnóstico en este ciclo"}
    P = D.get("planta") or {}
    LN = D.get("lineas") or {}
    RG = _leer_json(REGLAS_F)
    crit = _leer_json(CRIT_F)
    mi = _mineral()
    est_f = Path(dir_estado) / "gestion_estado.json"
    st = _leer_json(est_f, {})
    ahora = pd.Timestamp(ahora)
    kw = P.get("cr_kw") or {}
    kwmax = P.get("cr_kw_max45") or {}
    estados = P.get("chancadoras") or {}
    mantto = _leer_json(BASE / "granulometria" / "criterio_pebbles_mantto.json", {})
    abierta = bool(st.get("contingencia"))
    parada = [k for k, v in kw.items() if v is not None and v < CR_PARADA and mantto.get(k) != 0
              and ((kwmax.get(k) or 0) > CR_CARGA or (abierta and k in (st["contingencia"].get("cr") or [])))]
    bypass = bool(P.get("bypass"))
    ctrl = {L: (LN.get(L) or {}).get("ctrl") or {} for L in ("SAG1", "SAG2")}
    if abierta and (ahora - pd.Timestamp(st["contingencia"]["inicio"])).total_seconds() > 6 * 3600:
        st.pop("contingencia", None); abierta = False; parada = []
    if (parada or bypass) and not st.get("contingencia"):
        prev = st.get("normal_previo") or {}
        st["contingencia"] = {"inicio": str(ahora), "cr": parada, "previo": prev}
    elif parada and st.get("contingencia"):
        st["contingencia"]["cr"] = sorted(set((st["contingencia"].get("cr") or []) + parada))
    if not (parada or bypass) and st.get("contingencia"):
        st["recuperacion"] = {"inicio": str(ahora), **st["contingencia"]}
        st.pop("contingencia", None)
    if not (parada or bypass) and not st.get("contingencia"):
        normal = all((ctrl[L].get("apc_on") and (ctrl[L].get("lin") or -1) < -0.5 and (ctrl[L].get("p_slot") or 0) >= 650) for L in ctrl)
        if normal:
            st["normal_previo"] = {L: {"tg": ctrl[L].get("tg"), "p_slot": ctrl[L].get("p_slot")} for L in ctrl}
            if st.get("recuperacion"):
                st["ultima_recuperacion_min"] = round((ahora - pd.Timestamp(st["recuperacion"]["inicio"])).total_seconds() / 60)
                st.pop("recuperacion", None)
    acciones = []
    if st.get("contingencia"):
        modo = "contingencia"
        t0 = pd.Timestamp(st["contingencia"]["inicio"]); m = round((ahora - t0).total_seconds() / 60)
        caidas_cont = st["contingencia"].get("cr") or []
        otras = [k for k in ("CR001", "CR002") if k not in parada and k not in caidas_cont]
        for k in otras:
            if (kw.get(k) or 0) < CR_CARGA:
                acciones.append(_acc(1, "R1", f"Cargar {k}",
                                     f"Asegurar que {k} tome TODA la carga de pebbles (alimentador / compuerta / desvío hacia {k})",
                                     f"{', '.join(parada) or 'Una chancadora'} fuera hace {m} min y {k} está {estados.get(k, '—')}. "
                                     f"Histórico: la otra toma la carga solo en el {RG.get('R1_otra_toma_carga_pct', 29)} % de los casos; "
                                     f"cuando la toma, la pérdida típica baja de {RG.get('R1_perdida_p50_no', 541):,.0f} a {RG.get('R1_perdida_p50_si', 419):,.0f} t",
                                     f"~{RG.get('R1_perdida_p50_no', 541) - RG.get('R1_perdida_p50_si', 419):,.0f} t por evento"))
        if bypass:
            causa = P.get("recirc_causa") or "compuerta HV041 cerrada"
            acciones.append(_acc(1, "R2", "Pebbles recirculando sin chancar",
                                 ("Revisar la causa del enclavamiento de la HV041 (chancadora, chute, faja) y abrirla apenas se libere"
                                  if "enclavamiento" in causa else
                                  "La HV041 abre sola cuando el hopper baje a ~69 %: asegurar que la chancadora disponible tome TODA la carga para vaciarlo"),
                                 f"Causa: {causa}. "
                                 f"Retorno {P.get('chancado') or 0:,.0f} t/h con ambas chancadoras sin carga. Pasa en el {RG.get('R2_bypass_pct', 88)} % de las "
                                 f"contingencias (~{RG.get('R2_bypass_min_p50', 22):.0f} min típicos) y carga el molino: el peso sube "
                                 f"~{(RG.get('R3_peso_sube_t_p50') or {}).get('SAG1', 64):.0f} t en el SAG1 y ~{(RG.get('R3_peso_sube_t_p50') or {}).get('SAG2', 36):.0f} t en el SAG2"))
        if bypass:
            acciones += _recirculacion(J, RG)
            cortada = [L for L in ("SAG1", "SAG2") if ((LN.get(L) or {}).get("tph") or 0) < 1500]
            if len(cortada) == 1:
                otra = "SAG2" if cortada[0] == "SAG1" else "SAG1"
                acciones.append(_acc(1, "R8", f"Todo el retorno va al {otra}",
                                     f"Con el {cortada[0]} cortado y recirculando, el {otra} recibe todo el retorno sin chancar: bajar su target y vigilar su retorno (HH 1,325 t/h)",
                                     "24-oct 15:32: el retorno al SAG2 llegó a 1,437 t/h con el SAG1 cortado"))
        else:
            acciones.append(_acc(2, "R3", "Vigilar peso", "Si el peso proyectado del APC llega al límite alto del DCS, bajar el target de TPH del DCS en vez de cortar a mínimo",
                                 "Con la chancadora fuera el peso puede subir rápido; el 24-oct se cortó el SAG1 a 438 t/h"))
    elif st.get("recuperacion"):
        modo = "recuperación"
        prev = (st["recuperacion"].get("previo") or {})
        for L in ("SAG1", "SAG2"):
            c = ctrl[L]; pv = prev.get(L) or {}
            if c.get("p_slot") is not None and c["p_slot"] < 650:
                acciones.append(_acc(1, "R4", f"Devolver límite de pebbles {L}",
                                     f"Subir el límite de pebbles del {L} de {c['p_slot']:,.0f} a {pv.get('p_slot') or 750:,.0f} t/h — en AMBAS líneas a la vez",
                                     f"La chancadora ya volvió. Histórico: el SAG1 se devuelve ~{RG.get('R4_SAG1_despues_min_p50', 45):.0f} min después que el SAG2 en todos los casos; hoy costó ~180 t"))
            if c.get("lin") is not None and abs(c["lin"]) < 0.5:
                acciones.append(_acc(1, "R5", f"Reactivar maximización {L}", f"Volver el coeficiente lineal del TPH del {L} a −1",
                                     f"Con 0 el APC no sube el TPH. Histórico: apagada en el {RG.get('R5_sin_max_pct', 59)} % de los eventos, ~{RG.get('R5_sin_max_min_p50', 32):.0f} min"))
            if not c.get("apc_on"):
                pend = []
                if c.get("p_slot") is not None and c["p_slot"] < 650:
                    pend.append(f"límite de pebbles en {c['p_slot']:,.0f}")
                if c.get("lin") is not None and abs(c["lin"]) < 0.5:
                    pend.append("maximización apagada")
                if pend:
                    acciones.append(_acc(1, "R6", f"APC {L} fuera (rampa manual)",
                                         f"Antes de reconectar el APC del {L}, corregir: {', '.join(pend)}. Si se conecta así, recorta el TPH",
                                         f"Histórico: con el APC conectado y límite de pebbles reducido el TPH baja ~{abs(RG.get('R6_tph_10min_apc_on_lim_peb_reducido', 179)):.0f} t/h cada 10 min; "
                                         f"por eso el operador lo saca y rampea a mano (+{RG.get('R6_tph_10min_apc_fuera', 344):.0f} t/h cada 10 min)"))
                else:
                    acciones.append(_acc(2, "R6", f"APC {L} fuera (rampa manual)",
                                         f"Reconectar el APC del {L} cuando el TPH esté a menos de ~100 t/h del target y el peso bajo su límite alto del APC",
                                         "Los límites ya están normales: el APC puede tomar la rampa sin recortar"))
            if pv.get("tg") and c.get("tg") and c["tg"] < pv["tg"] - 20:
                acciones.append(_acc(2, "R7", f"Volver target {L}", f"Subir el target de TPH del DCS del {L} de {c['tg']:,.0f} a {pv['tg']:,.0f} t/h en pasos de 50",
                                     "Es el valor que tenía antes de la contingencia"))
        if not acciones:
            acciones.append(_acc(3, "R7", "Recuperación sin pendientes", "Dejar que el APC suba solo hasta su techo", "Límites y APC ya normales"))
    else:
        modo = "normal"
    if bypass:
        pass
    elif crit.get("nivel") in ("actuar", "crítico"):
        acciones.append(_acc(1 if crit["nivel"] == "crítico" else 2, "P1", f"Hopper/faja en riesgo ({crit['nivel']})", crit.get("recomendacion", ""),
                             f"Sin acción el hopper llega a {crit.get('hopper_max_sin_accion') or 0:.0f} % en 2 h (límite APC {((crit.get('limites') or {}).get('hop') or 84):.0f} %)"))
    elif crit.get("nivel") == "alerta":
        vac = [k for k, v in estados.items() if v == "en vacío"]
        acciones.append(_acc(3, "P2", "Hopper en alerta", (f"Asegurar que {', '.join(vac)} esté lista para tomar carga" if vac else "Vigilar el hopper"),
                             f"Sin acción el hopper llega a {crit.get('hopper_max_sin_accion') or 0:.0f} % en 2 h"))
    for a in (P.get("alertas") or []):
        if "disponible sin carga" in a:
            acciones.append(_acc(2, "R1", "Chancadora sin tomar carga", "Revisar alimentador, chute o taza", a))
        elif "HV041" in a:
            acciones.append(_acc(2, "R9", "Evitar la recirculación", "Cargar la chancadora disponible ahora para que el hopper no llegue a ~81 %", a))
        elif "Faja 3" in a or "Retorno al SAG" in a:
            acciones.append(_acc(1, "R10", "Retorno cerca del trip", "Bajar el target de la línea que recibe más retorno; no cargar más la faja 3", a))
    mr = crit.get("min_a_recirc_sin_accion")
    if not bypass and mr is not None and mr <= 60:
        acciones.append(_acc(2, "P3", f"Recirculación en ~{mr} min", "Cargar la chancadora disponible o aplicar la acción del criterio de pebbles para no llegar a ~81 %",
                             "El modelo dinámico proyecta el hopper en el umbral de cierre de la HV041"))
    endurece = False
    if mi.get("axb") is not None and mi.get("axb60") is not None:
        da = mi["axb60"] - mi["axb"]
        if mi["axb60"] < 40 and da <= -2:
            endurece = True
            acciones.append(_acc(2, "M1", "Viene mineral más duro", "No subir targets; si el peso está a < 30 t/h de su límite, bajar el target del DCS ~50 t/h antes de que llegue",
                                 f"Axb {mi['axb']:.1f} → {mi['axb60']:.1f} en 60 min: más peso y más pebbles"))
        elif da >= 3:
            acciones.append(_acc(3, "M2", "Viene mineral más blando", "Oportunidad de subir targets en pasos de 25–50 t/h cuando llegue",
                                 f"Axb {mi['axb']:.1f} → {mi['axb60']:.1f} en 60 min"))
    if (mi.get("cpy60") or 0) > 0.8 and (mi.get("axb60") or 99) < 40:
        acciones.append(_acc(2, "M3", "Más pebbles en camino", "Llevar el hopper bajo 70 % y tener ambas chancadoras disponibles",
                             f"Calcopirita {mi['cpy60']:.2f} % con Axb {mi['axb60']:.1f} a +60 min: históricamente sube la generación de pebbles (sobre todo SAG1)"))
    if modo == "normal":
        for L in ("SAG1", "SAG2"):
            d = LN.get(L) or {}
            rec = d.get("recomendacion")
            if not rec:
                continue
            if d.get("estado") in ("apc_fuera", "sin_max"):
                acciones.append(_acc(1, "D1", f"{L}: {d.get('restriccion')}", rec, " · ".join(d.get("pasos") or [])[:300]))
            elif d.get("estado") == "techo_dcs" and rec.startswith("Se puede subir"):
                if endurece or crit.get("nivel") in ("alerta", "actuar", "crítico"):
                    acciones.append(_acc(4, "D3", f"{L}: en el target del DCS", "Mantener el target (no subir)",
                                         "Hay margen, pero viene mineral más duro o el hopper está en riesgo"))
                else:
                    acciones.append(_acc(3, "D3", f"{L}: en el target del DCS", rec,
                                         f"Siguiente límite: {d.get('siguiente')} a ~{d.get('holgura_siguiente') or 0:,.0f} t/h"))
            else:
                acciones.append(_acc(4 if d.get("estado") in ("techo_dcs", "subiendo") else 2, "D2", f"{L}: {d.get('restriccion')}", rec,
                                     " · ".join((d.get("pasos") or [])[-1:])[:300]))
    acciones.sort(key=lambda a: a["prioridad"])
    try:
        Path(est_f).write_text(json.dumps(st, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception:
        pass
    return {"ts": str(ahora)[:16], "modo": modo, "acciones": acciones, "mineral": mi,
            "contingencia": st.get("contingencia") or st.get("recuperacion"),
            "reglas": {k: RG.get(k) for k in ("n_contingencias", "por_semana", "R1_otra_toma_carga_pct", "R2_bypass_pct", "R4_SAG1_despues_min_p50", "R6_apc_fuera_pct", "aprendido")},
            "catalogo": RG.get("catalogo")}