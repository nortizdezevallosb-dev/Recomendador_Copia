from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/api_estado.py'
import json
import math
from pathlib import Path
import os
import pandas as pd
LINEAS = ("SAG1", "SAG2")
DIR_ESTADO = Path(os.environ.get("IOC_DIR_ESTADO", "/home/datalab/.ioc_estado/estado_molino/estado"))
FAJA, LIMITE_PEB = 3500, 1300
ELASTICIDAD_TPH = {"SAG1": 0.699, "SAG2": 0.794}
KW_POR_01_RPM = {"SAG1": 294, "SAG2": 356}
VALIDACION = {
    "SAG1": [["Potencia (seguimiento, 1 min)", "595–624 kW · 3.5 %", "ver si el molino consume lo que debe"],
             ["Velocidad → potencia", "r 0.96 · signo 100 % · +294 kW por 0.1 rpm", "cuantitativo: se puede prescribir"],
             ["TPH vs sostenible → peso", "sobre +150 t/h: peso +4 t/h · bajo −150: −4.5 t/h", "dirección y orden: se puede prescribir"],
             ["Velocidad → pebbles", "signo 83 % · purga ×2 los primeros 30 min", "dirección; reservar holgura para la purga"],
             ["TPH → pebbles", "×0.8–0.9 del modelo a 30–90 min", "cuantitativo a 30–90 min"],
             ["Peso → potencia", "+4 kW/t observado; modelo débil", "solo dirección"],
             ["Bolas (balance)", "8–14 % bajo lo medido; se reinicia con cada medición", "referencia; validar con grinding out"]],
    "SAG2": [["Potencia (seguimiento, 1 min)", "764–776 kW · 4.1 %", "ver si el molino consume lo que debe"],
             ["Velocidad → potencia", "r 0.91 · signo 97 % · +356 kW por 0.1 rpm", "cuantitativo: se puede prescribir"],
             ["TPH vs sostenible → peso", "sobre +150 t/h: peso +2.6 t/h · bajo −150: −2.6 t/h", "dirección y orden: se puede prescribir"],
             ["Velocidad → pebbles", "signo 92 % · ×2–4 del modelo", "dirección; el modelo subestima"],
             ["TPH → pebbles", "×0.3–0.4 del modelo (exagera)", "conservador"],
             ["Peso → potencia", "+6 kW/t observado; r 0.37", "solo dirección"],
             ["Bolas (balance)", "8–14 % bajo lo medido; se reinicia con cada medición", "referencia; validar con grinding out"]],
}
def _r(v, d=0):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, d)
def _lista(a, d=0):
    return [] if a is None else [_r(v, d) for v in list(a)]
def _eje(ts: str, n: int, paso="5min") -> list[str]:
    fin = pd.Timestamp(ts).floor(paso)
    return [f"{t:%Y-%m-%d %H:%M}" for t in pd.date_range(end=fin, periods=n, freq=paso)]
def _estado_5min(L: str, idx: list[str]) -> pd.DataFrame | None:
    f = DIR_ESTADO / f"estado_1min_{L}.parquet"
    if not f.exists():
        return None
    E = pd.read_parquet(f)
    return E.resample("5min").mean(numeric_only=True).reindex(pd.to_datetime(idx))
def _suave(xs, k=6):
    out = []
    for i in range(len(xs)):
        w = [v for v in xs[max(0, i - k + 1): i + 1] if v is not None]
        out.append(sum(w) / len(w) if w else None)
    return out
def construir(ctx) -> dict:
    if isinstance(ctx, dict) and "lineas" in ctx:
        A = ctx
    else:
        import vistas
        A = vistas.ahora(ctx)
    ah_est = json.load(open(DIR_ESTADO / "ahora.json")) if (DIR_ESTADO / "ahora.json").exists() else {}
    arr = _arranques()
    tot = A["pebbles"].get("total")
    fj = A["pebbles"].get("faja") or {}
    if fj.get("pv15") is not None:
        tot = fj["pv15"]
    hh = fj.get("hh") or LIMITE_PEB + 100
    lim_peb = fj.get("apc_hi") or (hh - (fj.get("margen") or 190))
    out = {"ts": A["ts"][:16], "fuente": "en vivo", "lineas": {},
           "nota": "Modelos corridos en este proyecto con datos de planta + estado calibrado con mediciones. Prescripción en sombra: la decide el coordinador."}
    for L in LINEAS:
        X = A["lineas"][L]
        n = len(X["potencia"]["serie"]["real"])
        t = _eje(A["ts"], n)
        sp, sc, sb = X["potencia"]["serie"], X["ce"]["serie"], X["pebbles"]["serie"]
        tph = X["tph"]["real"]
        ce_esp = sc["esp"]
        sost = [p / c if p and c else None for p, c in zip(sp["real"], ce_esp)]
        E = _estado_5min(L, t)
        _ls = lambda s: [None if pd.isna(v) else float(v) for v in s]
        J = _ls(E["J"]) if E is not None else [None] * n
        peso = _ls(E["PESO_T"]) if E is not None and "PESO_T" in E else [None] * n
        ult = lambda a: (lambda w: sum(w) / len(w) if w else None)([v for v in (a or [])[-18:] if v is not None][-6:])
        u_tph, u_sost, u_pot, u_ce = ult(tph), ult(_suave(sost)), ult(sp["real"]), ult(ce_esp)
        zv = X["pebbles"].get("real")
        es = ah_est.get(L, {})
        hol = (lim_peb - tot) if tot is not None else None
        tph_peb = (u_tph * (1 + hol / max(zv or 50, 50)) ** (1 / ELASTICIDAD_TPH[L])) if (u_tph and hol is not None and hol > -max(zv or 50, 50)) else None
        lim = {"energia": _r(u_sost), "pebbles": _r(min(tph_peb, 9999)) if tph_peb else None, "faja": FAJA}
        validos = {k: v for k, v in lim.items() if v}
        manda = min(validos, key=validos.get) if validos else None
        obj = validos.get(manda)
        if u_tph and u_sost and u_tph > u_sost + 150:
            acc = (f"<b>Molino cargándose:</b> el TPH está {u_tph - u_sost:,.0f} t/h sobre lo sostenible. Bajar TPH a ~{obj:,.0f} t/h, "
                   f"o subir velocidad 0.1 rpm (+{KW_POR_01_RPM[L]} kW) si la tolva tiene holgura.")
        elif u_tph and u_sost and u_tph > u_sost + 50:
            acc = (f"<b>Al límite:</b> TPH {u_tph - u_sost:,.0f} t/h sobre lo sostenible. Vigilar el peso: si sube 30 min seguidos, "
                   f"bajar a ~{u_sost:,.0f} t/h.")
        elif u_tph and obj and obj - u_tph > 60:
            acc = f"<b>Hay molienda disponible:</b> subir TPH ~{0.5 * (obj - u_tph):,.0f} t/h (a ~{u_tph + 0.5 * (obj - u_tph):,.0f}) y confirmar en 30 min que el peso no sube."
        elif u_tph and u_sost:
            acc = f"<b>Mantener.</b> TPH en lo sostenible ({u_tph:,.0f} vs {u_sost:,.0f} t/h)."
        else:
            acc = "<b>Sin dato suficiente</b> para recomendar."
        dP, pmax = es.get("DPDW_KW_10T"), es.get("PESO_PMAX_T")
        razones = [
            f"Energía: sostiene {u_sost or 0:,.0f} t/h con {(u_pot or 0) / 1e3:,.1f} MW y CE esperado {u_ce or 0:.2f} kWh/t.",
            (f"Faja de pebbles: {tot:,.0f} t/h (media 15 min) · trip a {hh:,.0f} (HH)"
             + (f" · APC {fj['apc_hi']:,.0f}" if fj.get("apc_hi") else "")
             + f". Límite de operación (APC) {lim_peb:,.0f} → holgura {lim_peb - tot:+,.0f} t/h; sobre ~1,300 t/h de media 15 min el riesgo de trip sube a 12–18 % en 30 min"
             + (": sin holgura — no subir TPH ni velocidad hasta que baje." if lim_peb - tot < 50
                else ": no limita antes que la faja de alimentación." if (tph_peb or 0) > FAJA
                else f": esta línea llega a ~{tph_peb:,.0f} t/h antes del riesgo de trip.")
             + " Subir velocidad genera una purga ~2× los primeros 30 min.") if tot is not None else "Pebbles: sin dato de la faja.",
            (f"Peso {ult([v for v in peso if v is not None]) or 0:,.0f} t · J {es.get('J') or 0:.3f}: +10 t → {dP:+,.0f} kW; potencia máxima a ~{pmax:,.0f} t."
             if dP is not None and pmax is not None else f"J {es.get('J') or 0:.3f}."),
            f"+0.1 rpm → +{KW_POR_01_RPM[L]} kW (validado en cambios reales); no sube el TPH por sí sola.",
        ]
        fd = DIR_ESTADO / f"bolas_diario_{L}.parquet"
        bd = pd.read_parquet(fd) if fd.exists() else pd.DataFrame(columns=["inventario_t", "recarga_t", "consumo_g_kwh"])
        ini_c = _inicio_campana(L, arr)
        if ini_c is not None:
            bd = bd[bd.index >= ini_c.normalize()]
        med = []
        for m in ctx_inspecciones(L):
            if ini_c is None or pd.Timestamp(m["t"]) >= ini_c - pd.Timedelta(hours=6):
                med.append({"t": m["t"], "bolas_t": m["bolas_t"], "tipo": m["tipo"]})
        V = es.get("V_LIBRE_M3")
        out["lineas"][L] = {
            "ahora": {"campana": es.get("CAMPANA") or X["meta"].get("campana"), "Mt": _r(es.get("MT"), 2), "dia": X["meta"].get("dia"),
                      "tph": _r(u_tph), "pot": _r(u_pot), "pot_esp": _r(ult(sp["esp"])), "ce": _r(ult(sc["real"]), 2), "ce_esp": _r(u_ce, 2),
                      "peb": _r(zv), "peb_esp": _r(X["pebbles"].get("esperado")), "peb_total": _r(tot), "peso": _r(ult([v for v in peso if v is not None])),
                      "J": _r(es.get("J"), 3), "peso_pmax": _r(pmax), "bolas": _r(es.get("BOLAS_T")),
                      "Jb": _r(es.get("BOLAS_T") / (V * 0.6 * 7.8), 4) if es.get("BOLAS_T") and V else None,
                      "consumo_gkwh": _r(bd["consumo_g_kwh"].dropna().iloc[-1]) if len(bd) and bd["consumo_g_kwh"].notna().any() else None,
                      "consumo_gt": _r(bd["consumo_g_t"].dropna().iloc[-1]) if "consumo_g_t" in bd and bd["consumo_g_t"].notna().any() else None},
            "prescripcion": {"lim": lim, "manda": manda, "tph": _r(u_tph), "accion": acc, "razones": razones,
                             "peb": {"pv15": _r(tot), "hh": _r(hh), "apc_hi": _r(fj.get("apc_hi")), "seguro": _r(lim_peb), "pv_max15": _r(fj.get("pv_max15")),
                                     "linea_pv": _r((X.get("apc_peb") or {}).get("pv_ult")), "linea_lim": _r((X.get("apc_peb") or {}).get("lim_ult"))}},
            "s24": {"t": t, "pot": _lista(sp["real"]), "pot_esp": _lista(sp["esp"]), "pot_lo": _lista(sp.get("lo")), "pot_hi": _lista(sp.get("hi")), "pot_est": _lista(sp.get("esp_estado")),
                    "ce": _lista(sc["real"], 3), "ce_esp": _lista(ce_esp, 3), "ce_lo": _lista(sc.get("lo"), 3), "ce_hi": _lista(sc.get("hi"), 3),
                    "peb": _lista(sb["real"]), "peb_esp": _lista(sb["esp"]), "peb_lo": _lista(sb.get("lo")), "peb_hi": _lista(sb.get("hi")),
                    "tph": _lista(tph), "tph_sost": _lista(sost), "peso": _lista(peso), "J": _lista(J, 3),
                    "peso_pmax": _lista(list(E["PESO_PMAX_T"]) if E is not None and "PESO_PMAX_T" in E else []),
                    "Jb": _lista(list(E["BOLAS_T"] / (E["V_LIBRE_M3"] * 0.6 * 7.8)) if E is not None and {"BOLAS_T", "V_LIBRE_M3"} <= set(E.columns) else [], 4),
                    "lim_peso": {k: _lista(v) for k, v in (X.get("lim_peso") or {}).items()},
                    "faja": {k: _lista(v) for k, v in (A["pebbles"].get("serie") or {}).items()},
                    "apc_peb": {k: _lista(v) for k, v in (X.get("apc_peb") or {}).items() if k in ("pv", "lim")}},
            "bolas": {"t": [f"{i:%Y-%m-%d %H:%M}" for i in bd.index], "inventario": _lista(bd["inventario_t"]),
                      "recarga_t_dia": _lista(bd["recarga_t"], 1), "consumo_gkwh": _lista(bd["consumo_g_kwh"], 1), "consumo_gt": _lista(bd["consumo_g_t"], 1) if "consumo_g_t" in bd else [], "mediciones": med},
            "validacion": VALIDACION[L],
            "pronostico": ((A.get("pronostico") or {}).get("lineas") or {}).get(L),
            "mineral": X.get("mineral"),
            "desgaste": _desgaste(L, arr, A["ts"], es.get("MT")),
        }
        try:
            _banda(out["lineas"][L], L, bd, V)
        except Exception as e_:
            out["lineas"][L]["banda_error"] = f"{type(e_).__name__}: {e_}"[:160]
    out["circuito"] = A.get("circuito")
    out["chancado"] = A.get("chancado")
    pr = A.get("pronostico") or {}
    out["pronostico_ts"], out["mineral_proy"] = pr.get("ts"), pr.get("mineral")
    return out
def _arranques() -> dict:
    try:
        import sys
        sys.path.insert(0, str(DIR_ESTADO.parent))
        import estado_molino as em
        return em.cargar()["arranques"]
    except Exception:
        return {}
def _inicio_campana(L, arr=None):
    try:
        arr = arr if arr else _arranques()
        ahora = pd.Timestamp.now(tz="America/Lima").tz_localize(None)
        a = [pd.Timestamp(t) for t, _ in arr.get(L, []) if pd.Timestamp(t) <= ahora]
        return max(a) if a else None
    except Exception:
        return None
def _desgaste(L, arr, ts, mt):
    try:
        import desgaste
        ahora = pd.Timestamp(ts[:16])
        a = [t for t, _ in arr.get(L, []) if t <= ahora]
        return desgaste.molino(L, DIR_ESTADO, max(a) if a else None, ahora, mt)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
SIGMA0_MEDICION_T = 20.0
SIGMA0_ARRANQUE_T = 60.0
DERIVA_T_DIA = 0.5
def _anclas(L: str) -> list:
    import sys
    sys.path.insert(0, str(DIR_ESTADO.parent))
    import estado_molino as em
    cfg = em.cargar()
    a = [(pd.Timestamp(m["t"]), SIGMA0_MEDICION_T, m["tipo"]) for m in cfg["inspecciones"].get(L, [])
         if m.get("usar", True) and "Jb" in m and m["tipo"] in ("grinding_out", "inicio_campana")]
    a += [(pd.Timestamp(t), SIGMA0_ARRANQUE_T, "relineo") for t, _ in cfg["arranques"][L]]
    rng = [{"t": m["t"], "lo": m["bolas_rango_t"][0], "hi": m["bolas_rango_t"][1], "Jb": m.get("Jb_rango"), "tipo": m["tipo"]}
           for m in cfg["inspecciones"].get(L, []) if m.get("bolas_rango_t")]
    return sorted(a), rng, em.hp.GEO
def sigma_bolas(anc: list, t: pd.Timestamp):
    prev = [x for x in anc if x[0] <= t]
    if not prev:
        return None, None
    a = prev[-1]; d = (t - a[0]).total_seconds() / 86400
    return math.hypot(a[1], DERIVA_T_DIA * d), (a, d)
def _banda(o: dict, L: str, bd: pd.DataFrame, V) -> None:
    anc, rng, G = _anclas(L)
    b = o["bolas"]; inv = b.get("inventario") or []
    sd = [sigma_bolas(anc, t)[0] for t in bd.index]
    b["lo"] = [None if (v is None or s_ is None) else round(v - s_, 1) for v, s_ in zip(inv, sd)]
    b["hi"] = [None if (v is None or s_ is None) else round(v + s_, 1) for v, s_ in zip(inv, sd)]
    ini_c = _inicio_campana(L)
    b["rangos"] = [r for r in rng if ini_c is None or pd.Timestamp(r["t"]) >= ini_c - pd.Timedelta(hours=6)]
    b["inicio_campana"] = f"{ini_c:%Y-%m-%d %H:%M}" if ini_c is not None else None
    ahora = pd.Timestamp.now(tz="America/Lima").tz_localize(None)
    s_now, info = sigma_bolas(anc, ahora)
    if s_now is None or not V:
        return
    k_jb = 1.0 / (V * (1 - G["eps"]) * G["rb"])
    dJdB = (1 - G["ro"] / G["rb"]) / (V * ((1 - G["eps"]) * G["ro"] + G["eps"] * G["rp"]))
    a, d = info
    o["ahora"].update({"bolas_sd": _r(s_now), "Jb_sd": _r(s_now * k_jb, 4), "J_sd": _r(s_now * dJdB, 3),
                       "dias_medicion": int(d), "ult_medicion": f"{a[0]:%Y-%m-%d}", "ult_medicion_tipo": a[2]})
    J = o["s24"].get("J") or []
    o["s24"]["J_lo"] = [None if v is None else round(v - s_now * dJdB, 4) for v in J]
    o["s24"]["J_hi"] = [None if v is None else round(v + s_now * dJdB, 4) for v in J]
def ctx_inspecciones(L: str) -> list[dict]:
    import sys
    sys.path.insert(0, str(DIR_ESTADO.parent))
    import estado_molino as em
    cfg = em.cargar()
    out = []
    for m in cfg["inspecciones"].get(L, []):
        if m.get("usar", True) and "Jb" in m and m["tipo"] != "crash_stop":
            f = DIR_ESTADO / f"estado_1min_{L}.parquet"
            V = None
            if f.exists():
                E = pd.read_parquet(f, columns=["V_LIBRE_M3"])
                V = float(E.V_LIBRE_M3.asof(pd.Timestamp(m["t"]))) if pd.Timestamp(m["t"]) >= E.index.min() else float(E.V_LIBRE_M3.iloc[0])
            out.append({"t": m["t"], "bolas_t": _r(em.masa_bolas(m["Jb"], V or 830.0)), "tipo": m["tipo"]})
    return out