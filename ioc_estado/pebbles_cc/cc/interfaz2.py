import html, json, os
import numpy as np
import pandas as pd
from . import interfaz as v1
TAGS_OP = {"p1": "3220JI001", "p2": "3220JI002", "sp1": "3220JIC001.SP", "sp2": "3220JIC002.SP", "fs1": "3220FE001", "fs2": "3220FE002",
           "lv1": "3220LIT505", "lv2": "3220LIT705", "hop": "3220LIT045", "gen": "3220WIT018", "ret": "3220WIT148", "pP80": "3220AI235 P80", "pul1": "3220CSS002"}
def _vivo(TL):
    out = {}
    if TL is None or not len(TL):
        return out
    fin = TL.index.max()
    for k in TAGS_OP:
        if k not in TL:
            continue
        s = TL[k].dropna()
        if s.empty:
            out[k] = dict(v=None, edad=None, tag=TAGS_OP[k]); continue
        u = s.loc[fin - pd.Timedelta("10min"):]
        v = float(u.median()) if len(u) >= 3 else float(s.iloc[-1])
        out[k] = dict(v=round(v, 1), edad=round((fin - s.index[-1]).total_seconds() / 60), tag=TAGS_OP[k])
    h = TL["hop"].dropna().loc[fin - pd.Timedelta("60min"):] if "hop" in TL else pd.Series(dtype=float)
    if len(h) >= 20:
        x = (h.index - h.index[0]).total_seconds() / 3600
        out["hop_tasa"] = round(float(np.polyfit(x, h.values, 1)[0]), 1)
    for k in ("gen", "ret"):
        s = TL[k].dropna().loc[fin - pd.Timedelta("60min"):] if k in TL else pd.Series(dtype=float)
        out[k + "_1h"] = round(float(s.median())) if len(s) else None
    out["hasta"] = str(fin)[:16]
    return out
def generar(cfg, TL=None, df=None):
    out = cfg["_salida"]
    R = v1._j(out, "resumen.json", {}); EST = v1._j(out, "css_estado.json", []); VF = v1._j(out, "vida_forros.json", {})
    BT = v1._csv(out, "css_backtest.csv"); DG = v1._csv(out, "desgaste_por_campana.csv")
    PR = v1._parametros_recomendador(cfg, R, EST, VF, TL, df)
    try:
        PR["faltan"] = v1._faltantes(cfg, TL, EST)
    except Exception:
        PR["faltan"] = []
    PR["sin_confirmar"] = {e.get("cr"): a for e in EST for a in e.get("avisos", []) if "maniobra" in a}
    PR["est"] = {e.get("cr"): e for e in EST}
    PR["vf"] = VF
    PR["vivo"] = _vivo(TL)
    PR["ahora"] = str(pd.Timestamp.now(tz=cfg["zona_horaria"]))[:16]
    PR["datos"] = dict(desde=str(R.get("datos", {}).get("desde", ""))[:10], hasta=str(R.get("datos", {}).get("hasta", ""))[:16])
    PR["k_sag"] = {1: (R.get("setting", {}).get("k_SAG1") or {}).get("k"), 2: (R.get("setting", {}).get("k_SAG2") or {}).get("k")}
    PR["r_total"] = (R.get("recirculacion", {}).get("total") or {}).get("r")
    PR["zaranda_mm"] = {L: [m for m, _ in c] for L, c in (PR.get("cortes_linea") or {}).items()} or 13
    PR["equipo"] = v1._j(out, "css_equipo_backtest.json", {})
    try:
        PR["trend"] = v1._tendencias(cfg, TL, df, PR)
    except Exception:
        PR["trend"] = None
    figs = {"css": ["13_timeline_css.png"],
            "modelos": ["02_r_vs_setting.png", "07_camara_f13.png", "10_potencia_capacidad.png", "11_taza_potencia.png", "12_regimenes.png", "06_paridad_css_fisico.png", "04_balance_hopper.png", "14_cambio_forros.png", "15_vida_forros.png"],
            "operacion": ["09_modos_operacion.png", "08_una_chancadora.png", "05_circuito.png", "01_recirculacion.png", "03_sensibilidad_axb_granulometria.png"]}
    bt = BT.copy()
    if not bt.empty:
        bt["cr"] = "CR00" + bt.cr.astype(str); bt = bt.rename(columns={"cr": "Chancadora", "cat": "Caso", "rmse_hold": "Error ultima plomada (mm)", "rmse_nuevo": "Error soft sensor (mm)"})
    dg = DG.rename(columns={"cr": "Chancadora", "inicio": "Inicio", "fin": "Fin", "dH_mm": "dH (mm)", "mm_MWh": "mm/MWh", "pct_E_taza_vacia": "% E taza vacia", "pct_E_boca_llena": "% E boca llena"}) if not DG.empty else DG
    if not dg.empty:
        dg["Estado"] = np.where(DG.completa, "completa", "en curso"); dg = dg[["Chancadora", "Inicio", "Fin", "Estado", "dH (mm)", "MWh", "mm/MWh", "% E taza vacia", "% E boca llena"]]
    an = ""
    for tit, lst in (("CSS en linea", figs["css"]), ("Modelos contra lo medido", figs["modelos"]), ("Operacion historica", figs["operacion"])):
        an += "<h3>" + tit + "</h3>" + "".join(v1._img(out, f) for f in lst)
    an += "<h3>Validacion</h3>" + v1._tabla(bt, fmt={"Error ultima plomada (mm)": lambda v: "%.1f" % v, "Error soft sensor (mm)": lambda v: "%.1f" % v, "n": lambda v: "%.0f" % v})
    an += "<h3>Desgaste por campana</h3>" + v1._tabla(dg)
    try:
        eq = PR["equipo"]; filas = []
        for cr in ("1", "2"):
            for k, nom in (("persistencia", "Persistir la plomada anterior"), ("sp", "SP del hidroset"), ("sp_cambiado", "SP del hidroset (cambio en el seteo)"), ("pv_contador", "PV del contador (mm)")):
                x = (eq.get(cr) or {}).get(k) or {}
                if x.get("n"):
                    filas.append({"Chancadora": "CR00" + cr, "Estimador": nom, "n": x["n"], "|error| mediano (mm)": x["mediana_abs"], "% dentro de +-1 mm": round(100 * x["dentro_1mm"]), "% dentro de +-2 mm": round(100 * x["dentro_2mm"])})
        if filas:
            an += "<h3>Que dice el equipo en un seteo sin plomada (vs plomadas WhatsApp)</h3>" + v1._tabla(pd.DataFrame(filas))
            an += "<p class='mut'>Modo deriva (CSS = ancla + w x horas en carga) descartado: contra plomadas WhatsApp sin seteo intermedio el mejor w es 0 (CR001 n=25: 0.20 mm con w=0 vs 0.74 con w=0.07 mm/h; CR002 n=21: 0.50 vs 1.18).</p>"
    except Exception:
        pass
    tpl = open(os.path.join(os.path.dirname(__file__), "interfaz2_plantilla.html"), encoding="utf-8").read()
    ver = str(int(pd.Timestamp.now().timestamp()))
    pagina = tpl.replace("__DATA__", json.dumps(PR, default=float, ensure_ascii=False)).replace("__ANALISIS__", an).replace("__VER__", ver)
    tmp = os.path.join(out, ".interfaz.tmp"); open(tmp, "w", encoding="utf-8").write(pagina); os.replace(tmp, os.path.join(out, "interfaz.html"))
    open(os.path.join(out, ".v.tmp"), "w").write(ver); os.replace(os.path.join(out, ".v.tmp"), os.path.join(out, "interfaz.ver"))
    return os.path.join(out, "interfaz.html")