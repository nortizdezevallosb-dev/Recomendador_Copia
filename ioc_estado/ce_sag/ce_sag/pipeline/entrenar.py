from __future__ import annotations
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import RAIZ, Config, cargar
from ..features import construir
from ..model import ModeloCE
log = logging.getLogger("ce_sag.entrenar")
def _metricas(obs: pd.Series, esp: pd.Series) -> dict:
    e = np.log(obs / esp)
    o = pd.DataFrame({"obs": obs, "esp": esp})
    tur = o.resample("12h", offset="7h").mean().dropna()
    dia = o.resample("24h", offset="7h").mean().dropna()
    return {"rmse_pct": float(np.sqrt(np.mean(e ** 2)) * 100),
            "sesgo_pct": float(np.mean(e) * 100),
            "mape_turno_pct": float(np.mean(np.abs(tur.esp / tur.obs - 1)) * 100),
            "mape_dia_pct": float(np.mean(np.abs(dia.esp / dia.obs - 1)) * 100),
            "n": int(len(e))}
def _nuevo(cfg: Config, L: int, variante: str) -> ModeloCE:
    an = cfg["ancla"]
    return ModeloCE(linea=L, variante=variante, ventana_h=an["ventana_h"],
                    rezago_h=an["rezago_h"][variante], min_horas=an["min_horas"],
                    version=cfg.version)
def origen_movil(d: pd.DataFrame, cfg: Config, L: int) -> list[dict]:
    ent = cfg["entrenamiento"]; mlc = cfg["ml"]
    filas = []
    for corte in ent["cortes_origen_movil"]:
        t0 = pd.Timestamp(corte); t1 = t0 + pd.Timedelta(days=ent["horizonte_prueba_dias"])
        tr, te = d.loc[:t0], d.loc[(d.index > t0) & (d.index <= t1)]
        if len(te) < 10_000 or tr["camp"].nunique() < 2:
            continue
        fila = {"corte": corte, "n_prueba": int(len(te))}
        m = _nuevo(cfg, L, "monitoreo").ajustar(tr)
        p = m.predecir(d.loc[:t1], con_ml=False).loc[te.index]
        fila["fisico"] = _metricas(p.CE_obs, p.CE_esperado)
        m.ajustar_ml(tr, mlc["variables"], mlc["hiperparametros"])
        p = m.predecir(d.loc[:t1]).loc[te.index]
        fila["hibrido"] = _metricas(p.CE_obs, p.CE_esperado)
        mp = _nuevo(cfg, L, "pronostico").ajustar(tr)
        p = mp.predecir(d.loc[:t1], con_ml=False).loc[te.index]
        fila["pronostico"] = _metricas(p.CE_obs, p.CE_esperado)
        log.info("SAG%s corte %s: físico %.2f%% | híbrido %.2f%% | pronóstico %.2f%%", L, corte,
                 fila["fisico"]["rmse_pct"], fila["hibrido"]["rmse_pct"], fila["pronostico"]["rmse_pct"])
        filas.append(fila)
    return filas
def estabilidad_loco(d: pd.DataFrame, cfg: Config, L: int, coef_total: pd.Series) -> dict:
    tabla = {}
    for c in sorted(d["camp"].dropna().unique()):
        dc = d[d["camp"] != c]
        if dc["camp"].nunique() < 2:
            continue
        tabla[c] = _nuevo(cfg, L, "monitoreo").ajustar(dc).coef
    T = pd.DataFrame(tabla).drop(index="const")
    est = {}
    for k in T.index:
        base = abs(coef_total[k])
        est[k] = "nula" if base < 1e-6 else round(float((T.loc[k].max() - T.loc[k].min()) / base * 100), 0)
    if "ln_Axb" in T.index and "ln_sec" in T.index:
        da = float(np.log(45 / 39)); ds = 1.15 * da
        v = T.loc["ln_Axb"] * da + T.loc["ln_sec"] * ds
        f = coef_total["ln_Axb"] * da + coef_total["ln_sec"] * ds
        est["mineral (Axb+sec)"] = round(float((v.max() - v.min()) / abs(f) * 100), 0) if abs(f) > 1e-9 else "nula"
    return est
def entrenar_linea(df: pd.DataFrame, cfg: Config, L: int, rapido: bool = False) -> dict:
    d = construir(df, cfg, L)
    d = d[d.ok]
    log.info("SAG%s: %s minutos válidos (%.1f %% del tiempo)", L, f"{len(d):,}", len(d) / len(df) * 100)
    rep = {"linea": L, "n": int(len(d)), "cobertura_pct": float(len(d) / len(df) * 100),
           "campanas": {str(k): int(v) for k, v in d["camp"].value_counts().sort_index().items()}}
    rep["origen_movil"] = [] if rapido else origen_movil(d, cfg, L)
    mon = _nuevo(cfg, L, "monitoreo").ajustar(d)
    mon.estabilidad = estabilidad_loco(d, cfg, L, mon.coef)
    pro = _nuevo(cfg, L, "pronostico").ajustar(d)
    om = rep["origen_movil"]
    gana = sum(f["hibrido"]["rmse_pct"] < f["fisico"]["rmse_pct"] for f in om)
    minimo = cfg["entrenamiento"]["compuertas"]["ml_gana_min_ventanas"]
    rep["ml_gana_ventanas"] = f"{gana}/{len(om)}"
    usar_ml = bool(cfg["ml"]["usar"].get(L, True)) and (rapido or gana >= minimo)
    if usar_ml:
        mon.ajustar_ml(d, cfg["ml"]["variables"], cfg["ml"]["hiperparametros"])
    rep["usa_ml"] = usar_ml
    def prom(clave, met):
        v = [f[clave][met] for f in om]
        return float(np.mean(v)) if v else None
    clave = "hibrido" if usar_ml else "fisico"
    mon.metricas = {"origen_movil": {"rmse_pct": prom(clave, "rmse_pct"),
                                     "mape_turno_pct": prom(clave, "mape_turno_pct"),
                                     "mape_dia_pct": prom(clave, "mape_dia_pct"),
                                     "sesgo_pct": prom(clave, "sesgo_pct"),
                                     "fisico_rmse_pct": prom("fisico", "rmse_pct")},
                    "historico_rmse_pct": float(np.sqrt(np.mean(mon.residuo_final(d) ** 2)) * 100)}
    pro.metricas = {"origen_movil": {"rmse_pct": prom("pronostico", "rmse_pct"),
                                     "mape_dia_pct": prom("pronostico", "mape_dia_pct")},
                    "historico_rmse_pct": float(np.sqrt(np.mean(pro.residuo_final(d, con_ml=False) ** 2)) * 100)}
    rep["monitoreo"] = {"coef": mon.coef.round(5).to_dict(), "estabilidad_LOCO_pct": mon.estabilidad,
                        "banda": mon.banda, "banda_ml": mon.banda_ml, "metricas": mon.metricas}
    rep["pronostico"] = {"coef": pro.coef.round(5).to_dict(), "banda": pro.banda, "metricas": pro.metricas}
    cp = cfg["entrenamiento"]["compuertas"]
    om_m = mon.metricas["origen_movil"]
    fallas = []
    if om_m["rmse_pct"] is not None:
        if om_m["rmse_pct"] > cp["rmse_monitoreo_max_pct"]:
            fallas.append(f"RMSE {om_m['rmse_pct']:.2f} % > {cp['rmse_monitoreo_max_pct']} %")
        if om_m["mape_dia_pct"] > cp["mape_dia_monitoreo_max_pct"]:
            fallas.append(f"MAPE día {om_m['mape_dia_pct']:.2f} % > {cp['mape_dia_monitoreo_max_pct']} %")
        if abs(om_m["sesgo_pct"]) > cp["sesgo_abs_max_pct"]:
            fallas.append(f"sesgo {om_m['sesgo_pct']:+.2f} % fuera de ±{cp['sesgo_abs_max_pct']} %")
    for k in ("ln_phi", "ln_W"):
        if isinstance(mon.estabilidad.get(k), (int, float)) and mon.estabilidad[k] > 100:
            fallas.append(f"{k} inestable (±{mon.estabilidad[k]:.0f} %): revisar datos antes de publicar")
    rep["compuertas_fallidas"] = fallas
    return {"reporte": rep, "modelos": (mon, pro)}
def correr(parquet=None, lineas=None, hasta=None, rapido=False, publicar=False) -> dict:
    cfg = cargar()
    if parquet:
        from ..io.parquet import FuenteParquet
        from ..config import cargar_tags
        fuente = FuenteParquet(parquet, columnas=list(dict.fromkeys(list(cargar_tags()) + ["FULL", "PLANTA_OK", "CHANCADO_OK"])))
    else:
        from ..io.seeq import FuenteSeeq
        fuente = FuenteSeeq()
    hasta = pd.Timestamp(hasta) if hasta else pd.Timestamp.now(tz="America/Lima").tz_localize(None).floor("min")
    df = fuente.leer(pd.Timestamp(cfg["entrenamiento"]["inicio"]), hasta)
    version = cfg.version
    lineas = lineas or cfg.lineas
    ok_total = True
    destino = RAIZ / "artifacts" / version
    reportes = {}
    for L in lineas:
        r = entrenar_linea(df, cfg, L, rapido)
        rep = r["reporte"]
        reportes[f"SAG{L}"] = rep
        if rep["compuertas_fallidas"]:
            ok_total = False
            log.error("SAG%s NO pasa compuertas: %s", L, rep["compuertas_fallidas"])
        carpeta = destino if not rep["compuertas_fallidas"] else RAIZ / "artifacts" / "candidatos" / version
        for m in r["modelos"]:
            m.guardar(carpeta)
    ruta_rep = destino / "reporte_validacion.json"
    ruta_rep.parent.mkdir(parents=True, exist_ok=True)
    previo = json.load(open(ruta_rep)) if ruta_rep.exists() else {}
    previo.update(reportes)
    previo["_meta"] = {"version": version, "entrenado": datetime.now().isoformat(timespec="seconds"),
                       "datos_hasta": str(hasta), "rapido": rapido}
    json.dump(previo, open(ruta_rep, "w"), ensure_ascii=False, indent=1, default=str)
    if publicar and ok_total:
        (RAIZ / "artifacts" / "ACTUAL").write_text(version)
        log.info("Versión %s publicada como ACTUAL", version)
    return {"ok": ok_total, "version": version, "reportes": reportes}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="*", help="histórico en parquet (columnas canónicas)")
    ap.add_argument("--lineas", nargs="*", type=int, default=None)
    ap.add_argument("--hasta", default=None)
    ap.add_argument("--rapido", action="store_true", help="sin origen móvil (solo para pruebas)")
    ap.add_argument("--publicar", action="store_true", help="marcar como ACTUAL si pasa compuertas")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = correr(a.parquet, a.lineas, a.hasta, a.rapido, a.publicar)
    sys.exit(0 if r["ok"] else 1)
if __name__ == "__main__":
    main()