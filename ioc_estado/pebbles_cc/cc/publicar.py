import json, os
import numpy as np, pandas as pd
PREFIJO = "IOC.PEBCC"
DATASOURCE = "IOC Modelos"
MAXI = "40h"
SENALES = {}
for cr in (1, 2):
    SENALES.update({
        f"{PREFIJO}.CR00{cr}.CSS_MM": ("Step", f"CSS en línea CR00{cr} (mm): última plomada alineada al seteo; 0 si parada; SP del hidroset si el seteo no tiene plomada"),
        f"{PREFIJO}.CR00{cr}.CSS_BANDA_MM": ("Step", f"Banda de error del CSS CR00{cr} (± mm) por antigüedad de la plomada"),
        f"{PREFIJO}.CR00{cr}.CSS_MODO": ("Step", f"Origen del CSS CR00{cr}: plomada / equipo (SP hidroset) / curva post-forros / parada"),
        f"{PREFIJO}.CR00{cr}.CSS_EDAD_H": ("Linear", f"Horas desde la última plomada CR00{cr}"),
        f"{PREFIJO}.CR00{cr}.CSS_CAMARA_REL_MM": ("Linear", f"CSS probable CR00{cr} según deriva de la cámara del producto desde la plomada (mm)"),
        f"{PREFIJO}.CR00{cr}.H_BOWL_EST_MM": ("Linear", f"Altura del bowl estimada hoy CR00{cr} (mm), H = H0 − a·MWh^0.8 anclada a la última medición"),
        f"{PREFIJO}.CR00{cr}.DIAS_A_CAMBIO_FORROS": ("Linear", f"Días hasta el cambio de forros CR00{cr} (escenario campaña en curso, ritmo 7 d)"),
    })
SENALES.update({
    f"{PREFIJO}.REQUERIDO_TH": ("Linear", "Pebble a chancar requerido G0/(1−r) (t/h)"),
    f"{PREFIJO}.CAPACIDAD_TH": ("Linear", "Capacidad de la opción recomendada al CSS objetivo (t/h)"),
    f"{PREFIJO}.MARGEN_PCT": ("Linear", "Margen de capacidad de la opción recomendada (%)"),
    f"{PREFIJO}.CSS_OBJETIVO_MM": ("Step", "CSS objetivo recomendado (mm)"),
    f"{PREFIJO}.RECOMENDACION": ("Step", "Acción recomendada (texto)"),
    f"{PREFIJO}.OPCION": ("Step", "Opción recomendada: Solo CR001 / Solo CR002 / CR001 + CR002"),
    f"{PREFIJO}.LIMITE_ACTIVO": ("Step", "Límite activo de la opción recomendada: potencia / feeder"),
    f"{PREFIJO}.ESTADO": ("Step", "Estado de la recomendación: ok / atencion / critico"),
    f"{PREFIJO}.COLCHON_HOPPER_MIN": ("Linear", "Minutos hasta hopper 100 % si paran las chancadoras"),
    f"{PREFIJO}.HOPPER_1H_PCT": ("Linear", "Nivel de hopper proyectado a 1 h con la tendencia actual (%)"),
    f"{PREFIJO}.DUREZA_REL": ("Linear", "Dureza relativa del pebble (kWh/t del día / típico)"),
})
def _meta():
    m = pd.DataFrame([dict(Name=n, Type="Signal", **{"Interpolation Method": ip, "Maximum Interpolation": MAXI, "Description": d}) for n, (ip, d) in SENALES.items()])
    return m.set_index("Name", drop=False)
def fila(EST, rec, VF, ahora):
    v = {}
    est = {e.get("cr"): e for e in (EST or [])}
    for cr in (1, 2):
        e = est.get(f"CR00{cr}", {}); vf = (VF or {}).get(f"CR00{cr}", {})
        v[f"{PREFIJO}.CR00{cr}.CSS_MM"] = e.get("css")
        v[f"{PREFIJO}.CR00{cr}.CSS_BANDA_MM"] = e.get("banda_mm")
        v[f"{PREFIJO}.CR00{cr}.CSS_MODO"] = "parada" if e.get("estado") == "parada" else (e.get("modo") or "plomada")
        v[f"{PREFIJO}.CR00{cr}.CSS_EDAD_H"] = e.get("edad_h")
        v[f"{PREFIJO}.CR00{cr}.CSS_CAMARA_REL_MM"] = e.get("css_camara_rel")
        v[f"{PREFIJO}.CR00{cr}.H_BOWL_EST_MM"] = vf.get("H_estimado_hoy")
        f = ((vf.get("escenarios") or {}).get("campaña en curso") or {}).get("fecha_ritmo_7d")
        v[f"{PREFIJO}.CR00{cr}.DIAS_A_CAMBIO_FORROS"] = float((pd.Timestamp(f) - ahora.tz_localize(None).normalize()).days) if f else None
    if rec:
        v.update({f"{PREFIJO}.REQUERIDO_TH": rec.get("req"), f"{PREFIJO}.CAPACIDAD_TH": rec.get("cap"), f"{PREFIJO}.MARGEN_PCT": (rec.get("margen") * 100) if rec.get("margen") is not None else None,
                  f"{PREFIJO}.CSS_OBJETIVO_MM": rec.get("css_objetivo"), f"{PREFIJO}.RECOMENDACION": rec.get("accion"), f"{PREFIJO}.OPCION": rec.get("opcion") or "ninguna",
                  f"{PREFIJO}.LIMITE_ACTIVO": rec.get("limite") or "-", f"{PREFIJO}.ESTADO": rec.get("estado"), f"{PREFIJO}.COLCHON_HOPPER_MIN": rec.get("colchon_min"),
                  f"{PREFIJO}.HOPPER_1H_PCT": rec.get("hopper_1h"), f"{PREFIJO}.DUREZA_REL": rec.get("dureza")})
    return pd.DataFrame([v], index=pd.DatetimeIndex([ahora]))
def _push(df, cfg, quiet=True):
    from seeq import spy
    df = df.dropna(axis=1, how="all")
    if df.empty or not len(df.columns):
        return None
    m = _meta().loc[df.columns]
    for c in df.columns:
        if SENALES[c][0] == "Step" and not any(k in c for k in ("MODO", "RECOMENDACION", "OPCION", "LIMITE", "ESTADO")):
            df[c] = df[c].astype(float)
    return spy.push(data=df, metadata=m, datasource=DATASOURCE, workbook=None, quiet=quiet, errors="raise")
def publicar_estado(cfg, EST, rec, VF, ahora=None):
    ahora = ahora or pd.Timestamp.now(tz=cfg["zona_horaria"]).floor("min")
    df = fila(EST, rec, VF, ahora)
    if not cfg.get("publicar"):
        return None
    _push(df, cfg)
    return df
def publicar_historico(cfg, SS, dias=3):
    if not cfg.get("publicar") or SS is None or SS.empty:
        return None
    cols = {}
    for cr in (1, 2):
        cols[f"{PREFIJO}.CR00{cr}.CSS_MM"] = SS[f"CR00{cr}_css"].astype(float)
        cols[f"{PREFIJO}.CR00{cr}.CSS_BANDA_MM"] = SS[f"CR00{cr}_banda"].astype(float)
        cols[f"{PREFIJO}.CR00{cr}.CSS_MODO"] = SS[f"CR00{cr}_modo"].astype(str)
    df = pd.DataFrame(cols).dropna(how="all")
    df = df.loc[df.index.max() - pd.Timedelta(days=dias):]
    _push(df, cfg)
    return df