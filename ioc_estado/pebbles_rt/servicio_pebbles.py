from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import yaml
import nucleo
AQUI = Path(__file__).resolve().parent
CFG = yaml.safe_load((AQUI / "config.yaml").read_text(encoding="utf-8"))
DIR_ESTADO = AQUI / "estado"
DIR_SALIDA = AQUI / "salida"
TZ = "America/Lima"
def ahora_lima() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min")
def campanas_del_registro(cfg=CFG) -> dict:
    ruta = Path(cfg.get("registro_relineos", ""))
    if not ruta.exists():
        return {}
    sys.path.insert(0, cfg.get("geometria_sag", str(ruta.parent)))
    import geometria_sag as gs
    reg = gs.Registro(ruta)
    return {L: reg.vigente(L, ahora_lima()) for L in cfg["modelos"]}
def aplicar_registro(cfg=CFG) -> dict:
    camp = campanas_del_registro(cfg)
    for L, c in camp.items():
        cfg["modelos"][L]["inicio_campana"] = f"{c.arranque:%Y-%m-%d %H:%M}"
        if getattr(c, "nombre", None):
            cfg["modelos"][L]["campana"] = c.nombre
    try:
        import autoajuste
        autoajuste.aplicar(cfg)
    except Exception:
        pass
    return camp
def _fuente(parquet=None, sesion=None):
    if parquet or CFG.get("usar_parquet"):
        from peb_fuente import FuenteParquet
        return FuenteParquet(parquet or CFG["parquet_pruebas"], CFG["retraso_balanza_min"])
    from peb_fuente_seeq import FuenteSeeq
    return FuenteSeeq(CFG, DIR_ESTADO, sesion)
def _leer7(fuente, L, ini, fin):
    try:
        d = fuente.leer(L, ini - pd.Timedelta(days=7), fin, columnas=["recarga_kg", "TPH"])
    except TypeError:
        d = fuente.leer(L, ini - pd.Timedelta(days=7), fin)
    return d[["recarga_kg", "TPH"]]
def correr(fuente, ahora: pd.Timestamp, minutos: int | None = None, publicar=False, csv=False) -> dict:
    aplicar_registro()
    res, ahora_json = {}, {"ts": str(ahora)}
    for L in CFG["modelos"]:
        motor = nucleo.Motor(L, CFG, DIR_ESTADO)
        ult_disp = fuente.ultimo_minuto_disponible(L, ahora)
        est = motor.estado
        desde = (pd.Timestamp(est.ultimo_minuto) + pd.Timedelta(minutes=1)) if est.ultimo_minuto \
            else ult_disp - pd.Timedelta(minutes=(minutos or 1) - 1)
        pendientes = int((ult_disp - desde).total_seconds() // 60) + 1
        if pendientes <= 0:
            res[L] = pd.DataFrame()
            continue
        pendientes = min(pendientes, CFG["tope_minutos_motor"] if minutos is None else minutos)
        desde = ult_disp - pd.Timedelta(minutes=pendientes - 1)
        ini = ult_disp - pd.Timedelta(minutes=pendientes + CFG["ventana_min"])
        crudo = fuente.leer(L, ini, ult_disp)
        out = motor.puntuar(crudo, publicar_desde=desde, crudo7=_leer7(fuente, L, ini, ult_disp))
        out = out.dropna(how="all", axis=1)
        motor.guardar()
        if publicar:
            fuente.publicar(L, out)
        if csv:
            DIR_SALIDA.mkdir(exist_ok=True)
            out.to_csv(DIR_SALIDA / f"pebbles_{L}_{ult_disp:%Y%m%d_%H%M}.csv")
        res[L] = out
        ahora_L = _al_minuto(fuente, L, ahora, ult_disp, publicar)
        if len(out):
            pre = CFG["prefijo_publicacion"].format(L=L[-1])
            ahora_json.update({f"{pre}.{k}": (None if pd.isna(v) else round(float(v), 4))
                               for k, v in out.iloc[-1].items()})
            ahora_json[f"{pre}.MINUTOS"] = len(out)
            if ahora_L is not None and len(ahora_L):
                ahora_json.update({f"{pre}.{k}": (None if pd.isna(v) else round(float(v), 4))
                                   for k, v in ahora_L.iloc[-1].items()})
                ahora_json[f"{pre}.AL_MINUTO_TS"] = str(ahora_L.index[-1])
            ahora_json[f"{pre}.CAMPANA_MODELO"] = CFG["modelos"][L]["campana"]
    DIR_SALIDA.mkdir(exist_ok=True)
    json.dump(ahora_json, open(DIR_SALIDA / "ahora.json", "w"), indent=1, default=str)
    return res
def _al_minuto(fuente, L, ahora, ult_disp, publicar):
    import logging
    try:
        fin = pd.Timestamp(ahora).floor("min") - pd.Timedelta(minutes=1)
        if fin <= ult_disp:
            return None
        m = nucleo.Motor(L, CFG, DIR_ESTADO)
        ini = fin - pd.Timedelta(minutes=CFG["ventana_min"])
        o = m.puntuar(fuente.leer(L, ini, fin), crudo7=_leer7(fuente, L, ini, fin))
        o = o.loc[o.index > ult_disp, ["ESPERADO_TH", "BANDA_INF_TH", "BANDA_SUP_TH"]].dropna(how="all")
        o.columns = ["ESPERADO_AL_MINUTO_TH", "BANDA_INF_AL_MINUTO_TH", "BANDA_SUP_AL_MINUTO_TH"]
        if publicar and len(o):
            fuente.publicar(L, o)
        return o
    except Exception as e:
        logging.getLogger("pebbles").warning("estimado al minuto %s: %s", L, e)
        return None
def ciclo(ahora=None, minutos=None, publicar=True, sesion=None) -> dict:
    ahora = pd.Timestamp(ahora) if ahora is not None else ahora_lima()
    f = _fuente(sesion=sesion)
    r = correr(f, ahora, None if minutos is None else min(int(minutos), CFG["tope_minutos_motor"]), publicar=publicar)
    aj = json.load(open(DIR_SALIDA / "ahora.json")) if (DIR_SALIDA / "ahora.json").exists() else {}
    pre = lambda L: CFG["prefijo_publicacion"].format(L=L[-1])
    return {L: {"minutos": len(df), "esperado_th": (None if not len(df) else round(float(df.ESPERADO_TH.iloc[-1]), 1)),
                "al_minuto_th": aj.get(f"{pre(L)}.ESPERADO_AL_MINUTO_TH"), "al_minuto_ts": aj.get(f"{pre(L)}.AL_MINUTO_TS")}
            for L, df in r.items()}
def inicializar(fuente, ahora: pd.Timestamp, dias=None):
    aplicar_registro()
    dias = dias or CFG.get("dias_siembra_ancla", 3)
    DIR_ESTADO.mkdir(parents=True, exist_ok=True)
    for L in CFG["modelos"]:
        motor = nucleo.Motor(L, CFG, DIR_ESTADO)
        motor.estado = nucleo.Estado(linea=L)
        fin = fuente.ultimo_minuto_disponible(L, ahora)
        t, paso = fin - pd.Timedelta(days=dias), pd.Timedelta("6h")
        while t <= fin:
            ini = t - pd.Timedelta(minutes=CFG["ventana_min"])
            motor.puntuar(fuente.leer(L, ini, t), crudo7=_leer7(fuente, L, ini, t))
            t += paso
        motor.guardar()
        print(f"{L}: sembrado hasta {motor.estado.ultimo_minuto} · masa {motor.estado.M:.1f} t · "
              f"bolas de campaña {motor.estado.bolas_kg_acum / 1000:.0f} t")
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicializar", action="store_true")
    ap.add_argument("--sin-publicar", action="store_true")
    ap.add_argument("--ciclo", action="store_true")
    ap.add_argument("--hasta", default=None)
    ap.add_argument("--minutos", type=int, default=None)
    ap.add_argument("--dias", type=int, default=None)
    ap.add_argument("--parquet", default=None)
    a = ap.parse_args()
    fuente = _fuente(a.parquet)
    ahora = pd.Timestamp(a.hasta) if a.hasta else ahora_lima()
    if a.inicializar:
        inicializar(fuente, ahora, a.dias)
    else:
        r = correr(fuente, ahora, a.minutos, publicar=not a.sin_publicar, csv=True)
        for L, df in r.items():
            print(L, len(df), "min" if len(df) else "sin minutos pendientes")
            if len(df):
                print(df.tail(1).round(1).to_string())