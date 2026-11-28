import sys, time
from pathlib import Path
import pandas as pd
B = Path("/home/datalab/.ioc_estado")
sys.path[:0] = [str(B / "estado_molino"), str(B / "app")]
LOG = open(B / "analisis" / "llenado_campana.log", "a")
def log(*a): print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOG, flush=True)
try:
    from sesion import Sesion
    if len(sys.argv) > 1:
        Sesion(sys.argv[1]).asegurar()
    import servicio_estado as se, estado_molino as em
    DIR = B / "estado_molino" / "estado"
    tmp = B / "analisis" / "estado_tmp"; tmp.mkdir(exist_ok=True)
    S = se.Servicio(dir_estado=tmp)
    ahora = pd.Timestamp.now(tz="America/Lima").tz_localize(None).floor("min") - pd.Timedelta("1min")
    for L in se.LINEAS:
        arr = S.cfg["arranques"][L]
        ini = max(pd.Timestamp(t) for t, _ in arr if pd.Timestamp(t) <= ahora)
        d = S.fuente.leer(ini, ahora); df = S._df(d, L)
        E = S._extra(em.estado(df, L, S.cfg), df, L)
        H = E[[c for c in ("J", "BOLAS_T", "V_LIBRE_M3", "PESO_T", "CAMPANA") if c in E]].copy()
        camp = H["CAMPANA"].iloc[-1] if "CAMPANA" in H else None
        H = H.drop(columns=["CAMPANA"], errors="ignore").resample("1h").mean()
        H["Jb"] = H["BOLAS_T"] / (H["V_LIBRE_M3"] * 0.6 * 7.8)
        H.attrs["campana"] = str(camp); H.attrs["inicio"] = str(ini)
        H.to_parquet(DIR / f"llenado_campana_{L}.parquet")
        log(L, "desde", ini, "filas", len(H), "J", round(float(H.J.dropna().iloc[-1]), 3), "Jb", round(float(H.Jb.dropna().iloc[-1]), 3))
    log("fin")
except Exception:
    import traceback; log("ERROR", traceback.format_exc())