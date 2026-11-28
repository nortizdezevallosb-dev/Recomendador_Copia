import sys, time
from pathlib import Path
import pandas as pd
B = Path("/home/datalab/.ioc_estado")
sys.path[:0] = [str(B / "estado_molino"), str(B / "app")]
LOG = open(B / "analisis" / "llenado_hist.log", "a")
def log(*a): print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOG, flush=True)
try:
    from sesion import Sesion
    if len(sys.argv) > 1:
        Sesion(sys.argv[1]).asegurar()
    import servicio_estado as se, estado_molino as em
    tmp = B / "analisis" / "estado_tmp"; tmp.mkdir(exist_ok=True)
    S = se.Servicio(dir_estado=tmp)
    ahora = pd.Timestamp.now(tz="America/Lima").tz_localize(None).floor("min") - pd.Timedelta("1min")
    for L in se.LINEAS:
        arr = sorted(S.cfg["arranques"][L], key=lambda x: pd.Timestamp(x[0]))
        partes = []
        for k, (t, camp) in enumerate(arr):
            ini = pd.Timestamp(t)
            fin = pd.Timestamp(arr[k + 1][0]) if k + 1 < len(arr) else ahora
            if fin < pd.Timestamp("2024-01-01"):
                continue
            try:
                t0 = time.time()
                d = S.fuente.leer(ini, fin); df = S._df(d, L)
                E = S._extra(em.estado(df, L, S.cfg), df, L)
                H = E[[c for c in ("J", "BOLAS_T", "V_LIBRE_M3", "PESO_T") if c in E]].resample("1h").mean()
                H["Jb"] = H["BOLAS_T"] / (H["V_LIBRE_M3"] * 0.6 * 7.8)
                H["CAMPANA"] = camp
                partes.append(H)
                log(L, camp, ini, "→", fin, "horas", len(H), "J med", round(float(H.J.median()), 3), "Jb med", round(float(H.Jb.median()), 3), f"{time.time()-t0:.0f} s")
                pd.concat(partes).to_parquet(B / "analisis" / f"llenado_hist_{L}.parquet")
            except Exception:
                import traceback; log("ERROR", L, camp, traceback.format_exc()[-800:])
    log("fin")
except Exception:
    import traceback; log("ERROR", traceback.format_exc())