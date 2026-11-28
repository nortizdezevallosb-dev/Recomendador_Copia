import os, sys, time, traceback
from pathlib import Path
import pandas as pd
B = Path("/home/datalab/.ioc_estado"); sys.path[:0] = [str(B / "app")]
LOG = open(B / "analisis" / "backfill_presion_descansos.log", "a")
def log(*a): print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=LOG, flush=True)
IDS = {"SAG1.palim": "EA138D4B-51AB-4EF9-AD65-3F9363BADEA9", "SAG1.pdesc": "0EEC0C75-E140-77E0-8C7F-AE0533953411",
       "SAG2.palim": "C6BEAB9A-BFD9-4992-89BF-37AD809ED698", "SAG2.pdesc": "56B2294D-A6E1-48E8-ACD8-ABFF96CC38A8"}
try:
    from sesion import Sesion
    Sesion(B / ".seeq_token.json").asegurar()
    from seeq import spy
    f = B / "estado_molino" / "estado" / "motor_1h.parquet"
    a = pd.Timestamp("2026-07-11", tz="America/Lima"); fin = pd.Timestamp.now(tz="America/Lima")
    it = pd.DataFrame([{"ID": v, "Type": "Signal"} for v in IDS.values()]); inv = {v: k for k, v in IDS.items()}
    partes = []
    while a < fin:
        b = min(a + pd.Timedelta(days=10), fin); t0 = time.time()
        F = spy.pull(it, start=a, end=b, grid="1h", header="ID", quiet=True).rename(columns=inv).apply(pd.to_numeric, errors="coerce")
        F.index = F.index.tz_convert("America/Lima").tz_localize(None); partes.append(F)
        log("tramo", a.date(), "→", b.date(), "filas", len(F), f"{time.time() - t0:.0f} s"); a = b
    F = pd.concat(partes); F = F[~F.index.duplicated()]
    m0 = f.stat().st_mtime; t0 = time.time()
    while f.stat().st_mtime == m0 and time.time() - t0 < 900:
        time.sleep(2)
    time.sleep(2)
    H = pd.read_parquet(f)
    for c in IDS:
        H[c] = H[c].combine_first(F[c]) if c in H.columns else F[c].reindex(H.index)
    tmp = f.with_suffix(".tmp.parquet"); H.to_parquet(tmp); os.replace(tmp, f)
    log("fusionado", {c: int(H[c].notna().sum()) for c in IDS}, "de", len(H), "horas")
except Exception:
    log("ERROR", traceback.format_exc())