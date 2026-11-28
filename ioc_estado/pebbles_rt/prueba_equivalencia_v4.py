import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, yaml
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import nucleo
from peb_fuente import FuenteParquet
CFG = yaml.safe_load((AQUI / "config.yaml").read_text())
BASE, XB = sys.argv[1], {"SAG1": sys.argv[2], "SAG2": sys.argv[3]}
T0 = pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2026-09-10 06:00")
H = int(sys.argv[5]) if len(sys.argv) > 5 else 12
def servicio(L):
    f = FuenteParquet(BASE, 0)
    d = AQUI / "estado_prueba_v4"; d.mkdir(exist_ok=True)
    for p in d.glob("*.json"):
        p.unlink()
    m = nucleo.Motor(L, CFG, d)
    m.sembrar_ancla(f, T0, dias=1)
    filas, t = [], T0
    while t < T0 + pd.Timedelta(hours=H):
        t2 = t + pd.Timedelta(minutes=5)
        crudo = f.leer(L, t2 - pd.Timedelta(minutes=CFG["ventana_min"]), t2)
        c7 = f.leer(L, t2 - pd.Timedelta(minutes=CFG["ventana_min"]) - pd.Timedelta(days=7), t2)[["recarga_kg", "TPH"]]
        filas.append(m.puntuar(crudo, publicar_desde=t + pd.Timedelta(minutes=1), crudo7=c7))
        t = t2
    S = pd.concat(filas)
    return np.log(S.ESPERADO_TH) - np.log1p(S.DERIVA_ANCLA_PCT / 100)
def batch(L, idx):
    J = joblib.load(AQUI / "modelos" / CFG["modelos"][L]["gb"])
    X = pd.read_parquet(XB[L]).reindex(idx)
    v = X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1) & (X.lTPH > np.log(1500)) & (X.lRPM > np.log(6))
    p = pd.Series(np.nan, index=idx)
    p[v] = J["model"].predict(X.loc[v, J["features"]]) + X.fen_log[v]
    return p
if __name__ == "__main__":
    ok_total = True
    for L in ["SAG1", "SAG2"]:
        s = servicio(L)
        b = batch(L, s.index)
        ok = s.notna() & b.notna()
        rel = 100 * (np.exp(s - b) - 1)[ok]
        print(f"{L}: n={ok.sum()} · dif mediana {rel.abs().median():.3f} % · p95 {rel.abs().quantile(.95):.3f} % · máx {rel.abs().max():.2f} %")
        ok_total &= bool(rel.abs().quantile(.95) < 1.0)
    print("EQUIVALENTE" if ok_total else "DIFERENCIAS > 1 % (revisar)")