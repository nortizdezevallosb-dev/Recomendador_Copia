import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nucleo
from peb_fuente import FuenteParquet
AQUI = Path(__file__).resolve().parent
CFG = yaml.safe_load((AQUI / "config.yaml").read_text())
REF = pd.read_parquet("/mnt/user-data/outputs/pebbles_final/pebbles_final_1min.parquet")
T0 = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-09-14 06:00")
H = int(sys.argv[2]) if len(sys.argv) > 2 else 12
PASO = int(sys.argv[3]) if len(sys.argv) > 3 else 5
def correr(linea, retraso, hueco=None):
    f = FuenteParquet(CFG["parquet_pruebas"], retraso)
    dir_tmp = AQUI / "estado_prueba"; dir_tmp.mkdir(exist_ok=True)
    for p in dir_tmp.glob("*.json"):
        p.unlink()
    m = nucleo.Motor(linea, CFG, dir_tmp)
    ini = T0 - pd.Timedelta(minutes=CFG["ventana_min"])
    m.sembrar_ancla(f, T0, dias=int(CFG.get("dias_siembra_ancla", 3)))
    filas = []
    t = T0
    fin = T0 + pd.Timedelta(hours=H)
    while t < fin:
        t2 = min(t + pd.Timedelta(minutes=PASO), fin)
        if hueco and hueco[0] <= t < hueco[1]:
            t = t2; continue
        crudo = f.leer(linea, t2 - pd.Timedelta(minutes=CFG["ventana_min"]), t2)
        c7 = f.leer(linea, t2 - pd.Timedelta(minutes=CFG["ventana_min"]) - pd.Timedelta(days=7), t2)[["recarga_kg", "TPH"]]
        desde = pd.Timestamp(m.estado.ultimo_minuto) + pd.Timedelta(minutes=1) if m.estado.ultimo_minuto else t
        out = m.puntuar(crudo, publicar_desde=max(desde, t2 - pd.Timedelta(minutes=CFG["tope_minutos_motor"])), crudo7=c7)
        filas.append(out)
        t = t2
    S = pd.concat(filas)
    S = S[~S.index.duplicated(keep="last")].sort_index()
    return S
def comparar(linea, S, etiqueta):
    k = linea
    ref = REF[[f"{k}_ZV_con_ancla", f"{k}_ZV_real", f"{k}_valido"]].reindex(S.index)
    ok = (ref[f"{k}_valido"] == 1) & S.ESPERADO_TH.notna()
    ok &= S.index >= S.index.min() + pd.Timedelta(minutes=CFG["calentamiento_min"])
    d = (S.ESPERADO_TH - ref[f"{k}_ZV_con_ancla"])[ok]
    rel = 100 * (S.ESPERADO_TH / ref[f"{k}_ZV_con_ancla"] - 1)[ok]
    print(f"  {etiqueta:38s} n={ok.sum():4d} · dif máx {d.abs().max():6.2f} t/h ({rel.abs().max():5.2f} %) · "
          f"dif mediana {d.abs().median():5.2f} t/h · sesgo {d.mean():+5.2f} t/h")
    return d
if __name__ == "__main__":
  for linea in ["SAG1", "SAG2"]:
      print(f"\n=== {linea} · {T0} + {H} h ===")
      S0 = correr(linea, retraso=0)
      comparar(linea, S0, "ciclo normal, sin atraso")
      S1 = correr(linea, retraso=CFG["retraso_balanza_min"])
      comparar(linea, S1, f"con atraso de balanza ({CFG['retraso_balanza_min']} min)")
      hueco = (T0 + pd.Timedelta(hours=3), T0 + pd.Timedelta(hours=3, minutes=40))
      S2 = correr(linea, retraso=CFG["retraso_balanza_min"], hueco=hueco)
      comparar(linea, S2, "con hueco de 40 min y recuperación")
      falt = S2.index.difference(S1.index)
      print(f"  minutos recuperados tras el hueco: {len(S2.loc[hueco[0]:hueco[1]])} de {int((hueco[1]-hueco[0]).total_seconds()//60)}")