from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from ..config import cargar
def evaluar(senales: pd.DataFrame, cfg=None, hasta=None) -> dict:
    cfg = cfg or cargar()
    dv = cfg["deriva"]; pref = cfg["scoring"]["prefijo_senal"]
    hasta = pd.Timestamp(hasta) if hasta else senales.index.max()
    v = senales.loc[hasta - pd.Timedelta(days=dv["ventana_dias"]):hasta]
    out = {}
    for L in cfg.lineas:
        o, e = v.get(f"{pref}{L}_CE_obs"), v.get(f"{pref}{L}_CE_esperado")
        if o is None or e is None:
            continue
        ok = o.notna() & e.notna()
        if ok.sum() < 1000:
            out[f"SAG{L}"] = {"estado": "sin datos suficientes", "n": int(ok.sum())}
            continue
        r = np.log(o[ok] / e[ok])
        rmse, sesgo = float(np.sqrt(np.mean(r ** 2)) * 100), float(np.mean(r) * 100)
        cob = float(ok.mean() * 100)
        alarmas = []
        if rmse > dv["rmse_alarma_pct"]:
            alarmas.append(f"RMSE {rmse:.1f} % > {dv['rmse_alarma_pct']} %")
        if abs(sesgo) > dv["sesgo_alarma_pct"]:
            alarmas.append(f"sesgo {sesgo:+.1f} % fuera de ±{dv['sesgo_alarma_pct']} %")
        raz = v.get(f"{pref}{L}_razon")
        razones = raz.value_counts(normalize=True).mul(100).round(1).to_dict() if raz is not None else {}
        out[f"SAG{L}"] = {"estado": "ALARMA" if alarmas else "ok", "rmse_pct": round(rmse, 2),
                          "sesgo_pct": round(sesgo, 2), "cobertura_pct": round(cob, 1),
                          "alarmas": alarmas, "razones_pct": {int(k): v for k, v in razones.items()}}
    return out
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--hasta", default=None)
    a = ap.parse_args()
    print(json.dumps(evaluar(pd.read_parquet(a.parquet), hasta=a.hasta), indent=1, ensure_ascii=False))
if __name__ == "__main__":
    main()