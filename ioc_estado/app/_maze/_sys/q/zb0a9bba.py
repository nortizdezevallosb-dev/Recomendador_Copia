from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/desgaste.py'
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
SRC = Path(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"))
MT_RELINEO = {"SAG1": 16.3, "SAG2": 17.6}
MT_CAMPANAS = {"SAG1": [13.5, 14.8, 17.2, 17.0, 16.3], "SAG2": [14.0, 18.0, 18.3, 17.3]}
def _gs():
    p = str(SRC / "geometria_sag")
    if p not in sys.path:
        sys.path.insert(0, p)
    import geometria_sag as gs
    return gs
def validacion(L: str) -> list[dict]:
    try:
        import yaml
        R = (yaml.safe_load(open(SRC / "estado_molino" / "inspecciones.yaml", encoding="utf-8")) or {}).get("revestimientos", {}).get(L, [])
    except Exception:
        return []
    gs = _gs(); out = []
    for m in R:
        g = gs.geometria(np.array([float(m["Mt"])]), L).iloc[0]
        f = {"fecha": str(m["t"])[:10], "campana": m.get("campana"), "Mt": m["Mt"]}
        for k, col, off in (("alto_mm", "alto_mm", m.get("offset_alto_mm", 0)), ("bajo_mm", "bajo_mm", m.get("offset_bajo_mm", 0)), ("acero_t", "acero_perdido_t", 0)):
            if m.get(k) is not None:
                f[k] = {"medido": m[k], "modelo": round(float(g[col]) + off, 1)}
        out.append(f)
    return out
def molino(L: str, dir_estado: Path, arranque: pd.Timestamp | None, ahora: pd.Timestamp, mt_ahora: float | None) -> dict | None:
    if arranque is None or mt_ahora is None:
        return None
    gs = _gs()
    ritmo = None
    f = Path(dir_estado) / f"estado_1min_{L}.parquet"
    if f.exists():
        E = pd.read_parquet(f, columns=["MT"]).dropna()
        E = E.loc[E.index >= E.index.max() - pd.Timedelta("72h")]
        if len(E) > 600:
            dias = (E.index[-1] - E.index[0]).total_seconds() / 86400
            ritmo = float(E.MT.iloc[-1] - E.MT.iloc[0]) / dias if dias > 0.5 else None
    d_camp = max((ahora - arranque).total_seconds() / 86400, 0.1)
    if not ritmo or ritmo <= 0.01:
        ritmo = mt_ahora / d_camp
    mt_fin = max(MT_RELINEO[L], mt_ahora + 0.1)
    dias_rest = (mt_fin - mt_ahora) / ritmo
    fin = ahora + pd.Timedelta(days=dias_rest)
    t = pd.date_range(arranque.normalize(), fin.normalize() + pd.Timedelta("1D"), freq="1D")
    tt = (t - ahora).total_seconds().to_numpy() / 86400
    mt = np.where(tt <= 0, mt_ahora * (1 + tt / d_camp), mt_ahora + ritmo * tt).clip(0, None)
    g = gs.geometria(mt, L)
    real = tt <= 0
    r = lambda a, d: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    deff, acero = g["D_placa_m"].to_numpy(), g["acero_perdido_t"].to_numpy()
    G = gs.geometria(np.array([0.0, mt_ahora, mt_fin]), L)
    return {
        "t": [f"{i:%Y-%m-%d} 00:00" for i in t], "mt": r(mt, 2),
        "deff_real": r(np.where(real, deff, np.nan), 3), "deff_proy": r(np.where(~real | (np.abs(tt) < 1), deff, np.nan), 3),
        "acero_real": r(np.where(real, acero, np.nan), 0), "acero_proy": r(np.where(~real | (np.abs(tt) < 1), acero, np.nan), 0),
        "resumen": {"arranque": f"{arranque:%Y-%m-%d}", "dia": int(d_camp), "mt": round(mt_ahora, 2), "mt_dia": round(ritmo, 3),
                    "mt_relineo": mt_fin, "mt_campanas": MT_CAMPANAS[L], "fecha_relineo": f"{fin:%Y-%m-%d}", "dias_restantes": int(dias_rest),
                    "deff_nuevo": round(float(G.D_placa_m.iloc[0]), 3), "deff": round(float(G.D_placa_m.iloc[1]), 3), "deff_fin": round(float(G.D_placa_m.iloc[2]), 3),
                    "acero": round(float(G.acero_perdido_t.iloc[1])), "acero_fin": round(float(G.acero_perdido_t.iloc[2])),
                    "vol": round(float(G.volumen_libre_m3.iloc[1])), "vol_fin": round(float(G.volumen_libre_m3.iloc[2])),
                    "D_vol": round(float(G.D_vol_m.iloc[1]), 3), "D_vol_fin": round(float(G.D_vol_m.iloc[2]), 3)},
        "validacion": validacion(L),
    }