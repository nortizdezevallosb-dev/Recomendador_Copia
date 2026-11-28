from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/tipo_mineral.py'
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
RUTA = Path("/home/datalab/.ioc_estado/modelos/tipo_mineral.json")
TZ = "America/Lima"
PROPS = ["CU", "UCS", "AXB", "BWI", "CPY", "CAO", "MONT", "CC", "BN", "CV"]
TIPOS = ("HYA", "HYB", "SSA", "SSB")
HORIZ = ((60, 6), (120, 12))
_M = {}
def _feats(X, n, t, h):
    cols = {"now": X.get(f"SAG{n}.FRAC_{t}")}
    for v in PROPS:
        cols[f"l_{v}"] = X.get(f"SAG{n}.{v}")
        cols[f"p_{v}"] = X.get(f"{v}_P{h}")
    return pd.DataFrame({k: v for k, v in cols.items() if v is not None})
def _ridge(A, y, alpha=1.0):
    mu, sd = A.mean(0), A.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (A - mu) / sd
    b0 = y.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * len(Z) * 1e-3 * np.eye(Z.shape[1]), Z.T @ (y - b0))
    return mu, sd, w, b0
def _pred(m, A):
    return np.clip((A - np.array(m["mu"])) / np.array(m["sd"]) @ np.array(m["w"]) + m["b0"], 0, 1)
def entrenar(spy, dias=30):
    names = [f"IOC.PILECAM.SAG{n}.{v}" for n in (1, 2) for v in PROPS + [f"FRAC_{t}" for t in TIPOS]] + \
            [f"IOC.PILECAM.{v}_P{h}" for v in PROPS for h, _ in HORIZ]
    q = spy.search(pd.DataFrame({"Name": names}), quiet=True, all_properties=False)
    q = q[q.Name.isin(names) & (q["Datasource Name"] == "IOC Modelos")].drop_duplicates("Name")
    fin = pd.Timestamp.now(tz=TZ)
    X = spy.pull(q, start=fin - pd.Timedelta(days=dias), end=fin, grid="10min", header="Name", quiet=True)
    X.columns = [c.replace("IOC.PILECAM.", "") for c in X.columns]
    X = X.apply(pd.to_numeric, errors="coerce")
    out = {"entrenado": f"{fin:%Y-%m-%d %H:%M}", "dias": dias, "modelos": {}}
    for n in (1, 2):
        for t in TIPOS:
            for h, st in HORIZ:
                F = _feats(X, n, t, h)
                if "now" not in F:
                    continue
                y = F["now"].shift(-st)
                m = F.notna().all(axis=1) & y.notna()
                if m.sum() < 500:
                    continue
                A, Y = F[m].values, y[m].values
                k = int(len(A) * 0.65)
                mu, sd, w, b0 = _ridge(A[:k], Y[:k])
                mt = {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b0": float(b0)}
                p = _pred(mt, A[k:])
                e_m, e_p = np.abs(Y[k:] - p), np.abs(Y[k:] - A[k:, 0])
                big = e_p > 0.10
                mu, sd, w, b0 = _ridge(A, Y)
                out["modelos"][f"SAG{n}.{t}.{h}"] = {
                    "cols": list(F.columns), "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b0": float(b0),
                    "n": int(m.sum()), "mae": round(100 * float(e_m.mean()), 2), "mae_persist": round(100 * float(e_p.mean()), 2),
                    "mae_cambios": round(100 * float(e_m[big].mean()), 2) if big.any() else None,
                    "mae_persist_cambios": round(100 * float(e_p[big].mean()), 2) if big.any() else None}
    RUTA.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RUTA, "w"), indent=1)
    _M.clear()
    return out
def asegurar(spy, dias_max=7):
    if RUTA.exists() and time.time() - RUTA.stat().st_mtime < dias_max * 86400:
        return False
    entrenar(spy)
    return True
def proyectar(X, n, t, h):
    if "m" not in _M or _M.get("mt") != (RUTA.stat().st_mtime if RUTA.exists() else None):
        if not RUTA.exists():
            return None
        _M["m"], _M["mt"] = json.load(open(RUTA)), RUTA.stat().st_mtime
    m = _M["m"]["modelos"].get(f"SAG{n}.{t}.{h}")
    if not m:
        return None
    F = _feats(X, n, t, h)
    if list(F.columns) != m["cols"]:
        return None
    F = F.loc[F.index >= F.index.max() - pd.Timedelta("30min")].ffill().dropna()
    if not len(F):
        return None
    if m["mae"] >= m["mae_persist"]:
        return float(np.clip(F["now"].values[-1], 0, 1))
    return float(_pred(m, F.values[-1:])[0])
def proyectar_todos(X, n, h):
    v = {t: proyectar(X, n, t, h) for t in TIPOS}
    if any(x is None for x in v.values()):
        return v
    s = sum(v.values())
    return {t: (x / s if s > 0 else x) for t, x in v.items()}