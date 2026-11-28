from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/estado_molino/estado_molino.py'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
AQUI = Path(__file__).resolve().parent
import os
SRC = Path(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"))
for p in (SRC / "geometria_sag", SRC / "potencia_1min", SRC / "potencia_1min" / "hibrido"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import geometria_sag as gs
import hibrido_potencia as hp
GEO = hp.GEO
LINEAS = ("SAG1", "SAG2")
def cargar(base: Path = AQUI) -> dict:
    rel = yaml.safe_load(open(SRC / "geometria_sag" / "relineos.yaml", encoding="utf-8"))
    pend = base / "relineos_pendientes.yaml"
    pend = yaml.safe_load(open(pend, encoding="utf-8")) if pend.exists() else {}
    arr = {}
    for L in LINEAS:
        todos = {**rel.get(L, {}), **(pend or {}).get(L, {})}
        arr[L] = sorted((pd.Timestamp(v["arranque"]), k) for k, v in todos.items() if v.get("arranque"))
    insp = yaml.safe_load(open(base / "inspecciones.yaml", encoding="utf-8"))
    prm = {L: json.load(open(SRC / "potencia_rt" / "modelos" / f"potencia1m_explicativo_{L}.json"))["bolas"] for L in LINEAS}
    cal = json.load(open(base / "cal_estado.json")) if (base / "cal_estado.json").exists() else {}
    for L in LINEAS:
        if cal.get(L, {}).get("tau_bolas_dias"):
            prm[L] = {**prm[L], "tau_dias": cal[L]["tau_bolas_dias"]}
    return dict(arranques=arr, inspecciones=insp, bolas=prm, cal=cal)
def campana_mt(df: pd.DataFrame, L: str, arranques: list, mt0: float | None = None) -> tuple[pd.Series, pd.Series]:
    q = (df[f"{L}_TPH"].clip(lower=0) + df[f"{L}_Pebbles"].clip(lower=0).fillna(0))
    q = q.where(df[f"{L}_TPH"] > 500, 0).fillna(0) / 60 / 1e6
    mt = pd.Series(np.nan, index=df.index); cp = pd.Series(None, index=df.index, dtype=object)
    for i, (t, k) in enumerate(arranques):
        t2 = arranques[i + 1][0] if i + 1 < len(arranques) else df.index.max() + pd.Timedelta("1min")
        s = (df.index >= t) & (df.index < t2)
        mt[s] = q[s].cumsum() + (mt0 if (mt0 is not None and t < df.index.min()) else 0.0); cp[s] = k
    return mt, cp
def geometria(mt: pd.Series, L: str) -> pd.DataFrame:
    g = gs.geometria(mt.fillna(0).to_numpy(), L); g.index = mt.index
    return pd.DataFrame({"acero_t": g["acero_perdido_t"], "V_m3": g["volumen_libre_m3"], "D_m": g["D_placa_m"]})
def masa_bolas(Jb: float, V: float) -> float:
    return Jb * V * (1 - GEO["eps"]) * GEO["rb"]
def masa_carga(Jb: float, Jc: float, V: float) -> float:
    xb = Jb / Jc
    return V * Jc * ((1 - GEO["eps"]) * (xb * GEO["rb"] + (1 - xb) * GEO["ro"]) + GEO["eps"] * GEO["rp"])
def desfase_balanza(L: str, cfg: dict, geo_en, bolas_en=None) -> tuple[float, list]:
    det = []
    for m in cfg["inspecciones"].get(L, []):
        t = pd.Timestamp(m["t"]); acero, V = geo_en(t)
        Jb = m.get("Jb")
        if Jb is None and bolas_en is not None:
            Jb = bolas_en(t) / (V * (1 - GEO["eps"]) * GEO["rb"])
        if Jb is None:
            continue
        real = masa_carga(Jb, m["Jc"], V) if m["tipo"] == "crash_stop" else masa_bolas(Jb, V)
        det.append(dict(t=str(t), tipo=m["tipo"], masa_real_t=round(real), lectura_t=m["peso_t"],
                        desfase_t=round(real - (m["peso_t"] + acero)), usar=m.get("usar", True)))
    ok = [d["desfase_t"] for d in det if d["usar"]]
    return (float(np.mean(ok)) if ok else 0.0), det
def bolas(df: pd.DataFrame, L: str, prm: dict, reinicios: dict, B0: float | None = None) -> pd.Series:
    R = df[f"{L}_recarga_kg"].astype(float).fillna(0)
    R = (R.where(R <= 35000, 0.0) / 1000.0).to_numpy()
    P = df[f"{L}_Potencia"].interpolate(limit=120, limit_area="inside").clip(lower=0).fillna(0)
    N = df[f"{L}_RPM"].interpolate(limit=120, limit_area="inside")
    E = P.where((N > 6) & (P > 5000), 0.0).to_numpy()
    lam = E / (prm["energia_media_kW"] * prm["tau_dias"] * 1440)
    rs = sorted((t, v) for t, v in reinicios.items() if df.index.min() <= t <= df.index.max())
    b = prm["B_ss_t"] if B0 is None else B0
    out = np.empty(len(df)); j = 0; idx = df.index
    for i in range(len(df)):
        while j < len(rs) and idx[i] >= rs[j][0]:
            b = rs[j][1]; j += 1
        b = b * (1 - lam[i]) + R[i]; out[i] = b
    return pd.Series(out, index=df.index)
def curva_carga(W, B, V, D, N, cal, dW=np.arange(-300, 301, 5.0)):
    Ws = W + dW
    Js = hp.llenado(Ws, np.full_like(Ws, B), np.full_like(Ws, V))
    P = cal["P0"] + cal["K"] * hp.torque_rel(Ws, Js, np.full_like(Ws, N), np.full_like(Ws, D))
    i0 = int(np.argmin(np.abs(dW))); im = int(np.argmax(P))
    borde = im in (0, len(dW) - 1)
    return float(P[i0 + 2] - P[i0]), (np.nan if borde else float(dW[im])), float(Js[im])
GAP_RECARGA = pd.Timedelta("30min")
def consolidar_eventos(ev: pd.DataFrame, gap: pd.Timedelta = GAP_RECARGA) -> pd.DataFrame:
    if ev is None or ev.empty:
        return ev
    ev = ev.copy(); ev["inicio"] = pd.to_datetime(ev["inicio"]); ev["fin"] = pd.to_datetime(ev["fin"])
    out = []
    for mol, g in ev.sort_values(["molino", "inicio"]).groupby("molino", sort=False):
        grupo = (g["inicio"] > (g["fin"].cummax().shift() + gap)).cumsum()
        for _, c in g.groupby(grupo):
            r = c.loc[c["masa_kg"].idxmax()].copy(); r["inicio"], r["fin"] = c["inicio"].min(), c["fin"].max()
            out.append(r)
    return pd.DataFrame(out).sort_values(["molino", "inicio"]).reset_index(drop=True)
def recarga_desde_eventos(ev: pd.DataFrame, L: str, idx: pd.DatetimeIndex) -> pd.Series:
    e = consolidar_eventos(ev)
    e = e[e.molino.astype(str).str.replace(" ", "") == L]
    return e.groupby(e.inicio.dt.floor("min")).masa_kg.sum().reindex(idx).fillna(0.0)
def estado(df: pd.DataFrame, L: str, cfg: dict, B0: float | None = None, curva_cada: str = "15min", mt0: float | None = None) -> pd.DataFrame:
    arr = cfg["arranques"][L]
    mt, cp = campana_mt(df, L, arr, mt0)
    G = geometria(mt, L)
    insp = cfg["inspecciones"].get(L, [])
    reinicios = {t: cfg["bolas"][L]["B_ss_t"] for t, _ in arr}
    for m in insp:
        if m.get("usar", True) and m["tipo"] in ("grinding_out", "inicio_campana") and "Jb" in m:
            t = pd.Timestamp(m["t"])
            if t in G.index:
                reinicios[t] = masa_bolas(m["Jb"], float(G.V_m3.asof(t)))
    geo_en = lambda t: (float(G.acero_t.asof(t)), float(G.V_m3.asof(t)))
    c = cfg["cal"].get(L, {}).get("desfase_t")
    if c is None:
        c, _ = desfase_balanza(L, cfg, geo_en)
    Bv = bolas(df, L, cfg["bolas"][L], reinicios, B0)
    W = df[f"{L}_Peso"] + G.acero_t + c
    J = pd.Series(hp.llenado(W.to_numpy(), Bv.to_numpy(), G.V_m3.to_numpy()), index=df.index)
    out = pd.DataFrame({"CAMPANA": cp, "MT": mt, "PESO_T": df[f"{L}_Peso"], "D_M": G.D_m, "ACERO_T": G.acero_t, "V_LIBRE_M3": G.V_m3, "BOLAS_T": Bv,
                        "DESFASE_T": c, "W_CARGA_T": W, "J": J}, index=df.index)
    cal = cfg["cal"].get(L)
    if cal:
        op = (df[f"{L}_RPM"] > 6) & (df[f"{L}_TPH"] > 1500)
        cur = []
        for t in out.index[op.to_numpy()].floor(curva_cada).unique():
            s = df.loc[t:t + pd.Timedelta(curva_cada) - pd.Timedelta("1min")]
            s = s[(s[f"{L}_RPM"] > 6) & (s[f"{L}_TPH"] > 1500)]
            if s.empty:
                continue
            o = out.loc[s.index]
            dP, dWm, Jm = curva_carga(float(o.W_CARGA_T.median()), float(o.BOLAS_T.median()), float(o.V_LIBRE_M3.median()),
                                      float(G.D_m.loc[s.index].median()), float(s[f"{L}_RPM"].median()), cal)
            cur.append((t, dP, float(s[f"{L}_Peso"].median()) + dWm if dWm == dWm else np.nan, Jm))
        C = pd.DataFrame(cur, columns=["t", "DPDW_KW_10T", "PESO_PMAX_T", "J_PMAX"]).set_index("t")
        out = out.join(C.reindex(out.index, method="ffill", limit=int(pd.Timedelta(curva_cada) / pd.Timedelta("1min"))))
        out["MARGEN_PESO_T"] = out.PESO_PMAX_T - df[f"{L}_Peso"]
    return out