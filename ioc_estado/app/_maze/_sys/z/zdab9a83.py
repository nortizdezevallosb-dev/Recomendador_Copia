from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/recursivo.py'
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"))
AQUI = Path(__file__).resolve().parent
PAR = AQUI / "recursivo_param.json"
SAL = AQUI / "recursivo_estado.json"
log = logging.getLogger("recursivo")
_EST = {"t": 0.0, "corriendo": False, "error": None}
NOMBRES = {"nivel": "nivel", "dureza_aparente_h-1": "dureza aparente", "margen_rpm": "margen de velocidad",
           "peso_sobre_limite": "peso sobre el límite APC", "mineral_desv_7d": "mineral alineado"}
def _modulos():
    for p in (BASE / "ce_sag", AQUI):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import ce_sag.model as CM
    import ce_sag.features as CF
    import ce_sag.io.seeq as IS
    from ce_sag.config import cargar
    import secuencia as SQ
    return CM, CF, IS, cargar, SQ
def _mt(R, L, fin):
    try:
        e = json.load(open(BASE / "ce_sag" / "estado" / f"mt_sag{L}.json"))
        mt0, t0 = float(e["Mt"]), pd.Timestamp(e["ultimo"])
    except Exception:
        return None
    inc = ((R[f"SAG{L}_TPH"].clip(lower=0).fillna(0) + R[f"SAG{L}_Pebbles"].clip(lower=0).fillna(0)) / 60.0) / 1e6
    post = inc[::-1].cumsum()[::-1]
    corr = float(inc.loc[t0:].sum()) if t0 <= inc.index[-1] else 0.0
    return (mt0 + corr - post + inc).clip(lower=0)
def _horario(spy, fin, dias=10):
    CM, CF, IS, cargar, SQ = _modulos()
    cfg = cargar()
    act = (BASE / "ce_sag" / "artifacts" / "ACTUAL").read_text().strip()
    a = fin - pd.Timedelta(days=dias)
    R = IS.FuenteSeeq().leer(a, fin)
    X = SQ.leer(spy, fin, horas=dias * 24)
    B = SQ.clasificar(X)
    H = {}
    for L in (1, 2):
        d = CF.construir(R, cfg, L, Mt=_mt(R, L, fin))
        d = d[d.ok.astype(bool)]
        m = CM.ModeloCE.cargar(BASE / "ce_sag" / "artifacts" / act, L, "monitoreo")
        Xm = m._X(d); cf = m.coef
        oper = sum(Xm[c] * cf[c] for c in cf.index if c not in ("ln_Axb", "ln_BWI", "ln_sec", "const"))
        mine = sum(Xm[c] * cf[c] for c in cf.index if c in ("ln_Axb", "ln_BWI", "ln_sec"))
        noh = sum(Xm[c] * cf[c] for c in cf.index if c not in ("ln_Axb", "ln_BWI", "ln_sec", "const", "ln_phi"))
        F = B[f"SAG{L}"].reindex(d.index)
        D = pd.DataFrame({"lnce": np.log(d.CE), "oper": oper, "mine": mine, "noh": noh, "const": float(cf["const"]),
                          "tph": d.TPH, "peb": F.peb_v, "rpm": F.rpm, "rpm_hi": F.rpm_hi, "peso": F.peso_v, "peso_hi": F.peso_hi})
        h = D.resample("1h").mean()
        h["n"] = D.lnce.resample("1h").count()
        H[L] = h[h.n >= 40].asfreq("1h")
    return H
def _mineral(spy, a, fin):
    out = {}
    try:
        nm = {f"IOC.PILECAM.SAG{L}.{v}": (L, k) for L in (1, 2) for v, k in (("UCS", "ucs"), ("FRAC_HYA", "hya"), ("FRAC_HYB", "hyb"), ("AXB", "axb"), ("BWI", "bwi"))}
        q = spy.search(pd.DataFrame({"Name": list(nm)}), quiet=True, all_properties=False)
        q = q[q["Name"].isin(nm) & (q["Datasource Name"] == "IOC Modelos")].drop_duplicates("Name")
        X = spy.pull(q[["ID", "Name", "Type"]].reset_index(drop=True), start=pd.Timestamp(a).tz_localize("America/Lima"),
                     end=pd.Timestamp(fin).tz_localize("America/Lima"), grid="10min", header="Name", quiet=True, tz_convert="America/Lima")
        X.index = X.index.tz_localize(None); X = X.apply(pd.to_numeric, errors="coerce").resample("1h").mean()
        for L in (1, 2):
            out[L] = pd.DataFrame({k: X[n] for n, (LL, k) in nm.items() if LL == L and n in X})
    except Exception as e:
        log.warning("mineral PILECAM: %s", e)
    try:
        sys.path.insert(0, str(BASE / "mineral_local"))
        import mineral_local
        cols = ["IOC.PILE31.AXB_P60", "IOC.PILE31.AXB_P120", "IOC.PILE31.AXB_ALINEADO", "IOC.PILE31.BWI_P120", "IOC.PILE31.BWI_ALINEADO",
                "IOC.PILE31.CUCN_P120", "IOC.PILE31.CUCN_ALINEADO"]
        M = mineral_local.leer(cols, a, fin).resample("1h").mean()
        pr = pd.DataFrame({"axb_p60": M[cols[0]] - M[cols[2]], "axb_p120": M[cols[1]] - M[cols[2]],
                           "bwi_p120": M[cols[3]] - M[cols[4]], "cucn_p120": M[cols[5]] - M[cols[6]]})
        for L in (1, 2):
            out[L] = out.get(L, pd.DataFrame(index=pr.index)).join(pr, how="outer")
    except Exception as e:
        log.warning("proyección de la pila: %s", e)
    return out
def _esperada(pe, h, M, mezcla=None):
    mezcla = mezcla or {}
    """Dureza aparente esperada a +1/+2/+3 h (ridge entrenado may-oct con UCS; respaldo sin UCS)."""
    if not pe or M is None or not len(M):
        return None
    dev7 = lambda s: s - s.rolling("7D", min_periods=48).median().shift(1)
    M = M.reindex(h.index)
    hip = M.get("hya") + M.get("hyb") if "hya" in M and "hyb" in M else pd.Series(np.nan, index=h.index)
    X = pd.DataFrame({"h0": h, "h1": h.shift(1), "h3": h.shift(3)}, index=h.index)
    for c, v in (("hip", hip), ("hya", M.get("hya")), ("axb", M.get("axb")), ("bwi", M.get("bwi")), ("ucs", M.get("ucs"))):
        v = v if v is not None else pd.Series(np.nan, index=h.index)
        X[c + "_d"] = dev7(v); X[c + "_v3"] = v - v.shift(3)
    for c in ("axb_p60", "axb_p120", "bwi_p120", "cucn_p120"):
        X[c] = M[c] if c in M else np.nan
    res = {}
    for hz, mods in pe.items():
        if not hz.startswith("+"):
            continue
        vals = {}
        for nm in ("con_ucs", "sin_ucs"):
            m = mods[nm]; fila = X[m["vars"]].dropna()
            if len(fila) and fila.index[-1] >= h.index[-1] - pd.Timedelta("3h"):
                x = fila.iloc[-1].to_numpy(float)
                vals[nm] = float(m["b"][0] + x @ np.array(m["b"][1:])); res["desde"] = f"{fila.index[-1]:%H:%M}"
        if len(vals) == 2:
            w = mezcla.get("con_ucs", 0.5)
            res[hz] = round(w * vals["con_ucs"] + (1 - w) * vals["sin_ucs"], 2); res["modelo"] = "mezcla historia + UCS"
        elif vals:
            nm, v = next(iter(vals.items())); res[hz] = round(v, 2); res["modelo"] = "con UCS" if nm == "con_ucs" else "historia sin UCS"
    return res or None
def _escala(v, e):
    return ((v - e["m"]) / e["s"]).clip(-5, 5)
def _calcular(spy, fin):
    P0 = json.load(open(PAR))
    S = json.load(open(SAL)) if SAL.exists() else {}
    H = _horario(spy, fin)
    MIN = _mineral(spy, fin - pd.Timedelta(days=10), fin)
    out = {"ts": f"{fin:%Y-%m-%d %H:%M}", "version": P0["version"], "lineas": {}}
    q, r, clip = P0["q"], P0["r"], P0["clip"]
    for L in (1, 2):
        k = f"SAG{L}"; pl = P0["lineas"][k]; h = H[L]
        base = lambda s: s.rolling("7D", min_periods=48).median().shift(1)
        pr = np.log((h.peb / h.tph).where((h.peb / h.tph).between(0.03, 0.4)))
        dev = pd.DataFrame({"ce_noh": (h.lnce - h.noh) - base(h.lnce - h.noh), "peb": pr - base(pr),
                            "rpm": np.log(h.rpm) - base(np.log(h.rpm)), "peso": np.log(h.peso) - base(np.log(h.peso)),
                            "tph": -(np.log(h.tph) - base(np.log(h.tph)))})
        fz = pl["factor"]
        fac = ((dev[fz["vars"]] - np.array(fz["mu"])) / np.array(fz["sd"])) @ np.array(fz["pesos"])
        fac_s = fac.ewm(halflife=3).mean()
        es = pl["escala"]
        Xr = pd.DataFrame({"nivel": 1.0, "dureza_aparente_h-1": _escala(fac_s.shift(1), es["fz"]),
                           "margen_rpm": _escala((h.rpm_hi - h.rpm).clip(lower=0), es["mr"]),
                           "peso_sobre_limite": _escala(h.peso - h.peso_hi, es["we"]),
                           "mineral_desv_7d": _escala(h.mine - h.mine.rolling("7D", min_periods=48).median().shift(1), es["mine_d"])})
        fis = h.oper + h["const"] + h.mine
        y = h.lnce - fis
        st = S.get(k) or {"theta": pl["theta"], "P": pl["P"], "ultima_hora": pl["ultima_hora"]}
        th = np.array(st["theta"]); Pm = np.array(st["P"]); Q = np.eye(len(th)) * q
        ult = pd.Timestamp(st["ultima_hora"])
        hora_act = fin.floor("h")
        pred = pd.Series(np.nan, index=h.index)
        for t in h.index:
            x = Xr.loc[t].to_numpy(float)
            if not np.isfinite(x).all():
                continue
            pred[t] = x @ th
            if t <= ult or t >= hora_act or not np.isfinite(y[t]):
                continue
            Pm = Pm + Q
            Sv = x @ Pm @ x + r
            e = float(np.clip(y[t] - x @ th, -clip * np.sqrt(Sv), clip * np.sqrt(Sv)))
            K = Pm @ x / Sv; th = th + K * e; Pm = Pm - np.outer(K, x @ Pm); ult = t
        S[k] = {"theta": th.tolist(), "P": Pm.tolist(), "ultima_hora": str(ult)}
        ce_rec = np.exp(fis + pred)
        u = h.index[-1]
        x_u = Xr.loc[u]
        aporte = {NOMBRES[c]: round(100 * (np.exp(th[i] * x_u[c]) - 1), 1) for i, c in enumerate(Xr.columns) if np.isfinite(x_u[c]) and c != "nivel"}
        ida = fac_s.iloc[-1]
        esp = _esperada((P0.get("dureza_esperada") or {}).get("lineas", {}).get(k), fac_s, MIN.get(L), (P0.get("dureza_esperada") or {}).get("mezcla"))
        Mu = MIN.get(L)
        mu = Mu.dropna(how="all").iloc[-1] if Mu is not None and len(Mu.dropna(how="all")) else None
        ult24 = h.index[-24:]
        out["lineas"][k] = {
            "dureza_aparente": None if pd.isna(ida) else round(float(ida), 2),
            "dureza_nivel": None if pd.isna(ida) else ("alta" if ida >= 1.5 else "media" if ida >= 0.75 else "baja" if ida <= -0.75 else "normal"),
            "dureza_24h": [None if pd.isna(v) else round(float(v), 2) for v in fac_s.loc[ult24]],
            "horas": [f"{t:%H:%M}" for t in ult24],
            "ce_obs": None if pd.isna(h.lnce[u]) else round(float(np.exp(h.lnce[u])), 2),
            "ce_recursivo": None if pd.isna(ce_rec[u]) else round(float(ce_rec[u]), 2),
            "ce_fisico": None if pd.isna(fis[u]) else round(float(np.exp(fis[u])), 2),
            "brecha_24h_pct": round(float(100 * np.sqrt(np.nanmean((h.lnce - np.log(ce_rec)).loc[ult24] ** 2))), 1),
            "aporte_pct": aporte,
            "dureza_esperada": esp,
            "dureza_esperada_nivel": None if not esp or esp.get("+3h") is None else ("alta" if esp["+3h"] >= 1.5 else "media" if esp["+3h"] >= 0.75 else "baja" if esp["+3h"] <= -0.75 else "normal"),
            "mineral_ahora": None if mu is None else {"ucs": None if pd.isna(mu.get("ucs")) else round(float(mu["ucs"]), 1),
                                                      "hip_pct": None if pd.isna(mu.get("hya")) else round(100 * float(mu.get("hya", 0) + mu.get("hyb", 0)), 0),
                                                      "axb": None if pd.isna(mu.get("axb")) else round(float(mu["axb"]), 1)},
            "coef": {NOMBRES[c]: round(float(th[i]), 4) for i, c in enumerate(Xr.columns)}}
    json.dump(S, open(SAL, "w"), indent=1)
    (AQUI / "recursivo_ultimo.json").write_text(json.dumps(out, ensure_ascii=False))
    return out
def _job(spy, fin):
    try:
        _calcular(spy, fin)
        _EST["error"] = None
    except Exception as e:
        log.exception("recursivo")
        _EST["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        _EST["corriendo"] = False
def obtener(spy, ahora) -> dict:
    if not _EST["corriendo"] and time.time() - _EST["t"] >= 3600:
        _EST["corriendo"] = True; _EST["t"] = time.time()
        threading.Thread(target=_job, args=(spy, pd.Timestamp(ahora)), daemon=True).start()
    f = AQUI / "recursivo_ultimo.json"
    J = json.loads(f.read_text()) if f.exists() else {"ts": None, "lineas": {}}
    J["error"] = _EST["error"]; J["calculando"] = _EST["corriendo"]
    return J