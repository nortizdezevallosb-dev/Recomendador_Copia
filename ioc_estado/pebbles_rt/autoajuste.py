from __future__ import annotations
import json
import os
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
AQUI = Path(__file__).resolve().parent
ARCH = AQUI / "estado" / "autoajuste.json"
RESUMEN_CC = AQUI.parent / "pebbles_cc" / "salida" / "resumen.json"
ESCALONES_CC = AQUI.parent / "pebbles_cc" / "salida" / "escalones.csv"
CADA_H = 24
MIN_DIAS_PHI = 3
MAX_DIAS_PHI = 21
DIAS_RC = 14
GRILLA_PHI = np.round(np.arange(-2.5, 2.51, 0.1), 2)
MEJORA_MIN = 0.03
TOL_ESCALON = 0.10
RC_RANGO = (0.08, 0.45)
def _leer() -> dict:
    try:
        return json.loads(ARCH.read_text(encoding="utf-8"))
    except Exception:
        return {}
def _escribir(d: dict) -> None:
    ARCH.parent.mkdir(exist_ok=True)
    tmp = ARCH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, ARCH)
def aplicar(cfg: dict) -> None:
    for L in cfg.get("modelos", {}):
        try:
            _heredar_phi(cfg, L)
        except Exception:
            pass
    d = _leer()
    for L, v in (d.get("vigente") or {}).items():
        if L in cfg.get("r_c_por_linea", {}) and v.get("r_c") is not None:
            cfg["r_c_por_linea"][L] = float(v["r_c"])
def _heredar_phi(cfg, L) -> None:
    camp = cfg["modelos"][L].get("campana")
    if not camp:
        return
    f = _fisico(cfg, L)
    d = json.loads(f.read_text(encoding="utf-8"))
    clave = f"ln_phi_{camp}"
    if clave in d["names"]:
        return
    previos = [n for n in d["names"] if n.startswith("ln_phi_")]
    if not previos:
        return
    _guardar_param(cfg, L, clave, d["trainval"][d["names"].index(previos[-1])], f"heredado de {previos[-1]} (campaña nueva sin ajuste aún)")
def _fisico(cfg, L) -> Path:
    return AQUI / "modelos" / cfg["modelos"][L]["fisico"]
def _guardar_param(cfg, L, nombre: str, valor: float, nota: str) -> None:
    f = _fisico(cfg, L)
    d = json.loads(f.read_text(encoding="utf-8"))
    (AQUI / "modelos" / "respaldo").mkdir(exist_ok=True)
    shutil.copy(f, AQUI / "modelos" / "respaldo" / f"{f.stem}_{pd.Timestamp.now():%Y%m%d_%H%M}.json")
    if nombre in d["names"]:
        d["trainval"][d["names"].index(nombre)] = float(valor)
    else:
        d["names"].append(nombre); d["trainval"].append(float(valor))
    d.setdefault("autoajuste", []).append({"t": str(pd.Timestamp.now())[:16], "param": nombre, "valor": round(float(valor), 4), "nota": nota})
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(tmp, f)
def _correr(nucleo, spb, L, crudo, c7, campana=None, phi=None, rc=None, logit_fc0=None) -> pd.Series:
    m = nucleo.Motor(L, spb.CFG, spb.DIR_ESTADO)
    if campana:
        m.campana = campana
    if phi is not None:
        m.fisica.p[f"ln_phi_{m.campana}"] = float(phi)
    if rc is not None:
        m.fisica.rc = float(rc)
    if logit_fc0 is not None:
        m.fisica.p["logit_fc0"] = float(logit_fc0)
    return m.puntuar(crudo, crudo7=c7)["ESPERADO_TH"].reindex(crudo.index)
def _metricas(crudo, s, L) -> dict:
    op = (crudo.TPH > 1500) & (crudo.RPM > 6)
    h = pd.DataFrame({"r": crudo.ZV, "m": s})[op].resample("1h").mean().dropna()
    out = {"mae": float((h.r - h.m).abs().mean()) if len(h) else np.nan, "sesgo": float((h.m - h.r).mean()) if len(h) else np.nan,
           "horas": int(len(h)), "escalon": np.nan, "n_escalones": 0}
    try:
        E = pd.read_csv(ESCALONES_CC)
        E["t"] = pd.to_datetime(E.t, utc=True).dt.tz_convert("America/Lima").dt.tz_localize(None)
        E = E[(E.L == L) & E.valido & (E.t >= crudo.index.min() + pd.Timedelta("2h")) & (E.t <= crudo.index.max() - pd.Timedelta("1h"))]
        err = []
        for t in E.t:
            a, b = slice(t - pd.Timedelta("20min"), t - pd.Timedelta("2min")), slice(t + pd.Timedelta("15min"), t + pd.Timedelta("45min"))
            err.append(abs((s.loc[b].mean() - s.loc[a].mean()) - (crudo.ZV.loc[b].mean() - crudo.ZV.loc[a].mean())))
        if err:
            out["escalon"], out["n_escalones"] = float(np.nanmean(err)), len(err)
    except Exception:
        pass
    return out
def ajustar_phi(spb, nucleo, fuente, L, ahora) -> dict:
    camp = spb.campanas_del_registro().get(L)
    if camp is None:
        return {"estado": "sin campaña en el registro"}
    dias = (ahora - pd.Timestamp(camp.arranque)).total_seconds() / 86400
    if dias < MIN_DIAS_PHI + 1:
        return {"estado": f"campaña {camp.nombre} con {dias:.1f} días: espera {MIN_DIAS_PHI + 1}"}
    ini = max(pd.Timestamp(camp.arranque) + pd.Timedelta("1D"), ahora - pd.Timedelta(days=MAX_DIAS_PHI))
    crudo = fuente.leer(L, ini, ahora); c7 = spb._leer7(fuente, L, ini, ahora)
    res = []
    for phi in GRILLA_PHI:
        m = _metricas(crudo, _correr(nucleo, spb, L, crudo, c7, campana=camp.nombre, phi=phi), L)
        res.append((float(phi), m["sesgo"], m["mae"]))
    R = pd.DataFrame(res, columns=["phi", "sesgo", "mae"]).dropna()
    if R.empty:
        return {"estado": "sin horas válidas"}
    R = R.sort_values("phi")
    s = R.sesgo.values; p = R.phi.values
    cruce = [i for i in range(len(s) - 1) if s[i] * s[i + 1] <= 0]
    phi_ok = float(np.interp(0, [s[cruce[0]], s[cruce[0] + 1]], [p[cruce[0]], p[cruce[0] + 1]])) if cruce and s[cruce[0]] != s[cruce[0] + 1] \
        else float(R.loc[R.sesgo.abs().idxmin(), "phi"])
    d = json.loads(_fisico(spb.CFG, L).read_text(encoding="utf-8"))
    nombre = f"ln_phi_{camp.nombre}"
    previo = d["trainval"][d["names"].index(nombre)] if nombre in d["names"] else None
    if previo is None or abs(phi_ok - previo) >= 0.05:
        _guardar_param(spb.CFG, L, nombre, phi_ok, f"sesgo≈0 con {dias:.0f} días de {camp.nombre} ({ini:%d-%b} → {ahora:%d-%b})")
    m = _metricas(crudo, _correr(nucleo, spb, L, crudo, c7, campana=camp.nombre, phi=phi_ok), L)
    return {"estado": "ok", "campana": camp.nombre, "phi": round(phi_ok, 3), "phi_previo": previo, "dias": round(dias, 1), **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in m.items()}}
def ajustar_rc(spb, nucleo, fuente, L, ahora) -> dict:
    try:
        R = json.loads(RESUMEN_CC.read_text(encoding="utf-8"))
    except Exception:
        return {"estado": "sin resumen de pebbles_cc"}
    lin = ((R.get("recirculacion_escalones") or {}).get("lineas") or {}).get(L) or {}
    if lin.get("estado") != "vigente" or not lin.get("k"):
        return {"estado": f"k de {L} {lin.get('estado', 'sin dato')}: se mantiene r_c {spb.CFG['r_c_por_linea'][L]}"}
    f13 = float(lin.get("f_corte") or (R.get("camara_producto") or {}).get("f13_camara") or 0.55)
    rc_new = float(np.clip(lin["k"] * f13, *RC_RANGO))
    rc_old = float(spb.CFG["r_c_por_linea"][L])
    if abs(rc_new - rc_old) < 0.02:
        return {"estado": "sin cambio", "r_c": rc_old, "r_c_medido": round(rc_new, 3)}
    ini = ahora - pd.Timedelta(days=DIAS_RC)
    crudo = fuente.leer(L, ini, ahora); c7 = spb._leer7(fuente, L, ini, ahora)
    op = (crudo.TPH > 1500) & (crudo.RPM > 6)
    Fm, Rm = float(crudo.TPH[op].mean()), float(crudo.Retorno[op].mean())
    p = json.loads(_fisico(spb.CFG, L).read_text(encoding="utf-8"))
    lg0 = p["trainval"][p["names"].index("logit_fc0")]
    fc0 = 1 / (1 + np.exp(-lg0)); fcn = float(np.clip(fc0 + (rc_old - rc_new) * Rm / Fm, 0.01, 0.6))
    lg1 = float(np.log(fcn / (1 - fcn)))
    m0 = _metricas(crudo, _correr(nucleo, spb, L, crudo, c7), L)
    m1 = _metricas(crudo, _correr(nucleo, spb, L, crudo, c7, rc=rc_new, logit_fc0=lg1), L)
    mejora = (m0["mae"] - m1["mae"]) / m0["mae"] if m0["mae"] else 0.0
    esc_ok = not (np.isfinite(m0["escalon"]) and np.isfinite(m1["escalon"])) or m1["escalon"] <= m0["escalon"] * (1 + TOL_ESCALON)
    out = {"r_c_actual": rc_old, "r_c_medido": round(rc_new, 3), "mae": [round(m0["mae"], 1), round(m1["mae"], 1)],
           "escalon": [round(m0["escalon"], 1) if np.isfinite(m0["escalon"]) else None, round(m1["escalon"], 1) if np.isfinite(m1["escalon"]) else None]}
    if mejora >= MEJORA_MIN and esc_ok:
        _guardar_param(spb.CFG, L, "logit_fc0", lg1, f"compensa r_c {rc_old} → {rc_new:.3f} (R/F {Rm:.0f}/{Fm:.0f})")
        spb.CFG["r_c_por_linea"][L] = rc_new
        return {"estado": "adoptado", **out, "r_c": round(rc_new, 3)}
    return {"estado": "rechazado (no mejora)", **out, "r_c": rc_old}
def ciclo(spb, nucleo, fuente, ahora=None, forzar=False) -> dict:
    ahora = pd.Timestamp(ahora or pd.Timestamp.now(tz="America/Lima").tz_localize(None)).floor("min")
    d = _leer()
    ult = pd.Timestamp(d["ultimo"]) if d.get("ultimo") else None
    if not forzar and ult is not None and ahora - ult < pd.Timedelta(hours=CADA_H):
        return {"estado": "al día", "ultimo": str(ult)}
    t0 = time.time(); res = {}
    vig = d.get("vigente", {})
    for L in spb.CFG["modelos"]:
        r = {}
        for nombre, fn in (("phi", ajustar_phi), ("r_c", ajustar_rc)):
            try:
                r[nombre] = fn(spb, nucleo, fuente, L, ahora)
            except Exception as e:
                r[nombre] = {"estado": f"error {type(e).__name__}: {e}"[:200]}
        res[L] = r
        vig[L] = {"r_c": float(spb.CFG["r_c_por_linea"][L]), "campana": (r.get("phi") or {}).get("campana")}
    hist = (d.get("historial") or [])[-60:]
    hist.append({"t": str(ahora), "res": res})
    _escribir({"ultimo": str(ahora), "vigente": vig, "ultimo_resultado": res, "segundos": round(time.time() - t0), "historial": hist})
    return res