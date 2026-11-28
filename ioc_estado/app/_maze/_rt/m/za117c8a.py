from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/sens_modelos.py'
import json
import threading
import time
from pathlib import Path
_T = {"th": None}
PASOS = (("rpm+", "rpm", 0.25), ("rpm-", "rpm", -0.25), ("peso+", "peso", 20.0), ("peso-", "peso", -20.0))
HORIZ = (("p60", "1 h"), ("p120", "2 h"))
VARS = ("axb", "bwi", "sec")
def lanzar(PS, DIR, C, LOCK, cada_min=60):
    f = Path(DIR) / "sens_modelos.json"
    th = _T["th"]
    if th is not None and th.is_alive():
        return
    if f.exists() and time.time() - f.stat().st_mtime < cada_min * 60:
        return
    if "ce" not in PS or "peb" not in PS or not C.get("json"):
        return
    _T["th"] = threading.Thread(target=_correr, args=(PS, DIR, C, LOCK, f), daemon=True, name="sens_modelos")
    _T["th"].start()
def _mineral(J, L):
    filas = {x.get("k"): x for x in ((((J or {}).get("lineas") or {}).get(L) or {}).get("mineral") or {}).get("filas", [])}
    out = {}
    for h, _ in (("ahora", ""),) + HORIZ:
        out[h] = {k: filas[k].get(h) for k in VARS if k in filas and filas[k].get(h) is not None}
    fi = filas.get("fino") or {}
    for h, _ in HORIZ:
        if fi.get(h) is not None and fi.get("ahora") is not None and h in out:
            out[h]["d_fino"] = float(fi[h]) - float(fi["ahora"])
    return out
def _correr(PS, DIR, C, LOCK, f):
    import simulador
    out = {"t": time.strftime("%Y-%m-%d %H:%M"), "pasos": {k: d for k, _, d in PASOS}}
    try:
        if "sim" not in PS:
            PS["sim"] = simulador.Simulador(PS, DIR)
        J = C["json"]
        for L in ("SAG1", "SAG2"):
            try:
                def s(esc):
                    with LOCK:
                        r = PS["sim"].simular(L, dict(esc), J, PS.get("ch"))
                    if r.get("error"):
                        raise ValueError(r["error"])
                    e = r["escenario"]
                    return {"tph": float(e["tph_sost"]), "ce": float(e["ce"]), "peb": float(e["peb"]),
                            "pot": float(e["pot_kw"])}, r["entrada"]["base"]
                def bloque(extra):
                    b, x = s(extra)
                    o = {"base": b}
                    for k, v, d in PASOS:
                        y, _ = s({**extra, v: float(x[v]) + d})
                        o[k] = {q: round(y[q] - b[q], 3) for q in y}
                    return o
                M = _mineral(J, L)
                o = bloque({})
                xb = s({})[1]
                o["mineral"] = {h: M[h].get("axb") for h in M}
                o["finos"] = {"ahora": xb.get("finos"), **{h: (round(float(xb["finos"]) + M[h]["d_fino"], 1) if xb.get("finos") is not None
                                                             and M.get(h, {}).get("d_fino") is not None else None) for h, _ in HORIZ}}
                o["esc"] = {}
                for h, _ in HORIZ:
                    if M.get(h, {}).get("axb") is not None:
                        try:
                            esc = {k: v for k, v in M[h].items() if k != "d_fino"}
                            if o["finos"].get(h) is not None:
                                esc["finos"] = o["finos"][h]
                            o["esc"][h] = bloque(esc)
                        except Exception as e:
                            o["esc"][h] = {"error": f"{type(e).__name__}: {e}"[:120]}
                out[L] = o
            except Exception as e:
                out[L] = {"error": f"{type(e).__name__}: {e}"[:200]}
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    json.dump(out, open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)