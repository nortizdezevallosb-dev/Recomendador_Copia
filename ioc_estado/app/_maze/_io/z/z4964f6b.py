from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/peb_variables.py'
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
GRUPOS = [
    ("tph", "TPH alimentación", ["TPH"], "t/h", 0),
    ("rpm", "Velocidad", ["RPM"], "rpm", 2),
    ("peso", "Peso", ["Peso"], "t", 0),
    ("agua", "Agua de alimentación", ["Agua"], "m³/h", 0),
    ("imp", "Impactos (acústica)", ["Impactos"], "", 1),
    ("gran", "Granulometría (P80 · −1\")", ["P80", "Finos"], "mm · %", 1),
    ("dur", "Dureza (Axb · BWI)", ["Axb_al", "BWI_al"], "", 1),
    ("min", "Mineralogía (Cu, CuS, Cpy, Cc, CaO, Mont, Py)", ["Cu_al", "CuS_al", "CuCN_al", "Cpy_al", "Cc_al", "Cao_al", "Mont_al", "Py_al"], "", 2),
    ("pila", "Stockpile (nivel · edad)", ["nivel_pila", "edad_pila", "deficit"], "% · min", 0),
    ("fdr", "Feeders (extracción y posición)", None, "%", 0),
    ("aguazv", "Agua ZV / trommel", ["ZV_Agua", "Trommel_Agua"], "m³/h", 0),
]
def _pred(L, cr, c7, s, fin, over, spb, nucleo, nfut):
    fut = pd.date_range(fin + pd.Timedelta("1min"), periods=nfut, freq="1min")
    F = pd.DataFrame({k: s.get(k, np.nan) for k in cr.columns}, index=fut)
    for k, v in over.items():
        if k in F and pd.notna(v):
            F[k] = v
    if "ZV" in F:
        F["ZV"] = np.nan
    if "recarga_kg" in F:
        F["recarga_kg"] = 0.0
    C = pd.concat([cr, F[cr.columns]])
    C7 = pd.concat([c7, pd.DataFrame({"recarga_kg": 0.0, "TPH": float(F["TPH"].iloc[0])}, index=fut)])
    o = nucleo.Motor(L, spb.CFG, spb.DIR_ESTADO).puntuar(C, crudo7=C7)
    return float(o["ESPERADO_TH"].iloc[-30:].mean())
def calcular(spb, nucleo, f, lineas=("SAG1", "SAG2"), nfut=240):
    out = {"ts": f"{pd.Timestamp.now(tz='America/Lima'):%Y-%m-%d %H:%M}", "lineas": {},
           "nota": "aporte = pebbles esperados con la variable donde está ahora − con la variable en su valor típico de 24 h"}
    for L in lineas:
        t0 = time.time()
        fin = pd.Timestamp.now(tz="America/Lima").tz_localize(None).floor("min") - pd.Timedelta("8min")
        ini = fin - pd.Timedelta(minutes=spb.CFG["ventana_min"])
        cr = f.leer(L, ini, fin)
        c7 = spb._leer7(f, L, ini, fin)
        s = cr.tail(15).median(numeric_only=True)
        H = f.leer(L, fin - pd.Timedelta("24h"), fin)
        ref = H[H["TPH"] > 2000].median(numeric_only=True) if "TPH" in H else H.median(numeric_only=True)
        base = _pred(L, cr, c7, s, fin, {}, spb, nucleo, nfut)
        filas = []
        for k, nom, cols, un, d in GRUPOS:
            if cols is None:
                cols = [c for c in cr.columns if c.startswith("feeder") or c.startswith("runstop")]
            cols = [c for c in cols if c in cr.columns]
            if not cols:
                continue
            try:
                v = _pred(L, cr, c7, s, fin, {c: ref.get(c, np.nan) for c in cols}, spb, nucleo, nfut)
            except Exception:
                continue
            vis = [c for c in cols if not c.startswith("runstop")][:3]
            filas.append({"k": k, "n": nom, "u": un, "d": d,
                          "ahora": [None if pd.isna(s.get(c)) else round(float(s.get(c)), 3) for c in vis],
                          "tipico": [None if pd.isna(ref.get(c)) else round(float(ref.get(c)), 3) for c in vis],
                          "cols": vis, "aporte_th": round(base - v, 1)})
        filas.sort(key=lambda r: -abs(r["aporte_th"]))
        out["lineas"][L] = {"esperado_th": round(base, 1), "variables": filas, "seg": round(time.time() - t0, 1),
                            "real_th": None if pd.isna(s.get("ZV")) else round(float(s.get("ZV")), 1)}
    return out
def guardar(spb, nucleo, f, ruta: Path):
    J = calcular(spb, nucleo, f)
    tmp = Path(str(ruta) + ".tmp")
    tmp.write_text(json.dumps(J, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ruta)
    return J