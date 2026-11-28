import glob, os, re, zipfile
import numpy as np
import pandas as pd
_HDR = re.compile(r"\[(\d{1,2}/\d{2}/\d{2}), (\d{1,2}:\d{2}:\d{2}) ([ap])\. ?m\.\] ([^:]+): (.*)", re.S)
def _texto(ruta):
    if ruta.lower().endswith(".zip"):
        with zipfile.ZipFile(ruta) as z:
            n = [x for x in z.namelist() if x.endswith(".txt")][0]
            return z.read(n).decode("utf-8", "ignore")
    return open(ruta, encoding="utf-8", errors="ignore").read()
def leer_whatsapp(ruta):
    txt = _texto(ruta).replace("‎", "").replace(" ", " ").replace("\xa0", " ")
    filas = []
    for m in re.split(r"\n(?=\[\d{1,2}/\d{2}/\d{2}, )", txt):
        h = _HDR.match(m)
        if not h or "etting" not in h.group(5):
            continue
        hh, mm, ss = map(int, h.group(2).split(":"))
        hh = hh % 12 + (12 if h.group(3) == "p" else 0)
        t = pd.to_datetime(h.group(1), format="%d/%m/%y") + pd.Timedelta(hours=hh, minutes=mm, seconds=ss)
        b = h.group(5); hall = []
        hall += re.findall(r"CR\s*-?\s*0*([12])\*?[^\n]*\n[^\n]*?[Ss]etting\s*[:=]?\s*(\d+[.,]?\d*)", b)
        hall += re.findall(r"CR\s*0*([12])\s*:\s*(\d+[.,]?\d*)\s*mm", b)
        if not hall and re.search(r"se verific", b, re.I):
            cr = re.search(r"pebbles\s*0?([12])", b); v = re.search(r"(\d{2}[.,]\d)\s*mm", b)
            if cr and v:
                hall.append((cr.group(1), v.group(1)))
        for cr, v in hall:
            x = float(v.replace(",", "."))
            if 8 <= x <= 35:
                filas.append((t, int(cr), x, "whatsapp"))
    return pd.DataFrame(filas, columns=["ts", "cr", "css", "fuente"])
def leer_manual(cfg):
    s = cfg["setting"]
    c = pd.read_csv(os.path.join(cfg["_raiz"], s["archivo_css"]))
    hA, hB = s["turno_A"]
    ts = pd.to_datetime(c["fecha"].astype(str) + " " + np.where(c["turno"].astype(str).str.upper().str.startswith("A"), hA, hB))
    return pd.concat([pd.DataFrame({"ts": ts, "cr": cr, "css": c[col], "fuente": "manual"}).dropna(subset=["css"])
                      for cr, col in [(1, "CSS1"), (2, "CSS2")]])
def todas(cfg):
    partes = [leer_manual(cfg)]
    carpeta = os.path.join(cfg["_raiz"], cfg["setting"]["carpeta_whatsapp"])
    for f in sorted(glob.glob(os.path.join(carpeta, "*.zip")) + glob.glob(os.path.join(carpeta, "*.txt"))):
        partes.append(leer_whatsapp(f))
    for f in sorted(glob.glob(os.path.join(carpeta, "*.csv"))):
        d = pd.read_csv(f)
        if "css" not in d:
            continue
        d["fuente"] = "whatsapp"; partes.append(d[["ts", "cr", "css", "fuente"]])
    fi = os.path.join(cfg["_raiz"], "entrada", "plomadas_ioc.csv")
    if os.path.exists(fi):
        d = pd.read_csv(fi, header=0, names=["ts", "cr", "css", "hora_dada", "ingreso", "turno"], dtype={"turno": str})
        d = d[pd.to_numeric(d.css, errors="coerce").between(8, 35)]
        if len(d):
            d["fuente"] = "ioc"; d["ts"] = pd.to_datetime(d["ts"])
            partes.append(d[["ts", "cr", "css", "fuente"] + [c for c in ("hora_dada", "turno") if c in d]])
    P = pd.concat(partes, ignore_index=True)
    P["ts"] = pd.to_datetime(P["ts"]).dt.tz_localize(cfg["zona_horaria"], ambiguous="NaT", nonexistent="NaT")
    P = P.dropna(subset=["ts"]).sort_values(["ts", "fuente"]).drop_duplicates(["ts", "cr"], keep="last")
    return P.reset_index(drop=True)
def css_vigente(P, idx, cr, vigencia_h):
    s = P[P.cr == cr].set_index("ts")["css"].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.empty:
        return pd.Series(np.nan, index=idx)
    pos = s.index.searchsorted(idx, side="right") - 1
    ok = pos >= 0
    val = np.where(ok, s.values[np.clip(pos, 0, None)], np.nan)
    edad = np.where(ok, (idx - s.index[np.clip(pos, 0, None)]).total_seconds() / 3600, np.inf)
    return pd.Series(np.where(edad <= vigencia_h, val, np.nan), index=idx)
_CRX = r"(?:(?:3220[- ]?)?CRC?[- ]?0*([12])\b|pebbles?\s*0*([12])\b)"
_SPL = r"(?=(?:(?:3220[- ]?)?CRC?[- ]?0*[12]\b|pebbles?\s*0*[12]\b))"
_ALT = r"altura[^\d\n]{0,60}?(\d{3})(?:[.,]\d+)?\s*mm"
def leer_altura_whatsapp(ruta, cr_defecto=None):
    txt = _texto(ruta).replace("\u200e", "").replace("\u202f", " ").replace("\xa0", " ")
    filas = []
    for m in re.split(r"\n(?=\[\d{1,2}/\d{2}/\d{2}, )", txt):
        h = _HDR.match(m)
        if not h or not re.search(r"altura", h.group(5), re.I) or re.search(r"m[ií]nima", h.group(5), re.I):
            continue
        hh, mm, ss = map(int, h.group(2).split(":")); hh = hh % 12 + (12 if h.group(3) == "p" else 0)
        t = pd.to_datetime(h.group(1), format="%d/%m/%y") + pd.Timedelta(hours=hh, minutes=mm, seconds=ss)
        hit = False
        for p in re.split(_SPL, h.group(5), flags=re.I):
            c = re.match(_CRX, p, re.I); a = re.search(_ALT, p, re.I)
            if c and a:
                filas.append((t, int(c.group(1) or c.group(2)), float(a.group(1)))); hit = True
        if not hit and cr_defecto:
            a = re.search(_ALT, h.group(5), re.I)
            if a:
                filas.append((t, cr_defecto, float(a.group(1))))
    d = pd.DataFrame(filas, columns=["ts", "cr", "H_mm"])
    return d[d.H_mm.between(200, 560)].drop_duplicates(["ts", "cr"])
def alturas_whatsapp(cfg):
    carpeta = os.path.join(cfg["_raiz"], cfg["setting"]["carpeta_whatsapp"]); partes = []
    for f in sorted(glob.glob(os.path.join(carpeta, "*.zip")) + glob.glob(os.path.join(carpeta, "*.txt"))):
        partes.append(leer_altura_whatsapp(f, 2 if re.search(r"pebles?\s*2|comm", os.path.basename(f), re.I) else None))
    for f in sorted(glob.glob(os.path.join(carpeta, "*.csv"))):
        d = pd.read_csv(f)
        if "H_mm" in d:
            partes.append(d[["ts", "cr", "H_mm"]])
    if not partes:
        return pd.DataFrame(columns=["ts", "cr", "H_mm"])
    A = pd.concat(partes, ignore_index=True); A["ts"] = pd.to_datetime(A.ts).dt.tz_localize(cfg["zona_horaria"], ambiguous="NaT", nonexistent="NaT")
    return A.dropna(subset=["ts"]).drop_duplicates(["ts", "cr"]).sort_values("ts").reset_index(drop=True)