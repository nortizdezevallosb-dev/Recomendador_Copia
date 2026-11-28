import numpy as np
import pandas as pd
F13 = dict(P80_16=21.6, b=1.35, m=0.98, origen="literatura")
def f13_literatura(css):
    return np.clip(1 - 0.8 * (12.7 / (1.35 * np.asarray(css, float))) ** 0.98, 0, 1)
F13_CR = {}
def f13(css, cr=None):
    p = F13_CR.get(cr, F13) if cr else F13
    p80 = np.maximum(p["P80_16"] + p["b"] * (np.asarray(css, float) - 16), 12.7)
    return np.clip(1 - 0.8 * (12.7 / p80) ** p["m"], 0, 1)
def cortes_linea(cfg, L, t):
    tz = cfg.get("zona_horaria", "America/Lima")
    t = pd.Timestamp(t); t = t.tz_localize(tz) if t.tzinfo is None else t
    tab = sorted((cfg.get("zaranda") or {}).get(L) or [], key=lambda x: str(x["desde"]))
    vig = [x for x in tab if pd.Timestamp(x["desde"], tz=tz) <= t]
    if not vig:
        return [(12.7, 1.0)]
    x = vig[-1]
    mez = x.get("mezcla") or {x.get("mm", 12.7): 1.0}
    return [(float(m), float(w)) for m, w in mez.items()]
def f_corte(css, cr=None, cortes=((12.7, 1.0),)):
    p = F13_CR.get(cr, F13) if cr else F13
    p80 = np.maximum(p["P80_16"] + p["b"] * (np.asarray(css, float) - 16), 12.7)
    return sum(w * np.clip(1 - 0.8 * (mm / p80) ** p["m"], 0, 1) for mm, w in cortes)
def calibrar_f13(P80_16, b, m, origen="cámara retorno 3220AI235", cr=None):
    d = dict(P80_16=float(P80_16), b=float(b), m=float(m), origen=origen)
    if cr:
        F13_CR[cr] = d
    else:
        F13.update(d)
    return d
def asignar(E, cfg):
    from . import plomadas
    P = plomadas.todas(cfg)
    vig = cfg["setting"].get("vigencia_h", 24)
    P0 = cfg["setting"]["P0_kw"]
    idx = pd.DatetimeIndex(E.t)
    E = E.copy()
    E["css1"] = plomadas.css_vigente(P, idx, 1, vig).values
    E["css2"] = plomadas.css_vigente(P, idx, 2, vig).values
    w1 = (E.p1_on - P0).clip(lower=0); w2 = (E.p2_on - P0).clip(lower=0)
    W = (w1 + w2).replace(0, np.nan)
    fm = np.where(E.cr == "CR001", f13(E.css1, 1), np.where(E.cr == "CR002", f13(E.css2, 2),
                  (w1 * f13(E.css1, 1) + w2 * f13(E.css2, 2)) / W))
    E["f13_mezcla"] = fm
    for L in ("SAG1", "SAG2"):
        f = []
        for t, c1, c2, cr, a1, a2 in zip(E.t, E.css1, E.css2, E.cr, w1, w2):
            ct = cortes_linea(cfg, L, t)
            f1, f2 = f_corte(c1, 1, ct), f_corte(c2, 2, ct)
            f.append(float(f1 if cr == "CR001" else f2 if cr == "CR002" else ((a1 * f1 + a2 * f2) / (a1 + a2) if (a1 + a2) > 0 else np.nan)))
        E[f"f_{L}"] = f
    E["f_total"] = 0.5 * (E.f_SAG1 + E.f_SAG2)
    E["css_evento"] = np.where(E.cr == "CR001", E.css1, np.where(E.cr == "CR002", E.css2,
                               (w1 * E.css1 + w2 * E.css2) / W))
    return E, P
def _periodo(t, cfg):
    for p in cfg["periodos"]:
        a = pd.Timestamp(p["desde"], tz=cfg["zona_horaria"])
        b = pd.Timestamp(p["hasta"], tz=cfg["zona_horaria"]) if p["hasta"] else pd.Timestamp("2100-01-01", tz=cfg["zona_horaria"])
        if a <= t < b:
            return p["nombre"]
    return "otro"
def ajustar(E, cfg, n_boot=500, seed=0):
    V = E[E.valido & np.isfinite(E.f13_mezcla) & (E.cr != "?")].copy()
    V["periodo"] = [_periodo(t, cfg) for t in V.t]
    rng = np.random.default_rng(seed)
    out = {"n": int(len(V))}
    for nombre, col, filt in [("total", "r", V.r.between(-0.5, 1.2)),
                              ("SAG1", "r_SAG1", (V.d_r1.abs() > 150) & V.r_SAG1.between(-0.5, 1.2)),
                              ("SAG2", "r_SAG2", (V.d_r2.abs() > 150) & V.r_SAG2.between(-0.5, 1.2))]:
        fc = {"total": "f_total", "SAG1": "f_SAG1", "SAG2": "f_SAG2"}[nombre] if "f_total" in V else "f13_mezcla"
        x = (V.loc[filt, col] / V.loc[filt, fc]).replace([np.inf, -np.inf], np.nan).dropna()
        b = [np.median(rng.choice(x.values, len(x))) for _ in range(n_boot)]
        out[f"k_{nombre}"] = dict(k=float(np.median(x)), ic90=[float(np.percentile(b, 5)), float(np.percentile(b, 95))], n=int(len(x)))
    U = V[V.cr.isin(["CR001", "CR002"]) & V.css_evento.notna()].copy()
    U["bin"] = pd.cut(U.css_evento, cfg["setting"]["bins"])
    out["por_css"] = [dict(rango=str(k), css=float(v.css_evento.median()), r=float(v.r.median()), n=int(len(v)))
                      for k, v in U.groupby("bin", observed=True) if len(v) >= 5]
    D = pd.get_dummies(U.periodo, drop_first=False).astype(float)
    A = np.column_stack([U.css_evento.values, D.values]); y = U.r.values
    beta = np.linalg.lstsq(A, y, rcond=None)[0][0]
    bb = []
    for _ in range(n_boot):
        s = rng.integers(0, len(y), len(y)); bb.append(np.linalg.lstsq(A[s], y[s], rcond=None)[0][0])
    out["pendiente_medida_por_mm"] = dict(valor=float(beta), ic90=[float(np.percentile(bb, 5)), float(np.percentile(bb, 95))], n=int(len(y)))
    kt = out["k_total"]["k"]
    out["pendiente_fisica_por_mm_a_16"] = float(kt * (f13(16.5) - f13(15.5)))
    out["por_periodo"] = V.groupby("periodo").r.agg(["median", "size"]).rename(columns={"median": "r", "size": "n"}).reset_index().to_dict("records")
    out["por_chancadora"] = V.groupby("cr").r.agg(["median", "size"]).rename(columns={"median": "r", "size": "n"}).reset_index().to_dict("records")
    return out, V