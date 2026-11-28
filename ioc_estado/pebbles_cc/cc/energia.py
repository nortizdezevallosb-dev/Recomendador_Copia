import numpy as np
import pandas as pd
P_MIN, HOP_MIN = 750, 55
def horas(df, P, cfg, camaras=None, axb=None):
    from .plomadas import css_vigente
    kw, kp, P0 = cfg["eventos"]["en_carga_kw"], cfg["eventos"].get("parada_kw", 200), cfg["setting"]["P0_kw"]; out = []
    for cr, me, ot, sp in [(1, "p1", "p2", "sp1"), (2, "p2", "p1", "sp2")]:
        cs = css_vigente(P, df.index, cr, cfg["setting"]["vigencia_h"])
        m = (df[me] > kw) & ~(df[ot] >= kp) & cs.notna() & (df.ret_T > 300)
        d = pd.DataFrame({"P": df[me], "Q": df.ret_T, "css": cs, "hop": df.hop, "SP": df[sp].ffill(limit=720) if sp in df else np.nan})[m]
        if camaras is not None:
            d = d.join(camaras)
        h = d.resample("1h").median(); h["n"] = d.P.resample("1h").count(); h = h[h.n >= 25]; h["cr"] = cr; out.append(h)
    H = pd.concat(out).sort_index(); H["E"] = (H.P - P0) / H.Q
    if axb is not None:
        H["axb"] = axb.reindex(H.index.floor("h")).values
    H = H[(H.E > 0.2) & (H.E < 1.6)]
    H["boca_llena"] = (H.P > P_MIN) & (H.hop > HOP_MIN)
    return H
def _ols(d, cols, nb=300, fe=True):
    D = pd.get_dummies(d.index.strftime("%Y-%m"), drop_first=True).astype(float).values if fe else np.empty((len(d), 0))
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols] + [D]); y = np.log(d.E.values)
    b = np.linalg.lstsq(X, y, rcond=None)[0]; days = d.index.floor("D"); ud = np.unique(days); rng = np.random.default_rng(0); B = []
    for _ in range(nb):
        pk = rng.choice(ud, len(ud)); ix = np.concatenate([np.where(days == u)[0] for u in pk])
        B.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
    B = np.array(B); res = y - X @ b
    return {c: dict(valor=float(b[i]), ic90=np.percentile(B[:, i], [5, 95]).tolist()) for i, c in enumerate(["cte"] + cols)}, res
def ajustar(H, desde="2026-05-01", ventana_viva="24h", P0=115):
    d = H[H.boca_llena & (H.index >= desde)].copy()
    if len(d) < 80:
        d = H[H.boca_llena].copy()
    d["lncss"] = np.log(d.css / 16); d["CR002"] = (d.cr == 2).astype(float)
    base, _ = _ols(d, ["lncss"])
    n = float(-base["lncss"]["valor"])
    e16 = d.E * (d.css / 16) ** n; E16 = float(e16.median()); res = np.log(e16 / E16).values
    pruebas = {"CR002 vs CR001": _ols(d, ["lncss", "CR002"])[0]["CR002"]}
    if "fP80" in d and d.fP80.notna().sum() > 100:
        dd = d.dropna(subset=["fP80"]).copy(); dd["ln_fP80"] = np.log(dd.fP80 / dd.fP80.median())
        pruebas["P80 alimentación (cámara 3220AI095)"] = _ols(dd, ["lncss", "ln_fP80"])[0]["ln_fP80"]
    if "axb" in d and d.axb.notna().sum() > 100:
        dd = d.dropna(subset=["axb"]).copy(); dd["axb_10"] = (dd.axb - 50) / 10
        pruebas["Axb (por 10 unidades)"] = _ols(dd, ["lncss", "axb_10"])[0]["axb_10"]
    d["E16h"] = d.E * (d.css / 16) ** n
    viva = d.E16h.rolling(ventana_viva, closed="left", min_periods=3).median()
    cap_fijo = (d.P - P0) / (E16 * (d.css / 16) ** (-n)); cap_vivo = (d.P - P0) / (viva * (d.css / 16) ** (-n))
    ef, ev = (cap_fijo - d.Q) / d.Q, ((cap_vivo - d.Q) / d.Q)[viva.notna()]
    d["cap_fijo"], d["cap_vivo"] = cap_fijo, cap_vivo
    return dict(E16=E16, n=n, ic_n=[-x for x in base["lncss"]["ic90"][::-1]], horas=int(len(d)), desde=str(d.index.min()),
                E16_p25=float(e16.quantile(.25)), E16_p75=float(e16.quantile(.75)),
                resid_sd=float(res.std()), pruebas=pruebas,
                cap_error_fijo=dict(mae=float(ef.abs().mean()), sesgo=float(ef.mean())),
                cap_error_vivo=dict(mae=float(ev.abs().mean()), sesgo=float(ev.mean()), ventana=ventana_viva),
                E16_vivo_actual=float(d.E16h.iloc[-24:].median())), d
def ajustar_por_chancadora(H, P0, min_h=80):
    RE, DE = ajustar(H, P0=P0); por = {}
    for cr in (1, 2):
        h = H[H.cr == cr]
        if (h.boca_llena & (h.index >= "2026-05-01")).sum() >= min_h:
            r, _ = ajustar(h, P0=P0); r["origen"] = "propio"
        else:
            r = dict(RE); r["origen"] = "conjunto (pocas horas)"
        por[f"CR00{cr}"] = {k: r[k] for k in ["E16", "n", "ic_n", "horas", "E16_p25", "E16_p75", "cap_error_fijo", "cap_error_vivo", "origen"]}
    RE["por_chancadora"] = por
    return RE, DE