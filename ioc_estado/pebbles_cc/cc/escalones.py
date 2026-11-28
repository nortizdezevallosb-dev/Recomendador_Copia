import numpy as np
import pandas as pd
LINEAS = [("SAG1", "r1", "zv1", "t1", "w1"), ("SAG2", "r2", "zv2", "t2", "w2")]
DEF = dict(min_dret=300, fresca_min=2000, max_dfresca=300, sep_min=45, fresca_previa_h=6,
           n_min=25, ventana_dias=90, inicio={"SAG1": None, "SAG2": None}, n_boot=500)
def _p(cfg):
    p = dict(DEF); p.update(cfg.get("escalones") or {})
    p["pre"], p["post"] = cfg["eventos"]["pre"], cfg["eventos"]["post"]
    return p
def _en(R, idx, off_min):
    v = R.reindex(idx + pd.Timedelta(minutes=off_min), method="nearest", tolerance=pd.Timedelta(minutes=3))
    v.index = idx
    return v
def detectar(df, cfg):
    p = _p(cfg)
    cols = [c for c in ["r1", "r2", "zv1", "zv2", "t1", "t2", "w1", "w2", "p1", "p2"] if c in df]
    X = df[cols].astype(float)
    (a0, a1), (b0, b1) = p["pre"], p["post"]
    pre = _en(X.rolling(f"{a1 - a0}min").mean(), X.index, a1)
    post = _en(X.rolling(f"{b1 - b0}min").mean(), X.index, b1)
    fmin = {t: X[t].rolling(f"{int(p['fresca_previa_h'] * 60)}min").min() for t in ("t1", "t2") if t in X}
    filas = []
    for L, rr, zv, tt, ww in LINEAS:
        if rr not in X or zv not in X:
            continue
        d = (post[rr] - pre[rr]).dropna()
        cand = d[d.abs() > p["min_dret"]]
        if cand.empty:
            continue
        grp = (cand.index.to_series().diff() > pd.Timedelta(minutes=30)).cumsum()
        tt_ = pd.DatetimeIndex(cand.abs().groupby(grp).idxmax().values).tz_localize("UTC").tz_convert(X.index.tz) \
            if X.index.tz is not None else pd.DatetimeIndex(cand.abs().groupby(grp).idxmax().values)
        for i, t in enumerate(tt_):
            aisl = (i == 0 or t - tt_[i - 1] >= pd.Timedelta(minutes=p["sep_min"])) and \
                   (i + 1 == len(tt_) or tt_[i + 1] - t >= pd.Timedelta(minutes=b1))
            a, b = pre.loc[t], post.loc[t]
            filas.append(dict(L=L, t=t, tipo="sube" if b[rr] > a[rr] else "baja", d_ret=b[rr] - a[rr], d_zv=b[zv] - a[zv],
                              d_fresca=b[tt] - a[tt], fresca_pre=a[tt], fresca_post=b[tt],
                              fresca_min_previa=float(fmin[tt].loc[t]) if tt in fmin else np.nan,
                              d_peso=b.get(ww, np.nan) - a.get(ww, np.nan),
                              p1_on=np.nanmax([a.get("p1", np.nan), b.get("p1", np.nan)]),
                              p2_on=np.nanmax([a.get("p2", np.nan), b.get("p2", np.nan)]), aislado=aisl))
    E = pd.DataFrame(filas)
    if E.empty:
        return E
    E["r"] = E.d_zv / E.d_ret
    kw = cfg["eventos"]["en_carga_kw"]
    E["cr"] = np.where((E.p1_on > kw) & (E.p2_on > kw), "AMBAS", np.where(E.p1_on > kw, "CR001", np.where(E.p2_on > kw, "CR002", "?")))
    ok = E.aislado & (E.cr != "?")
    ok &= E[["fresca_pre", "fresca_post"]].min(axis=1) > p["fresca_min"]
    ok &= E.fresca_min_previa > p["fresca_min"] * 0.5
    ok &= E.d_fresca.abs() < p["max_dfresca"]
    ok &= E.r.between(-0.5, 1.2)
    E["valido"] = ok
    return E.sort_values("t").reset_index(drop=True)
def _boot(x, n, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return float(np.median(x)) if len(x) else np.nan, [np.nan, np.nan]
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return float(np.median(x)), [float(np.percentile(b, 5)), float(np.percentile(b, 95))]
def calibrar(E, cfg, df=None, ahora=None):
    from .setting import cortes_linea
    p = _p(cfg); tz = cfg["zona_horaria"]
    ahora = ahora or (E.t.max() if len(E) else pd.Timestamp.now(tz=tz))
    V = E[E.valido & np.isfinite(E.get("f13_mezcla", np.nan))].copy() if len(E) else E
    out = {"metodo": "escalones parciales del retorno por línea", "n_min": p["n_min"], "lineas": {}, "mensual": []}
    if V.empty:
        return out
    fl = np.where(V.L == "SAG1", V.get("f_SAG1", V.f13_mezcla), V.get("f_SAG2", V.f13_mezcla)) if "f_SAG1" in V else V.f13_mezcla
    V["f_linea"] = fl
    V["k"] = V.r / V.f_linea
    for L, *_ in LINEAS:
        ini = ahora - pd.Timedelta(days=p["ventana_dias"])
        i0 = (p.get("inicio") or {}).get(L)
        if i0:
            ini = max(ini, pd.Timestamp(i0, tz=tz))
        S = V[(V.L == L) & (V.t >= ini)]
        k, ic = _boot(S.k, p["n_boot"]); r, _ = _boot(S.r, 50)
        out["lineas"][L] = dict(desde=str(ini)[:10], n=int(len(S)), k=k, ic90=ic, r=r,
                                css=float(S.css_evento.median()) if len(S) else None,
                                f_corte=float(S.f_linea.median()) if len(S) else None,
                                corte_mm=[m for m, _ in cortes_linea(cfg, L, ahora)],
                                retorno_medio_th=float(df.loc[ini:, "r1" if L == "SAG1" else "r2"].mean()) if df is not None else None,
                                estado="vigente" if len(S) >= p["n_min"] else f"acumulando ({len(S)}/{p['n_min']})")
    M = V.assign(mes=V.t.dt.strftime("%Y-%m")).groupby(["L", "mes"])
    out["mensual"] = [dict(L=L, mes=m, n=int(len(g)), r=float(g.r.median()), k=float(g.k.median())) for (L, m), g in M]
    return out
def aplicar(S, RS):
    S = dict(S); lin = RS.get("lineas", {})
    for L in ("SAG1", "SAG2"):
        d = lin.get(L) or {}
        if d.get("estado") == "vigente" and np.isfinite(d.get("k", np.nan)):
            S[f"k_{L}_paradas"] = S.get(f"k_{L}")
            S[f"k_{L}"] = dict(k=d["k"], ic90=d["ic90"], n=d["n"], origen=f"escalones desde {d['desde']}")
    v = [lin.get(L) or {} for L in ("SAG1", "SAG2")]
    if all(x.get("estado") == "vigente" for x in v):
        w = np.array([x.get("retorno_medio_th") or np.nan for x in v], float)
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
        S["k_total_paradas"] = S.get("k_total")
        S["k_total"] = dict(k=float(np.dot(w, [x["k"] for x in v]) / w.sum()), n=int(sum(x["n"] for x in v)),
                            origen="escalones por línea, ponderado por retorno")
    return S