import numpy as np
import pandas as pd
COLS = ["gen_T", "zv1", "zv2", "ret_T", "r1", "r2", "t1", "t2", "w1", "w2", "p1", "p2"]
def _estado(s, on, off):
    e = pd.Series(np.where(s > on, 1.0, np.where(s < off, 0.0, np.nan)), index=s.index)
    return e.ffill()
def detectar(df, cfg):
    p = cfg["eventos"]
    cols = [c for c in COLS if c in df]
    est = _estado(df["ret_T"], p["on_th"], p["off_th"])
    cambio = est.diff().fillna(0) != 0
    tt = est.index[cambio.values]
    sep = pd.Timedelta(minutes=p["sep_min"])
    fin_post = pd.Timedelta(minutes=p["post"][1])
    filas = []
    for i, t in enumerate(tt):
        if i > 0 and t - tt[i - 1] < sep:
            continue
        if i + 1 < len(tt) and tt[i + 1] - t < fin_post:
            continue
        a = df.loc[t + pd.Timedelta(minutes=p["pre"][0]): t + pd.Timedelta(minutes=p["pre"][1]), cols].mean()
        b = df.loc[t + pd.Timedelta(minutes=p["post"][0]): t + fin_post, cols].mean()
        tipo = "parada" if est.loc[t] == 0 else "arranque"
        mitad = (a["ret_T"] + b["ret_T"]) / 2
        w = df.loc[t - pd.Timedelta(minutes=20): t + pd.Timedelta(minutes=10), "ret_T"]
        cruce = w[(w < mitad)] if tipo == "parada" else w[(w > mitad)]
        t_mid = cruce.index[0] if len(cruce) else t
        on = a if tipo == "parada" else b
        c1, c2 = on.get("p1", np.nan) > p["en_carga_kw"], on.get("p2", np.nan) > p["en_carga_kw"]
        cr = "AMBAS" if (c1 and c2) else ("CR001" if c1 else ("CR002" if c2 else "?"))
        filas.append(dict(t=t, t_mid=t_mid, tipo=tipo, cr=cr, ret_on=on["ret_T"], p1_on=on.get("p1", np.nan), p2_on=on.get("p2", np.nan),
                          t1_pre=a["t1"], t2_pre=a["t2"], t1_post=b["t1"], t2_post=b["t2"],
                          **{f"d_{k}": v for k, v in (b - a).to_dict().items()}))
    E = pd.DataFrame(filas)
    if E.empty:
        return E
    E["r"] = E.d_gen_T / E.d_ret_T
    E["r_SAG1"] = E.d_zv1 / E.d_r1
    E["r_SAG2"] = E.d_zv2 / E.d_r2
    ok = (E.d_ret_T.abs() > p["min_dret"])
    ok &= E[["t1_pre", "t2_pre", "t1_post", "t2_post"]].min(axis=1) > p["fresca_min"]
    ok &= (E.d_t1.abs() < p["max_dfresca"]) & (E.d_t2.abs() < p["max_dfresca"])
    ok &= E.r.between(-0.5, 1.2)
    E["valido"] = ok
    return E
def _boot_mediana(x, n, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 5:
        return (np.nan, np.nan, np.nan, len(x))
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, (n, len(x))), axis=1)
    return (float(np.median(x)), float(np.percentile(b, 5)), float(np.percentile(b, 95)), len(x))
def resumen(E, cfg):
    n = cfg["eventos"]["n_boot"]
    V = E[E.valido]
    s1 = V[(V.d_r1.abs() > 150) & V.r_SAG1.between(-0.5, 1.2)]
    s2 = V[(V.d_r2.abs() > 150) & V.r_SAG2.between(-0.5, 1.2)]
    out = {}
    for nombre, col, sub in [("total", "r", V), ("SAG1", "r_SAG1", s1), ("SAG2", "r_SAG2", s2)]:
        m, lo, hi, k = _boot_mediana(sub[col], n)
        out[nombre] = dict(r=m, ic90=[lo, hi], n=k)
    for tipo in ["parada", "arranque"]:
        m, lo, hi, k = _boot_mediana(V.loc[V.tipo == tipo, "r"], n)
        out[tipo] = dict(r=m, ic90=[lo, hi], n=k)
    out["peso_SAG_45min_t"] = dict(SAG1=float(V.d_w1.median()), SAG2=float(V.d_w2.median()))
    out["n_eventos_detectados"] = int(len(E)); out["n_eventos_validos"] = int(len(V))
    out["desde"] = str(E.t.min()); out["hasta"] = str(E.t.max())
    return out
def perfil_transito(df, E, cfg, max_eventos=400):
    p = cfg["eventos"]
    V = E[E.valido & (E.d_gen_T.abs() > 30)].tail(max_eventos)
    taus = np.arange(p["perfil"][0], p["perfil"][1] + 1, 2)
    M = []
    for _, e in V.iterrows():
        s = df["gen_T"].reindex([e.t_mid + pd.Timedelta(minutes=int(x)) for x in taus]).values
        pre = df.loc[e.t + pd.Timedelta(minutes=p["pre"][0]): e.t + pd.Timedelta(minutes=p["pre"][1]), "gen_T"].mean()
        M.append((s - pre) / e.d_gen_T)
    M = np.array(M)
    med = np.nanmedian(M, axis=0)
    q25, q75 = np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0)
    pos = taus > 0
    def cruce(nivel):
        x, y = taus[taus >= 0], med[taus >= 0]
        j = int(np.argmax(y >= nivel))
        return float(x[j] if j == 0 else x[j - 1] + (nivel - y[j - 1]) / (y[j] - y[j - 1]) * (x[j] - x[j - 1]))
    muerto, t50 = cruce(0.10), cruce(0.50)
    ipk = int(np.argmax(np.where(pos & (taus <= 30), med, -np.inf)))
    pico = float(taus[ipk])
    fuera = (np.abs(med - 1) > 0.10) & (taus >= pico) & (taus <= p["post"][1])
    estable = float(taus[np.where(fuera)[0].max() + 1]) if fuera.any() else pico
    return dict(tau=taus.tolist(), mediana=med.tolist(), q25=q25.tolist(), q75=q75.tolist(),
                muerto_min=round(muerto, 1), t50_min=round(t50, 1), pico_min=pico, sobrepaso=float(med[ipk]),
                estable_min=estable, n=int(len(M)))