import numpy as np
import pandas as pd
TAGS = {"lv1": "PCS.P.CPE_CHANCADORAS.3220LIT505.PV.PV_OUT.VALUE", "lv2": "PCS.P.CPE_CHANCADORAS.3220LIT705.PV.PV_OUT.VALUE",
        "fs1": "PCS.P.CPE_CHANCADORAS.3220FE001MO1.DRV.RBKOUT.VALUE", "fs2": "PCS.P.CPE_CHANCADORAS.3220FE002MO1.DRV.RBKOUT.VALUE",
        "mv1": "PCS.P.CPE_CHANCADORAS.3220JIC001.PID.MV.VALUE", "mv2": "PCS.P.CPE_CHANCADORAS.3220JIC002.PID.MV.VALUE"}
BINS = [-1, 10, 25, 40, 55, 70, 110]
def extraer(cfg, desde="2026-05-01"):
    from seeq import spy
    tz = cfg["zona_horaria"]; it = []
    for k, n in TAGS.items():
        r = spy.search({"Name": n}, quiet=True); r = r[r.Name == n]
        it.append(dict(ID=r.iloc[0].ID, Name=k, Type=r.iloc[0].Type))
    ini, fin = pd.Timestamp(desde, tz=tz), pd.Timestamp.now(tz=tz).floor("h")
    return pd.concat([spy.pull(pd.DataFrame(it), start=a, end=min(a + pd.offsets.MonthBegin(1), fin), grid="1min", header="Name",
                               quiet=True, tz_convert=tz) for a in pd.date_range(ini, fin, freq="MS", tz=tz)])
def tabla(df, P, cfg, L, cam=None):
    from .plomadas import css_vigente
    P0, kp = cfg["setting"]["P0_kw"], cfg["eventos"].get("parada_kw", 200)
    base = df[[c for c in ["p1", "p2", "ret_T", "sp1", "sp2", "hop"] if c in df]].loc[L.index.min():].resample("1min").interpolate(limit=2)
    D = base.join(L, how="inner"); out = []
    for cr, me, ot in [(1, "p1", "p2"), (2, "p2", "p1")]:
        cs = css_vigente(P, D.index, cr, cfg["setting"]["vigencia_h"])
        d = pd.DataFrame({"P": D[me], "lv": D[f"lv{cr}"], "fs": D[f"fs{cr}"], "Q": D.ret_T.shift(-3), "css": cs,
                          "SP": D[f"sp{cr}"].ffill(limit=720) if f"sp{cr}" in D else np.nan, "hop": D.hop if "hop" in D else np.nan})
        d = d[(D[me] > 200) & ~(D[ot] >= kp) & cs.notna()].resample("5min").median().dropna(subset=["P", "lv", "Q", "css"]); d["cr"] = cr; out.append(d)
    Z = pd.concat(out); Z["E"] = (Z.P - P0) / Z.Q
    Z = Z[(Z.Q > 300) & Z.lv.between(0, 100) & Z.E.between(0.2, 1.6)]
    if cam is not None:
        Z = Z.join(cam.resample("5min").median(), how="left")
    return Z
def ajustar(Z):
    res = {}
    for cr in (1, 2):
        z = Z[Z.cr == cr]
        if len(z) < 200:
            continue
        D = pd.get_dummies(z.index.strftime("%Y-%m"), drop_first=True).astype(float).values
        A = np.column_stack([np.ones(len(z)), np.log(z.css / 16), np.minimum(z.lv, 40) / 10, D])
        b = np.linalg.lstsq(A, np.log(z.E), rcond=None)[0]
        zc = z[z.css.between(14.5, 16.5)]; g = zc.groupby(pd.cut(zc.lv, BINS), observed=True)
        tb = g[[c for c in ["P", "Q", "E", "pP80", "fs"] if c in zc]].median(); tb["n"] = g.size()
        res[f"CR00{cr}"] = dict(n=-float(b[1]), gamma_por_10pct=float(b[2]), n_5min=int(len(z)),
                                corr_nivel_feeder=float(z.lv.corr(z.fs)), corr_nivel_css=float(z.lv.corr(z.css)),
                                corr_Q_feeder=float(z.Q.corr(z.fs)), corr_Q_nivel=float(z.Q.corr(z.lv)),
                                por_nivel_css_15_16=tb.reset_index().assign(lv=lambda x: x.lv.astype(str)).round(3).to_dict("records"))
    return res
REG = [(-1, 10, "hambrienta"), (10, 40, "transición"), (40, 85, "boca llena"), (85, 106, "taza saturada")]
def regimenes(Z, P0=115):
    Z = Z.copy(); Z["reg"] = pd.cut(Z.lv, [r[0] for r in REG] + [REG[-1][1]], labels=[r[2] for r in REG])
    out = {}
    for cr in (1, 2):
        z = Z[Z.cr == cr]; filas = []
        for nom in [r[2] for r in REG]:
            x = z[z.reg == nom]
            if len(x) < 10:
                filas.append(dict(regimen=nom, fraccion=float(len(x) / max(len(z), 1)))); continue
            h = (z.reg == nom).astype(int); ep = z[h == 1].groupby(((h != h.shift()).cumsum())[h == 1]).size() * 5
            filas.append(dict(regimen=nom, fraccion=float(len(x) / len(z)), P=float(x.P.median()), P_menos_SP=float((x.P - x.SP).median()),
                              Q=float(x.Q.median()), E=float(((x.P - P0) / x.Q).median()), feeder=float(x.fs.median()),
                              r_Q_feeder=float(x.Q.corr(x.fs)), r_P_Q=float(x.P.corr(x.Q)), bajo_SP_50kW=float(((x.SP - x.P) > 50).mean()),
                              episodio_mediano_min=float(ep.median()), hopper=float(x.hop.median())))
        out[f"CR00{cr}"] = filas
    return out, Z