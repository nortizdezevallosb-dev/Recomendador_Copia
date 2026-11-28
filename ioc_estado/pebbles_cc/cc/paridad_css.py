import numpy as np
import pandas as pd
def tabla(df, P, cfg, ventana=(10, 70)):
    c = cfg["circuito"]; E16, n, P0 = c["E16_catalogo_kwh_t"], c["n_catalogo"], cfg["setting"]["P0_kw"]
    kw = cfg["eventos"]["en_carga_kw"]; filas = []
    for _, p in P.iterrows():
        w = df.loc[p.ts + pd.Timedelta(minutes=ventana[0]): p.ts + pd.Timedelta(minutes=ventana[1])]
        if len(w) < 20:
            continue
        me, ot = ("p1", "p2") if p.cr == 1 else ("p2", "p1")
        ok = (w[me] > kw) & ~(w[ot] >= cfg["eventos"].get("parada_kw", 200)) & (w.ret_T > 300)
        if ok.mean() < 0.8:
            continue
        q, pw = w.ret_T[ok].mean(), w[me][ok].mean()
        filas.append(dict(ts=p.ts, cr=int(p.cr), css=p.css, fuente=p.fuente, q=q, P=pw, E=(pw - P0) / q, hop=w.hop[ok].mean()))
    X = pd.DataFrame(filas)
    X["css_fis"] = 16 * (X.E / E16) ** (-1 / n)
    A = np.column_stack([np.ones(len(X)), np.log(X.css / 16)])
    b = np.linalg.lstsq(A, np.log(X.E), rcond=None)[0]
    cal = dict(E16=float(np.exp(b[0])), n=float(-b[1]))
    X["css_cal"] = (16 * (X.E / cal["E16"]) ** (-1 / cal["n"])).clip(5, 45)
    return X, cal
def estad(a, b):
    e = b - a
    return dict(n=int(len(a)), sesgo=float(e.mean()), mae=float(e.abs().mean()), r=float(np.corrcoef(a, b)[0, 1]),
                R2=float(1 - (e ** 2).sum() / ((a - a.mean()) ** 2).sum()))
def resumen(X, cal, cfg):
    bins = [0, 13.5, 14.5, 15.5, 16.5, 18, 21, 45]
    B = X.groupby(pd.cut(X.css, bins), observed=True).agg(css=("css", "median"), E=("E", "median"),
            css_fis=("css_fis", "median"), css_cal=("css_cal", "median"), n=("E", "size")).reset_index(drop=True)
    return dict(catalogo=dict(E16=cfg["circuito"]["E16_catalogo_kwh_t"], n=cfg["circuito"]["n_catalogo"]), planta=cal,
                punto_catalogo=estad(X.css, X.css_fis), punto_calibrado=estad(X.css, X.css_cal),
                bins_catalogo=estad(B.css, B.css_fis), bins_calibrado=estad(B.css, B.css_cal), bins=B.round(3).to_dict("records"))