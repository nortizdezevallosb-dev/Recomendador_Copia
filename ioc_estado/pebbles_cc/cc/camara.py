import numpy as np
import pandas as pd
from .setting import f13_literatura
TAGS = {"pas12": "PCS.P.CPE_RETORNO.3220AI235AH20.PV.PV_OUT.VALUE", "P80": "PCS.P.CPE_RETORNO.3220AI235AH24.PV.PV_OUT.VALUE"}
def extraer(cfg, desde="2026-05-01"):
    from seeq import spy
    tz = cfg["zona_horaria"]; items = []
    for k, n in TAGS.items():
        r = spy.search({"Name": n}, quiet=True); r = r[r.Name == n]
        items.append(dict(ID=r.iloc[0].ID, Name=k, Type="StoredSignal"))
    ini = pd.Timestamp(desde, tz=tz); fin = pd.Timestamp.now(tz=tz).floor("h"); partes = []
    for a in pd.date_range(ini, fin, freq="MS", tz=tz):
        partes.append(spy.pull(pd.DataFrame(items), start=a, end=min(a + pd.offsets.MonthBegin(1), fin), grid=cfg["grilla"],
                               header="Name", quiet=True, tz_convert=tz))
    C = pd.concat(partes)
    return C.where((C.pas12 > 0) & (C.pas12 < 100) & (C.P80 > 2) & (C.P80 < 80))
def por_plomada(df, C, P, cfg, ventana=(10, 70)):
    kw = cfg["eventos"]["en_carga_kw"]; D = df.join(C, how="inner"); filas = []
    for _, p in P[P.ts >= C.index.min()].iterrows():
        w = D.loc[p.ts + pd.Timedelta(minutes=ventana[0]): p.ts + pd.Timedelta(minutes=ventana[1])]
        if len(w) < 20:
            continue
        me, ot = ("p1", "p2") if p.cr == 1 else ("p2", "p1")
        ok = (w[me] > kw) & ~(w[ot] >= cfg["eventos"].get("parada_kw", 200)) & (w.ret_T > 300) & w.pas12.notna()
        if ok.mean() < 0.6:
            continue
        filas.append(dict(ts=p.ts, cr=int(p.cr), css=p.css, pas12=w.pas12[ok].median(), P80=w.P80[ok].median()))
    K = pd.DataFrame(filas)
    K = K[(K.pas12 > 10) & (K.pas12 < 79)].copy()
    K["f13_cam"] = 1 - K.pas12 / 100; K["f13_mod"] = f13_literatura(K.css)
    K["m"] = np.log(K.pas12 / 80) / np.log(12.7 / K.P80); K["mes"] = K.ts.dt.strftime("%Y-%m")
    return K
def _fe(K, y, x, nb=500):
    D = pd.get_dummies(K.mes + "_" + K.cr.astype(str)).astype(float).values
    A = np.column_stack([K[x].values, D]); yy = K[y].values
    b = np.linalg.lstsq(A, yy, rcond=None)[0][0]; rng = np.random.default_rng(0); B = []
    for _ in range(nb):
        s = rng.integers(0, len(yy), len(yy)); B.append(np.linalg.lstsq(A[s], yy[s], rcond=None)[0][0])
    return dict(valor=float(b), ic90=np.percentile(B, [5, 95]).tolist())
def resumen(K):
    return dict(n=int(len(K)), P80_sobre_CSS=float((K.P80 / K.css).median()), P80_sobre_CSS_iqr=(K.P80 / K.css).quantile([.25, .75]).tolist(),
                m_schuhmann=float(K.m.median()), m_iqr=K.m.quantile([.25, .75]).tolist(),
                f13_camara=float(K.f13_cam.median()), f13_modelo=float(K.f13_mod.median()),
                dP80_dCSS=_fe(K, "P80", "css"), df13_dCSS_camara=_fe(K, "f13_cam", "css"),
                df13_dCSS_modelo=float(f13_literatura(16.5) - f13_literatura(15.5)))
def parametros_f13(K, RC, cr=None, min_n=30):
    if cr is None:
        b = RC["dP80_dCSS"]["valor"]; k = K
    else:
        k = K[K.cr == cr]
        if len(k) < min_n:
            return None
        D = pd.get_dummies(k.mes).astype(float).values; A = np.column_stack([k.css.values, D])
        b = float(np.linalg.lstsq(A, k.P80.values, rcond=None)[0][0])
    return dict(P80_16=float((k.P80 - b * (k.css - 16)).median()), b=float(b), m=float(k.m.median()))
def extraer_alimentacion(cfg, desde="2026-05-01"):
    from seeq import spy
    n = "PCS.P.CPE_ALIMENTACION.3220AI095AH24.PV.PV_OUT.VALUE"; tz = cfg["zona_horaria"]
    r = spy.search({"Name": n}, quiet=True); r = r[r.Name == n]
    it = pd.DataFrame([dict(ID=r.iloc[0].ID, Name="fP80", Type="StoredSignal")])
    ini = pd.Timestamp(desde, tz=tz); fin = pd.Timestamp.now(tz=tz).floor("h")
    C = pd.concat([spy.pull(it, start=a, end=min(a + pd.offsets.MonthBegin(1), fin), grid=cfg["grilla"], header="Name", quiet=True, tz_convert=tz)
                   for a in pd.date_range(ini, fin, freq="MS", tz=tz)])
    return C.where(C.fP80.between(5, 200))