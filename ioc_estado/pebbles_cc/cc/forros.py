import numpy as np
import pandas as pd
BETA = 0.8
H_CAMBIO = 276.0
H_CAMBIO_SD = 10.0
RITMO_SOLA = 17.0
H_MINIMO = 260.0
SALTO_CAMBIO_MM = 40.0
def serie_H(cfg, tz, con_fuente=False):
    from .css_linea import _registro_H
    from .plomadas import alturas_whatsapp
    C = _registro_H(cfg, tz); A = alturas_whatsapp(cfg); out = {}
    for cr in (1, 2):
        h = C[f"H{cr}"].dropna(); h = h[h.between(200, 800)]; h = h[~h.index.duplicated(keep="last")].sort_index()
        a = A[A.cr == cr].set_index("ts").H_mm.sort_index(); a = a[~a.index.duplicated(keep="last")]
        reg = [(t, v) for t, v in h.items() if not ((a.index >= t - pd.Timedelta("12h")) & (a.index < t + pd.Timedelta("12h")) & (a.values == v)).any()]
        S = pd.concat([pd.DataFrame(dict(H=a.values, fuente="whatsapp"), index=a.index),
                       pd.DataFrame(dict(H=[v for _, v in reg], fuente="registro"), index=pd.DatetimeIndex([t for t, _ in reg]))]).sort_index()
        S = S[~S.index.duplicated(keep="first")]
        med = S.H.rolling(5, center=True, min_periods=3).median()
        S = S[(S.H - med).abs() <= 40]
        out[cr] = S if con_fuente else S.H
    return out
def energia(df, cr):
    p = df[f"p{cr}"].fillna(0).clip(lower=0)
    dt = p.index.to_series().diff().dt.total_seconds().fillna(0).clip(upper=600) / 3600
    return (p * dt / 1000).cumsum()
def campanas(h, M):
    seg = (h.diff() > SALTO_CAMBIO_MM).cumsum(); out = []
    gs = [x for _, x in h.groupby(seg) if len(x) >= 5]
    for i, x in enumerate(gs):
        u = M.reindex(x.index, method="nearest").values; u = u - u[0]
        H0 = float(x.iloc[0]); den = np.sum(u ** (2 * BETA))
        a = float(np.sum((H0 - x.values) * u ** BETA) / den) if den > 0 else np.nan
        out.append(dict(x=x, u=u, H0=H0, a=a, completa=i < len(gs) - 1, nuevo=H0 >= 450))
    return out
def estimar(cfg, df):
    Hs = serie_H(cfg, df.index.tz); res = {}
    for cr in (1, 2):
        M = energia(df, cr); C = campanas(Hs[cr], M)
        if not C:
            continue
        c = C[-1]; x = c["x"]; t0 = x.index[0]
        a_tip = [k["a"] for k in C if k["completa"] and k["nuevo"] and np.isfinite(k["a"])] or [k["a"] for k in C if k["completa"]]
        u_now = float(M.iloc[-1] - M.reindex([t0], method="nearest").values[0])
        r7 = float((M.iloc[-1] - M.loc[:M.index[-1] - pd.Timedelta("7D")].iloc[-1]) / 7)
        ahora = M.index[-1]
        u_a = float(c["u"][-1]); H_a = float(x.iloc[-1])
        def pron(a, ritmo):
            u_fin = (max(H_a - H_CAMBIO, 0) / a + u_a ** BETA) ** (1 / BETA)
            return u_fin, (ahora + pd.Timedelta(days=max(u_fin - u_now, 0) / ritmo)) if ritmo > 0.5 else None
        esc = {}
        for nm, a in (("campaña en curso", c["a"]), ("típico de la chancadora", float(np.median(a_tip)))):
            u_fin, f7 = pron(a, r7); _, fs = pron(a, RITMO_SOLA)
            esc[nm] = dict(a=round(a, 2), MWh_vida=round(u_fin), MWh_restantes=round(max(u_fin - u_now, 0)),
                           fecha_ritmo_7d=str(f7.date()) if f7 is not None else None, fecha_si_opera_sola=str(fs.date()))
        a_t = float(np.median(a_tip)); H_tip = c["H0"] - a_t * u_now ** BETA
        aviso = None
        if abs(H_tip - float(x.iloc[-1])) > 30 and u_now > 50:
            ritmo_rel = c["a"] / a_t
            aviso = (f"H medido {x.iloc[-1]:.0f} mm vs {H_tip:.0f} mm con desgaste típico: esta campaña se desgasta al {100 * ritmo_rel:.0f} % del ritmo típico "
                     f"por MWh ({'más lento' if ritmo_rel < 1 else 'más rápido'}); manda el ritmo de la campaña")
        res[f"CR00{cr}"] = dict(aviso_H=aviso, H_esperado_energia=round(H_tip), inicio_campana=str(t0.date()), H0=c["H0"], H_ultimo=float(x.iloc[-1]), H_ultimo_fecha=str(x.index[-1].date()),
                                H_estimado_hoy=round(H_a - c["a"] * (u_now ** BETA - u_a ** BETA)), MWh_al_ultimo_H=round(u_a), MWh_campana=round(u_now), ritmo_7d_MWh_dia=round(r7, 1),
                                escenarios=esc, a_campanas_previas=[round(v, 2) for v in a_tip])
    return _forros_registrados(cfg, df, res)
def _forros_registrados(cfg, df, res):
    import json, os
    try:
        f = os.path.join(cfg["_raiz"], "entrada", "estado_chancadoras.json")
        EC = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
    except Exception:
        EC = {}
    for k, ec in EC.items():
        r = res.get(k); fn = ec.get("forros_nuevos")
        if not r or not fn:
            continue
        fn = pd.Timestamp(fn).tz_localize(df.index.tz)
        if pd.Timestamp(r["inicio_campana"]).tz_localize(df.index.tz) >= fn.normalize() - pd.Timedelta("1D"):
            continue
        cr = int(k[-1]); M = energia(df, cr); ahora = M.index[-1]
        u_now = max(float(M.iloc[-1] - M.reindex([fn], method="nearest").values[0]), 0.0)
        r7 = float((M.iloc[-1] - M.loc[:ahora - pd.Timedelta("7D")].iloc[-1]) / 7)
        prev = [v for v in r.get("a_campanas_previas", []) if np.isfinite(v)] + [r["escenarios"]["campaña en curso"]["a"]]
        a_t = float(np.median(prev)); H0 = float(ec.get("bowl_mm") or 512)
        u_fin = (max(H0 - H_CAMBIO, 0) / a_t) ** (1 / BETA)
        f7 = ahora + pd.Timedelta(days=max(u_fin - u_now, 0) / r7) if r7 > 0.5 else None
        fs = ahora + pd.Timedelta(days=max(u_fin - u_now, 0) / RITMO_SOLA)
        e = dict(a=round(a_t, 2), MWh_vida=round(u_fin), MWh_restantes=round(max(u_fin - u_now, 0)),
                 fecha_ritmo_7d=str(f7.date()) if f7 is not None else None, fecha_si_opera_sola=str(fs.date()))
        Hh = round(H0 - a_t * u_now ** BETA)
        res[k] = dict(aviso_H=f"forros nuevos desde {fn:%d-%b %H:%M} (registro IOC), H0 {H0:.0f} mm: ritmo típico hasta tener 5 alturas medidas",
                      H_esperado_energia=Hh, inicio_campana=str(fn.date()), H0=H0, H_ultimo=H0, H_ultimo_fecha=str(fn.date()),
                      H_estimado_hoy=Hh, MWh_al_ultimo_H=0, MWh_campana=round(u_now), ritmo_7d_MWh_dia=round(r7, 1),
                      escenarios={"campaña en curso": e, "típico de la chancadora": e}, a_campanas_previas=[round(v, 2) for v in prev])
    return res
def diagnostico_desgaste(df, cfg, nivel=None):
    Hs = serie_H(cfg, df.index.tz); filas = []
    for cr in (1, 2):
        p = df[f"p{cr}"].fillna(0).clip(lower=0); dt = p.index.to_series().diff().dt.total_seconds().fillna(0).clip(upper=600) / 3600
        e = p * dt / 1000; E = e.cumsum()
        lv = nivel[f"lv{cr}"].resample("2min").mean().reindex(p.index).ffill(limit=5) if nivel is not None else pd.Series(np.nan, p.index)
        for c in campanas(Hs[cr], E):
            a, b = c["x"].index[0], c["x"].index[-1]; ee = e.loc[a:b]; ll = lv.loc[a:b]; tot = ee.sum()
            filas.append(dict(cr=f"CR00{cr}", inicio=str(a.date()), fin=str(b.date()), completa=c["completa"], forros_nuevos=c["nuevo"],
                              dH_mm=float(c["x"].iloc[0] - c["x"].iloc[-1]), MWh=round(tot), mm_MWh=round(float(c["x"].iloc[0] - c["x"].iloc[-1]) / max(tot, 1), 2),
                              pct_E_taza_vacia=round(100 * ee[ll < 10].sum() / tot) if ll.notna().any() else None,
                              pct_E_boca_llena=round(100 * ee[ll >= 40].sum() / tot) if ll.notna().any() else None))
    return pd.DataFrame(filas)