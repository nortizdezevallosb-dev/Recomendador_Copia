import os, pickle
import numpy as np
import pandas as pd
from .plomadas import css_vigente
from .setting import F13_CR, F13
BANDAS = [(12, 0.6, "vigente"), (48, 1.5, "envejecida"), (1e9, 3.0, "vencida")]
BANDAS_CR = {1: [(12, 1.1, "vigente"), (48, 1.7, "envejecida"), (1e9, 4.2, "vencida")],
             2: [(12, 1.4, "vigente"), (48, 3.0, "envejecida"), (1e9, 4.0, "vencida")]}
TAGS = {"pul1": "PCS.P.CPE_CHANCADORAS.3220CSS002.PV.PV_OUT.VALUE", "mm1": "PCS.P.CPE_CHANCADORAS.3220CSS001.PV.PV_OUT.VALUE",
        "p1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "p2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
        "ret": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE", "lv1": "PCS.P.CPE_CHANCADORAS.3220LIT505.PV.PV_OUT.VALUE",
        "lv2": "PCS.P.CPE_CHANCADORAS.3220LIT705.PV.PV_OUT.VALUE", "pP80": "PCS.P.CPE_RETORNO.3220AI235AH24.PV.PV_OUT.VALUE",
        "fs1": "PCS.P.CPE_CHANCADORAS.3220FE001MO1.DRV.RBKOUT.VALUE", "fs2": "PCS.P.CPE_CHANCADORAS.3220FE002MO1.DRV.RBKOUT.VALUE",
        "sp1": "PCS.P.CPE_CHANCADORAS.3220JIC001.PID.SP.VALUE", "sp2": "PCS.P.CPE_CHANCADORAS.3220JIC002.PID.SP.VALUE",
        "gen": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE", "hop": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE",
        "set1": "PCS.P.CPE_CHANCADORAS.3220HY002_EM.DOL.FBKFWDOUT.VALUE", "set2": "PCS.P.CPE_CHANCADORAS.3220HY002_EM2.DOL.FBKFWDOUT.VALUE",
        "run1": "PCS.P.CPE_CHANCADORAS.3220CR001MO1.DOL.FBKFWDOUT.VALUE", "run2": "PCS.P.CPE_CHANCADORAS.3220CR002MO1.DOL.FBKFWDOUT.VALUE",
        "csp1": "PCS.P.CPE_CHANCADORAS.3220HY002_EM.CSSSP.SP_OUT.VALUE", "cpv1": "PCS.P.CPE_CHANCADORAS.3220HY002_EM.CSSSP.PV_IN.VALUE",
        "csp2": "PCS.P.CPE_CHANCADORAS.3220HY002_EM2.CSSSP.SP_OUT.VALUE", "cpv2": "PCS.P.CPE_CHANCADORAS.3220HY002_EM2.CSSSP.PV_IN.VALUE",
        "pit1": "PCS.P.CPE_CHANCADORAS.3220PIT621.PV.PV_OUT.VALUE", "pit2": "PCS.P.CPE_CHANCADORAS.3220PIT821.PV.PV_OUT.VALUE"}
_ITEMS = None
def _items():
    global _ITEMS
    if _ITEMS is None:
        from seeq import spy
        it = []
        for k, n in TAGS.items():
            r = spy.search({"Name": n}, quiet=True); r = r[r.Name == n]
            if len(r):
                it.append(dict(ID=r.iloc[0].ID, Name=k, Type=r.iloc[0].Type))
        _ITEMS = pd.DataFrame(it)
    return _ITEMS
def extraer(cfg, dias=3, inicio=None, fin=None):
    from seeq import spy
    tz = cfg["zona_horaria"]
    fin = pd.Timestamp.now(tz=tz).floor("min") if fin is None else fin
    inicio = fin - pd.Timedelta(days=dias) if inicio is None else inicio
    T = spy.pull(_items(), start=inicio, end=fin, grid="1min", header="Name", quiet=True, tz_convert=tz)
    if "pP80" in T:
        T["pP80"] = T.pP80.where(T.pP80.between(5, 60))
    return T
ESCALONADOS = ("fs1", "fs2", "sp1", "sp2", "pul1", "mm1", "set1", "set2", "run1", "run2", "csp1", "csp2", "cpv1", "cpv2")
def completar(T, horas=24):
    T = T.copy()
    for k in ESCALONADOS:
        if k in T:
            T[k] = T[k].ffill(limit=horas * 60)
    return T
def maniobras(pul, umbral=1, junta="30min"):
    s = pul.dropna(); d = s.diff(); ev = d[d.abs() >= umbral]
    if ev.empty:
        return pd.DataFrame(columns=["t0", "t1", "pulsos", "mm"])
    g = (ev.index.to_series().diff() > pd.Timedelta(junta)).cumsum()
    grp = ev.groupby(g.values)
    M = pd.DataFrame(dict(t0=[x.index.min() for _, x in grp], t1=[x.index.max() for _, x in grp], pulsos=[x.sum() for _, x in grp]))
    M["mm"] = M.pulsos * 0.41
    return M[["t0", "t1", "pulsos", "mm"]].reset_index(drop=True)
def css_camara(P80, cr):
    p = F13_CR.get(cr, F13)
    return 16 + (P80 - p["P80_16"]) / p["b"]
def estado(P, T, cfg, cr, cambios=None, posibles=None, desarmes=None, seteos_por_cr=None, ce=None, sph=None):
    ahora = T.index.max(); p = P[(P.cr == cr) & (P.ts <= ahora)].sort_values("ts")
    if p.empty:
        return dict(cr=f"CR00{cr}", css=None, estado="sin plomada")
    u = p.iloc[-1]; edad = (ahora - u.ts).total_seconds() / 3600
    banda, nom = next((b, n) for h, b, n in BANDAS_CR.get(cr, BANDAS) if edad < h)
    out = dict(cr=f"CR00{cr}", css=float(u.css), plomada=str(u.ts), fuente=u.fuente, edad_h=round(edad, 1), banda_mm=banda, estado=nom, avisos=[])
    if cr == 1 and "pul1" in T:
        dd = T.pul1.dropna().diff(); dd = dd[dd.index > u.ts]
        if (dd.abs() > 100).any():
            out["avisos"].append("salto grande del contador (cambio de forros / desmontaje de taza): CSS desconocido hasta nueva plomada")
        M = maniobras(T.pul1); M = M[(M.t0 > u.ts) & (M.pulsos.abs() <= PULSOS_RUTINA_MAX)]
        if len(M):
            out["avisos"].append(f"{len(M)} maniobra(s) de taza después de la plomada ({M.pulsos.sum():+.0f} pulsos ≈ {M.mm.sum():+.1f} mm en el contador), sin plomada que la confirme")
            okm = (T.p1 > cfg["eventos"]["en_carga_kw"]) & ~(T.p2.fillna(0) >= cfg["eventos"].get("parada_kw", 200))
            pasos = []
            for _, m_ in M.iterrows():
                a = T.pP80[okm].loc[m_.t0 - pd.Timedelta("70min"): m_.t0 - pd.Timedelta("10min")].dropna()
                b = T.pP80[okm].loc[m_.t1 + pd.Timedelta("15min"): m_.t1 + pd.Timedelta("75min")].dropna()
                if len(a) >= 15 and len(b) >= 15 and F13_CR.get(cr, F13)["b"] >= 0.2:
                    pasos.append(float(css_camara(b.median(), cr) - css_camara(a.median(), cr)))
            if pasos:
                d_ = sum(pasos); out["salto_camara_mm"] = round(d_, 1); out["css_probable"] = round(float(u.css) + d_, 1)
                out["avisos"].append(f"la cámara indica {'cierre' if d_ < 0 else 'apertura'} de ~{abs(d_):.1f} mm en la(s) maniobra(s): CSS probable ~{u.css + d_:.1f} mm; tomar plomada para confirmar")
    me, ot = ("p1", "p2") if cr == 1 else ("p2", "p1")
    ok = (T[me] > cfg["eventos"]["en_carga_kw"]) & ~(T[ot] >= cfg["eventos"].get("parada_kw", 200))
    ult = T.loc[max(ahora - pd.Timedelta("6h"), u.ts):]
    c = ult.pP80[ok.reindex(ult.index)].dropna()
    if len(c) >= 60 and F13_CR.get(cr, F13)["b"] >= 0.2:
        cc = float(css_camara(c.median(), cr)); out["css_camara_6h"] = round(cc, 1)
        c0 = T.loc[u.ts: u.ts + pd.Timedelta("3h")]; c0 = c0.pP80[ok.reindex(c0.index).fillna(False)].dropna()
        if len(c0) >= 30:
            der = float(css_camara(c.median(), cr) - css_camara(c0.median(), cr)); out["deriva_camara_mm"] = round(der, 1)
            out["css_camara_rel"] = round(float(u.css) + der, 1)
            if abs(der) > 2 and edad > 12 and not (cr == 1 and "salto_camara_mm" in out):
                out["avisos"].append(f"la cámara del producto se movió {der:+.1f} mm desde la plomada: CSS probable ~{u.css + der:.1f} mm, confirmar con plomada")
        if abs(cc - u.css) > 4:
            out["avisos"].append(f"la cámara del producto sugiere ~{cc:.0f} mm (±4) vs plomada {u.css:.1f} mm")
    if not ok.iloc[-60:].any():
        out["avisos"].append("chancadora sin carga en la última hora")
    if cambios and cambios.get(cr):
        R = max(cambios[cr]); out["ultimo_cambio_forros"] = str(R)
        S = soft(P, T, cfg, cr, cambios, desarmes).iloc[-1]
        if S.modo.startswith(("curva", "plomada +", "desarme")):
            out.update(css=round(float(S.plomada), 1), banda_mm=float(S.banda), modo=S.modo)
            out["avisos"].append(f"arranque hace {(ahora - R).total_seconds() / 3600:.0f} h: {S.modo}")
    if posibles and posibles.get(cr):
        q = [t for t in posibles[cr] if t > u.ts and t not in (cambios or {}).get(cr, [])]
        if q:
            out["avisos"].append(f"parada ≥ 12 h después de la plomada (arranque {max(q):%d-%b %H:%M}): si hubo desarme sin forros nuevos el CSS vuelve "
                                 f"cerca del set previo (±1.5 mm); si hubo forros nuevos ≈ {curva(cr, 0):.0f} mm al arrancar. Confirmar con plomada")
    par = parada(T, cfg, cr)
    if par.iloc[-1]:
        ini = par[~par].index.max()
        out.update(css_ultima_plomada=out["css"], css=0.0, banda_mm=0.0, estado="parada",
                   parada_desde=str(ini) if pd.notna(ini) else f"antes de {T.index.min()}")
        hp = par[::-1].cumprod().sum() / 60 if pd.isna(ini) else (ahora - ini).total_seconds() / 3600
        if hp >= 12:
            out["avisos"].append(f"parada de {hp:.0f} h o más: desarme sin forros nuevos → al arrancar CSS ≈ {out['css_ultima_plomada']:.1f} ± 1.5 mm (set previo); "
                                 f"con forros nuevos → ≈ {curva(cr, 0):.0f} mm → {curva(cr, 24):.0f} (24 h) → {curva(cr, 72):.0f} mm (72 h). Confirmar con plomada")
    if "hora" in p:
        out["hora_plomada"] = u.hora; out["plomada_registro"] = str(u.ts_registro)
    if seteos_por_cr is not None and f"set{cr}" in T:
        st = seteos_por_cr.get(cr, [])
        if u.fuente == "manual" and "seteo" in p and u.seteo is False:
            out["avisos"].append(f"la plomada {u.css:.1f} mm del registro no coincide con un seteo del hidroset en ese turno (medición sin cambio de seteo, o valor copiado)")
        pw = T[f"p{cr}"].fillna(0)
        desp = [t for t in st if t > u.ts + pd.Timedelta("10min") and (pw.loc[t: t + pd.Timedelta("2h")] > cfg["eventos"]["en_carga_kw"]).any()]
        if desp:
            out["seteo_sin_plomada"] = str(desp[-1])[:16]
            det = []
            for t in desp:
                fz = firma_seteo(T, cr, t, _FIN_SESION.get(t), cfg)
                sp_t = None
                if ce is not None and len(ce):
                    c_ = ce[(ce.cr == cr) & ((ce.t - t).abs() <= pd.Timedelta("2h")) & ce.sp_cambio]
                    if len(c_):
                        sp_t = float(c_.sp_despues.iloc[-1])
                det.append(dict(t=str(t)[:16], firma=fz.get("dir"), dPf=fz.get("dPf"), d_feeder=fz.get("df"), d_P80=fz.get("dP80"), sp=sp_t))
            out["seteos_sin_plomada"] = det
            txt = "; ".join(f"{d['t'][11:]} ({'SP ' + format(d['sp'], '.1f') + ' mm' if d['sp'] is not None else 'sin SP, firma: ' + d['firma']})" for d in det)
            out["avisos"].append(f"{len(desp)} seteo(s) después de la plomada: {txt}. La magnitud no es medible con las señales actuales: ingresar la plomada")
    if sph is not None and sph.get(cr, {}).get("csp") is not None and len(sph[cr]["csp"]):
        spv, tsp = _ultimo(sph[cr]["csp"], ahora)
        if pd.notna(spv):
            out["sp_hidroset"] = round(spv, 1); out["sp_hidroset_desde"] = str(tsp)[:16]
    if u.fuente == "equipo":
        out["modo"] = "equipo"; out["banda_mm"] = min(out.get("banda_mm", BANDA_EQUIPO) or BANDA_EQUIPO, 1.0) if out.get("estado") != "parada" else 0.0
        out["avisos"].insert(0, f"seteo a las {u.ts_registro:%d-%b %H:%M} sin plomada: CSS tomado del setpoint del hidroset ({u.css:.1f} mm, {u.hora}); confirmar con plomada")
    elif ce is not None and len(ce) and "sp_hidroset" in out and out.get("estado") != "parada":
        c = ce[(ce.cr == cr) & (ce.t >= u.ts - pd.Timedelta("3h")) & (ce.t <= u.ts + pd.Timedelta("3h")) & ce.sp_cambio]
        if len(c) and abs(float(c.sp_despues.iloc[-1]) - float(u.css)) > 2:
            out["avisos"].append(f"la plomada {u.css:.1f} mm difiere del setpoint del hidroset ({c.sp_despues.iloc[-1]:.1f} mm) en ese seteo: revisar cuál es el vigente")
    return out
PULSOS_RUTINA_MAX = 30
def contador_historico(cfg, TL=None):
    import os
    f = os.path.join(cfg["_salida"], "cache", "css_instrumento.pkl")
    s = pd.read_pickle(f).pul002.dropna() if os.path.exists(f) else pd.Series(dtype=float)
    if TL is not None and "pul1" in TL:
        s = pd.concat([s[s.index < TL.index.min()], TL.pul1.dropna()])
    return s
def alinear(P, pul, turno_h=12, seteos_por_cr=None):
    M = maniobras(pul) if len(pul) else pd.DataFrame(columns=["t0", "t1", "pulsos", "mm"])
    M = M[M.pulsos.abs() <= PULSOS_RUTINA_MAX]
    P = P.copy(); P["ts_registro"] = P.ts; P["hora"] = np.where(P.fuente == "manual", "inicio de turno", "mensaje WhatsApp")
    dt = pd.Timedelta(hours=turno_h)
    for i, r in P[P.fuente == "ioc"].iterrows():
        if str(r.get("turno", "")).upper() in ("A", "B"):
            wa = P[(P.cr == r.cr) & (P.fuente == "whatsapp") & (P.ts_registro >= r.ts) & (P.ts_registro < r.ts + dt)]
            m = M[(M.t0 >= r.ts) & (M.t1 < r.ts + dt)] if r.cr == 1 else M.iloc[0:0]
            if len(wa):
                P.at[i, "ts"] = wa.ts_registro.max(); P.at[i, "hora"] = "WhatsApp del turno (interfaz)"
            elif len(m):
                P.at[i, "ts"] = m.t1.max() + pd.Timedelta("5min"); P.at[i, "hora"] = "tras maniobra del turno (interfaz)"
            else:
                P.at[i, "hora"] = "inicio de turno (interfaz)"
            continue
        if str(r.get("hora_dada", "")).lower() in ("1", "true", "si", "sí"):
            P.at[i, "hora"] = "hora indicada"; continue
        if r.cr == 1:
            m = M[(M.t1 <= r.ts) & (M.t1 > r.ts - dt)]
            if len(m):
                P.at[i, "ts"] = m.t1.max() + pd.Timedelta("5min"); P.at[i, "hora"] = "tras la última maniobra (interfaz)"; continue
        P.at[i, "hora"] = "hora de ingreso (interfaz)"
    P["seteo"] = None
    for i, r in P[P.fuente == "manual"].iterrows():
        wa = P[(P.cr == r.cr) & (P.fuente != "manual") & (P.ts_registro >= r.ts) & (P.ts_registro < r.ts + dt)]
        st = seteo_en((seteos_por_cr or {}).get(r.cr, []), r.ts, r.ts + dt)
        P.at[i, "seteo"] = bool(st)
        if len(wa):
            P.at[i, "ts"] = wa.ts_registro.max(); P.at[i, "hora"] = "WhatsApp del turno"; continue
        if st:
            P.at[i, "ts"] = st[-1] + pd.Timedelta("5min"); P.at[i, "hora"] = "tras seteo del hidroset"; continue
        if r.cr == 1:
            m = M[(M.t0 >= r.ts) & (M.t1 < r.ts + dt)]
            if len(m):
                P.at[i, "ts"] = m.t1.max() + pd.Timedelta("5min"); P.at[i, "hora"] = "tras maniobra del turno"
    return P.sort_values(["ts", "fuente"]).reset_index(drop=True)
def parada(T, cfg, cr):
    pw = T["p1" if cr == 1 else "p2"].fillna(0); baja = pw < cfg["eventos"].get("parada_kw", 200)
    blk = baja.ne(baja.shift()).cumsum(); dur = baja.groupby(blk).transform(lambda x: x.index.max() - x.index.min())
    return baja & (dur >= pd.Timedelta("30min"))
def soft(P, T, cfg, cr, cambios=None, desarmes=None):
    idx = T.index; p = P[P.cr == cr].sort_values("ts")
    s = p.drop_duplicates("ts", keep="last").set_index("ts").css
    u = s.index.union(idx)
    v = s.reindex(u).ffill().reindex(idx)
    tp = pd.Series(s.index, index=s.index).reindex(u).ffill().reindex(idx)
    edad = (idx.to_series() - tp).dt.total_seconds() / 3600
    B = BANDAS_CR.get(cr, BANDAS)
    banda = pd.Series(np.select([edad < 12, edad < 48], [B[0][1], B[1][1]], B[2][1]), idx).where(v.notna())
    modo = pd.Series("plomada", idx)
    for R in (cambios or {}).get(cr, []):
        m = (idx >= R) & (idx < R + VENTANA_CAMBIO)
        if not m.any():
            continue
        hr = (idx[m] - R).total_seconds() / 3600
        tpm = tp[m]; con = (tpm >= R).values
        hp = np.where(con, (tpm - R).dt.total_seconds() / 3600, 0)
        nv = np.where(con, v[m].values + curva(cr, hr) - curva(cr, hp), curva(cr, hr))
        nb = np.where(con, banda[m].values, BANDA_CAMBIO[cr])
        v.loc[m] = nv; banda.loc[m] = nb; modo.loc[m] = np.where(con, "plomada + curva post-cambio", "curva post-cambio (sin plomada)")
    for R in (desarmes or {}).get(cr, []):
        m = (idx >= R) & (tp < R).values
        banda.loc[m] = np.maximum(banda[m], BANDA_DESARME); modo.loc[m] = "desarme: última plomada, forros sin confirmar"
    par = parada(T, cfg, cr)
    return pd.DataFrame(dict(css=v.where(~par, 0.0), banda=banda.where(~par, 0.0), plomada=v, edad_h=edad, parada=par, modo=modo.where(~par, "parada")))
CURVA = {1: dict(base=15.8, A=11.4, tau=57.0), 2: dict(base=17.5, A=10.1, tau=34.0)}
BANDA_CAMBIO = {1: 3.9, 2: 3.0}
BANDA_DESARME = 3.0
VENTANA_CAMBIO = pd.Timedelta("10D")
def curva(cr, h):
    c = CURVA[cr]; return c["base"] + c["A"] * np.exp(-np.asarray(h, dtype=float) / c["tau"])
def episodios_parada(p, umbral=200, minimo_h=0.5):
    b = p.fillna(0) < umbral; g = b.ne(b.shift()).cumsum()
    E = pd.DataFrame([(x.index.min(), x.index.max()) for _, x in b.groupby(g) if x.iloc[0]], columns=["t0", "t1"])
    if E.empty:
        return E.assign(h=[])
    E["h"] = (E.t1 - E.t0).dt.total_seconds() / 3600
    return E[E.h >= minimo_h].reset_index(drop=True)
def _registro_H(cfg, tz):
    import os
    f = os.path.join(cfg["_raiz"], cfg["setting"]["archivo_css"])
    if not os.path.exists(f):
        return None
    c = pd.read_csv(f); c["fecha"] = pd.to_datetime(c.fecha)
    c["ts"] = pd.to_datetime(c.fecha.dt.strftime("%Y-%m-%d") + np.where(c.turno == "A", " 07:00", " 19:00")).dt.tz_localize(tz)
    return c.set_index("ts")
def cambios_forro(df, pul, cfg, T=None):
    kw = cfg["eventos"].get("parada_kw", 200); forros = {1: [], 2: []}; desarmes = {1: [], 2: []}; posibles = {1: [], 2: []}
    for cr in (1, 2):
        p = df[f"p{cr}"]
        if T is not None and f"p{cr}" in T:
            p = pd.concat([p[p.index < T.index.min()], T[f"p{cr}"]])
        E = episodios_parada(p, kw); C = _registro_H(cfg, p.index.tz)
        h = C[f"H{cr}"].dropna() if C is not None else pd.Series(dtype=float); h = h[h.between(50, 800)]
        inicio_H = h.index.min() if len(h) else None; dh = h.diff()
        for t in dh[dh > 100].index:
            x = E[(E.h >= 4) & (E.t1 <= t + pd.Timedelta("12h")) & (E.t1 > t - pd.Timedelta("120h"))]
            if len(x):
                forros[cr].append(x.t1.max())
        if cr == 1 and len(pul):
            sal = pul.diff().abs()
            for _, e in E[E.h >= 4].iterrows():
                if sal.loc[e.t0 - pd.Timedelta("1h"): e.t1 + pd.Timedelta("1h")].max() > 500:
                    if any(abs(e.t1 - f) < pd.Timedelta("3D") for f in forros[1]):
                        continue
                    (forros if inicio_H is None or e.t1 < inicio_H else desarmes)[1].append(e.t1)
        if cr == 2:
            posibles[2] = [e.t1 for _, e in E[(E.h >= 12) & (E.t1 < p.index.max())].iterrows()
                           if not any(abs(e.t1 - f) < pd.Timedelta("3D") for f in forros[2])]
        for d in (forros, desarmes):
            r = sorted(set(d[cr])); d[cr] = [t for i, t in enumerate(r) if i == 0 or (t - r[i - 1]) > pd.Timedelta("3D")]
    return forros, desarmes, posibles
def backtest(P, cambios, desde="2025-03-01"):
    rows = []
    for cr in (1, 2):
        RR = pd.Series(cambios.get(cr, []), dtype="datetime64[ns, America/Lima]")
        Q = P[P.cr == cr].drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
        for i in range(1, len(Q)):
            a, b = Q.iloc[i - 1], Q.iloc[i]
            if b.ts < pd.Timestamp(desde, tz=b.ts.tz) or (b.ts - a.ts) < pd.Timedelta("1h"):
                continue
            cam = RR[(RR > a.ts) & (RR <= b.ts)]; ult = RR[RR <= a.ts].max() if (RR <= a.ts).any() else pd.NaT
            if len(cam):
                nv = float(curva(cr, (b.ts - cam.max()).total_seconds() / 3600)); cat = "cruza cambio de forros"
            elif pd.notna(ult) and (a.ts - ult) < VENTANA_CAMBIO:
                nv = a.css + float(curva(cr, (b.ts - ult).total_seconds() / 3600) - curva(cr, (a.ts - ult).total_seconds() / 3600)); cat = "post cambio (<10 d)"
            else:
                nv = a.css; cat = "normal"
            rows.append(dict(cr=cr, cat=cat, y=b.css, hold=a.css, nuevo=nv))
    W = pd.DataFrame(rows)
    return W.groupby(["cr", "cat"]).apply(lambda x: pd.Series(dict(n=len(x), rmse_hold=np.sqrt(((x.y - x.hold) ** 2).mean()),
                                                                 rmse_nuevo=np.sqrt(((x.y - x.nuevo) ** 2).mean())))).reset_index()
def seteos(cfg, TL=None):
    import os, pickle
    out = {1: [], 2: []}
    f = os.path.join(cfg["_salida"], "cache", "motores_ajuste.pkl")
    hist = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
    for cr, k in ((1, "hy1"), (2, "hy2")):
        partes = []
        if k in hist:
            h = hist[k]; partes.append(h[~h.index.duplicated()].astype(float))
        if TL is not None and f"set{cr}" in TL:
            partes.append(TL[f"set{cr}"].dropna().astype(float))
        if not partes:
            continue
        x = pd.concat(partes).sort_index(); x = x[~x.index.duplicated(keep="last")]
        ch = x[x.diff().fillna(1) != 0]; st = [t for t, v in ch.items() if v == 1]
        r = []
        for t in st:
            if not r or (t - r[-1]) > pd.Timedelta("2h"):
                r.append(t)
        out[cr] = r
    hist_pit = {}
    f2 = os.path.join(cfg["_salida"], "cache", "abrazadera.pkl")
    if os.path.exists(f2):
        hist_pit = pickle.load(open(f2, "rb"))
    SA = sesiones_abrazadera(TL, hist_pit)
    for cr in (1, 2):
        s = SA.get(cr)
        if s is None or not len(s):
            continue
        r = list(out[cr])
        for _, e in s.iterrows():
            _FIN_SESION[e.t0] = e.t1
            if not any(abs(e.t0 - t) <= pd.Timedelta("2h") for t in r):
                r.append(e.t0)
            else:
                t = min(r, key=lambda t: abs(e.t0 - t)); _FIN_SESION[t] = max(_FIN_SESION.get(t, t), e.t1)
        out[cr] = sorted(r)
    return out
def seteo_en(seteos_cr, t0, t1):
    return [t for t in seteos_cr if t0 <= t < t1]
PIT_LIBERADA_KPA = 2000
PIT_PRESURIZADA_KPA = 10000
SESION_SETEO = pd.Timedelta("45min")
FIRMA_VENTANA = pd.Timedelta("4h")
FIRMA_UMBRAL = dict(dPf=0.03, df=1.5)
def sesiones_abrazadera(TL, hist=None):
    out = {}
    for cr in (1, 2):
        partes = []
        if hist and cr in hist and len(hist[cr]):
            partes.append(hist[cr].astype(float))
        if TL is not None and f"pit{cr}" in TL:
            partes.append(TL[f"pit{cr}"].dropna().astype(float))
        if not partes:
            out[cr] = pd.DataFrame(columns=["t0", "t1", "n"]); continue
        x = pd.concat(partes).sort_index(); x = x[~x.index.duplicated(keep="last")]
        lib = x < PIT_LIBERADA_KPA
        if not lib.any():
            out[cr] = pd.DataFrame(columns=["t0", "t1", "n"]); continue
        g = lib.ne(lib.shift()).cumsum()
        ep = pd.DataFrame([(b.index.min(), b.index.max()) for _, b in lib.groupby(g) if b.iloc[0]], columns=["t0", "t1"])
        if len(ep):
            prev = ep.t0.map(lambda t: x[:t - pd.Timedelta("1min")].iloc[-1] if len(x[:t - pd.Timedelta("1min")]) else np.nan)
            ep = ep[((ep.t1 - ep.t0) <= pd.Timedelta("60min")) & (prev >= PIT_PRESURIZADA_KPA)].reset_index(drop=True)
        ses = []
        for _, e in ep.iterrows():
            if ses and (e.t0 - ses[-1]["t1"]) <= SESION_SETEO:
                ses[-1]["t1"] = max(ses[-1]["t1"], e.t1); ses[-1]["n"] += 1
            else:
                ses.append(dict(t0=e.t0, t1=e.t1, n=1))
        out[cr] = pd.DataFrame(ses)
    return out
_FIN_SESION = {}
def firma_seteo(T, cr, t0, t1=None, cfg=None):
    t1 = t1 if t1 is not None else t0 + pd.Timedelta("10min")
    kw = cfg["eventos"]["en_carga_kw"] if cfg else 500
    p, fs, lv = f"p{cr}", f"fs{cr}", f"lv{cr}"
    if T is None or not {p, fs, lv}.issubset(T.columns):
        return dict(dir="sin datos")
    def w(a, b):
        d = T.loc[a:b]; d = d[(d[p] > kw) & (d[lv].fillna(0) > 15) & (d[fs].fillna(0) > 20)]
        if len(d) < 20:
            return None
        return dict(Pf=float(np.log(d[p] / d[fs]).median()), f=float(d[fs].median()), P80=float(d.pP80.median()) if "pP80" in d else np.nan, n=len(d))
    a = w(t0 - FIRMA_VENTANA, t0 - pd.Timedelta("10min")); b = w(t1 + pd.Timedelta("10min"), t1 + FIRMA_VENTANA)
    if a is None or b is None:
        return dict(dir="sin carga", n_antes=a["n"] if a else 0, n_despues=b["n"] if b else 0)
    dPf, df, dP80 = b["Pf"] - a["Pf"], b["f"] - a["f"], b["P80"] - a["P80"]
    if dPf > FIRMA_UMBRAL["dPf"] and df < -FIRMA_UMBRAL["df"]:
        d = "cierre"
    elif dPf < -FIRMA_UMBRAL["dPf"] and df > FIRMA_UMBRAL["df"]:
        d = "apertura"
    else:
        d = "indefinida"
    return dict(dir=d, dPf=round(dPf, 3), df=round(df, 1), dP80=round(dP80, 1) if pd.notna(dP80) else None, n_antes=a["n"], n_despues=b["n"])
BANDA_EQUIPO = 0.7
SP_VALIDO = (8.0, 35.0)
def sp_hidroset(cfg, TL=None):
    import os, pickle
    f = os.path.join(cfg["_salida"], "cache", "sp_hidroset.pkl")
    hist = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
    out = {}
    for cr in (1, 2):
        d = {}
        for k in (f"csp{cr}", f"cpv{cr}"):
            partes = []
            if k in hist:
                partes.append(hist[k].astype(float))
            if TL is not None and k in TL:
                partes.append(TL[k].dropna().astype(float))
            if partes:
                x = pd.concat(partes).sort_index(); x = x[~x.index.duplicated(keep="last")]
                d[k[:3]] = x[x.diff().fillna(1) != 0]
        out[cr] = d
    return out
def _ultimo(s, t):
    s = s[:t]
    return (float(s.iloc[-1]), s.index[-1]) if len(s) else (np.nan, None)
def css_equipo(cfg, TL, seteos_por_cr, sph=None, P=None):
    sph = sph if sph is not None else sp_hidroset(cfg, TL)
    rows = []
    for cr in (1, 2):
        sp = sph.get(cr, {}).get("csp"); pv = sph.get(cr, {}).get("cpv")
        for t in seteos_por_cr.get(cr, []):
            r = dict(cr=cr, t=t, sp_antes=np.nan, sp_despues=np.nan, sp_cambio=False, pv_despues=np.nan, modo="manual", css_eq=np.nan, banda_eq=np.nan)
            if sp is not None and len(sp):
                a, _ = _ultimo(sp, t - pd.Timedelta("6h"))
                b, tb = _ultimo(sp, t + pd.Timedelta("3h"))
                r.update(sp_antes=a, sp_despues=b)
                w = sp[t - pd.Timedelta("6h"): t + pd.Timedelta("3h")]
                r["sp_cambio"] = bool(len(w)) and (np.isnan(a) or (w != a).any())
            if pv is not None and len(pv):
                q = pv[t + pd.Timedelta("20min"): t + pd.Timedelta("3h")]
                r["pv_despues"] = float(q.iloc[0]) if len(q) else _ultimo(pv, t + pd.Timedelta("3h"))[0]
            b = r["sp_despues"]
            if pd.notna(b) and SP_VALIDO[0] <= b <= SP_VALIDO[1]:
                if r["sp_cambio"]:
                    r.update(modo="sp cambiado", css_eq=b, banda_eq=BANDA_EQUIPO)
                elif pd.notna(r["pv_despues"]) and abs(r["pv_despues"] - b) <= 1.0:
                    r.update(modo="automático", css_eq=b, banda_eq=BANDA_EQUIPO)
                elif cr == 2:
                    r.update(modo="sp vigente", css_eq=b, banda_eq=1.0)
            rows.append(r)
    return pd.DataFrame(rows)
def plomadas_equipo(P, CE, T=None, cfg=None, horas=8, hist=None):
    if CE is None or CE.empty:
        return P
    add = []
    for _, r in CE[CE.modo.isin(["sp cambiado", "automático", "sp vigente"])].iterrows():
        p = P[(P.cr == r.cr) & (P.ts >= r.t - pd.Timedelta("3h")) & (P.ts <= r.t + pd.Timedelta(hours=horas))]
        if len(p):
            continue
        src = T if (T is not None and len(T) and r.t >= T.index.min()) else hist
        if src is not None and cfg is not None and f"p{r.cr}" in src:
            pw = src[f"p{r.cr}"].fillna(0).loc[r.t: r.t + pd.Timedelta("2h")]
            if len(pw) and not (pw > cfg["eventos"]["en_carga_kw"]).any():
                continue
        add.append(dict(ts=r.t + pd.Timedelta("10min"), cr=int(r.cr), css=float(r.css_eq), fuente="equipo",
                        ts_registro=r.t, hora=f"SP del hidroset ({r.modo})", seteo=True, clase="equipo"))
    if not add:
        return P
    out = pd.concat([P, pd.DataFrame(add)], ignore_index=True).sort_values(["cr", "ts"]).reset_index(drop=True)
    return out
def backtest_equipo(P, CE, seteos_por_cr):
    rows = []
    for cr in (1, 2):
        pa = P[(P.cr == cr) & (P.fuente != "equipo")].sort_values("ts")
        wa = pa[pa.clase == "whatsapp"] if "clase" in pa else pa[pa.fuente == "whatsapp"]
        ce = CE[CE.cr == cr].set_index("t") if len(CE) else pd.DataFrame()
        for t in seteos_por_cr.get(cr, []):
            w = wa[(wa.ts >= t - pd.Timedelta("3h")) & (wa.ts <= t + pd.Timedelta("10h"))]
            if not len(w):
                continue
            prev = pa[pa.ts < t - pd.Timedelta("3h")]
            r = ce.loc[t] if t in ce.index else None
            rows.append(dict(cr=cr, t=t, css_real=float(w.css.iloc[0]), persistencia=float(prev.css.iloc[-1]) if len(prev) else np.nan,
                             sp=float(r.sp_despues) if r is not None else np.nan, sp_cambio=bool(r.sp_cambio) if r is not None else False,
                             pv=float(r.pv_despues) if r is not None else np.nan, modo=r.modo if r is not None else "manual",
                             css_eq=float(r.css_eq) if r is not None else np.nan))
    return pd.DataFrame(rows)
def resumen_backtest_equipo(B):
    def q(e):
        e = e.dropna()
        return dict(n=int(len(e)), mediana_abs=round(float(e.abs().median()), 2), dentro_1mm=round(float((e.abs() <= 1).mean()), 2), dentro_2mm=round(float((e.abs() <= 2).mean()), 2)) if len(e) else dict(n=0)
    out = {}
    for cr in (1, 2):
        b = B[B.cr == cr]
        out[cr] = dict(persistencia=q(b.persistencia - b.css_real), sp=q(b.sp - b.css_real), sp_cambiado=q(b[b.sp_cambio].sp - b[b.sp_cambio].css_real),
                       equipo=q(b.css_eq - b.css_real), pv_contador=q(b.pv - b.css_real))
    return out