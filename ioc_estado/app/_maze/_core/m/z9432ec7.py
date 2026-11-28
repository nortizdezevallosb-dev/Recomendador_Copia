from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/peso_rec.py'
import numpy as np
import pandas as pd
TZ = "America/Lima"
SENS, JPMAX = 0.048, 36.5
ILIM = {"SAG1": 4000, "SAG2": 3950}
IEST = {"SAG1": "3ED263DB-FDDC-4B4E-AD4E-D194207A50BA", "SAG2": "54F94DAC-0FAB-47A7-824C-3C43E6994121"}
AXB = {"SAG1": "IOC.PILECAM.SAG1.AXB", "SAG2": "IOC.PILECAM.SAG2.AXB"}
KS = ["tph", "peso", "peso_tg", "peso_hi_dcs", "peso_lo_dcs", "lim_oper", "rpm", "rpm_hi", "p_pv", "p_slot", "p_delta", "k_pv"]
SOL = {"SAG1": ("0F142EC4-7444-EE90-B109-CD61C64732A9", "F6E8BFDB-6BCF-4A4D-B421-515E8327B196"),
       "SAG2": ("0F142EC4-7447-75A0-868C-0F343F2F470B", "EC7653C0-3131-48A2-A6D9-2C28053D98AC")}
SOL_EF = {"SAG1": dict(tph=4, ce=0.0, peb=5.0, peso=1.1), "SAG2": dict(tph=17, ce=-0.063, peb=6.5, peso=2.4)}
SOL_OBJ, SOL_MAX, SOL_MIN, SOL_PASO = 77.5, 78.0, 74.0, 0.5
REG = {0: "manda el SAG (más TPH)", 1: "mandan los pebbles (menos % pebbles)", 2: "manda otra cosa (menos kWh/t)"}
OBJ = {0: ("tph", True), 1: ("rp", False), 2: ("ce", False)}
_LIB, _IT = {}, {}
def _biblioteca(base, L):
    f = base / "analisis" / f"backtest_peso2_{L}.parquet"
    if L not in _LIB or _LIB[L][0] != f.stat().st_mtime:
        T = pd.read_parquet(f, columns=["axb", "Jb", "dias", "Jc", "tph", "ce", "sag", "rpm", "p_pv", "p_slot", "p_delta"])
        T = T.dropna(subset=["axb", "Jb", "dias", "Jc", "tph", "ce", "rpm"])
        T["rp"] = 100 * T.p_pv / T.tph
        peb = T.p_pv > (T.p_slot - T.p_delta.fillna(0)) - 30
        T["reg"] = np.where(T.sag, 0, np.where(peb.fillna(False), 1, 2))
        Z = T[["axb", "Jb", "dias"]].values.astype(float)
        _LIB[L] = (f.stat().st_mtime, T, Z.mean(0), Z.std(0))
    return _LIB[L][1:]
def _items(spy, apc, L):
    if L not in _IT:
        N = apc.nombres()
        nm = {N[f"{L}.{k}"]: k for k in KS if f"{L}.{k}" in N}; nm[N["hopper"]] = "hopper"; nm[AXB[L]] = "axb"
        q = spy.search(pd.DataFrame({"Name": list(nm)}), quiet=True).drop_duplicates("Name")
        q = q[q.Name.isin(list(nm))]
        it = pd.concat([q[["ID"]], pd.DataFrame({"ID": [IEST[L], *SOL[L]]})]).assign(Type="Signal").reset_index(drop=True)
        idn = dict(zip(q.ID, q.Name.map(nm))); idn[IEST[L]] = "I"; idn[SOL[L][0]] = "sol"; idn[SOL[L][1]] = "sol_sp"
        _IT[L] = (it, idn)
    return _IT[L]
def _actual(spy, apc, L, fin):
    it, idn = _items(spy, apc, L)
    R = spy.pull(it, start=fin - pd.Timedelta("3h"), end=fin, grid="5min", header="ID", quiet=True)
    R = R.rename(columns=idn).apply(pd.to_numeric, errors="coerce")
    R.index = R.index.tz_convert(TZ).tz_localize(None)
    R = R.ffill()
    a, u = R.iloc[-6:].mean(), R.iloc[-1].copy()
    h0 = R.iloc[:6].mean()
    for k in ("rpm", "peso", "axb", "p_pv"):
        if k in R:
            a[k + "_3h"] = float(h0[k])
    lims = ("peso_lo_dcs", "peso_hi_dcs", "lim_oper", "p_slot", "p_delta", "peso_tg", "rpm_hi", "sol_sp")
    ids = [i for i, k in idn.items() if k in lims]
    Q = spy.pull(pd.DataFrame({"ID": ids, "Type": "Signal"}), start=fin - pd.Timedelta(days=120), end=fin, grid=None,
                 header="ID", quiet=True).rename(columns=idn).apply(pd.to_numeric, errors="coerce")
    for k in lims:
        if k in Q and Q[k].notna().any():
            a[k] = u[k] = float(Q[k].dropna().iloc[-1])
    return a, u
CHT = {"p1": "PCS.P.CPE_CHANCADORAS.3220JI001.PV.PV_OUT.VALUE", "p2": "PCS.P.CPE_CHANCADORAS.3220JI002.PV.PV_OUT.VALUE",
       "g": "PCS.P.CPE_ALIMENTACION.3220WIT018.PV.PV_OUT.VALUE", "ret": "PCS.P.CPE_RETORNO.3220WIT148.PV.PV_OUT.VALUE",
       "hop": "PCS.P.CPE_CHANCADORAS.3220LIT045.PV.PV_OUT.VALUE"}
CSS_OBJ, CSS_TPH_MM = 15.0, (8, 20)
_CHI = {}
def _chancado(spy, base, fin):
    if "it" not in _CHI:
        q = spy.search(pd.DataFrame({"Name": list(CHT.values())}), quiet=True).drop_duplicates("Name")
        inv = {v: k for k, v in CHT.items()}
        _CHI["it"] = (q[["ID"]].assign(Type="Signal").reset_index(drop=True), dict(zip(q.ID, q.Name.map(inv))))
    it, idn = _CHI["it"]
    R = spy.pull(it, start=fin - pd.Timedelta("40min"), end=fin, grid="5min", header="ID", quiet=True)
    R = R.rename(columns=idn).apply(pd.to_numeric, errors="coerce").ffill()
    a = R.iloc[-6:].mean()
    hs = R["hop"].dropna() if "hop" in R else pd.Series(dtype=float)
    hop_d = float(hs.iloc[-1] - hs.iloc[0]) if len(hs) > 2 else 0.0
    css = {}
    f = base / "pebbles_cc" / "salida" / "css_estado.json"
    if f.exists() and (pd.Timestamp.now().timestamp() - f.stat().st_mtime) < 3 * 3600:
        import json
        for x in json.load(open(f)):
            css[x.get("cr")] = x
    crs = []
    for i, cr in ((1, "CR001"), (2, "CR002")):
        kw = float(a.get(f"p{i}", np.nan)); x = css.get(cr, {})
        v = x.get("css"); v = float(v) if v not in (None, 0, 0.0) else None
        crs.append({"cr": cr, "kw": None if pd.isna(kw) else round(kw), "carga": bool(kw > 450), "css": v,
                    "fuente": x.get("hora_plomada") or x.get("fuente"), "edad_h": x.get("edad_h"), "estado": x.get("estado")})
    try:
        import json
        EC = json.load(open(base / "pebbles_cc" / "entrada" / "estado_chancadoras.json", encoding="utf-8"))
    except Exception:
        EC = {}
    ahora = pd.Timestamp(fin).tz_convert(TZ).tz_localize(None) if pd.Timestamp(fin).tzinfo else pd.Timestamp(fin)
    for c in crs:
        ec = EC.get(c["cr"]) or {}
        fases = [(pd.Timestamp(x), pd.Timestamp(y), t) for x, y, t in ec.get("fases", [])]
        act = [z for z in fases if z[0] <= ahora < z[1]]
        if ec.get("estado") == "asentamiento" and act:
            c["asentamiento"] = f"asentamiento de forros nuevos ({act[0][2]}) hasta las {fases[-1][1]:%H:%M}"
            c["carga"] = True
            if not c.get("css") and ec.get("css_inicial_mm"):
                c["css"] = float(ec["css_inicial_mm"])
    n = sum(c["carga"] for c in crs)
    hop = float(a.get("hop", np.nan))
    pedir = None
    if n == 0:
        acc, tipo = "sin chancado en carga: el pebble se va a piso; priorizar arrancar una chancadora", "sin"
    elif n == 1:
        on = [c for c in crs if c["carga"]][0]; off = [c for c in crs if not c["carga"]][0]
        pide = bool(hop > 72 or (hop > 60 and hop_d >= 2))
        if pide:
            pedir = f"Hopper {hop:.0f} %" + (" y subiendo" if hop_d >= 2 else "") + f": cargar {off['cr']} ahora" + ("" if hop > 72 else " (no esperar 72 %)")
        acc = (f"una sola chancadora ({on['cr']}): mantener CSS (cerrar baja su capacidad a tope de potencia y llena el hopper)"
               + (f"; hopper {hop:.0f} %" + (f" y subiendo (+{hop_d:.0f} en 40 min)" if hop_d >= 2 else "")
                  + f": cargar {off['cr']} ahora; luego cerrar a {CSS_OBJ:.0f} mm" if pide else ""))
        tipo = "una"
    else:
        ab = [c for c in crs if c["css"] and c["css"] > CSS_OBJ + 1]
        if ab:
            mm = sum(c["css"] - CSS_OBJ for c in ab) / 2
            acc = (f"dos chancadoras en carga: cerrar {', '.join(c['cr'] + ' ' + format(c['css'], '.1f') for c in ab)} mm → {CSS_OBJ:.0f} mm"
                   f" ≈ −{CSS_TPH_MM[0] * mm:.0f} a −{CSS_TPH_MM[1] * mm:.0f} t/h de pebbles")
        else:
            acc = f"dos chancadoras en carga y CSS ≤ {CSS_OBJ + 1:.0f} mm: mantener"
        tipo = "dos"
        if ab and any(c["css"] > 20 for c in ab):
            acc += " · forros nuevos: cerrar de a 2–3 mm por turno"
    ase = [c for c in crs if c.get("asentamiento")]
    if ase:
        c = ase[0]; o = [x["cr"] for x in crs if x is not c]
        acc = (f"{c['cr']} en {c['asentamiento']}: no forzar carga ni cerrar CSS" + (f" (CSS {c['css']:.1f} mm)" if c.get("css") else "")
               + (f"; {o[0]} lleva el circuito." if any(x["carga"] and x["kw"] and x["kw"] > 450 for x in crs if x is not c) else f"; {o[0]} sin carga: cargarla para que lleve el circuito.")
               + f" Al terminar, cerrar de a 2–3 mm por turno hacia {CSS_OBJ:.0f} mm")
        tipo = "asent"
    return {"crs": crs, "n_carga": n, "tipo": tipo, "accion": acc, "g": None if pd.isna(a.get("g")) else round(float(a.g)),
            "ret": None if pd.isna(a.get("ret")) else round(float(a.ret)), "hopper": None if pd.isna(hop) else round(hop),
            "hop_d": round(hop_d, 1), "pedir_cr": pedir if tipo == "una" else None}
def _morrell24(DIR, L):
    f = DIR / "morrell_res_1h.parquet"
    if not f.exists():
        return None
    x = pd.read_parquet(f)
    x = x[(x.L == L) & (x.t > x.t.max() - pd.Timedelta("24h"))]
    return float(x.res.median()) if len(x) >= 12 else None
def _solidos(L, reg, a, u, plim, mres):
    if pd.isna(a.get("sol")):
        return None
    sp0 = float(u.sol_sp) if pd.notna(u.get("sol_sp")) else float(a.sol)
    ef = SOL_EF[L]
    obj, mot = sp0, ""
    if reg == 1:
        if L == "SAG1" and sp0 > 75.0:
            obj, mot = max(SOL_MIN, sp0 - SOL_PASO), "mandan pebbles: bajar 0.5 % (≈ −2.5 t/h de pebbles); palancas principales rpm y CSS"
        else:
            obj, mot = sp0, "mandan pebbles: no subir sólidos (+5–6 t/h de pebbles por 1 %); palancas principales rpm y CSS"
    elif L == "SAG2":
        if sp0 < SOL_OBJ:
            obj = min(SOL_OBJ, sp0 + SOL_PASO)
            mot = ("manda el SAG: subir hacia 77.5 % por TPH" if reg == 0 else "manda otra cosa: subir hacia 77.5 % por kWh/t") + " · pasos de 0.5 % cada 6 h"
        else:
            obj, mot = min(sp0, SOL_MAX), "en objetivo (77.5–78 %)"
    else:
        obj, mot = sp0, "SAG1: sin efecto comprobado en TPH ni kWh/t; mantener"
    if obj > sp0:
        frenos = []
        if mres is not None and mres < -4:
            frenos.append(f"Morrell {mres:+.1f} %: posible pozo de pulpa/taponamiento")
        if pd.notna(a.get("peso_hi_dcs")) and a.peso > a.peso_hi_dcs - 20:
            frenos.append("peso a < 20 t del HI DCS")
        if a.I > ILIM[L] - 150:
            frenos.append("corriente cerca del límite")
        if pd.notna(plim) and a.p_pv > plim - 30:
            frenos.append("pebbles a < 30 t/h de su límite")
        if a.hopper > 75:
            frenos.append("hopper de pebbles > 75 %")
        if frenos:
            obj, mot = sp0, "mantener: " + "; ".join(frenos)
    d = obj - sp0
    return {"sol": round(float(a.sol), 1), "sol_sp": round(sp0, 1), "sol_rec": round(obj, 1), "sol_motivo": mot,
            "sol_efecto": {k: round(v * d, 2 if k == "ce" else 1) for k, v in ef.items()} if abs(d) > 0.05 else None,
            "sol_ef_1pct": ef}
CAL = {"SAG1": {("rpm", "peb"): 0.5}, "SAG2": {("rpm", "peb"): 0.47, ("peso", "ce"): 0.47}}
SENS_AUD = {"SAG1": {"base": {"tph": 3075}, "rpm+": dict(tph=20, ce=0.21, peb=39), "rpm-": dict(tph=-22, ce=-0.20, peb=-35),
                     "peso+": dict(tph=2, ce=0.05, peb=4), "peso-": dict(tph=-1, ce=-0.06, peb=-24)},
            "SAG2": {"base": {"tph": 2930}, "rpm+": dict(tph=36, ce=0.21, peb=79), "rpm-": dict(tph=-40, ce=-0.22, peb=-57),
                     "peso+": dict(tph=-26, ce=0.08, peb=5), "peso-": dict(tph=21, ce=-0.09, peb=4)}}
MIN_GAN = {0: ("tph", 10.0), 1: ("peb", -5.0), 2: ("ce", -0.03)}
def _sens(DIR, L):
    import json
    import time
    f = DIR / "sens_modelos.json"
    try:
        if f.exists() and time.time() - f.stat().st_mtime < 6 * 3600:
            S = json.load(open(f, encoding="utf-8"))
            if L in S and "error" not in S[L]:
                return S[L], "simulador " + S.get("t", "")[-5:]
    except Exception:
        pass
    return SENS_AUD[L], "simulador (auditoría 07-nov)"
def _efecto(L, S, dr, dw, ds):
    c = CAL[L]
    o = {"tph": 0.0, "ce": 0.0, "peb": 0.0}
    if dr:
        e = S["rpm+" if dr > 0 else "rpm-"]
        for q in o:
            o[q] += e[q] * abs(dr) / 0.25 * c.get(("rpm", q), 1.0)
    if dw:
        for q in o:
            m = (S["peso+"][q] - S["peso-"][q]) / 40.0
            o[q] += m * dw * c.get(("peso", q), 1.0)
    if ds:
        for q in o:
            o[q] += SOL_EF[L][q] * ds
    return o
NOM_R = {"peso": "peso", "pebbles": "pebbles", "potencia": "potencia"}
def _tph_target(L, ap):
    t = (ap or {}).get("techo") or {}
    h = {k: v for k, v in (t.get("holgura") or {}).items() if v is not None}
    lim = ap.get("lim_oper"); tph = ap.get("tph")
    otras = {k: float(v) for k, v in h.items() if k in NOM_R}
    if lim is None:
        return None
    lim = float(lim)
    base = {"actual": lim, "causa": t.get("causa"), "holguras": {x: round(v) for x, v in h.items()}, "sube": 0, "fijo": True}
    o = ap.get("optimizador") or {}
    opt = o.get("objetivo")
    if o.get("conectado") and opt is not None and float(opt) < lim - 30 and tph is not None and float(tph) >= float(opt) - 60:
        cerca = ""
        if otras:
            k0 = min(otras, key=otras.get)
            if otras[k0] < 60:
                cerca = f"; {NOM_R[k0]} a {otras[k0]:.0f} t/h de su límite"
        return {**base, "manda": True, "optimizador": round(float(opt)),
                "texto": f"El optimizador de planta tiene el TPH en {float(opt):.0f} t/h, {lim - float(opt):.0f} t/h bajo el target{cerca}"}
    manda = t.get("causa") == "lim" or str(ap.get("restriccion") or "").startswith("target de TPH")
    if not manda or not otras:
        return {**base, "manda": False}
    k = min(otras, key=otras.get); hol = otras[k]
    return {**base, "manda": True, "luego": k, "holgura_luego": round(hol),
            "texto": f"En el techo: target de TPH {lim:.0f} t/h. Sostenerlo; "
                    + (f"ojo: {NOM_R[k]} ya está en su límite" if hol <= 10 else f"lo siguiente que limitaría es {NOM_R[k]} ({hol:.0f} t/h de holgura)")}
def _frenazo(L, ap, a, plim):
    s = (ap or {}).get("serie") or {}
    pe, hi, rp = s.get("peso") or [], s.get("peso_hi") or [], s.get("rpm") or []
    n = min(len(pe), len(hi), len(rp))
    pe, hi, rp = pe[n - 36:n], hi[n - 36:n], rp[n - 36:n]
    tq = [p is not None and h is not None and p >= h - 1 for p, h in zip(pe, hi)]
    ini = [i for i, x in enumerate(tq) if x and (i == 0 or not tq[i - 1])]
    rpm_al = None
    if ini:
        w = [v for v in rp[ini[-1]:ini[-1] + 7] if v is not None]
        rpm_al = max(w) if w else None
    pk = (ap or {}).get("peso") or {}
    hapc = pk.get("hi_apc")
    p2 = (ap or {}).get("peso_v2") or {}
    p90 = [v for v in (p2.get("p90") or [])[:2] if v is not None]
    toca = bool(((ap or {}).get("peso_modelo") or {}).get("toca_limite_apc"))
    riesgo = bool(hapc is not None and ((p90 and max(p90) >= hapc) or toca))
    out = {"toques_3h": len(ini), "riesgo": riesgo, "hi_apc": hapc, "p90_60": round(max(p90), 1) if p90 else None}
    if not (riesgo or len(ini) >= 2):
        return out
    q = [f"el peso tocó el límite del APC ({hapc:.0f} t) {len(ini)} {'vez' if len(ini) == 1 else 'veces'} en 3 h"] if ini else []
    if riesgo:
        q.append(f"el pronóstico (p90) llega a {max(p90):.0f} t en la próxima hora" if p90 else "el modelo del APC prevé tocar el límite")
    txt = "Riesgo de que el APC baje TPH por peso: " + "; ".join(q)
    rpm_now = float(a.rpm)
    hol_peb = (plim - float(a.p_pv)) if pd.notna(plim) else 999
    piso = round(max(rpm_al, rpm_now) * 20) / 20 if rpm_al is not None else None
    dpeb = (piso - rpm_now) * {"SAG1": 74.0, "SAG2": 127.0}[L] if piso is not None else 0.0
    if False and piso is not None and hol_peb >= 60 and dpeb <= hol_peb - 40:
        out["rpm_piso"] = piso
        txt += f" → no dejar bajar la RPM de {piso:.2f} (con esa RPM el APC alivió el peso; pebbles +{dpeb:.0f} t/h, holgura {hol_peb:.0f} t/h)"
    out["texto"] = txt
    return out
def _aviso_peb(a, plim):
    g = lambda k: float(a.get(k, np.nan))
    dr, dw = g("rpm") - g("rpm_3h"), g("peso") - g("peso_3h")
    dax, dp = g("axb") - g("axb_3h"), g("p_pv") - g("p_pv_3h")
    sube = (dr >= 0.15) or (dw >= 15)
    duro = (dax <= -1.0) or (dp >= 20)
    cerca = pd.isna(plim) or g("p_pv") > plim - 150
    if not (sube and duro and cerca):
        return None
    q = []
    if dr >= 0.15:
        q.append(f"RPM +{dr:.2f}")
    if dw >= 15:
        q.append(f"peso +{dw:.0f} t")
    m = [f"Axb {dax:+.1f}"] if dax <= -1 else []
    if dp >= 20:
        m.append(f"pebbles +{dp:.0f} t/h")
    lim = f" (límite {plim:.0f})" if pd.notna(plim) else ""
    return {"texto": f"Aviso pebbles: {' y '.join(q)} en 3 h con mineral más duro ({', '.join(m)}); pebbles {g('p_pv'):.0f} t/h{lim}"
                     f" → no subir RPM y bajar sólidos 0.5 %",
            "d_rpm_3h": round(dr, 2), "d_peso_3h": round(dw), "d_axb_3h": round(dax, 1), "d_peb_3h": round(dp)}
def _modelo(L, reg, a, u, r, nb, Jc, peso, wpm, plim, rpm_hi, pv2_bloq, DIR):
    S, fuente = _sens(DIR, L)
    tg = float(u.peso_tg)
    I_alta = a.I > ILIM[L] - 150
    R = [0.0]
    if a.rpm - 0.25 >= 8.0:
        R.append(-0.25)
    if not I_alta and (rpm_hi is None or a.rpm + 0.25 <= rpm_hi + 0.25 + 1e-6):
        R.append(0.25)
    ap = r.get("_ap") or {}
    try:
        off = float(ap["hi_apc"]) - float(ap["target"])
        off = off if 5 <= off <= 40 else 15.0
    except Exception:
        off = 15.0
    centro = (float(a.peso_hi_dcs) + float(a.peso_lo_dcs)) / 2
    rest = (ap.get("holgura_tph") is not None and float(ap["holgura_tph"]) <= 5
            and ap.get("margen_ss_t") is not None and float(ap["margen_ss_t"]) <= 3)
    jobj = r.get("Jc_obj")
    sube_ok = (tg < centro - 5 and jobj is not None and Jc < float(jobj) - 1
               and (pd.isna(plim) or a.p_pv < plim - 50) and not I_alta)
    W = [0.0]
    for dw in (-20.0, -10.0, 10.0, 20.0):
        w = tg + dw
        if w < a.peso_lo_dcs + 5:
            continue
        if dw > 0 and (pv2_bloq or I_alta or w > wpm or w + off > a.peso_hi_dcs - 30):
            continue
        if dw > 0 and rest and (not sube_ok or dw > 10):
            continue
        W.append(dw)
    D = [0.0]
    if r.get("sol_sp") is not None:
        sp = r["sol_sp"]
        if r.get("sol_rec", sp) > sp + 0.05:
            D.append(SOL_PASO)
        if sp - SOL_PASO >= SOL_MIN:
            D.append(-SOL_PASO)
    if L == "SAG2" and r.get("_causa") in ("lim", "peso"):
        D = [x for x in D if x <= 0]
    av = _aviso_peb(a, plim)
    if av:
        R = [x for x in R if x <= 0]
        D = [x for x in D if x <= 0]
    base_tph = float((S.get("base") or {}).get("tph") or a.tph)
    holg = base_tph - float(a.tph)
    ESC = [("ahora", S)] + [(k, v) for k, v in (S.get("esc") or {}).items()
                            if isinstance(v, dict) and all(x in v for x in ("rpm+", "rpm-", "peso+", "peso-"))]
    q, lim = MIN_GAN[reg]
    cands = []
    for dr in R:
        for dw in W:
            for ds in D:
                n = (dr != 0) + (dw != 0) + (ds != 0)
                Jn = Jc + (tg + dw - peso) * SENS if dw else Jc
                rn = a.rpm + dr
                if n:
                    k = int((((nb.Jc - Jn).abs() <= 1.0) & ((nb.rpm - rn).abs() <= 0.2)).sum())
                    if k < 15:
                        continue
                else:
                    k = None
                es, ok = [], True
                for nom, Sk in ESC:
                    e = _efecto(L, Sk, dr, dw, ds)
                    if reg == 0:
                        if n and pd.notna(plim) and a.p_pv + e["peb"] > plim - 30 and e["peb"] > 0:
                            ok = False
                        sc = e["tph"] - 5 * n
                    elif reg == 1:
                        if n and e["tph"] < -max(15.0, holg):
                            ok = False
                        sc = -e["peb"] - 2 * n - 50 * max(0.0, e["ce"] - 0.05)
                    else:
                        if n and (e["peb"] > 5 or e["tph"] < -max(10.0, holg)):
                            ok = False
                        sc = -100 * e["ce"] - 1 * n
                    es.append((nom, e, sc, (e[q] >= lim) if q == "tph" else (e[q] <= lim)))
                if not ok:
                    continue
                e0 = es[0][1]
                cands.append({"d_rpm": dr, "d_peso": dw, "d_sol": ds, "n": n, "score": round(min(x[2] for x in es), 2), "horas_hist": k,
                              "gana_todos": all(x[3] for x in es),
                              "pred": {"tph": round(e0["tph"]), "ce": round(e0["ce"], 2), "peb": round(e0["peb"])},
                              "pred_esc": {nom: {"tph": round(e["tph"]), "ce": round(e["ce"], 2), "peb": round(e["peb"])} for nom, e, _, _ in es}})
    cands.sort(key=lambda c: -c["score"])
    mejor = next((c for c in cands if c["n"] == 0), None)
    for c in cands:
        if c["n"] and c["gana_todos"] and c["score"] > 0:
            mejor = c
            break
    apc_txt = None
    if rest:
        c10 = [c for c in cands if c["d_peso"] == 10.0 and c["d_rpm"] == 0 and c["d_sol"] == 0]
        if sube_ok and c10 and all(v["tph"] >= -5 and v["peb"] <= 15 for v in c10[0]["pred_esc"].values()) and not av:
            mejor = c10[0]
            apc_txt = (f"Restringe peso del APC (límite {tg + off:.0f} t) y la carga está bajo su objetivo ({Jc:.1f} vs {float(jobj):.1f} %):"
                       f" subir target 10 t, el APC mantiene ±{off:.0f} t → límite {tg + 10 + off:.0f} t, {a.peso_hi_dcs - tg - 10 - off:.0f} t bajo el HI DCS")
        elif tg < centro - 5:
            why = (f"la carga ya está en su objetivo ({Jc:.1f} vs {float(jobj):.1f} %)" if (jobj is not None and Jc >= float(jobj) - 1) else
                   "pebbles cerca del límite" if (pd.notna(plim) and a.p_pv >= plim - 50) else
                   "corriente alta" if I_alta else "el modelo no gana TPH")
            apc_txt = f"Restringe peso del APC (límite {tg + off:.0f} t): no subir target, {why}"
    if av and (mejor is None or mejor["d_sol"] >= 0) and -SOL_PASO in D:
        c2 = [c for c in cands if c["d_sol"] < 0 and c["d_rpm"] <= 0]
        if c2:
            mejor = c2[0]
        else:
            e0 = _efecto(L, S, 0.0, 0.0, -SOL_PASO)
            mejor = {"d_rpm": 0.0, "d_peso": 0.0, "d_sol": -SOL_PASO, "n": 1, "score": None, "horas_hist": None, "gana_todos": False,
                     "pred": {"tph": round(e0["tph"]), "ce": round(e0["ce"], 2), "peb": round(e0["peb"])}}
    return {**(mejor or {"d_rpm": 0.0, "d_peso": 0.0, "d_sol": 0.0, "n": 0, "pred": {"tph": 0, "ce": 0, "peb": 0}}),
            "objetivo": REG[reg], "fuente": fuente, "aviso_peb": av, "apc_peso": apc_txt, "apc_rango_t": round(off, 1), "mineral": S.get("mineral"), "finos": S.get("finos"), "robusto": len(ESC) > 1, "holgura_energia": round(holg),
            "alternativas": [c for c in cands if c is not mejor][:3], "evaluadas": len(cands),
            "historia": {"w_rec": r.get("w_rec"), "rpm_tope": r.get("rpm_tope"), "sol_rec": r.get("sol_rec"), "motivo": r.get("motivo")}}
def _aplicar(L, r, m, a, u, peso, rpm_hi):
    tg = float(u.peso_tg)
    p = m["pred"]
    txt = f"modelo: TPH {p['tph']:+.0f} t/h · kWh/t {p['ce']:+.2f} · pebbles {p['peb']:+.0f} t/h"
    r["w_rec"] = 5 * round((tg + m["d_peso"]) / 5)
    r["Jc_rec"] = round(r["Jc"] + (r["w_rec"] - peso) * SENS, 1) if m["d_peso"] else r["Jc"]
    r["motivo"] = (f"modelo ({m['fuente']}): " + ("mantener" if not m["d_peso"] else f"{m['d_peso']:+.0f} t")
                   + (f" · {m['horas_hist']} h reales parecidas" if m.get("horas_hist") else ""))
    if m["d_rpm"]:
        t = float(a.rpm) + m["d_rpm"]
        r["rpm_tope"] = round(max(t, rpm_hi) if (m["d_rpm"] > 0 and rpm_hi is not None) else t, 2)
        r["rpm_motivo"] = f"modelo: {m['d_rpm']:+.2f} rpm"
    else:
        r["rpm_tope"] = rpm_hi if rpm_hi is not None else round(float(a.rpm), 2)
        r["rpm_motivo"] = "modelo: mantener"
    if r.get("sol_sp") is not None:
        r["sol_rec"] = round(r["sol_sp"] + m["d_sol"], 1)
        r["sol_efecto"] = {k: round(v * m["d_sol"], 2 if k == "ce" else 1) for k, v in SOL_EF[L].items()} if m["d_sol"] else None
        r["sol_motivo"] = ("modelo: " + (f"{m['d_sol']:+.1f} % · " + str(r.get("sol_motivo") or "") if m["d_sol"] else "mantener (otra palanca rinde más o no hay ganancia)"))[:160]
    m["texto"] = txt
    r["modelo"] = m
def _mejor(nb, y, por, mx, nmin):
    g = nb.groupby(por)[y].agg(["size", "mean"])
    g = g[g["size"] >= nmin]
    if g.empty:
        return None
    return float(g["mean"].idxmax() if mx else g["mean"].idxmin())
def recomendar(spy, apc, J, DIR, BASE) -> dict:
    fin = pd.Timestamp.now(tz=TZ)
    out = {}
    try:
        ch = _chancado(spy, BASE, fin)
    except Exception as e:
        ch = {"error": str(e)[:200]}
    for L in ("SAG1", "SAG2"):
        ln = (J.get("lineas") or {}).get(L)
        if ln is None:
            continue
        try:
            a, u = _actual(spy, apc, L, fin)
            if pd.isna(a.get("peso_lo_dcs")) or pd.isna(a.get("peso_hi_dcs")):
                raise ValueError("sin límites de peso del DCS")
            E = pd.read_parquet(DIR / f"estado_1min_{L}.parquet").iloc[-30:].apply(pd.to_numeric, errors="coerce").mean(numeric_only=True)
            Jc = 100 * float(E["J"]); Jb = 100 * float(E["BOLAS_T"] / (E["V_LIBRE_M3"] * 0.6 * 7.8))
            ini = pd.Timestamp((ln.get("llenado_camp") or {}).get("inicio"))
            dias = (fin.tz_localize(None) - ini).total_seconds() / 86400
            plim = a.p_slot - (a.p_delta if pd.notna(a.p_delta) else 0)
            if a.tph < a.lim_oper - 50 and not (a.p_pv > plim - 30) and a.hopper < 80:
                reg = 0
            elif a.p_pv > plim - 30:
                reg = 1
            else:
                reg = 2
            y, mx = OBJ[reg]
            T, mu, sd = _biblioteca(BASE, L)
            S = T[T.reg == reg]
            z = (np.array([a.axb, Jb, dias]) - mu) / sd
            d = (((S[["axb", "Jb", "dias"]].values - mu) / sd - z) ** 2).sum(1)
            nb = S.iloc[np.argsort(d)[:400]]
            jobj = _mejor(nb, y, nb.Jc.round(), mx, 10 if reg == 0 else 25)
            if jobj is None:
                raise ValueError("sin análogos suficientes")
            peso = float(a.peso)
            w = peso + (jobj - Jc) / SENS; motivo = "análogos"
            if reg == 1:
                w, motivo = float(u.peso_tg), "mandan pebbles: mantener (el peso no baja pebbles)"
            jpm = 100 * float(E["J_PMAX"]) if "J_PMAX" in E and pd.notna(E["J_PMAX"]) else JPMAX
            if L == "SAG2":
                jpm = max(jpm, 38.0)
            wpm = peso + (jpm - Jc) / SENS - 60
            if w > wpm: w, motivo = wpm, "margen a potencia máxima (Jc " + f"{jpm:.1f}" + " %)"
            pv2 = (((J.get("apc") or {}).get("lineas") or {}).get(L) or {}).get("peso_v2") or {}
            g_pv2 = None
            if not pv2.get("error") and pv2.get("p90"):
                hd = pv2.get("hi_dcs") or float(a.peso_hi_dcs)
                pmx = max(pv2["p90"] + [pv2.get("max15_p90") or 0])
                if (pv2.get("riesgo_dcs15") or pmx >= hd - 30) and w > float(u.peso_tg):
                    w, motivo = float(u.peso_tg), "pronóstico de peso v2 llega a " + f"{pmx:.0f}" + " t (HI DCS " + f"{hd:.0f}" + "): no subir"
                g_pv2 = {"p90_max": round(pmx, 1), "hi_dcs": hd, "riesgo15": bool(pv2.get("riesgo_dcs15"))}
            if a.I > ILIM[L] - 150 and w > peso - 10: w, motivo = peso - 10, "corriente cerca del límite"
            if w > a.peso_hi_dcs - 30: w, motivo = a.peso_hi_dcs - 30, "HI DCS"
            if w < a.peso_lo_dcs + 5: w, motivo = a.peso_lo_dcs + 5, "LO DCS"
            w = 5 * round(w / 5)
            Jc_rec = Jc + (w - peso) * SENS
            k = nb[(nb.Jc - jobj).abs() <= 2]
            rb = _mejor(k, y, (np.floor(k.rpm / 0.25) * 0.25).round(2), mx, 15)
            rpm_hi = round(float(a.rpm_hi), 2) if pd.notna(a.get("rpm_hi")) else None
            rpm_top = rpm_mot = None
            if L == "SAG1" and reg == 1:
                rb, rpm_mot = None, "sin validación (SAG1 con pebbles mandando)"
            if rb is not None:
                rpm_top, rpm_mot = rb + 0.25, "análogos"
                if Jc - Jc_rec > 1.5 and rpm_top < a.rpm:
                    rpm_top, rpm_mot = float(a.rpm), "primero bajar peso"
                if a.I > ILIM[L] - 150 and rpm_top > a.rpm - 0.1:
                    rpm_top, rpm_mot = float(a.rpm) - 0.1, "corriente cerca del límite"
                if rpm_hi is not None and rpm_top > rpm_hi:
                    rpm_top, rpm_mot = rpm_hi, "límite alto APC"
                if rpm_top < 8.0:
                    rpm_top, rpm_mot = 8.0, "piso 8.0 rpm"
                rpm_top = round(rpm_top * 20) / 20
            r = {"t": f"{fin:%Y-%m-%d %H:%M}", "w_rec": w, "tg": float(u.peso_tg), "peso": round(peso, 1),
                 "Jc": round(Jc, 1), "Jc_rec": round(Jc_rec, 1), "Jc_obj": jobj, "Jb": round(Jb, 1),
                 "regimen": REG[reg], "motivo": motivo, "jpmax": round(jpm, 1), "peso_pmax": round(peso + (jpm - Jc) / SENS), "pv2": g_pv2,
                 "lo_dcs": float(a.peso_lo_dcs), "hi_dcs": float(a.peso_hi_dcs), "axb": round(float(a.axb), 1),
                 "dias": round(dias, 1), "tph": round(float(a.tph)), "ce": round(float(a.k_pv) * 1000 / float(a.tph), 2) if a.tph > 0 else None,
                 "I": round(float(a.I)), "rpm": round(float(a.rpm), 2), "rpm_hi": rpm_hi, "rpm_tope": rpm_top,
                 "rpm_banda": [rb, rb + 0.25] if rb is not None else None, "rpm_motivo": rpm_mot,
                 "peb": round(float(a.p_pv)), "peb_lim": round(float(plim)) if pd.notna(plim) else None,
                 "rp": round(100 * float(a.p_pv) / float(a.tph), 1) if a.tph > 0 else None}
            try:
                s = _solidos(L, reg, a, u, plim, _morrell24(DIR, L))
                if s:
                    r.update(s)
            except Exception as e:
                r["sol_motivo"] = f"error: {str(e)[:120]}"
            try:
                pv2_bloq = bool(g_pv2 and (g_pv2["riesgo15"] or g_pv2["p90_max"] >= g_pv2["hi_dcs"] - 30))
                apl = ((J.get("apc") or {}).get("lineas") or {}).get(L) or {}
                r["_ap"] = apl.get("peso") or {}
                r["_causa"] = (apl.get("techo") or {}).get("causa")
                try:
                    r["tph_target"] = _tph_target(L, apl)
                except Exception as e:
                    r["tph_target"] = {"error": str(e)[:120]}
                if (r.get("tph_target") or {}).get("manda") and (r.get("tph_target") or {}).get("optimizador") is None and reg == 2:
                    r["regimen"] = "en el techo de TPH: sostenerlo con menos kWh/t"
                m = _modelo(L, reg, a, u, r, nb, Jc, peso, wpm, plim, rpm_hi, pv2_bloq, DIR)
                r.pop("_ap", None); r.pop("_causa", None)
                if m.get("apc_peso"):
                    r["apc_peso"] = m["apc_peso"]
                _aplicar(L, r, m, a, u, peso, rpm_hi)
                try:
                    fz = _frenazo(L, apl, a, plim)
                    r["frenazo"] = fz
                    if fz.get("texto"):
                        r["regimen"] = "en el techo de TPH: evitar que el APC lo baje por peso"
                        if fz.get("rpm_piso"):
                            r["rpm_piso"] = fz["rpm_piso"]
                        jo = r.get("Jc_obj"); tg0 = float(u.peso_tg)
                        off = (m.get("apc_rango_t") or 15.0)
                        if (m.get("d_peso", 0) == 0 and jo is not None and r["Jc"] + 10 * SENS <= float(jo) + 0.1
                                and tg0 + 10 + off <= float(a.peso_hi_dcs) - 30 and not (r.get("pv2") or {}).get("riesgo15")):
                            Sx, _ = _sens(DIR, L)
                            e = _efecto(L, Sx, 0.0, 10.0, 0.0)
                            if e["tph"] >= -5 and (pd.isna(plim) or float(a.p_pv) + e["peb"] < plim - 30):
                                r["w_rec"] = int(tg0 + 10); r["Jc_rec"] = round(r["Jc"] + 10 * SENS, 1)
                                r["motivo"] = f"evitar frenazo: +10 t sube el límite del APC a {tg0 + 10 + off:.0f} t; la carga queda en {r['Jc_rec']:.1f} % (obj. {float(jo):.0f} %)"
                                m["d_peso"] = 10.0
                                m["pred"] = {"tph": round(e["tph"]), "ce": round(e["ce"], 2), "peb": round(e["peb"])}
                except Exception as e:
                    r["frenazo"] = {"error": str(e)[:120]}
                if m.get("aviso_peb"):
                    r["aviso_peb"] = m["aviso_peb"]["texto"]
                    r["rpm_tope"] = min(float(r.get("rpm_tope") or 99), round(float(a.rpm), 2))
                    r["rpm_motivo"] = "aviso pebbles: no subir RPM"
            except Exception as e:
                r["modelo"] = {"error": f"{type(e).__name__}: {e}"[:160]}
            out[L] = r
        except Exception as e:
            out[L] = {"error": str(e)[:200]}
    f = DIR / "peso_rec_log.parquet"
    filas = [{"L": L, **{k: v for k, v in r.items() if not isinstance(v, (list, dict))}} for L, r in out.items() if "error" not in r]
    if filas:
        N = pd.DataFrame(filas); N["t"] = pd.to_datetime(N["t"])
        Lg = pd.concat([pd.read_parquet(f), N]) if f.exists() else N
        Lg = Lg[Lg.t > Lg.t.max() - pd.Timedelta(days=90)]
        Lg.to_parquet(f)
        for L in out:
            if "error" in out[L]:
                continue
            x = Lg[Lg.L == L].set_index("t")
            ag = {c: "mean" for c in ("Jc", "Jc_rec", "tph", "ce", "rp", "rpm", "rpm_tope") if c in x}
            ag["regimen"] = "last"
            h = x.resample("1h").agg(ag).dropna(subset=["Jc", "Jc_rec", "tph"])
            h["dist"] = (h.Jc - h.Jc_rec).abs()
            v = {"desde": f"{x.index.min():%Y-%m-%d %H:%M}", "horas": int(len(h)),
                 "seguido_pct": round(100 * float((h.dist <= 0.5).mean()), 0) if len(h) else None}
            if "rpm_tope" in h and h.rpm_tope.notna().any():
                hr = h.dropna(subset=["rpm_tope"])
                v["rpm_bajo_tope_pct"] = round(100 * float((hr.rpm <= hr.rpm_tope + 0.05).mean()), 0)
            if len(h) >= 48:
                for reg, (y, _) in OBJ.items():
                    Y = h[h.regimen == REG[reg]]
                    if y not in Y:
                        continue
                    c, l = Y[Y.dist <= 0.5][y], Y[Y.dist >= 1.5][y]
                    if len(c) >= 12 and len(l) >= 12:
                        v[{"tph": "tph", "rp": "peb_pct", "ce": "kwht"}[y] + "_cerca_menos_lejos"] = round(float(c.mean() - l.mean()), 2)
            out[L]["sombra"] = v
    for L, r in out.items():
        r["chancado"] = ch
        ln = (J.get("lineas") or {}).get(L)
        if ln is not None:
            ln["peso_rec"] = r
    return out