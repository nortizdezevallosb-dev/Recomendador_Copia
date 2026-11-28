import numpy as np
import pandas as pd
from .setting import f13
class Circuito:
    def __init__(self, cfg, k1, k2, s1, kh):
        c = cfg["circuito"]
        self.T = np.array(c["capacidad_tabla"], float)
        self.Pmax, self.P0 = c["Pmax_kw"], cfg["setting"]["P0_kw"]
        self.E16, self.n = c["E16_kwh_t"], c["n_ecs"]
        self.tau, self.dead = c["tau_min"], c["muerto_min"]
        self.k1, self.k2, self.s1, self.kh = k1, k2, s1, kh
        self.solo_potencia = c.get("capacidad", "potencia") == "potencia"
    @property
    def kbar(self):
        return self.k1 * self.s1 + self.k2 * (1 - self.s1)
    def qcap(self, css):
        css = np.asarray(css, float)
        qpow = (self.Pmax - self.P0) / (self.E16 * (css / 16) ** (-self.n))
        if self.solo_potencia:
            return qpow
        return np.minimum(qpow, np.interp(css, self.T[:, 0], (self.T[:, 1] + self.T[:, 2]) / 2))
    def estado(self, G0, css1, css2=None, on1=True, on2=False):
        c1 = float(self.qcap(css1)) if on1 else 0.0
        c2 = float(self.qcap(css2)) if (on2 and css2 is not None) else 0.0
        cap = c1 + c2
        w1 = c1 / cap if cap > 0 else 0.0
        fm = (w1 * float(f13(css1)) if on1 else 0) + ((1 - w1) * float(f13(css2)) if on2 else 0)
        r = self.kbar * fm
        gen = G0 / (1 - r)
        if cap >= gen:
            return dict(gen=float(gen), ret=float(gen), cap=float(cap), r=float(r), dh=0.0)
        gen = G0 + r * cap
        return dict(gen=float(gen), ret=float(cap), cap=float(cap), r=float(r), dh=float((gen - cap) / self.kh))
    def umbral_G0(self, css=16.0):
        cap = float(self.qcap(css)); return cap * (1 - self.kbar * float(f13(css)))
    def recomendar(self, G0, css_1=16.0, css_2=13.0):
        e1 = self.estado(G0, css_1)
        if e1["dh"] == 0:
            return "1 chancadora", e1
        e2 = self.estado(G0, css_2, css_2, True, True)
        return ("2 chancadoras" if e2["dh"] == 0 else "2 chancadoras + bajar fresca"), e2
    def simular(self, G0_fn, estrategia, H0=58.0, horas=8, dt=1 / 60, hsp=None):
        n = int(horas / dt); H = H0
        rec = self.kbar * float(f13(16.0)) * min(float(self.qcap(16.0)), G0_fn(0) / (1 - self.kbar * float(f13(16.0))))
        buf = [rec] * (int(self.dead) + 1); on = (True, 16.0, False, 16.0)
        out = {k: np.zeros(n) for k in ["t", "H", "gen", "ret", "cap", "on2"]}
        for i in range(n):
            t = i * dt; on = estrategia(t, H, on); on1, c1, on2, c2 = on
            q1 = float(self.qcap(c1)) if on1 else 0.0; q2 = float(self.qcap(c2)) if on2 else 0.0; cap = q1 + q2
            w1 = q1 / cap if cap > 0 else 0.0
            fm = (w1 * float(f13(c1)) if on1 else 0) + ((1 - w1) * float(f13(c2)) if on2 else 0)
            gen = G0_fn(t) + rec
            ret = (cap if H > 3 else min(cap, gen)) if (hsp is None or not on2) else float(np.clip(gen + (H - hsp) * self.kh / 0.5, 0, cap))
            buf.append(self.kbar * fm * ret); rec += (buf.pop(0) - rec) * (dt * 60 / self.tau)
            H = float(np.clip(H + (gen - ret) / self.kh * dt, 0, 100))
            for k, v in zip(out, [t, H, gen, ret, cap, float(on2)]):
                out[k][i] = v
        return out
def G0_actual(df, r_total, dias):
    d = df.loc[df.index.max() - pd.Timedelta(days=dias):]
    g0 = d.gen_T - r_total * d.ret_T.shift(5)
    ok = (d.t1 > 2000) & (d.t2 > 2000) & (d.gen_T > 150)
    return float(g0[ok].median()), float(d.loc[ok, "gen_T"].median())
def validar_capacidad(df, P, C, cfg, hopper_min=70):
    from .plomadas import css_vigente
    on = {1: df.p1 > cfg["eventos"]["en_carga_kw"], 2: df.p2 > cfg["eventos"]["en_carga_kw"]}
    out = []
    for cr in (1, 2):
        cs = css_vigente(P, df.index, cr, cfg["setting"]["vigencia_h"])
        m = on[cr] & ~(df[f"p{3 - cr}"] >= cfg["eventos"].get("parada_kw", 200)) & (df.hop > hopper_min) & cs.notna() & (df.ret_T > 300)
        if m.sum() < 500:
            continue
        sp = f"sp{cr}"
        if sp in df and df[sp].notna().any():
            s = df[sp].ffill(limit=720)[m].fillna(C.Pmax).values; c = cs[m].values
            qpow = (s - C.P0) / (C.E16 * (c / 16) ** (-C.n))
            qcap = np.minimum(qpow, np.interp(c, C.T[:, 0], (C.T[:, 1] + C.T[:, 2]) / 2))
        else:
            qcap = C.qcap(cs[m].values)
        ratio = df.ret_T[m].values / qcap
        out.append(dict(cr=f"CR00{cr}", horas=round(m.sum() * 2 / 60), css_mediana=float(cs[m].median()),
                        retorno_mediano_th=float(df.ret_T[m].median()), capacidad_modelo_th=float(np.median(qcap)),
                        ratio_p50=float(np.median(ratio)), ratio_p10=float(np.percentile(ratio, 10)), ratio_p90=float(np.percentile(ratio, 90))))
    d = df.loc[df.index.max() - pd.Timedelta(days=cfg["circuito"]["G0_ventana_dias"]):]
    o1, o2 = d.p1 > cfg["eventos"]["en_carga_kw"], d.p2 > cfg["eventos"]["en_carga_kw"]
    g1, g2 = d.p1 >= cfg["eventos"].get("parada_kw", 200), d.p2 >= cfg["eventos"].get("parada_kw", 200)
    modos = dict(solo_CR001=float((o1 & ~g2).mean()), solo_CR002=float((o2 & ~g1).mean()),
                 ambas=float(((o1 | o2) & g1 & g2).mean()), ninguna=float((~o1 & ~o2).mean()))
    return out, modos
def resolver_parametros(df, cfg, cal):
    c = cfg["circuito"]; kw = cfg["eventos"]["en_carga_kw"]; info = {}
    if c["E16_kwh_t"] == "planta":
        c["E16_kwh_t"], info["E16_origen"] = cal["E16"], "calibrado con plomadas"
    if c["n_ecs"] == "planta":
        c["n_ecs"] = cal["n"]
    if c["Pmax_kw"] == "setpoint":
        d = df.loc[df.index.max() - pd.Timedelta(days=c["G0_ventana_dias"]):]
        v = []
        for sp, p in [("sp1", "p1"), ("sp2", "p2")]:
            if sp in d:
                v.append(d[sp].ffill(limit=720)[d[p] > kw])
        s = pd.concat(v).dropna() if v else pd.Series(dtype=float)
        c["Pmax_kw"] = float(s.median()) if len(s) > 100 else c["Pmax_defecto_kw"]
        info["Pmax_origen"] = "mediana del setpoint de potencia" if len(s) > 100 else "valor por defecto"
    info.update(E16_kwh_t=c["E16_kwh_t"], n_ecs=c["n_ecs"], Pmax_kw=c["Pmax_kw"], Pmax_mecanico_kw=c["Pmax_mecanico_kw"])
    return info
def puntos_una_chancadora(df, P, r_total, cfg, dias=120):
    from .plomadas import css_vigente
    kw = cfg["eventos"]["en_carga_kw"]; vh = cfg["setting"]["vigencia_h"]
    d = df.loc[df.index.max() - pd.Timedelta(days=dias):].copy()
    kp = cfg["eventos"].get("parada_kw", 200)
    s1, s2 = (d.p1 > kw) & ~(d.p2 >= kp), (d.p2 > kw) & ~(d.p1 >= kp)
    d["css"] = np.where(s1, css_vigente(P, d.index, 1, vh), np.where(s2, css_vigente(P, d.index, 2, vh), np.nan))
    d["cr"] = np.where(s1, 1, np.where(s2, 2, 0))
    d["g0"] = d.gen_T - r_total * d.ret_T.shift(freq="10min").reindex(d.index)
    h = d[["css", "g0", "hop", "t1", "t2"]].resample("1h").mean()
    h["cr"] = d.cr.resample("1h").agg(lambda x: x.mode().iloc[0] if len(x) else 0)
    h["solo"] = d.cr.resample("1h").agg(lambda x: (x > 0).mean() > 0.95 and x.nunique() == 1)
    h["dh"] = d.hop.resample("1h").last() - d.hop.resample("1h").first()
    h = h[h.solo.astype(bool) & h.css.notna() & (h.t1 > 2000) & (h.t2 > 2000) & h.hop.between(10, 95)]
    return h[["css", "g0", "dh", "cr", "hop"]]
def energia_a_boca_llena(df, P, cfg, hopper_min=60):
    from .plomadas import css_vigente
    c = cfg["circuito"]; kw = cfg["eventos"]["en_carga_kw"]; P0 = cfg["setting"]["P0_kw"]; out, res = [], {}
    q = lambda e: {f"p{k}": float(e.quantile(k / 100)) for k in (10, 25, 50, 75, 90)} | {"n_horas": int(len(e))}
    for cr, me, ot in [(1, "p1", "p2"), (2, "p2", "p1")]:
        cs = css_vigente(P, df.index, cr, cfg["setting"]["vigencia_h"])
        m = (df[me] > kw) & ~(df[ot] >= cfg["eventos"].get("parada_kw", 200)) & (df.hop > hopper_min) & cs.notna() & (df.ret_T > 300)
        e = ((df[me][m] - P0) / df.ret_T[m] * (cs[m] / 16) ** c["n_ecs"]).resample("1h").median().dropna()
        res[f"CR00{cr}"] = q(e); out.append(e)
    return q(pd.concat(out)) | res
def umbral_con_energia(C, css, E16):
    cap = (C.Pmax - C.P0) / (E16 * (np.asarray(css, float) / 16) ** (-C.n))
    return cap * (1 - C.kbar * f13(np.asarray(css, float)))
def dh_una(C, G0, css, E16):
    cap = (C.Pmax - C.P0) / (E16 * (np.asarray(css, float) / 16) ** (-C.n)); r = C.kbar * f13(css)
    gen = G0 / (1 - r)
    return np.where(gen <= cap, 0.0, (G0 + r * cap - cap) / C.kh)
def evaluar_una_chancadora(C, pts):
    out = {}
    for cr in (1, 2):
        d = pts[pts.cr == cr]; eb = C.E_banda.get(f"CR00{cr}")
        if len(d) < 30 or not eb:
            continue
        lim = umbral_con_energia(C, d.css.values, eb["p50"]); sobre = d.g0.values > lim; sube = d.dh.values > 2
        out[f"CR00{cr}"] = dict(horas=int(len(d)), E16_p50=eb["p50"], limite_G0_16mm=float(umbral_con_energia(C, 16.0, eb["p50"])),
                                acierto=float((sobre == sube).mean()), sobre_limite_sube=float(sube[sobre].mean()) if sobre.any() else None,
                                bajo_limite_no_sube=float((~sube[~sobre]).mean()) if (~sobre).any() else None)
    return out
def cap_una(C, css, E16=None, sp=None, cr=None, banda=None):
    n = C.n
    if cr is not None and getattr(C, "par_cr", None):
        p = C.par_cr[f"CR00{cr}"]; n = p["n"]
        if E16 is None:
            E16 = p["E16"] if banda is None else p[f"E16_{banda}"]
    E16 = C.E16 if E16 is None else E16; sp = C.Pmax if sp is None else sp
    return (sp - C.P0) / (E16 * (np.asarray(css, float) / 16) ** (-n))
def horas_modo(df, P, cfg, dias=120):
    from .plomadas import css_vigente
    kw, kp, vh = cfg["eventos"]["en_carga_kw"], cfg["eventos"].get("parada_kw", 200), cfg["setting"]["vigencia_h"]
    d = df.loc[df.index.max() - pd.Timedelta(days=dias):].copy()
    c1, c2 = css_vigente(P, d.index, 1, vh), css_vigente(P, d.index, 2, vh)
    s1 = (d.p1 > kw) & ~(d.p2 >= kp); s2 = (d.p2 > kw) & ~(d.p1 >= kp); am = (d.p1 > kw) & (d.p2 > kw)
    d["modo"] = np.select([s1, s2, am], [1, 2, 3], 0)
    d["css"] = np.select([s1, s2, am], [c1, c2, (c1 + c2) / 2], np.nan)
    d["css1"], d["css2"] = c1, c2
    h = d[["gen_T", "ret_T", "css", "css1", "css2", "hop", "t1", "t2"]].resample("1h").mean()
    g = d.modo.resample("1h")
    h["modo"] = g.agg(lambda x: x.mode().iloc[0] if len(x) else 0)
    h["puro"] = g.agg(lambda x: len(x) > 0 and (x == x.mode().iloc[0]).mean() > 0.95)
    h["dh"] = d.hop.resample("1h").last() - d.hop.resample("1h").first()
    h = h[h.puro.astype(bool) & (h.modo > 0) & h.css.notna() & (h.t1 > 2000) & (h.t2 > 2000) & h.hop.between(10, 95)]
    return h.rename(columns={"gen_T": "gen", "ret_T": "ret"})[["modo", "css", "css1", "css2", "gen", "ret", "dh", "hop"]]
def evaluar_modos(C, Hm):
    out = {}
    for m, nom in [(1, "CR001 sola"), (2, "CR002 sola"), (3, "ambas")]:
        d = Hm[Hm.modo == m]
        if len(d) < 30:
            continue
        cap = cap_una(C, d.css1, cr=1) + cap_una(C, d.css2, cr=2) if m == 3 else cap_una(C, d.css, cr=m)
        cap16 = float(cap_una(C, 16.0, cr=1) + cap_una(C, 16.0, cr=2)) if m == 3 else float(cap_una(C, 16.0, cr=m))
        sobre, sube = d.gen.values > np.asarray(cap), d.dh.values > 2
        out[nom] = dict(horas=int(len(d)), acierto=float((sobre == sube).mean()),
                        sobre_capacidad_sube=float(sube[sobre].mean()) if sobre.any() else None,
                        bajo_capacidad_no_sube=float((~sube[~sobre]).mean()) if (~sobre).any() else None,
                        capacidad_16mm=cap16, utilizacion=float((d.ret / np.asarray(cap)).median()))
    return out