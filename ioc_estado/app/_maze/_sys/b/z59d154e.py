from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/planta.py'
import json
import time
import numpy as np
import apc as APC
import simulador as S
EF_P80 = {"SAG1": -0.0868, "SAG2": -0.1353}
EF_GPT = {"SAG1": -0.0108, "SAG2": -0.0053}
PURGA_AGUA = {"SAG1": 0.25, "SAG2": 0.0}
T_GRID = [2400.0, 2700.0, 3000.0, 3300.0, 3600.0, 3900.0]
R_FAC = [0.5, 1.0, 1.5]
PASO = 25.0
HORIZONTE_H = 12.0
LIM_HOPPER = 84.0
FCAL_RANGO = (0.85, 1.30)
LINEAS = ("SAG1", "SAG2")
K_AXB = {"SAG1": 16.0, "SAG2": 8.0}
HOLGURA_MAX = 300.0
K_HOL = {"SAG1": 3.1, "SAG2": 2.3}
HOPPER_OPT = 78.0
def _interp(x, xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if x <= xs[0]:
        return float(ys[0] + (ys[1] - ys[0]) / (xs[1] - xs[0]) * (x - xs[0]))
    if x >= xs[-1]:
        return float(ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (x - xs[-1]))
    return float(np.interp(x, xs, ys))
def _f(v, d=0):
    try:
        return None if v is None or not np.isfinite(float(v)) else round(float(v), d)
    except (TypeError, ValueError):
        return None
class Curva:
    def __init__(self, G, Rg, extra_cte, extra_pct):
        self.G, self.Rg = np.asarray(G, float), list(Rg)
        self.cte, self.pct = extra_cte, extra_pct
    def __call__(self, T, R):
        col = [_interp(T, T_GRID, self.G[:, j]) for j in range(len(self.Rg))]
        return max(0.0, _interp(R, self.Rg, col) + self.cte + self.pct / 100.0 * T)
class Planta:
    _apc = None
    def __init__(self, sim):
        self.sim = sim
        self._grid = {}
    def _grilla(self, L, b, base, e, dpeso):
        key = (L, round(b["t"]), json.dumps({k: _f(e.get(k), 3) for k in ("axb", "bwi", "rpm", "finos", "f80")},
                                             sort_keys=True), round(float(dpeso), 1))
        if key in self._grid:
            return self._grid[key]
        m0 = self.sim._peb_modelo(L, b, base["axb"], base["bwi"], base["tph"], base["rpm"], base["peso"])
        k = base["peb"] / m0 if m0 > 0 else 1.0
        R0 = S._num(b["s"].get("Retorno")) or 0.0
        Rg = [max(1.0, f * R0) for f in R_FAC]
        G = [[k * self.sim._peb_modelo(L, b, e["axb"], e["bwi"], T, e["rpm"], base["peso"] + dpeso, e["finos"], e["f80"],
                                       retorno=R) for R in Rg] for T in T_GRID]
        self._grid = {kk: v for kk, v in self._grid.items() if kk[1] == key[1]}
        self._grid[key] = (G, Rg, R0)
        return self._grid[key]
    def linea(self, L, el, J, CH):
        el = dict(el or {})
        lim_oper = el.pop("lim_oper", None)
        rec = float(el.pop("d_bolas_t_turno", 0) or 0)
        d_agua = float(el.pop("d_agua_m3h", 0) or 0)
        en = self.sim.simular(L, {**el, "_solo_energia": True}, J, CH)
        if en.get("error"):
            return en
        b = self.sim._base(L)
        base, e, dpeso, aj = en["_base"], en["_e"], en["_dpeso"], en["_aj"]
        en_b = self.sim.simular(L, {"_solo_energia": True}, J, CH)
        tph_e0 = en_b.get("tph_e", en["tph_e"])
        if abs(float(e["axb"]) - float(base["axb"])) > 1e-6:
            en_a = self.sim.simular(L, {**el, "axb": base["axb"], "_solo_energia": True}, J, CH)
            tph_e_na = en_a.get("tph_e", en["tph_e"])
        else:
            tph_e_na = en["tph_e"]
        d_energia = tph_e_na - tph_e0
        d_axb = K_AXB[L] * (float(e["axb"]) - float(base["axb"]))
        xs, ys = S.EDAD_PEB[L]
        d_edad = (np.interp(e["mt"], xs, ys) - np.interp(base["mt"], xs, ys) + aj.get("dpeb_pct", 0.0)) / 100.0
        Gs, Rg, R0 = self._grilla(L, b, base, e, dpeso)
        e0 = {k: base[k] for k in ("axb", "bwi", "rpm", "finos", "f80")}
        Gb, _, _ = self._grilla(L, b, base, e0, 0.0)
        dp80 = (e["f80"] - base["f80"]) if (e.get("f80") is not None and base.get("f80") is not None) else 0.0
        efectos = {"edad_pct": 100 * d_edad, "f80_pct": EF_P80[L] * dp80,
                   "bolas_th": EF_GPT[L] * rec * 2e6 / 24 / 100,
                   "agua_purga_th": PURGA_AGUA[L] * d_agua}
        cs = Curva(Gs, Rg, efectos["bolas_th"], 100 * d_edad + efectos["f80_pct"])
        cb = Curva(Gb, Rg, 0.0, 0.0)
        av = list(en.get("avisos") or [])
        if rec:
            av.append(f"Bolas {rec:+.1f} t/turno: {efectos['bolas_th']:+.0f} t/h de pebbles con efecto pleno a los 3–5 días "
                      "(no corrige dentro del turno)")
        if d_agua > 0 and PURGA_AGUA[L]:
            av.append(f"Agua {d_agua:+.0f} m³/h: purga de ~{efectos['agua_purga_th']:+.0f} t/h de pebbles los primeros 30 min "
                      "(lavado del molino); sin efecto estable medido")
        return {"L": L, "tph0": base["tph"], "T_esc": e["tph"], "tph_e": en["tph_e"], "ce": en["ce"], "pot": en["pot"],
                "J": en.get("J"), "pmax": en.get("pmax"), "curva": cs, "curva_base": cb, "R0": R0, "peb0": base["peb"],
                "rpm0": base["rpm"], "rpm": e["rpm"], "peso0": base["peso"], "peso": base["peso"] + dpeso,
                "efectos": efectos, "avisos": av, "faja0": base["faja"], "lim_linea": base["lim_linea"],
                "seguro": base["seguro"], "hh": base["hh"], "lim_oper_esc": lim_oper,
                "d_energia": d_energia, "d_axb": d_axb, "tph_e0": tph_e0,
                "entrada": {k: _f(e.get(k), 2) for k in ("axb", "bwi", "tph", "rpm", "peso", "mt", "finos", "f80")},
                "entrada_base": {k: _f(base.get(k), 2) for k in ("axb", "bwi", "tph", "rpm", "peso", "mt", "finos", "f80")}}
    @staticmethod
    def chancado(CH, J, esc, faja0=None):
        Hs = {i: esc.get(f"h{i}") for i in (1, 2) if esc.get(f"h{i}") not in (None, "")}
        SPs = {i: esc.get(f"sp{i}") for i in (1, 2) if esc.get(f"sp{i}") not in (None, "")}
        ch = CH.capacidad(esc.get("crs"), esc.get("css"), Hs or None, SPs or None) if CH is not None else None
        ch0 = CH.capacidad() if CH is not None else None
        if not ch:
            return None
        jc = (J or {}).get("chancado") or {}
        viv = jc.get("cr") or {}
        lim, vivos = [], []
        for nom, c in viv.items():
            if not c.get("opera"):
                continue
            i = int(str(nom)[-1]); vivos.append(i)
            en_lim = (c.get("kw") or 0) >= (c.get("sp_kw") or 1e9) - 30 or (c.get("taza_pct") or 0) >= 75 or (c.get("feeder_pct") or 0) >= 93
            if en_lim:
                lim.append(i)
        kh = ch.get("kh") or 10.4
        gen, tasa = (faja0 or jc.get("generado_th")), jc.get("hopper_tasa_pct_h")
        obs = (gen - kh * tasa) if (gen is not None and tasa is not None) else jc.get("retorno_1h")
        h_hoy = jc.get("hopper_pct") or 0
        fcal, nota = 1.0, "capacidad del modelo (ninguna chancadora en su límite: no se calibra)"
        manio = [str(n)[-1] for n, c in viv.items() if c.get("opera") and (c.get("edad_h") if c.get("edad_h") is not None else 99) < 1.5]
        if manio:
            nota = f"capacidad del modelo (CR00{'/CR00'.join(manio)} con plomada o seteo en la última hora: no se calibra con esa hora)"
        if lim and obs and ch0 and ch0.get("cap") and h_hoy > 10 and not manio:
            fcal = float(np.clip(obs / ch0["cap"], *FCAL_RANGO))
            nota = (f"calibrada con lo chancado hoy ({obs:,.0f} t/h = faja {gen:,.0f} + hopper {-tasa:+.1f} %/h × {kh:.1f} t/%, "
                    f"CR00{'/CR00'.join(map(str, lim))} en su límite) vs modelo {ch0['cap']:,.0f} t/h → ×{fcal:.2f}")
        det = []
        cap = 0.0
        for d in ch.get("por_chancadora", []):
            f = fcal if d.get("cr") in vivos else 1.0
            c = float(d.get("cap") or 0) * f
            cap += c
            det.append({"cr": d.get("cr"), "cap": _f(c), "cap_modelo": d.get("cap"), "limita": d.get("limita"), "calibrada": f != 1.0})
        return {"cap": cap, "cap_modelo": ch.get("cap"), "fcal": fcal, "nota": nota, "fr": ch.get("factor_recirc") or 1.0,
                "chanca_hoy": obs if (obs and h_hoy > 10) else None,
                "kh": kh, "hopper_pct": ch.get("hopper_pct") if ch.get("hopper_pct") is not None else jc.get("hopper_pct"),
                "lim_hopper": ch.get("lim_hopper") or LIM_HOPPER, "detalle": det}
    @staticmethod
    def resolver(T, Ls, ch, off, share, modo="lleno", curva="curva"):
        cap, er = ch["cap"], ch.get("esc_ret", 1.0)
        Rc = cap if modo == "lleno" else (ch.get("chanca_hoy") or cap)
        Z = {}
        for _ in range(12):
            Z = {L: Ls[L][curva](T[L], share[L] * Rc * er) for L in LINEAS}
            faja = (sum(Z.values()) + off) * ch["fr"]
            Rn = cap if modo == "lleno" else min(faja, cap)
            if abs(Rn - Rc) < 0.5:
                Rc = Rn
                break
            Rc = 0.5 * Rc + 0.5 * Rn
        faja = (sum(Z.values()) + off) * ch["fr"]
        return Z, faja, Rc
    @staticmethod
    def hopper(fA, fB, ch, horas=HORIZONTE_H, pico=0.0):
        h0 = float(ch["hopper_pct"] or 0.0); kh = ch["kh"]; cap = ch["cap"]
        h, serie, t80, tvac = h0, [], None, None
        for i in range(int(horas * 6) + 1):
            serie.append(round(float(h), 1))
            if t80 is None and h >= ch["lim_hopper"]:
                t80 = i * 10
            if h > 3:
                d = fA + (pico if i < 3 else 0.0) - cap
            else:
                if tvac is None:
                    tvac = i * 10
                d = max(0.0, fB + (pico if i < 3 else 0.0) - cap)
            h = min(100.0, max(0.0, h + d / kh / 6))
        return {"pct0": _f(h0, 1), "pct_h": _f((fA - cap) / kh, 1), "min_80": t80, "min_vacio": tvac, "serie": serie}
    def evaluar(self, T, Ls, ch, off, share, horas):
        ZA, fA, RA = self.resolver(T, Ls, ch, off, share, "lleno")
        ZB, fB, RB = self.resolver(T, Ls, ch, off, share, "vacio")
        h0 = float(ch["hopper_pct"] or 0.0)
        drena = fA < ch["cap"]
        Z, faja, Rc = (ZB, fB, RB) if (drena or h0 <= 3) else (ZA, fA, RA)
        pico = 0.0
        for L in LINEAS:
            x = Ls[L]
            pico += x["efectos"]["agua_purga_th"]
            if x["rpm"] - x["rpm0"] > 0.05:
                pico += max(0.0, ZA[L] - x["curva_base"](T[L], share[L] * RA * ch.get("esc_ret", 1.0)))
        hp = self.hopper(fA, fB, ch, horas, pico)
        m = {}
        ctx = self._apc or {}
        lp = self.lim_pebbles(Z, hp)
        for L in LINEAS:
            c = ctx.get(L) or {}
            if c.get("cap_peso"):
                m[f"peso {L} (APC)"] = (c["cap_peso"] - T[L]) / c["cap_peso"]
            else:
                m[f"energía {L}"] = (Ls[L]["tph_e"] - T[L]) / Ls[L]["tph_e"]
            if c.get("lim_oper"):
                m[f"límite operador {L}"] = (c["lim_oper"] - T[L]) / c["lim_oper"]
            lim = lp.get(L) or Ls[L]["lim_linea"]
            if lim:
                m[f"pebbles {L} (APC)"] = (lim - Z[L] * c.get("k_peb", 1.0)) / lim
        seg = Ls["SAG1"]["seguro"] or Ls["SAG2"]["seguro"]
        hh = Ls["SAG1"]["hh"] or Ls["SAG2"]["hh"]
        fmax = faja
        if seg:
            m["faja (límite APC)"] = (seg - fmax) / seg
        if hh and pico > 0:
            m["faja pico 30 min (trip)"] = (hh - fmax - pico) / hh
        if hp["min_80"] is not None:
            m["hopper 80 %"] = hp["min_80"] / 60.0 / horas - 1.0
        manda = min(m, key=m.get) if m else None
        return {"Z": Z, "ZA": ZA, "faja": faja, "faja_ahora": fA, "pico": fmax + pico, "Rc": Rc, "RA": RA, "hopper": hp,
                "lim_peb": lp, "margenes": m, "manda": manda, "ok": all(v >= 0 for v in m.values())}
    def lim_pebbles(self, Z, hp):
        ctx = self._apc or {}
        z0, h0 = ctx.get("_z0"), ctx.get("_h0")
        if not z0 or h0 is None:
            return {}
        hs = max(hp["serie"][:13]) if hp.get("serie") else h0
        m0 = APC.reparto(z0["SAG1"], z0["SAG2"], h0)
        ms = APC.reparto(Z["SAG1"], Z["SAG2"], hs)
        out = {"_presupuesto": ms["presupuesto"], "_presupuesto0": m0["presupuesto"], "_hopper": hs}
        for L in LINEAS:
            v0 = (ctx.get(L) or {}).get("p_lim0")
            if v0:
                out[L] = max(0.0, v0 + ms[L] - m0[L])
        return out
    def optimo(self, Ls, ch, off, share, horas, total_fijo=None, T_ref=None):
        ctx = self._apc or {}
        top = {L: min(max(Ls[L]["tph_e"], (ctx.get(L) or {}).get("cap_peso") or 0), T_GRID[-1]) for L in LINEAS}
        mejor, cand = None, []
        r1 = np.arange(2400.0, top["SAG1"] + 0.1, PASO)
        for T1 in r1:
            if total_fijo is not None:
                T2s = [total_fijo - T1]
            else:
                T2s = np.arange(2400.0, top["SAG2"] + 0.1, PASO)
            for T2 in T2s:
                if T2 < 2400 or T2 > top["SAG2"] + 0.1:
                    continue
                T = {"SAG1": float(T1), "SAG2": float(T2)}
                ev = self.evaluar(T, Ls, ch, off, share, horas)
                if not ev["ok"]:
                    if total_fijo is None:
                        break
                    continue
                cl = (T1 + T2, min(ev["margenes"].values()))
                cand.append((cl, T, ev))
                if mejor is None or cl > mejor[0]:
                    mejor = (cl, T, ev)
        if mejor is not None and T_ref:
            cerca = [c for c in cand if c[0][0] >= mejor[0][0] - PASO]
            mejor = min(cerca, key=lambda c: (sum(abs(c[1][L] - T_ref[L]) for L in LINEAS), -c[0][0]))
        return mejor
    def simular(self, esc: dict, J: dict, CH, palancas: bool = False) -> dict:
        t0 = time.time()
        esc = dict(esc or {})
        horas = float(esc.get("horas") or HORIZONTE_H)
        Ls = {}
        for L in LINEAS:
            r = self.linea(L, esc.get(L) or {}, J, CH)
            if r.get("error"):
                return {"error": r["error"]}
            Ls[L] = r
        ch = self.chancado(CH, J, esc, Ls["SAG1"]["faja0"] or Ls["SAG2"]["faja0"])
        if not ch:
            return {"error": "chancado de pebbles sin estado todavía (primer ciclo de la app)"}
        R0t = sum(Ls[L]["R0"] for L in LINEAS)
        share = {L: (Ls[L]["R0"] / R0t if R0t > 0 else 0.5) for L in LINEAS}
        ch["esc_ret"] = (R0t / ch["chanca_hoy"]) if ch.get("chanca_hoy") else 1.0
        faja0 = Ls["SAG1"]["faja0"] or Ls["SAG2"]["faja0"]
        T0 = {L: Ls[L]["tph0"] for L in LINEAS}
        Zb = {L: Ls[L]["curva_base"](T0[L], Ls[L]["R0"]) for L in LINEAS}
        off = (faja0 - sum(Zb.values())) if faja0 else 0.0
        T = {L: float((esc.get(L) or {}).get("tph") or T0[L]) for L in LINEAS}
        A = (J or {}).get("apc") or {}
        AL = {} if A.get("error") else (A.get("lineas") or {})
        ctx = {}
        for L in LINEAS:
            a = AL.get(L) or {}
            lo = Ls[L]["lim_oper_esc"]
            lo = float(lo) if lo not in (None, "") else a.get("lim_oper")
            pz = a.get("peso") or {}
            hol = pz.get("holgura_tph")
            cap_peso = None
            if hol is not None and a.get("apc_on"):
                hol = float(np.clip(K_HOL[L] * hol, -HOLGURA_MAX, HOLGURA_MAX))
                cap_peso = T0[L] + hol + Ls[L]["d_energia"] + Ls[L]["d_axb"]
            ctx[L] = {"lim_oper": lo, "cap_peso": cap_peso, "holgura": hol,
                      "p_lim0": (a.get("pebbles") or {}).get("lim_apc") or Ls[L]["lim_linea"]}
        self._apc = ctx
        if AL:
            ctx["_z0"] = dict(self.evaluar(T0, Ls, ch, off, share, horas)["Z"])
            ctx["_h0"] = float(ch["hopper_pct"] or 0.0)
            for L in LINEAS:
                pv = ((AL.get(L) or {}).get("pebbles") or {}).get("pv")
                ctx[L]["k_peb"] = float(np.clip(pv / ctx["_z0"][L], 0.6, 1.4)) if (pv and ctx["_z0"][L] > 0) else 1.0
        ev = self.evaluar(T, Ls, ch, off, share, horas)
        op = self.optimo(Ls, ch, off, share, horas, T_ref=T)
        op_fijo = self.optimo(Ls, ch, off, share, horas, total_fijo=round((T["SAG1"] + T["SAG2"]) / PASO) * PASO)
        op_sin = None
        if any((ctx.get(L) or {}).get("lim_oper") for L in LINEAS):
            self._apc = {**ctx, **{L: {**ctx[L], "lim_oper": None} for L in LINEAS}}
            op_sin = self.optimo(Ls, ch, off, share, horas, T_ref=T)
            self._apc = ctx
        av = [f"{L}: {a}" for L in LINEAS for a in Ls[L]["avisos"]]
        hmax = max(ev["hopper"]["serie"]) if ev["hopper"].get("serie") else 0
        capa = {}
        for L in LINEAS:
            a = AL.get(L) or {}
            c = ctx[L]
            opz = a.get("optimizador") or {}
            if opz.get("conectado") and hmax >= HOPPER_OPT:
                av.append(f"{L}: optimizador de planta conectado (objetivo {opz.get('objetivo') or 0:,.0f} t/h); con el hopper "
                          f"sobre {HOPPER_OPT:.0f} % recorta su objetivo de TPH")
            if opz.get("conectado") is False:
                av.append(f"{L}: optimizador de planta desconectado: el TPH lo sube solo el APC hasta el límite del operador")
            capa[L] = {"restriccion_hoy": a.get("restriccion"), "apc_on": a.get("apc_on"), "tph_hoy": a.get("tph"), "sp": a.get("sp"),
                       "lim_oper": _f(c["lim_oper"]), "lim_oper_hoy": a.get("lim_oper"),
                       "optimizador": opz, "rpm": a.get("rpm"), "rpm_hi": a.get("rpm_hi"),
                       "peso": a.get("peso"), "cap_peso": _f(c["cap_peso"]), "holgura_peso": _f(c["holgura"]),
                       "d_energia": _f(Ls[L]["d_energia"]), "d_axb": _f(Ls[L]["d_axb"]),
                       "peb_hoy": (a.get("pebbles") or {}).get("pv"), "peb_lim_hoy": _f(c["p_lim0"]),
                       "peb_activo": (a.get("pebbles") or {}).get("activo"),
                       "peb_lim_esc": _f(ev["lim_peb"].get(L)), "peb_esc": _f(ev["Z"][L] * c.get("k_peb", 1.0)), "k_peb": _f(c.get("k_peb", 1.0), 2)}
        if ev["hopper"]["min_80"] is not None and ev["hopper"]["min_80"] < horas * 60:
            av.append(f"Hopper llega al {ch['lim_hopper']:.0f} % en ~{ev['hopper']['min_80'] / 60:.1f} h")
        out = {
            "segundos": None,
            "lineas": {L: {"tph": _f(T[L]), "tph_energia": _f(Ls[L]["tph_e"]), "ce": _f(Ls[L]["ce"], 2), "pot_kw": _f(Ls[L]["pot"]),
                           "peb": _f(ev["Z"][L]), "peb_hoy": _f(Ls[L]["peb0"]), "lim_linea": _f(Ls[L]["lim_linea"]),
                           "retorno": _f(share[L] * ev["Rc"]), "peb_ahora": _f(ev["ZA"][L]), "reparto_retorno": _f(share[L], 2), "J": _f(Ls[L]["J"], 3),
                           "efectos": {k: _f(v, 1) for k, v in Ls[L]["efectos"].items()},
                           "entrada": Ls[L]["entrada"], "entrada_base": Ls[L]["entrada_base"]} for L in LINEAS},
            "total": _f(T["SAG1"] + T["SAG2"]),
            "faja": {"t_h": _f(ev["faja"]), "ahora": _f(ev["faja_ahora"]), "pico_30min": _f(ev["pico"]), "hoy": _f(faja0),
                     "seguro": _f(Ls["SAG1"]["seguro"]),
                     "hh": _f(Ls["SAG1"]["hh"])},
            "chancado": {**{k: (_f(v) if k in ("cap", "cap_modelo") else v) for k, v in ch.items() if k != "fr"},
                         "chanca": _f(ev["Rc"]), "factor_recirc": _f(ch["fr"], 3)},
            "hopper": ev["hopper"],
            "margenes_pct": {k: _f(100 * v, 1) for k, v in ev["margenes"].items()},
            "manda": ev["manda"], "sostenible": ev["ok"],
            "optimo": ({"SAG1": _f(op[1]["SAG1"]), "SAG2": _f(op[1]["SAG2"]), "total": _f(op[0][0]),
                        "ganancia": _f(op[0][0] - (T["SAG1"] + T["SAG2"])), "manda": op[2]["manda"],
                        "faja": _f(op[2]["faja"]), "hopper_pct_h": op[2]["hopper"]["pct_h"]} if op else None),
            "reparto_mismo_total": ({"SAG1": _f(op_fijo[1]["SAG1"]), "SAG2": _f(op_fijo[1]["SAG2"]), "manda": op_fijo[2]["manda"],
                                     "faja": _f(op_fijo[2]["faja"])} if op_fijo else None),
            "optimo_sin_lim_oper": ({"SAG1": _f(op_sin[1]["SAG1"]), "SAG2": _f(op_sin[1]["SAG2"]), "total": _f(op_sin[0][0]),
                                     "ganancia": _f(op_sin[0][0] - (T["SAG1"] + T["SAG2"])), "manda": op_sin[2]["manda"]}
                                    if op_sin else None),
            "apc": ({"ts": A.get("ts"), "lineas": capa,
                     "presupuesto_hoy": _f(ev["lim_peb"].get("_presupuesto0")), "presupuesto_esc": _f(ev["lim_peb"].get("_presupuesto")),
                     "hopper_presupuesto": _f(ev["lim_peb"].get("_hopper"), 1), "modelo": A.get("pebbles_modelo")} if AL else
                    {"error": A.get("error") or "sin datos del APC en este ciclo"}),
            "avisos": av,
        }
        if palancas:
            out["palancas"] = self.palancas(esc, J, CH, out)
        out["segundos"] = round(time.time() - t0, 1)
        return out
    PALANCAS = [
        ("−0.3 rpm SAG1", {"SAG1": {"d_rpm": -0.3}}), ("−0.3 rpm SAG2", {"SAG2": {"d_rpm": -0.3}}),
        ("+0.2 rpm SAG1", {"SAG1": {"d_rpm": 0.2}}), ("+0.2 rpm SAG2", {"SAG2": {"d_rpm": 0.2}}),
        ("−30 t peso SAG1", {"SAG1": {"d_peso": -30}}), ("−30 t peso SAG2", {"SAG2": {"d_peso": -30}}),
        ("+2 t/turno bolas SAG1", {"SAG1": {"d_bolas_t_turno": 2}}), ("+2 t/turno bolas SAG2", {"SAG2": {"d_bolas_t_turno": 2}}),
        ("CR001 + CR002", {"crs": [1, 2]}), ("CSS 13 mm", {"css": 13}),
    ]
    def palancas(self, esc, J, CH, ref):
        filas = []
        base_tot = (ref.get("optimo") or {}).get("total")
        for nom, d in self.PALANCAS:
            e2 = json.loads(json.dumps(esc))
            for k, v in d.items():
                if k in LINEAS:
                    lx = dict(e2.get(k) or {})
                    eb = ref["lineas"][k]["entrada"]
                    if "d_rpm" in v:
                        lx["rpm"] = round(float(lx.get("rpm") or eb["rpm"]) + v["d_rpm"], 2)
                    if "d_peso" in v:
                        lx["peso"] = round(float(lx.get("peso") or eb["peso"]) + v["d_peso"], 1)
                    if "d_bolas_t_turno" in v:
                        lx["d_bolas_t_turno"] = float(lx.get("d_bolas_t_turno") or 0) + v["d_bolas_t_turno"]
                    e2[k] = lx
                else:
                    e2[k] = v
            try:
                r = self.simular(e2, J, CH, palancas=False)
            except Exception as ex:
                filas.append({"palanca": nom, "error": f"{type(ex).__name__}: {ex}"[:160]})
                continue
            if r.get("error"):
                filas.append({"palanca": nom, "error": r["error"]})
                continue
            o = r.get("optimo") or {}
            filas.append({"palanca": nom, "total_max": o.get("total"),
                          "delta_total": _f((o.get("total") or 0) - (base_tot or 0)) if base_tot else None,
                          "SAG1": o.get("SAG1"), "SAG2": o.get("SAG2"), "manda": o.get("manda"),
                          "faja_hoy_tph": r["faja"]["t_h"], "d_faja": _f(r["faja"]["t_h"] - ref["faja"]["t_h"]),
                          "hopper_pct_h": r["hopper"]["pct_h"]})
        filas.sort(key=lambda f: -(f.get("delta_total") if f.get("delta_total") is not None else -1e9))
        return filas