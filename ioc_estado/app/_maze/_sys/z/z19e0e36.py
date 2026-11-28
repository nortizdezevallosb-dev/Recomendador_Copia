from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/simulador.py'
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
GRANU_CE = {"SAG1": {"finos": -0.109, "f80": 0.0}, "SAG2": {"finos": 0.0, "f80": 0.025}}
KW_RPM = {"SAG1": 294.0, "SAG2": 356.0}
MIN_FUTURO = 240
TPH_RANGO = (1800.0, 4800.0)
SRC = Path(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"))
EDAD_PEB = {"SAG1": ([0.0, 14.0, 16.0, 19.0], [0.0, 0.0, 2.1, 2.1]), "SAG2": ([0.0, 19.0], [0.0, 0.0])}
EDAD_E = {"SAG1": ([0.0, 19.0], [0.0, 0.0]), "SAG2": ([0.0, 19.0], [0.0, 0.0])}
PESO_ETAPA = {"SAG1": {"Mt": [0.5, 1.5, 3, 5, 7, 9, 11, 13, 15, 17.5], "tg": [1050, 1050, 1050, 1040, 1033, 980, 990, 950, 910, 880],
                       "hi": [1100, 1130, 1130, 1120, 1120, 1040, 1040, 1020, 980, 960]},
              "SAG2": {"Mt": [0.5, 1.5, 3, 5, 7, 9, 11, 13, 15, 17.5], "tg": [930, 930, 915, 900, 890, 840, 800, 800, 780, 800],
                       "hi": [980, 980, 960, 940, 940, 870, 840, 840, 840, 840]}}
def peso_etapa(L: str, mt: float) -> tuple[float, float]:
    t = PESO_ETAPA[L]
    return float(np.interp(mt, t["Mt"], t["tg"])), float(np.interp(mt, t["Mt"], t["hi"]))
def _num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None
def _f(v, d=0):
    return None if v is None or not np.isfinite(v) else round(float(v), d)
class Simulador:
    def __init__(self, PS: dict, dir_estado):
        self.PS, self.dir = PS, dir_estado
        self._cache = {}
        self._fis = None
    def _fisica(self):
        if self._fis is None:
            for p in (SRC / "geometria_sag", SRC / "potencia_1min", SRC / "potencia_1min" / "hibrido"):
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
            import geometria_sag as gs
            import hibrido_potencia as hp
            self._fis = (gs, hp, json.load(open(SRC / "estado_molino" / "cal_estado.json")))
        return self._fis
    def pot_fis(self, L, peso, mt, rpm, B, desfase=None):
        gs, hp, cal = self._fisica()
        c = cal[L]
        g = gs.geometria(np.array([float(mt)]), L)
        acero, V, D = (float(g[k].iloc[0]) for k in ("acero_perdido_t", "volumen_libre_m3", "D_placa_m"))
        W = np.array([float(peso) + acero + float(c["desfase_t"] if desfase is None else desfase)])
        J = hp.llenado(W, np.array([float(B)]), np.array([V]))
        P = c["P0"] + c["K"] * hp.torque_rel(W, J, np.array([float(rpm)]), np.array([D]))
        return float(np.ravel(P)[0]), acero, float(np.ravel(J)[0])
    def peso_pmax(self, L, mt, rpm, B):
        ps = np.arange(600.0, 1500.0, 5.0)
        P = [self.pot_fis(L, p, mt, rpm, B)[0] for p in ps]
        i = int(np.argmax(P))
        return float(ps[i]) if 0 < i < len(ps) - 1 else None
    def _base(self, L: str) -> dict:
        c = self._cache.get(L)
        if c and time.time() - c["t"] < 300:
            return c
        import servicio_pebbles as spb
        f = self.PS["peb"]
        fin = pd.Timestamp.now(tz="America/Lima").tz_localize(None).floor("min") - pd.Timedelta("8min")
        ini = fin - pd.Timedelta(minutes=spb.CFG["ventana_min"])
        cr = f.leer(L, ini, fin)
        c = {"t": time.time(), "cr": cr, "c7": spb._leer7(f, L, ini, fin), "fin": fin,
             "s": cr.tail(15).median(numeric_only=True)}
        self._cache[L] = c
        return c
    def _peb_modelo(self, L, b, axb, bwi, tph, rpm, peso=None, finos=None, p80=None, retorno=None) -> float:
        import nucleo
        import servicio_pebbles as spb
        cr, fin, s = b["cr"], b["fin"], b["s"]
        fut = pd.date_range(fin + pd.Timedelta("1min"), periods=MIN_FUTURO, freq="1min")
        F = pd.DataFrame({k: s.get(k, np.nan) for k in cr.columns}, index=fut)
        F["Axb_al"], F["BWI_al"], F["TPH"], F["RPM"] = axb, bwi, tph, rpm
        if peso is not None and "Peso" in F:
            F["Peso"] = peso
        if finos is not None and "Finos" in F:
            F["Finos"] = finos
        if p80 is not None and "P80" in F:
            F["P80"] = p80
        if retorno is not None and "Retorno" in F:
            F["Retorno"] = retorno
        if "ZV" in F:
            F["ZV"] = np.nan
        if "recarga_kg" in F:
            F["recarga_kg"] = 0.0
        C = pd.concat([cr, F[cr.columns]])
        C7 = pd.concat([b["c7"], pd.DataFrame({"recarga_kg": 0.0, "TPH": tph}, index=fut)])
        o = nucleo.Motor(L, spb.CFG, spb.DIR_ESTADO).puntuar(C, crudo7=C7)
        return float(o["ESPERADO_TH"].iloc[-30:].mean())
    def _ce(self, L, base, e, dpeso=0.0) -> tuple[float, list]:
        from ce_sag.features import construir
        n = int(L[-1])
        p, df = self.PS["ce"], self.PS.get("ce_df")
        H = pd.read_parquet(self.dir / "ce_local.parquet")
        mt0 = float(H[f"CE_SAG{n}_Mt"].dropna().iloc[-1])
        ce0 = float(H[f"CE_SAG{n}_CE_esperado"].dropna().tail(15).mean())
        mod = p.modelos[(n, "monitoreo")]
        d0 = construir(df, p.cfg, n, Mt=pd.Series(mt0, index=df.index))
        ok = d0.ok
        d0 = d0[ok].tail(15)
        if d0.empty:
            return ce0, ["CE: sin minutos válidos en la ventana; se usa el CE esperado actual"]
        d1 = d0.copy()
        avisos = []
        est = mod.estabilidad
        def estable(k):
            v = est.get(f"ln_{k}", est.get(k))
            return v is not None and not isinstance(v, str) and v <= 50
        for k, v, v0 in (("Axb", e["axb"], base["axb"]), ("BWI", e["bwi"], base["bwi"]), ("sec", e["sec"], base["sec"])):
            if v is None or not v0 or abs(v / v0 - 1) < 1e-6:
                continue
            if estable(k):
                d1[k] = d1[k] * v / v0
            else:
                avisos.append(f"CE: {k} no entra (coeficiente varía ±{est.get(f'ln_{k}')} % entre campañas)")
        d1["phi"] = d1["phi"] * e["rpm"] / base["rpm"]
        d1["W"] = d1["W"] + dpeso
        for k in ("W", "phi"):
            lo, hi = mod.rango.get(k, (-np.inf, np.inf))
            if float(((d1[k] < lo) | (d1[k] > hi)).mean()) > 0.1:
                avisos.append(f"CE: {k} fuera del rango entrenado [{lo:.3g}, {hi:.3g}]: extrapolación")
        r = float(np.mean(np.exp(mod._lin(d1) - mod._lin(d0))))
        return ce0 * r, avisos
    def simular(self, L: str, esc: dict, J: dict, CH=None) -> dict:
        t0 = time.time()
        b = self._base(L)
        s = b["s"]
        X = (J or {}).get("lineas", {}).get(L, {})
        pr = X.get("prescripcion", {}).get("peb", {}) or {}
        mi = {f["k"]: f.get("ahora") for f in (X.get("mineral") or {}).get("filas", [])}
        base = {"axb": mi.get("axb") or float(s.get("Axb_al")), "bwi": mi.get("bwi") or float(s.get("BWI_al")),
                "sec": mi.get("sec"), "tph": float(s["TPH"]), "rpm": float(s["RPM"]), "pot": float(s["Potencia"]),
                "peb": float(pr.get("linea_pv") or s.get("ZV")), "faja": pr.get("pv15"),
                "lim_linea": pr.get("linea_lim"), "seguro": pr.get("seguro"), "hh": pr.get("hh"),
                "finos": _num(s.get("Finos")), "f80": _num(s.get("P80"))}
        if not (np.isfinite(base["tph"]) and base["tph"] > 1000 and np.isfinite(base["rpm"]) and base["rpm"] > 6):
            return {"linea": L, "error": f"{L} detenido o sin datos en los últimos 15 min: el simulador se ancla a la operación actual. "
                                         "Vuelve a correrlo cuando la línea opere estable."}
        est = {}
        try:
            est = json.load(open(self.dir / "ahora.json")).get(L, {})
        except Exception:
            pass
        lp = ((X.get("s24") or {}).get("lim_peso") or {})
        ult = lambda a: next((v for v in reversed(a or []) if v is not None), None)
        base.update({"peso": float(est.get("PESO_T") or s.get("Peso")), "mt": float(est.get("MT") or 0.0),
                     "bolas": float(est.get("BOLAS_T") or 650.0), "peso_hi": ult(lp.get("hi")), "peso_tg": ult(lp.get("tg"))})
        otra_etapa = esc.get("mt") not in (None, "") and abs(float(esc["mt"]) - base["mt"]) > 0.3
        if otra_etapa and esc.get("peso_ref") in (None, ""):
            esc = {**esc, "peso_ref": peso_etapa(L, float(esc["mt"]))[0]}
            if esc.get("peso") in (None, ""):
                esc["peso"] = esc["peso_ref"]
        e = {k: (float(esc[k]) if esc.get(k) not in (None, "") else base[k]) for k in ("axb", "bwi", "sec", "tph", "rpm", "peso", "mt", "finos", "f80")}
        peso_ref = float(esc["peso_ref"]) if esc.get("peso_ref") not in (None, "") else base["peso"]
        hi_s = float(esc["peso_hi"]) if esc.get("peso_hi") not in (None, "") else (
            peso_etapa(L, e["mt"])[1] if otra_etapa else base["peso_hi"])
        avisos = []
        if hi_s and e["peso"] > hi_s:
            avisos.append(f"Peso {e['peso']:.0f} t sobre el límite alto del APC ({hi_s:.0f} t): se acota al límite")
            e["peso"] = hi_s
        dpeso = e["peso"] - peso_ref
        P0f = self.pot_fis(L, base["peso"], base["mt"], base["rpm"], base["bolas"])[0]
        P1f, _, J_s = self.pot_fis(L, base["peso"] + dpeso, base["mt"], base["rpm"], base["bolas"])
        aj = {k: float(esc.get(k) or 0.0) for k in ("dpot_kw", "dce_pct", "dpeb_pct")}
        pot_s = base["pot"] + (P1f - P0f) + KW_RPM[L] * (e["rpm"] - base["rpm"]) / 0.1 + aj["dpot_kw"]
        pmax_s = self.peso_pmax(L, e["mt"], e["rpm"], base["bolas"])
        if pmax_s and e["peso"] > pmax_s:
            avisos.append(f"Peso {e['peso']:.0f} t pasa el de potencia máxima con ese desgaste (~{pmax_s:.0f} t): lado sobrecargado de la curva")
        ce_s, av = self._ce(L, base, e, dpeso)
        d_gr = {k: (e[k] - base[k]) if (e[k] is not None and base[k] is not None) else 0.0 for k in ("finos", "f80")}
        ce_gr = sum(GRANU_CE[L][k] * d_gr[k] for k in d_gr)
        if any(abs(v) > 1e-9 for v in d_gr.values()):
            ce_s += ce_gr
            avisos.append(f"Granulometría: CE {ce_gr:+.2f} kWh/t por finos {d_gr['finos']:+.1f} pts y F80 {d_gr['f80']:+.1f} mm "
                          f"(efecto medido con ±60 % de error; la cámara cambia de nivel entre trimestres: usar cambios cerca del valor actual)")
            for k, v, sd in (("finos", d_gr["finos"], {"SAG1": 1.7, "SAG2": 3.8}[L]), ("F80", d_gr["f80"], {"SAG1": 5.8, "SAG2": 9.9}[L])):
                if abs(v) > 2.5 * sd:
                    avisos.append(f"{k}: cambio de {v:+.1f} sobre 2.5 desvíos típicos del trimestre (±{sd}): extrapolación")
        ce_s *= 1 + aj["dce_pct"] / 100.0
        avisos += av
        H = pd.read_parquet(self.dir / "ce_local.parquet")
        ce0 = float(H[f"CE_SAG{L[-1]}_CE_esperado"].dropna().tail(15).mean())
        xe, ye = EDAD_E[L]
        f_edad = 1 + (np.interp(e["mt"], xe, ye) - np.interp(base["mt"], xe, ye)) / 100.0
        tph_e = f_edad * pot_s / ce_s
        if esc.get("_solo_energia"):
            return {"linea": L, "tph_e": float(tph_e), "ce": float(ce_s), "pot": float(pot_s), "J": J_s, "pmax": pmax_s,
                    "avisos": avisos, "_base": base, "_e": e, "_dpeso": float(dpeso), "_aj": aj}
        m0 = self._peb_modelo(L, b, base["axb"], base["bwi"], base["tph"], base["rpm"], base["peso"])
        k = base["peb"] / m0 if m0 > 0 else 1.0
        xs, ys = EDAD_PEB[L]
        d_edad = (np.interp(e["mt"], xs, ys) - np.interp(base["mt"], xs, ys) + aj["dpeb_pct"]) / 100.0
        Hs = {i: esc.get(f"h{i}") for i in (1, 2) if esc.get(f"h{i}") not in (None, "")}
        SPs = {i: esc.get(f"sp{i}") for i in (1, 2) if esc.get(f"sp{i}") not in (None, "")}
        ch = CH.capacidad(esc.get("crs"), esc.get("css"), Hs or None, SPs or None) if CH is not None else None
        fr = ch["factor_recirc"] if ch else 1.0
        rec_lineas = {}
        try:
            Rr = json.load(open(SRC / "pebbles_cc" / "salida" / "resumen.json", encoding="utf-8"))
            st = Rr.get("setting", {}); kt = float(st["k_total"]["k"])
            f13m = (float(ch["r"]) / kt) if (ch and ch.get("r")) else 0.55
            rec_lineas = {Lx: float(st[f"k_{Lx}"]["k"]) * f13m for Lx in ("SAG1", "SAG2") if st.get(f"k_{Lx}")}
            if ch and ch.get("r_linea"):
                rec_lineas.update(ch["r_linea"])
        except Exception:
            pass
        R_L = _num(s.get("Retorno")) or 0.0
        ret_tot = float(base["faja"]) if base["faja"] else None
        share = min(max(R_L / ret_tot, 0.0), 1.0) if ret_tot else 0.5
        r_otra = rec_lineas.get("SAG2" if L == "SAG1" else "SAG1", 0.15)
        memo = {}
        def lazo(tph):
            c = round(float(tph))
            if c not in memo:
                dF = 0.0
                for _ in range(5):
                    zv = k * self._peb_modelo(L, b, e["axb"], e["bwi"], c, e["rpm"], base["peso"] + dpeso, e["finos"], e["f80"],
                                              retorno=R_L + share * dF) + d_edad * c
                    dF = (zv - base["peb"]) + r_otra * (1 - share) * dF
                memo[c] = (zv, dF)
            return memo[c]
        def peb_fn(tph):
            return lazo(tph)[0]
        peb_s = peb_fn(e["tph"])
        def faja_t(tph):
            if base["faja"] is None:
                return None
            return (base["faja"] + lazo(tph)[1]) * fr
        def faja_de(peb):
            return faja_t(e["tph"])
        faja_s = faja_t(e["tph"])
        def exceso(tph):
            p = peb_fn(tph); f = faja_t(tph)
            r = {"pebbles línea (APC)": p - base["lim_linea"] if base["lim_linea"] else -1e9,
                 "faja (límite APC)": f - base["seguro"] if (f is not None and base["seguro"]) else -1e9,
                 "chancado de pebbles": f - ch["cap"] if (f is not None and ch and ch.get("cap")) else -1e9}
            return r
        lo, hi = TPH_RANGO
        if max(exceso(lo).values()) > 0:
            tph_p, limita_p = lo, max(exceso(lo), key=exceso(lo).get)
        elif max(exceso(hi).values()) <= 0:
            tph_p, limita_p = hi, None
        else:
            for _ in range(7):
                mid = (lo + hi) / 2
                if max(exceso(mid).values()) > 0:
                    hi = mid
                else:
                    lo = mid
            tph_p = lo; ex = exceso(hi); limita_p = max(ex, key=ex.get)
        tph_max, limita = (tph_e, "energía (peso estable)") if tph_e <= tph_p else (tph_p, limita_p)
        def techo(clave):
            f = lambda t: exceso(t)[clave]
            a, z = TPH_RANGO
            if f(a) > 0:
                return a
            if f(z) <= 0:
                return None
            for _ in range(7):
                m = (a + z) / 2
                a, z = (a, m) if f(m) > 0 else (m, z)
            return a
        techos = {"energía (peso estable)": _f(tph_e)}
        for c in exceso(base["tph"]):
            techos[c] = _f(techo(c)) if techo(c) is not None else None
        rango = [("Axb", e["axb"], 26.2, 83.0), ("BWI", e["bwi"], 5.3, 14.8)]
        for nom, v, a, z in rango:
            if v < a or v > z:
                avisos.append(f"{nom} {v:g} fuera del rango entrenado [{a}, {z}]: extrapolación")
        hop_h = None
        if ch and ch.get("cap") and faja_s is not None and ch.get("kh"):
            hop_h = (faja_s - ch["cap"]) / ch["kh"]
        hop_min80 = None
        if hop_h is not None and ch.get("hopper_pct") is not None:
            hp0 = float(ch["hopper_pct"])
            if hp0 >= ch["lim_hopper"]:
                hop_min80 = 0.0
                avisos.append(f"Hopper ya en {hp0:.0f} % (límite APC {ch['lim_hopper']:.0f} %)")
            elif hop_h > 0:
                hop_min80 = (ch["lim_hopper"] - hp0) / hop_h * 60
                if hop_min80 < 120:
                    avisos.append(f"Hopper sube {hop_h:.0f} %/h: llega al límite APC de {ch['lim_hopper']:.0f} % en ~{hop_min80:.0f} min")
        for d in (ch or {}).get("por_chancadora", []):
            if d.get("limita", "").startswith("taza"):
                avisos.append(f"CR00{d['cr']}: la taza llega al límite APC ({ch['lim_taza']:.0f} %) antes que la potencia" +
                              (f" con H {d['H']} mm (hoy {d['H_actual']})" if d.get("H") and d.get("H_actual") and d["H"] != d["H_actual"] else ""))
        return {
            "linea": L, "segundos": round(time.time() - t0, 1),
            "entrada": {"base": {k: _f(base[k], 2 if k in ("bwi", "sec", "rpm", "mt") else 1) for k in ("axb", "bwi", "sec", "tph", "rpm", "peso", "mt", "finos", "f80")},
                        "escenario": {k: _f(e[k], 2 if k in ("bwi", "sec", "rpm", "mt") else 1) for k in e}},
            "base": {"ce": _f(ce0, 2), "pot_kw": _f(base["pot"]), "tph_sost": _f(base["pot"] / ce0) if ce0 else None,
                     "peb": _f(base["peb"]), "faja": _f(base["faja"])},
            "escenario": {"ce": _f(ce_s, 2), "pot_kw": _f(pot_s), "tph_sost": _f(tph_e), "peb": _f(peb_s), "faja": _f(faja_s),
                          "silo_pct_h": _f(hop_h, 1), "retorno_linea": _f(R_L), "reparto_retorno": _f(share, 2), "r_otra_linea": _f(r_otra, 3),
                          "faja_por_lazo": _f(lazo(e["tph"])[1]), "hopper_min_80": _f(hop_min80) if hop_h is not None else None, "J": _f(J_s, 3), "peso_pmax": _f(pmax_s), "edad_peb_pct": _f(100 * d_edad, 2)},
            "tph_por_limite": techos,
            "limites": {"lim_linea": _f(base["lim_linea"]), "seguro": _f(base["seguro"]), "hh": _f(base["hh"]),
                        "peso_hi": _f(hi_s), "peso_tg": _f(peso_ref if otra_etapa else base["peso_tg"]),
                        "chancado": _f(ch["cap"]) if ch else None, "chancado_det": ch},
            "tph_max": _f(tph_max), "limita": limita, "avisos": avisos,
        }