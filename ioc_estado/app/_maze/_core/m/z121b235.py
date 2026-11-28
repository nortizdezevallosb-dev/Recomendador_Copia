from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/chancado_peb.py'
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
RAIZ = Path(__file__).resolve().parents[1] / "pebbles_cc"
TAZA = {1: {"bQ": 0.61, "bH": -1.27, "bE_H": 0.005}, 2: {"bQ": 1.54, "bH": -2.91, "bE_H": 0.007}}
TAZA_NIVEL_TIPICO = 45.0
TAZA_TABLA_H = [290, 365, 425, 485]
TAZA_TABLA_Q = [600, 750, 850, 950, 1050, 1175]
TAZA_TABLA = {1: [[49, 58, 61, 64, 64, 64], [43, 46, 53, 59, 59, 59], [32, 35, 42, 52, 54, 54], [32, 32, 35, 48, 54, 54]],
              2: [[72, 72, 74, 74, 74, 74], [43, 57, 66, 66, 70, 70], [43, 43, 43, 45, 70, 70], [43, 43, 43, 45, 70, 70]]}
def nivel_taza_tabla(cr: int, H, Q) -> float:
    M = np.array(TAZA_TABLA[cr], float)
    Hh = float(np.clip(H if H else 400.0, TAZA_TABLA_H[0], TAZA_TABLA_H[-1]))
    Qq = float(np.clip(Q, TAZA_TABLA_Q[0], TAZA_TABLA_Q[-1]))
    col = np.array([np.interp(Qq, TAZA_TABLA_Q, M[i]) for i in range(len(TAZA_TABLA_H))])
    return float(np.interp(Hh, TAZA_TABLA_H, col))
LIM_TAZA = 80.0
SP_MAX_KW = 900.0
LIM_HOPPER = 84.0
def lim_hopper_vigente(dir_salida) -> float:
    try:
        import json as _j
        v = _j.loads((Path(dir_salida) / "ultima_api.json").read_text())["circuito"]["silo"]["hi"]
        return float(v) if v and 50 <= float(v) <= 95 else LIM_HOPPER
    except Exception:
        return LIM_HOPPER
def _r(v, d=1):
    try:
        return None if v is None or pd.isna(v) else round(float(v), d)
    except Exception:
        return None
class Servicio:
    def __init__(self):
        if str(RAIZ) not in sys.path:
            sys.path.insert(0, str(RAIZ))
        from cc import cargar_config
        self.cfg = cargar_config()
        self.out = self.cfg["_salida"]
        self.TL = self.df = self.VF = None
        self.t_df = self.t_vf = 0.0
    def _json(self, nombre, obj):
        tmp = os.path.join(self.out, f".{nombre}.tmp")
        json.dump(obj, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
        os.replace(tmp, os.path.join(self.out, nombre))
    def ciclo(self, dir_salida: Path) -> dict:
        self.dir_salida = dir_salida
        from cc import css_linea as cl, plomadas, datos, forros, recomendar, interfaz as v1, interfaz2
        cfg = self.cfg
        ahora = pd.Timestamp.now(tz=cfg["zona_horaria"]).floor("min")
        if self.df is None or time.time() - self.t_df > 3600:
            self.df, self.t_df = datos.extraer(cfg), time.time()
        if self.TL is None:
            self.TL = cl.extraer(cfg, dias=3)
        else:
            nuevo = cl.extraer(cfg, inicio=ahora - pd.Timedelta("15min"), fin=ahora)
            if len(nuevo):
                self.TL = nuevo.combine_first(self.TL); self.TL.update(nuevo)
        TL = self.TL = cl.completar(self.TL.loc[ahora - pd.Timedelta(days=3):].sort_index())
        df = self.df
        SET = cl.seteos(cfg, TL)
        PA = cl.alinear(plomadas.todas(cfg), cl.contador_historico(cfg, TL), seteos_por_cr=SET)
        SPH = cl.sp_hidroset(cfg, TL)
        CE = cl.css_equipo(cfg, TL, SET, SPH)
        PA = cl.plomadas_equipo(PA, CE, TL, cfg, hist=df)
        CB, DS, POS = cl.cambios_forro(df, cl.contador_historico(cfg, TL), cfg, TL)
        EST = [cl.estado(PA, TL, cfg, cr, CB, POS, DS, SET, CE, SPH) for cr in (1, 2)]
        self._json("css_estado.json", EST)
        if self.VF is None or time.time() - self.t_vf > 3600:
            self.VF, self.t_vf = forros.estimar(cfg, df), time.time()
            self._json("vida_forros.json", self.VF)
            try:
                self.FS = serie_forros(cfg, df)
            except Exception as e:
                self.FS = {"error": f"{type(e).__name__}: {e}"[:200]}
        R = json.load(open(os.path.join(self.out, "resumen.json"), encoding="utf-8"))
        PR = v1._parametros_recomendador(cfg, R, EST, self.VF, TL, df)
        PR["vivo"] = interfaz2._vivo(TL)
        REC = recomendar.recomendar(PR, vivo=PR["vivo"])
        self.PR = PR
        viv = PR["vivo"]
        crs = {}
        for e in EST:
            cr = int(str(e["cr"])[-1]); p = PR["cr"][cr]; vf = (self.VF or {}).get(e["cr"], {})
            css = e.get("css") if e.get("estado") != "parada" else None
            cap = None
            if css:
                ev = recomendar.evalua(PR, [cr], float(css), PR["G"], PR["h"])
                cap = {"t_h": _r(ev["cap"], 0), "potencia_t_h": _r(ev["capP"], 0), "feeder_t_h": _r(p.get("Qfeed"), 0), "limita": ev["lim"]}
            esc = (vf.get("escenarios") or {}).get("campaña en curso") or {}
            crs[e["cr"]] = {
                "estado": e.get("estado"), "css": _r(css), "banda_mm": _r(e.get("banda_mm")), "fuente": e.get("fuente"),
                "plomada": str(e.get("plomada") or "")[:16], "edad_h": _r(e.get("edad_h")), "sp_hidroset": _r(e.get("sp_hidroset")),
                "css_ultima_plomada": _r(e.get("css_ultima_plomada")), "avisos": e.get("avisos", [])[:4],
                "kw": (viv.get(f"p{cr}") or {}).get("v"), "sp_kw": (viv.get(f"sp{cr}") or {}).get("v"),
                "feeder_pct": (viv.get(f"fs{cr}") or {}).get("v"), "taza_pct": (viv.get(f"lv{cr}") or {}).get("v"),
                "H_mm": _r(vf.get("H_estimado_hoy"), 0), "H_medido": _r(vf.get("H_ultimo"), 0), "H_fecha": vf.get("H_ultimo_fecha"),
                "cambio_forros": esc.get("fecha_si_opera_sola") or esc.get("fecha_ritmo_7d"), "capacidad": cap,
                "opera": bool(p.get("opera")),
            }
        J = {"ts": str(ahora)[:16], "cr": crs, "rec": {k: REC.get(k) for k in ("estado", "accion", "opcion", "css_objetivo", "cap", "req",
                                                                            "margen", "limite", "colchon_min", "hopper", "hopper_1h")},
             "opciones": REC.get("opciones"), "generado_th": _r(PR.get("G"), 0), "hopper_pct": (viv.get("hop") or {}).get("v"),
             "hopper_tasa_pct_h": viv.get("hop_tasa"), "retorno_1h": viv.get("ret_1h"), "dureza": PR.get("h"), "kh_t_pct": PR.get("kh"),
             "recirculacion": PR.get("k"), "forros_serie": getattr(self, "FS", None)}
        tmp = Path(dir_salida) / ".chancado_peb.tmp"
        tmp.write_text(json.dumps(J, ensure_ascii=False, default=str)); os.replace(tmp, Path(dir_salida) / "chancado_peb.json")
        return {"accion": J["rec"].get("accion"), "css": {k: v["css"] for k, v in crs.items()}}
    def capacidad(self, crs=None, css=None, H=None, SP=None) -> dict | None:
        from cc import recomendar
        PR = getattr(self, "PR", None)
        if PR is None:
            return None
        ids = [int(c) for c in (crs or [])] or [i for i in (1, 2) if PR["cr"][i].get("opera")] or [1, 2]
        c0 = next((PR["cr"][i].get("css") for i in ids if PR["cr"][i].get("css")), None) or 16.0
        c = float(css) if css not in (None, "") else c0
        ev, ev0 = recomendar.evalua(PR, ids, c, PR["G"], PR["h"]), recomendar.evalua(PR, ids, c0, PR["G"], PR["h"])
        viv = PR.get("vivo") or {}
        v = lambda k: (viv.get(k) or {}).get("v") if isinstance(viv.get(k), dict) else viv.get(k)
        P0 = PR["P0"]; pw = {i: max((v(f"p{i}") or 0) - P0, 0) for i in (1, 2)}
        ret = viv.get("ret_1h") or 0.0; tot = sum(pw.values()) or 1.0
        det, cap = [], 0.0
        for i in ids:
            p = PR["cr"][i]; t = TAZA[i]
            H0 = p.get("H"); Hs = float((H or {}).get(i) or (H or {}).get(str(i)) or H0 or 0) or None
            dH = (Hs - H0) if (Hs and H0) else 0.0
            sp_v = v(f"sp{i}")
            sp_s = (SP or {}).get(i) or (SP or {}).get(str(i))
            sp = float(sp_s) if sp_s not in (None, "") else (float(sp_v) if sp_v and sp_v > 300 else float(PR["SP"]))
            sp = min(sp, SP_MAX_KW)
            xp = recomendar._cap(c, p, (PR.get("h_cr") or {}).get(i, PR["h"]), sp, P0) * float(np.exp(-t["bE_H"] * dH / 10.0))
            xf = p.get("Qfeed") or 1e9
            q_now = ret * pw[i] / tot if pw[i] > 0 else None
            lv0 = v(f"lv{i}")
            if q_now is None or lv0 is None or lv0 < 5:
                q_now = min(xp, xf); lv0 = nivel_taza_tabla(i, H0, q_now)
            lv_cap = lv0 + t["bH"] * dH / 10.0
            xt = q_now + (LIM_TAZA - lv_cap) * 100.0 / t["bQ"]
            x = min(xp, xf, xt); lim = "potencia" if x == xp else ("feeder" if x == xf else f"taza {LIM_TAZA:.0f} %")
            lv_x = lv_cap + t["bQ"] * (x - q_now) / 100.0
            cap += x
            det.append({"cr": i, "cap": round(x), "por_potencia": round(xp), "por_feeder": round(xf) if xf < 1e8 else None,
                        "por_taza": round(xt), "limita": lim, "H": round(Hs) if Hs else None, "H_actual": round(H0) if H0 else None,
                        "taza_actual": _r(lv0, 0), "taza_a_cap": _r(min(lv_x, 100), 0),
                        "dureza": (PR.get("h_cr") or {}).get(i, PR["h"]), "sp_kw": round(sp), "sp_actual_kw": round(float(sp_v)) if sp_v else None})
        hop = v("hop")
        r_linea = {}
        for j, L in ((1, "SAG1"), (2, "SAG2")):
            kL = (PR.get("k_sag") or {}).get(j)
            cL = (PR.get("cortes_linea") or {}).get(L)
            if kL and cL:
                r_linea[L] = round(float(kL) * float(np.mean([recomendar.f13(c, PR["cr"][i], cL)[0] for i in ids])), 3)
        return {"r_linea": r_linea, "cortes_zaranda": {L: [m for m, _ in v_] for L, v_ in (PR.get("cortes_linea") or {}).items()}, "ids": ids, "css": round(c, 1), "css_actual": round(float(c0), 1), "cap": round(cap),
                "factor_recirc": ev["req"] / ev0["req"] if ev0["req"] else 1.0, "r": round(ev["r"], 3),
                "kh": PR.get("kh"), "limita": " / ".join(d["limita"] for d in det), "P80_mm": round(ev["P80"], 1),
                "por_chancadora": det, "hopper_pct": hop, "lim_hopper": lim_hopper_vigente(getattr(self, "dir_salida", None) or Path(__file__).resolve().parents[1] / "estado_molino" / "estado"), "lim_taza": LIM_TAZA}
def serie_forros(cfg, df, dias_max: int = 450) -> dict:
    from cc import forros as fo
    Hs = fo.serie_H(cfg, df.index.tz)
    out = {}
    for cr in (1, 2):
        M = fo.energia(df, cr)
        C = fo.campanas(Hs[cr], M)
        if not C:
            continue
        c = C[-1]; x = c["x"]; t0 = x.index[0]; a = float(c["a"]); H0 = float(c["H0"])
        u = (M - float(M.reindex([t0], method="nearest").values[0])).clip(lower=0)
        ud = u.loc[t0:].resample("1D").last().dropna()
        aj = H0 - a * ud ** fo.BETA
        ahora = M.index[-1]; u_now = float(u.iloc[-1])
        r7 = float((M.iloc[-1] - M.loc[:ahora - pd.Timedelta("7D")].iloc[-1]) / 7)
        u_a, H_a = float(c["u"][-1]), float(x.iloc[-1])
        def proy(ritmo):
            ts, hs = [], []
            if not ritmo or ritmo <= 0.5:
                return {"t": ts, "H": hs}
            for k in range(dias_max + 1):
                h = H_a - a * ((u_now + ritmo * k) ** fo.BETA - u_a ** fo.BETA)
                ts.append(f"{ahora + pd.Timedelta(days=k):%Y-%m-%d}"); hs.append(round(float(h), 1))
                if h <= fo.H_CAMBIO:
                    break
            return {"t": ts, "H": hs}
        out[f"CR00{cr}"] = {"inicio": f"{t0:%Y-%m-%d}", "a": round(a, 2), "H0": H0, "ritmo_7d": round(r7, 1),
                            "ajuste": {"t": [f"{i:%Y-%m-%d}" for i in aj.index], "H": [round(float(v), 1) for v in aj]},
                            "medido": [{"t": f"{i:%Y-%m-%d %H:%M}", "H": float(v)} for i, v in x.items()],
                            "proy_7d": proy(r7), "proy_sola": proy(fo.RITMO_SOLA), "H_cambio": fo.H_CAMBIO, "H_min": fo.H_MINIMO}
    return out
def registrar_plomada(cr: int, css: float, ts: str | None = None, altura_mm: float | None = None) -> str:
    t = pd.Timestamp(ts) if ts else pd.Timestamp.now(tz="America/Lima").tz_localize(None).floor("min")
    f = RAIZ / "entrada" / "plomadas_ioc.csv"
    nuevo = not f.exists()
    with open(f, "a", encoding="utf-8") as h:
        if nuevo:
            h.write("ts,cr,css,hora_dada,ingreso,turno\n")
        h.write(f"{t:%Y-%m-%d %H:%M},{int(cr)},{float(css):.1f},1,{pd.Timestamp.now(tz='America/Lima'):%Y-%m-%d %H:%M},\n")
    if altura_mm:
        g = RAIZ / "entrada" / "whatsapp" / "altura_bowl_ioc.csv"
        nuevo = not g.exists()
        with open(g, "a", encoding="utf-8") as h:
            if nuevo:
                h.write("ts,cr,H_mm\n")
            h.write(f"{t:%Y-%m-%d %H:%M},{int(cr)},{float(altura_mm):.0f}\n")
    return str(t)