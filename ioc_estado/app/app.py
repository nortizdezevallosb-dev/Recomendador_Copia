from __future__ import annotations
import argparse
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parents[1]
os.environ.setdefault("IOC_SRC", str(BASE))
os.environ.setdefault("IOC_DIR_ESTADO", str(BASE / "estado_molino" / "estado"))
sys.path[:0] = [str(BASE / "app"), str(BASE / "estado_molino")]
# --- blindaje IO parquet: escritura atomica + lectura resiliente de bolas_eventos ---
def _blindar_parquet_io():
    import pandas as _pd, os as _os
    _tp0 = _pd.DataFrame.to_parquet
    def _tp(self, path=None, *a, **k):
        if path is None or not isinstance(path, (str, _os.PathLike)) or "partition_cols" in k:
            return _tp0(self, path, *a, **k)
        p = _os.fspath(path); tmp = f"{p}.tmp.{_os.getpid()}"
        _tp0(self, tmp, *a, **k); _os.replace(tmp, p)
    _pd.DataFrame.to_parquet = _tp
    _rp0 = _pd.read_parquet
    _bueno = str(BASE / "potencia_rt" / "estado" / "bolas_eventos.parquet")
    def _rp(path, *a, **k):
        try:
            return _rp0(path, *a, **k)
        except Exception:
            try:
                if isinstance(path, (str, _os.PathLike)) and _os.fspath(path).endswith("bolas_eventos.parquet") and _os.path.abspath(_os.fspath(path)) != _os.path.abspath(_bueno) and _os.path.exists(_bueno):
                    return _rp0(_bueno)
            except Exception:
                pass
            raise
    _pd.read_parquet = _rp
_blindar_parquet_io()
from flask import Flask, jsonify, request, send_from_directory
import api_estado
import datos_seeq
import sesion
import servicio_estado as se
TZ = "America/Lima"
PUBLICAR = os.environ.get("IOC_EST_PUBLICAR", "1") == "1"
DIR = Path(os.environ["IOC_DIR_ESTADO"])
log = logging.getLogger("ioc_estado")
C = {"json": None, "ts": None, "error": None, "ciclos": 0, "publicado": None, "segundos": None, "inicio": str(pd.Timestamp.now(tz=TZ))}
_REENT = {"corriendo": False, "ultimo": None}
def _reentreno_semanal(apc, ahora, dias_min=7):
    import os, time as _t
    f = f"{apc.DIR_MOD}/peso_apc.joblib"
    edad = (_t.time() - os.path.getmtime(f)) / 86400 if os.path.exists(f) else 99
    if _REENT["corriendo"] or edad < dias_min or not (0 <= ahora.hour < 5):
        return
    def job():
        _REENT["corriendo"] = True
        try:
            from seeq import spy
            r = apc.reentrenar(spy, ahora)
            _REENT["ultimo"] = {"ts": str(ahora), **{k: v for k, v in r.items() if k != "curva_pebbles"}}
            (DIR / "reentreno_apc.json").write_text(json.dumps({"ts": str(ahora), **r}, ensure_ascii=False, default=str))
            log.info("reentreno APC: %s", _REENT["ultimo"])
        except Exception:
            log.exception("reentreno APC")
            _REENT["ultimo"] = {"ts": str(ahora), "error": True}
        finally:
            _REENT["corriendo"] = False
    threading.Thread(target=job, daemon=True, name="reentreno_apc").start()
_APR = {"corriendo": False}
def _aprendizaje_semanal(ahora, dias_min=7):
    f = BASE / "app" / "reglas_aprendidas.json"
    try:
        ult = pd.Timestamp(json.loads(f.read_text(encoding="utf-8")).get("aprendido"))
    except Exception:
        ult = None
    if _APR["corriendo"] or not (1 <= ahora.hour < 5) or (ult is not None and ahora - ult < pd.Timedelta(days=dias_min)):
        return
    def job():
        _APR["corriendo"] = True
        try:
            from seeq import spy
            import eventos
            r = eventos.aprender(spy)
            log.info("aprendizaje de contingencias: %s eventos de parada, %s tipos", r.get("n_contingencias"), len(r.get("catalogo") or {}))
        except Exception:
            log.exception("aprendizaje de contingencias")
        finally:
            _APR["corriendo"] = False
    threading.Thread(target=job, daemon=True, name="aprendizaje_contingencias").start()
_TOT_CS = {"SAG1": "PCS.P.ML1_ALIMENTACION.3210QFQIC961.TOT.CS", "SAG2": "PCS.P.ML2_ALIMENTACION.3210QFQIC971.TOT.CS"}
_CS_CACHE = {}
def _oficial_turno(spy, L, t0, fin):
    c = _CS_CACHE.get(L)
    if c and time.time() - c[0] < 600 and c[1] <= t0:
        s = c[2]
    else:
        it = spy.search({"Name": _TOT_CS[L], "Datasource Name": "QVC-PHD-MES"}, quiet=True)
        it = it[it["Name"] == _TOT_CS[L]]
        d = spy.pull(it.head(1), start=t0.tz_localize(TZ), end=fin.tz_localize(TZ), grid=None, header="Name", quiet=True)
        s = pd.to_numeric(d.iloc[:, 0], errors="coerce").dropna() if len(d.columns) else pd.Series(dtype=float)
        s.index = s.index.tz_convert(TZ).tz_localize(None)
        _CS_CACHE[L] = (time.time(), t0, s)
    s = s[s.index >= t0]
    k = t0 + ((s.index - t0) // pd.Timedelta("12h")) * pd.Timedelta("12h")
    return (s.groupby(k).max() / 1000).to_dict()
def _recargas_turno(L, desde, spy=None):
    ev = pd.read_parquet(BASE / "potencia_rt" / "estado" / "bolas_eventos.parquet")
    ev = ev[ev["molino"] == f"SAG {L[-1]}"]
    t0 = pd.Timestamp(desde).floor("D") + pd.Timedelta("7h")
    while t0 > desde:
        t0 -= pd.Timedelta("12h")
    fin = pd.Timestamp.now(tz=TZ).tz_localize(None)
    tur = pd.date_range(t0, fin, freq="12h")
    s = pd.Series(ev["masa_kg"].astype(float).values / 1000, index=pd.to_datetime(ev["inicio"])).sort_index()
    s = s[(s.index >= t0) & (s.index <= fin)]
    k = ((s.index - t0) // pd.Timedelta("12h")).astype(int)
    tot = pd.Series(0.0, index=range(len(tur))); det = {i: [] for i in range(len(tur))}
    for (t, v), i in zip(s.items(), k):
        if 0 <= i < len(tur):
            tot[i] += v; det[i].append(f"{t:%H:%M} {v:.1f} t")
    fd = DIR / f"bolas_diario_{L}.parquet"
    bdia = pd.read_parquet(fd) if fd.exists() else pd.DataFrame(columns=["consumo_g_kwh", "consumo_g_t"])
    cons = bdia["consumo_g_kwh"]
    cgt = bdia["consumo_g_t"] if "consumo_g_t" in bdia else pd.Series(dtype=float)
    ofi = {}
    if spy is not None:
        try:
            ofi = _oficial_turno(spy, L, t0, fin)
        except Exception as e:
            log.warning("bolas TOT.CS %s: %s", L, e)
    out = {"t": [], "turno": [], "t_rec": [], "n": [], "det": [], "gkwh": [], "gt": [], "t_of": []}
    for i, ts in enumerate(tur):
        dia = ts.hour == 7
        out["t"].append(f"{ts + pd.Timedelta('6h'):%Y-%m-%d %H:%M}")
        out["turno"].append(f"{ts:%d-%b} · turno {'día 07–19' if dia else 'noche 19–07'}")
        out["t_rec"].append(round(float(tot[i]), 1)); out["n"].append(len(det[i])); out["det"].append(", ".join(det[i]))
        c = cons.get(ts.normalize())
        out["gkwh"].append(None if c is None or pd.isna(c) else round(float(c), 1))
        g = cgt.get(ts.normalize())
        out["gt"].append(None if g is None or pd.isna(g) else round(float(g), 1))
        o = ofi.get(ts)
        out["t_of"].append(None if o is None or pd.isna(o) else round(float(o), 1))
    return out
_MOTOR_IDS = {"SAG1": {"iest": "3ED263DB-FDDC-4B4E-AD4E-D194207A50BA", "tq": "F690E638-645C-4B7C-A2AA-FFAB6FAB5A47",
                       "tg": "119F4AA1-A2E0-4E91-9306-759A608F5376",
                       "pot": "2DC25BEA-5582-4A05-849F-1A39CD224F9D", "rpm": "A990D106-6B2A-4974-A137-AA3CBEBA2C52", "peso": "473D3E7E-D4A8-45A2-8B4B-1F71507E23F6",
                       "palim": "EA138D4B-51AB-4EF9-AD65-3F9363BADEA9", "pdesc": "0EEC0C75-E140-77E0-8C7F-AE0533953411"},
              "SAG2": {"iest": "54F94DAC-0FAB-47A7-824C-3C43E6994121", "tq": "0C8C8093-E46C-486E-91E6-724A80070EDA",
                       "tg": "0BF5B11C-9B91-48A0-8D31-80C9239931EA",
                       "pot": "9B508898-3352-46F5-B9BA-2A893C2C135D", "rpm": "7FFA4943-C1F3-4684-9C60-3F4A91891783", "peso": "68E7642B-6E05-43AF-8C4C-A82F5F37DD8D",
                       "palim": "C6BEAB9A-BFD9-4992-89BF-37AD809ED698", "pdesc": "56B2294D-A6E1-48E8-ACD8-ABFF96CC38A8"}}
_LIM_I = {"SAG1.hi": "CC540BFC-6C27-47BC-A151-1019A7F5D193", "SAG2.hi": "75C42E30-819E-4043-9AB7-50099279EE80",
          "SAG1.hh": "9E741B9C-C038-4D9A-966C-0DE0EF55BDB8", "SAG2.hh": "5598E3D1-7E31-4043-980C-8260073EC527"}
def _motor(spy, J):
    ids = {f"{L}.{k}": v for L, d in _MOTOR_IDS.items() for k, v in d.items()}
    inv = {v: k for k, v in ids.items()}
    it = pd.DataFrame([{"ID": v, "Type": "Signal"} for v in ids.values()])
    fin = pd.Timestamp.now(tz=TZ)
    def pull(a, b, g):
        R = spy.pull(it, start=a, end=b, grid=g, header="ID", quiet=True).rename(columns=inv).apply(pd.to_numeric, errors="coerce")
        R.index = R.index.tz_convert(TZ).tz_localize(None)
        return R.reindex(columns=list(ids))
    f = DIR / "motor_1h.parquet"
    if f.exists():
        H = pd.read_parquet(f)
    else:
        a = BASE / "analisis" / "carga_motor_1h.parquet"
        H = pd.read_parquet(a).reindex(columns=list(ids)) if a.exists() else pd.DataFrame(columns=list(ids))
    if len(H):
        for c in ids:
            if c not in H.columns:
                H[c] = np.nan
        tope = H.index.max() - pd.Timedelta("2h")
        cola = [c for c in ids if (H[c].last_valid_index() or H.index.min()) < tope]
        if cola:
            a0 = max(min(H[c].last_valid_index() or H.index.min() for c in cola), H.index.max() - pd.Timedelta(days=3))
            it_c = pd.DataFrame([{"ID": ids[c], "Type": "Signal"} for c in cola])
            F = spy.pull(it_c, start=a0.tz_localize(TZ), end=fin, grid="1h", header="ID", quiet=True)
            F = F.rename(columns=inv).apply(pd.to_numeric, errors="coerce")
            F.index = F.index.tz_convert(TZ).tz_localize(None)
            H = H.reindex(columns=list(ids)).combine_first(F.reindex(columns=list(ids)))
    ini = (H.index.max() - pd.Timedelta("2h")).tz_localize(TZ) if len(H) else fin - pd.Timedelta(days=130)
    N = pull(ini, fin, "1h")
    if len(N):
        H = pd.concat([H[H.index < N.index.min()], N]).sort_index()
        H.to_parquet(f)
    M = pull(fin - pd.Timedelta("26h"), fin, "5min")
    r = lambda s: [None if pd.isna(v) else round(float(v)) for v in s]
    lim = {}
    try:
        li = {v: k for k, v in _LIM_I.items()}
        Q = spy.pull(pd.DataFrame([{"ID": v, "Type": "Signal"} for v in _LIM_I.values()]), start=fin - pd.Timedelta(days=60), end=fin,
                     grid=None, header="ID", quiet=True).rename(columns=li).apply(pd.to_numeric, errors="coerce")
        lim = {k: round(float(Q[k].dropna().iloc[-1])) for k in Q if Q[k].notna().any()}
    except Exception as e:
        log.warning("límites de corriente: %s", e)
    def brazo(D, L):
        w = D[f"{L}.rpm"] * 2 * np.pi / 60
        b = (D[f"{L}.pot"] * 1e3 / w) / (D[f"{L}.peso"] * 1e3 * 9.81)
        b[(D[f"{L}.rpm"] < 5) | (D[f"{L}.iest"] < 2000)] = np.nan
        return [None if pd.isna(v) or not np.isfinite(v) else round(float(v), 3) for v in b]
    r1 = lambda s: [None if pd.isna(v) else round(float(v), 2) for v in s]
    for L in _MOTOR_IDS:
        ln = (J.get("lineas") or {}).get(L)
        if ln is None:
            continue
        c0 = (ln.get("llenado_camp") or {}).get("inicio")
        h = H.loc[pd.Timestamp(c0):] if c0 else H.iloc[-24 * 30:]
        ln["motor"] = {"t": [f"{t:%Y-%m-%d %H:%M}" for t in h.index], "iest": r(h[f"{L}.iest"]), "tq": r(h[f"{L}.tq"].abs()),
                       "t5": [f"{t:%Y-%m-%d %H:%M}" for t in M.index], "iest5": r(M[f"{L}.iest"]), "tq5": r(M[f"{L}.tq"].abs()),
                       "tg": r(h[f"{L}.tg"]), "tg5": r(M[f"{L}.tg"]),
                       "lim_hi": lim.get(f"{L}.hi"), "lim_hh": lim.get(f"{L}.hh"),
                       "arm": brazo(h, L), "arm5": brazo(M, L), "rpm": r1(h[f"{L}.rpm"]), "rpm5": r1(M[f"{L}.rpm"]),
                       "palim": r(h[f"{L}.palim"]), "palim5": r(M[f"{L}.palim"]), "pdesc": r(h[f"{L}.pdesc"]), "pdesc5": r(M[f"{L}.pdesc"])}
def _llenado_camp(J):
    for L in ("SAG1", "SAG2"):
        f = DIR / f"llenado_campana_{L}.parquet"
        if not f.exists():
            continue
        H = pd.read_parquet(f)
        e = DIR / f"estado_1min_{L}.parquet"
        if e.exists():
            E = pd.read_parquet(e, columns=["J", "BOLAS_T", "V_LIBRE_M3", "PESO_T"])
            N = E.loc[E.index >= H.index.max()].resample("1h").mean()
            if len(N):
                N["Jb"] = N["BOLAS_T"] / (N["V_LIBRE_M3"] * 0.6 * 7.8)
                H = pd.concat([H[H.index < N.index.min()], N[H.columns.intersection(N.columns)]]).sort_index()
                H.to_parquet(f)
        ln = (J.get("lineas") or {}).get(L)
        if ln is not None:
            r = lambda s, d=4: [None if pd.isna(v) else round(float(v), d) for v in s]
            ln["llenado_camp"] = {"t": [f"{t:%Y-%m-%d %H:%M}" for t in H.index], "J": r(H["J"]), "Jb": r(H["Jb"]),
                                  "inicio": f"{H.index.min():%Y-%m-%d %H:%M}"}
            try:
                from seeq import spy
                ln["recargas_turno"] = _recargas_turno(L, H.index.min(), spy)
            except Exception as e:
                log.warning("recargas por turno %s: %s", L, e)
def ciclo(sv, ses):
    from seeq import spy
    ses.asegurar()
    ahora = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min") - pd.Timedelta("1min")
    if not all((DIR / f"estado_1min_{L}.parquet").exists() for L in se.LINEAS):
        log.info("inicializando desde el arranque: %s", sv.inicializar(ahora))
    pub = PUBLICAR
    r = sv.ciclo(ahora, publicar=pub)
    if pub:
        C["publicado"] = str(ahora)
    _modelos_locales(ahora)
    A = datos_seeq.ahora(spy, DIR, sv.cfg["arranques"], ahora)
    J = api_estado.construir(A)
    try:
        _llenado_camp(J)
    except Exception as e:
        log.warning("llenado campaña: %s", e)
    try:
        _motor(spy, J)
    except Exception as e:
        log.warning("motor (corriente y torque): %s", e)
    try:
        import seteos_peb
        J["seteos_peb"] = seteos_peb.leer(spy, DIR)
    except Exception as e:
        log.warning("seteos pebbles: %s", e)
    J["servicio"] = r
    try:
        import apc
        J["apc"] = apc.leer(spy, ahora)
        _reentreno_semanal(apc, ahora)
    except Exception as e:
        log.warning("apc: %s", e)
        J["apc"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        import sens_modelos
        sens_modelos.lanzar(_PS, DIR, C, _SIM_LOCK)
    except Exception as e:
        log.warning("sens_modelos: %s", e)
    try:
        import peso_rec, apc as _apc
        peso_rec.recomendar(spy, _apc, J, DIR, BASE)
    except Exception as e:
        log.warning("peso recomendado: %s", e)
    try:
        import morrell_mon
        morrell_mon.monitor(J, DIR, BASE)
    except Exception as e:
        log.warning("morrell: %s", e)
    try:
        import equipos
        import balance_jk
        J["equipos"] = equipos.leer(spy, ahora)
        J["balance"] = balance_jk.calcular(J)
        for _k, _f in (("regimenes", BASE / "app" / "regimenes_circuito.json"),
                       ("sim_mineral", BASE / "granulometria" / "sim_mineralogia_casos.json")):
            if _f.exists():
                J[_k] = json.loads(_f.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning("equipos/balance: %s", e)
        J.setdefault("equipos", {"error": f"{type(e).__name__}: {e}"[:200]})
        J["balance"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        import secuencia
        J["secuencia"] = secuencia.calcular(spy, ahora)
    except Exception as e:
        log.warning("secuencia: %s", e)
        J["secuencia"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        import recursivo
        J["recursivo"] = recursivo.obtener(spy, ahora)
    except Exception as e:
        log.warning("recursivo: %s", e)
        J["recursivo"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        import recomendacion
        J["reco"] = recomendacion.calcular(J)
    except Exception as e:
        log.warning("reco: %s", e)
        J["reco"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        import diagnostico
        J["diagnostico"] = diagnostico.diagnosticar(spy, J, ahora)
    except Exception as e:
        log.warning("diagnostico: %s", e)
        J["diagnostico"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    try:
        import gestion
        J["gestion"] = gestion.gestionar(J, DIR, ahora)
        _aprendizaje_semanal(ahora)
    except Exception as e:
        log.warning("gestion: %s", e)
        J["gestion"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    (DIR / "ultima_api.json").write_text(json.dumps(J, ensure_ascii=False, default=str))
    C.update(json=J, ts=str(ahora), error=None)
_PS = {}
_SIM_LOCK = threading.Lock()
H_LOCAL = "26h"
def _guardar(nombre, T, ahora):
    if T is None or not len(T):
        return
    f = DIR / f"{nombre}_local.parquet"
    H = pd.read_parquet(f) if f.exists() else None
    if H is not None and len(H):
        H = pd.concat([H[H.index < T.index.min()], T])
        H = H[~H.index.duplicated(keep="last")].sort_index()
    else:
        H = T
    H.loc[ahora - pd.Timedelta(H_LOCAL):].to_parquet(f)
def _ruta(p):
    p = str(BASE / p)
    if p not in sys.path:
        sys.path.insert(0, p)
def _mineral(ahora):
    _ruta("mineral_local")
    import mineral_local as ml
    return ml.actualizar(ahora + pd.Timedelta("1min"))
def _ce(ahora):
    _ruta("ce_sag")
    if "ce" not in _PS:
        from ce_sag.io.seeq import FuenteSeeq as FCE
        from ce_sag.pipeline.puntear import Punteador
        _PS["ce"] = Punteador(FCE())
        f, leer = _PS["ce"].fuente, _PS["ce"].fuente.leer
        def leer_y_guardar(inicio, fin, columnas=None):
            d = leer(inicio, fin, columnas)
            if columnas is None:
                _PS["ce_df"] = d
            return d
        f.leer = leer_y_guardar
        if not all((BASE / "ce_sag" / "estado" / f"mt_sag{n}.json").exists() for n in (1, 2)):
            _PS["ce"].inicializar(ahora - pd.Timedelta("2h"))
    out = _PS["ce"].correr(publicar=False)
    _guardar("ce", out, ahora)
    return {"minutos": len(out)}
def _pebbles(ahora):
    _ruta("pebbles_rt")
    import servicio_pebbles as spb
    if "peb" not in _PS:
        _PS["peb"] = spb._fuente()
        if not all((BASE / "pebbles_rt" / "estado" / f"estado_{L}.json").exists() for L in se.LINEAS):
            spb.inicializar(_PS["peb"], ahora)
    r = spb.correr(_PS["peb"], ahora + pd.Timedelta("1min"), None, publicar=False)
    T = pd.concat({L: df for L, df in r.items() if len(df)}, axis=1) if any(len(df) for df in r.values()) else None
    if T is not None:
        T.columns = [f"IOC.PEB.{L}.{c}" for L, c in T.columns]
        _guardar("pebbles", T, ahora)
    _autoajuste_pebbles(spb, ahora)
    _peb_variables(spb)
    return {L: len(df) for L, df in r.items()}
def _peb_variables(spb):
    import threading
    h = _PS.get("pv_hilo")
    if h is not None and h.is_alive():
        return
    f = DIR / "peb_variables.json"
    if f.exists() and time.time() - f.stat().st_mtime < 600:
        return
    import nucleo
    import peb_variables as pv
    def correr():
        try:
            pv.guardar(spb, nucleo, spb._fuente(), f)
        except Exception:
            log.exception("variables del modelo de pebbles")
    _PS["pv_hilo"] = threading.Thread(target=correr, daemon=True, name="peb_variables")
    _PS["pv_hilo"].start()
def _autoajuste_pebbles(spb, ahora):
    import threading
    import autoajuste as aa
    h = _PS.get("aa_hilo")
    if h is not None and h.is_alive():
        return
    d = aa._leer()
    if d.get("ultimo") and pd.Timestamp(ahora) - pd.Timestamp(d["ultimo"]) < pd.Timedelta(hours=aa.CADA_H):
        return
    import nucleo
    def correr():
        try:
            aa.ciclo(spb, nucleo, spb._fuente(), ahora)
        except Exception:
            log.exception("autoajuste pebbles")
    _PS["aa_hilo"] = threading.Thread(target=correr, daemon=True, name="autoajuste_pebbles")
    _PS["aa_hilo"].start()
def _pronostico(ahora):
    import pronostico as pr
    import servicio_pebbles as spb
    _ruta("mineral_local")
    import mineral_local as ml
    M = pd.read_parquet(ml.ARCH).iloc[-1]
    Tp = pd.read_parquet(DIR / "potencia_local.parquet")
    Hc = pd.read_parquet(DIR / "ce_local.parquet")
    res, err = {}, {}
    for L in se.LINEAS:
        n = int(L[-1])
        partes = {}
        for k, fn in (("pot", lambda: pr.potencia(Tp, L)),
                      ("ce", lambda: pr.ce(_PS["ce"], _PS.get("ce_df"), M, Hc, n)),
                      ("peb", lambda: pr.pebbles(spb, _PS["peb"], L, ahora, M))):
            try:
                partes[k] = fn()
            except Exception as e:
                log.exception("pronóstico %s %s", L, k)
                partes[k], err[f"{L}.{k}"] = {}, f"{type(e).__name__}: {e}"[:200]
        res[L] = pr.armar(partes["pot"], partes["ce"], partes["peb"])
    J = {"ts": str(ahora), "lineas": res, "errores": err,
         "mineral": {h: {k: (None if pd.isna(M.get(f"IOC.PILE31.{k}_{h}")) else round(float(M.get(f"IOC.PILE31.{k}_{h}")), 2))
                         for k in ("AXB", "BWI")} for h in ("ALINEADO", "P60", "P120")}}
    (DIR / "pronostico.json").write_text(json.dumps(J, ensure_ascii=False))
    return {L: res[L]["P60"] for L in res}
def _chancado(ahora):
    import chancado_peb
    if "ch" not in _PS:
        _PS["ch"] = chancado_peb.Servicio()
    return _PS["ch"].ciclo(DIR)
def _modelos_locales(ahora):
    res = {}
    for nombre, fn in (("mineral", _mineral), ("ce", _ce), ("pebbles", _pebbles), ("potencia", _potencia_local),
                       ("bolas", _bolas), ("pronostico", _pronostico), ("chancado", _chancado)):
        t0 = time.time()
        try:
            res[nombre] = {"ok": True, "r": fn(ahora), "s": round(time.time() - t0, 1)}
        except Exception as e:
            log.exception(nombre)
            res[nombre] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400], "s": round(time.time() - t0, 1)}
    C["modelos"] = res
def _bolas(ahora):
    from seeq import spy
    import correccion_bolas as cb
    T = cb.ciclo(spy, datos_seeq._buscar, DIR, ahora)
    _guardar("bolas", T, ahora)
    u = T.iloc[-1]
    return {L: round(float(sum(u.get(f"IOC.BOL.{L}.T_{v}", 0) for v in ("0_1H", "1_3H", "3_6H"))), 1) for L in ("SAG1", "SAG2")}
def _potencia_local(ahora):
    import yaml
    P = BASE / "potencia_rt"
    if str(P) not in sys.path:
        sys.path.insert(0, str(P))
    import servicio_potencia as sp
    if "ps" not in _PS:
        cfgp = yaml.safe_load(open(P / "config.yaml", encoding="utf-8"))
        sp._rutas(cfgp)
        from fuente import FuenteSeeq
        est = P / "estado"
        _PS["ps"] = sp.Servicio(cfgp, FuenteSeeq(cfgp, est), est)
        if not all((est / f).exists() for f in ("publicado.json", "bolas_SAG1.parquet", "bolas_SAG2.parquet", "mt_SAG1.json", "mt_SAG2.json")):
            _PS["ps"].inicializar(ahora)
    T = _PS["ps"].ciclo(ahora, publicar=False)
    _guardar("potencia", T, ahora)
    return {"filas": len(T)}
def ciclo_rapido(ses):
    from seeq import spy
    if not C.get("json"):
        return
    ses.asegurar()
    ahora = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min") - pd.Timedelta("1min")
    J = dict(C["json"])
    import apc
    J["apc"] = apc.leer(spy, pd.Timestamp.now(tz=TZ).tz_localize(None))
    try:
        import piso
        J["piso"] = piso.leer(spy, pd.Timestamp.now(tz=TZ))
    except Exception as e:
        log.warning("rápido piso: %s", e)
    try:
        import equipos
        import balance_jk
        J["equipos"] = equipos.leer(spy, ahora)
        J["balance"] = balance_jk.calcular(J)
    except Exception as e:
        log.warning("rápido equipos/balance: %s", e)
    try:
        import recomendacion
        J["reco"] = recomendacion.calcular(J)
    except Exception as e:
        log.warning("rápido reco: %s", e)
    try:
        import diagnostico
        J["diagnostico"] = diagnostico.diagnosticar(spy, J, ahora)
    except Exception as e:
        log.warning("rápido diagnostico: %s", e)
    J["ts_rapido"] = f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M:%S}"
    C.update(json=J)
def bucle():
    ses = sesion.Sesion(BASE / ".seeq_token.json")
    sv = se.Servicio(dir_estado=DIR)
    ult = 0.0
    while True:
        t0 = time.time()
        if t0 - ult >= 280 or not C.get("json"):
            try:
                ciclo(sv, ses)
                C["ciclos"] += 1
            except Exception:
                C["error"] = traceback.format_exc()[-3000:]
                log.exception("ciclo con error")
            C["segundos"] = round(time.time() - t0, 1)
            ult = t0
        else:
            try:
                ciclo_rapido(ses)
                C["rapidos"] = C.get("rapidos", 0) + 1
            except Exception:
                log.exception("ciclo rápido con error")
            C["seg_rapido"] = round(time.time() - t0, 1)
        time.sleep(max(3, 30 - (time.time() % 30) + 5))
_SOMBRA = {"ultimo": None, "error": None, "corridas": 0}
def _hilo_sombra(cada_min=10):
    import warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    g = str(BASE / "granulometria")
    if g not in sys.path:
        sys.path.insert(0, g)
    ses = sesion.Sesion(BASE / ".seeq_token.json")
    while True:
        time.sleep(max(20, cada_min * 60 - (time.time() % (cada_min * 60)) + 40))
        try:
            from seeq import spy
            import sombra_pebbles as SP
            ses.asegurar()
            r = SP.correr(spy, registrar=True)
            _SOMBRA.update(ultimo=f"{r.get('ts')} {r.get('nivel')} {r.get('recomendacion', '')}", error=None)
            _SOMBRA["corridas"] += 1
        except Exception as e:
            log.exception("criterio pebbles sombra")
            _SOMBRA["error"] = f"{type(e).__name__}: {e}"[:300]
_LOCK = {"fd": None}
def _tomar_candado():
    import fcntl
    if _LOCK["fd"] is not None:
        return True
    fd = open(DIR / "ciclo.lock", "a+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fd.close()
        return False
    fd.seek(0); fd.truncate(); fd.write(f"{os.getpid()} {pd.Timestamp.now(tz=TZ)}"); fd.flush()
    _LOCK["fd"] = fd
    return True
def _arrancar_hilos():
    C["rol"] = "principal"
    threading.Thread(target=bucle, daemon=True, name="ciclo").start()
    threading.Thread(target=_hilo_sombra, daemon=True, name="sombra_pebbles").start()
def _espejo():
    f = DIR / "ultima_api.json"
    while True:
        if _tomar_candado():
            log.info("candado tomado: esta copia pasa a principal")
            _arrancar_hilos()
            return
        try:
            if f.exists():
                C["json"] = json.loads(f.read_text())
                C["ts"] = str(pd.Timestamp.fromtimestamp(f.stat().st_mtime, tz=TZ).floor("s"))
        except Exception:
            pass
        time.sleep(30)
def crear_app(arrancar=True):
    app = Flask(__name__, static_folder=None)
    st = BASE / "app" / "static"
    f = DIR / "ultima_api.json"
    if f.exists():
        try:
            C["json"] = json.loads(f.read_text())
        except Exception:
            pass
    app.add_url_rule("/", "pagina", lambda: send_from_directory(st, "estado_modelos.html"))
    app.add_url_rule("/estado_modelos", "pagina2", lambda: send_from_directory(st, "estado_modelos.html"))
    app.add_url_rule("/simulacion", "simulacion", lambda: send_from_directory(st, "simulacion.html"))
    app.add_url_rule("/api/guardias", "guardias", lambda: send_from_directory(BASE / "analisis", "guardias_12m.json"))
    def api():
        if C["json"] is None:
            return jsonify({"error": "sin datos todavía", "detalle": C["error"]}), 503
        return jsonify(C["json"])
    app.add_url_rule("/api/estado_modelos", "api", api)
    def plomada():
        from flask import request
        import chancado_peb
        d = request.get_json(force=True, silent=True) or {}
        try:
            cr, css = int(d.get("cr")), float(d.get("css"))
            if cr not in (1, 2) or not (5 <= css <= 40):
                raise ValueError("CR 1/2 y CSS entre 5 y 40 mm")
            h = float(d["altura_mm"]) if d.get("altura_mm") not in (None, "") else None
            if h is not None and not (150 <= h <= 600):
                raise ValueError("altura de bowl entre 150 y 600 mm")
            ts = chancado_peb.registrar_plomada(cr, css, d.get("ts") or None, h)
            return jsonify({"ok": True, "ts": ts, "nota": "se usa en el próximo ciclo (≤ 5 min)"})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400
    app.add_url_rule("/api/plomada", "plomada", plomada, methods=["POST"])
    def simular():
        from flask import request
        import simulador
        d = request.get_json(force=True, silent=True) or {}
        L = d.get("L", "SAG1")
        if L not in ("SAG1", "SAG2"):
            return jsonify({"error": "línea inválida"}), 400
        if "ce" not in _PS or "peb" not in _PS:
            return jsonify({"error": "los modelos aún no corren su primer ciclo"}), 503
        if "sim" not in _PS:
            _PS["sim"] = simulador.Simulador(_PS, DIR)
        try:
            with _SIM_LOCK:
                return jsonify(_PS["sim"].simular(L, d, C["json"], _PS.get("ch")))
        except Exception as e:
            log.exception("simulador")
            return jsonify({"error": f"{type(e).__name__}: {e}"[:300]}), 500
    app.add_url_rule("/api/simular", "simular", simular, methods=["POST"])
    def simular_planta():
        from flask import request
        import simulador
        import planta
        d = request.get_json(force=True, silent=True) or {}
        if "ce" not in _PS or "peb" not in _PS:
            return jsonify({"error": "los modelos aún no corren su primer ciclo"}), 503
        if "sim" not in _PS:
            _PS["sim"] = simulador.Simulador(_PS, DIR)
        if "planta" not in _PS:
            _PS["planta"] = planta.Planta(_PS["sim"])
        try:
            with _SIM_LOCK:
                return jsonify(_PS["planta"].simular(d, C["json"], _PS.get("ch"), palancas=bool(d.get("palancas"))))
        except Exception as e:
            log.exception("simulador de planta")
            return jsonify({"error": f"{type(e).__name__}: {e}"[:300]}), 500
    app.add_url_rule("/api/simular_planta", "simular_planta", simular_planta, methods=["POST"])
    def criterio_pebbles():
        g = BASE / "granulometria"
        f = g / "criterio_pebbles_ultimo.json"
        if not f.exists():
            return jsonify({"error": "el criterio aún no corre (hilo sombra_pebbles, cada 10 min)"}), 503
        try:
            J = json.loads(f.read_text(encoding="utf-8"))
            J["edad_min"] = round((time.time() - f.stat().st_mtime) / 60, 1)
            lg = g / "criterio_pebbles_log.csv"
            if lg.exists():
                J["registro"] = json.loads(pd.read_csv(lg).tail(36).iloc[::-1].to_json(orient="records", force_ascii=False))
            return jsonify(J)
        except Exception as e:
            return jsonify({"error": f"{type(e).__name__}: {e}"[:300]}), 500
    app.add_url_rule("/api/criterio_pebbles", "criterio_pebbles", criterio_pebbles)
    def peb_variables():
        f = DIR / "peb_variables.json"
        if not f.exists():
            return jsonify({"error": "aún no se calcula (cada 10 min)"}), 503
        J = json.loads(f.read_text(encoding="utf-8"))
        J["edad_min"] = round((time.time() - f.stat().st_mtime) / 60, 1)
        return jsonify(J)
    app.add_url_rule("/api/peb_variables", "peb_variables", peb_variables)
    app.add_url_rule("/salud.json", "salud", lambda: jsonify({**{k: v for k, v in C.items() if k != "json"}, "sombra_pebbles": _SOMBRA}))
    import hashlib as _hl, hmac as _hm
    fdet, cook, ttl = BASE / "app" / "detalle_auth.json", "ioc_est_det", 12 * 3600
    def det_conf():
        try:
            return json.loads(fdet.read_text())
        except Exception:
            return {}
    def det_firma(exp, sec):
        return _hm.new(sec.encode(), str(exp).encode(), _hl.sha256).hexdigest()
    def detalle_ok():
        try:
            c = det_conf(); tok = request.cookies.get(cook, "")
            if not c.get("secret") or "." not in tok:
                return False
            exp, sig = tok.split(".", 1)
            return int(exp) > time.time() and _hm.compare_digest(sig, det_firma(int(exp), c["secret"]))
        except Exception:
            return False
    SOLO_DETALLE = {"/simulacion", "/api/guardias", "/api/peb_variables", "/api/plomada"}
    @app.before_request
    def _restringir():
        if request.path in SOLO_DETALLE and not detalle_ok():
            return ("Not Found", 404)
    def det_estado():
        return jsonify({"activo": detalle_ok(), "configurado": bool(det_conf().get("hash"))})
    def det_login():
        c = det_conf(); pwd = (request.get_json(silent=True) or {}).get("password") or ""
        if not c.get("hash"):
            return jsonify({"ok": False, "msg": "Modo detalle sin contraseña configurada."}), 403
        calc = _hl.pbkdf2_hmac("sha256", pwd.encode(), bytes.fromhex(c["salt"]), 200_000).hex()
        if not _hm.compare_digest(calc, c["hash"]):
            time.sleep(1.5)
            return jsonify({"ok": False, "msg": "Contraseña incorrecta."}), 401
        exp = int(time.time()) + ttl
        r = jsonify({"ok": True})
        r.set_cookie(cook, f"{exp}.{det_firma(exp, c['secret'])}", max_age=ttl, httponly=True, secure=True, samesite="Lax", path="/")
        return r
    def det_logout():
        r = jsonify({"ok": True}); r.delete_cookie(cook, path="/"); return r
    app.add_url_rule("/api/detalle/estado", "det_estado", det_estado)
    app.add_url_rule("/api/detalle/login", "det_login", det_login, methods=["POST"])
    app.add_url_rule("/api/detalle/logout", "det_logout", det_logout, methods=["POST"])
    if arrancar:
        if _tomar_candado():
            _arrancar_hilos()
        else:
            C["rol"] = "espejo"
            threading.Thread(target=_espejo, daemon=True, name="espejo").start()
    return app
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--puerto", type=int, default=8851)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    crear_app().run(host="127.0.0.1", port=a.puerto, threaded=True)