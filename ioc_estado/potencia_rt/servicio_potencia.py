from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
AQUI = Path(__file__).resolve().parent
TZ = "America/Lima"
def _rutas(cfg):
    r = cfg["rutas"]
    base = Path(r["potencia_1min"])
    for p in [r["geometria_sag"], base, base / "hibrido", base / "explicativo", AQUI]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
class Servicio:
    LINEAS = ("SAG1", "SAG2")
    def __init__(self, cfg: dict, fuente, dir_estado: Path | None = None):
        _rutas(cfg)
        global mp, hp, ex, gs
        import modelo_potencia_1min as mp
        import hibrido_potencia as hp
        import explicativo_potencia as ex
        import geometria_sag as gs
        self.cfg, self.fuente = cfg, fuente
        self.s = cfg["servicio"]
        self.dir = Path(dir_estado or (AQUI / cfg["rutas"]["estado"]))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.reg = gs.Registro(Path(cfg["rutas"]["geometria_sag"]) / "relineos.yaml")
        mcfg = cfg["modelos"]
        self.M1 = hp.leer(AQUI / mcfg["SAG1"]["archivo"])
        if self.M1["cal"].get("geometria", "fija") != hp.GEOMETRIA:
            raise RuntimeError(f"hibrido_potencia.GEOMETRIA={hp.GEOMETRIA} pero el modelo SAG1 es "
                               f"{self.M1['cal'].get('geometria', 'fija')}: revisar el parche instalado")
        hp.ANCLA.update(ventana="24h", rezago="1h")
        self.E2 = ex.leer(AQUI / mcfg["SAG2"]["archivo"])
        self.P = {m: ex.leer(AQUI / mcfg[m]["pronostico"])["pronostico"] for m in self.LINEAS}
        self.prm = {"SAG1": self.M1["bolas"], "SAG2": self.E2["bolas"]}
        self.banda = json.load(open(AQUI / mcfg["bandas"]))
        self.ME = {m: hp.leer(AQUI / "modelos" / f"potencia_hibrido_{m}_estado.pkl") for m in self.LINEAS
                   if (AQUI / "modelos" / f"potencia_hibrido_{m}_estado.pkl").exists()}
        import os
        self.dir_em = Path(os.environ.get("IOC_DIR_ESTADO", str(AQUI.parent / "estado_molino" / "estado")))
    def _f(self, nombre):
        return self.dir / nombre
    def _cont(self, m):
        return gs.ContadorMt(self._f(f"mt_{m}.json"), self.reg, m)
    def _grilla(self, d, ini, fin):
        d = d[~d.index.duplicated(keep="last")].sort_index()
        return d.reindex(pd.date_range(pd.Timestamp(ini).floor("min"), pd.Timestamp(fin).floor("min"), freq="1min"))
    def inicializar(self, ahora: pd.Timestamp):
        ahora = pd.Timestamp(ahora).floor("min")
        for m in self.LINEAS:
            c = self.reg.vigente(m, ahora)
            d = self._grilla(self.fuente.leer(c.arranque - pd.Timedelta("1h"), ahora), c.arranque - pd.Timedelta("1h"), ahora)
            self._cont(m).inicializar(d)
            B = mp.inventario_bolas(d, m, self.prm[m])
            B.loc[ahora - pd.Timedelta(hours=self.s["cache_h"]):].to_frame("B").to_parquet(self._f(f"bolas_{m}.parquet"))
        ini = ahora - pd.Timedelta(hours=self.s["cache_h"])
        self._grilla(self.fuente.leer(ini, ahora), ini, ahora).to_parquet(self._f("cache_1min.parquet"))
        json.dump({"ultimo": str(ahora)}, open(self._f("publicado.json"), "w"))
    def _cache(self, ahora):
        f = self._f("cache_1min.parquet")
        ini = ahora - pd.Timedelta(hours=self.s["cache_h"])
        rel = ahora - pd.Timedelta(hours=self.s["relectura_h"])
        C = pd.read_parquet(f) if f.exists() else None
        if C is None or C.index.max() < rel or C.index.min() > ini + pd.Timedelta("1h"):
            C = self.fuente.leer(ini, ahora)
        else:
            N = self.fuente.leer(rel, ahora)
            C = pd.concat([C[C.index < N.index.min()], N])
        C = self._grilla(C, ini, ahora)
        C.to_parquet(f)
        return C
    def _bolas(self, C, m, ahora):
        H = pd.read_parquet(self._f(f"bolas_{m}.parquet"))["B"]
        rel = ahora - pd.Timedelta(hours=self.s["relectura_h"])
        t0 = H.index[H.index <= rel].max() if (H.index <= rel).any() else H.index.min()
        seg = C.loc[C.index > t0]
        R = mp._recarga_t(seg, m).to_numpy()
        E = mp._energia(seg, m)
        prm = self.prm[m]
        lam = (E / (prm["energia_media_kW"] * prm["tau_dias"] * 1440)).to_numpy()
        camp = mp.asignar(seg.index, m)[0].astype(str).to_numpy()
        cp = str(mp.asignar(pd.DatetimeIndex([t0]), m)[0].iloc[0])
        B, out = float(H.loc[t0]), np.empty(len(seg))
        for i in range(len(seg)):
            if camp[i] != cp:
                B, cp = prm["B_ss_t"], camp[i]
            B = B * (1 - lam[i]) + R[i]
            out[i] = B
        H = pd.concat([H.loc[:t0], pd.Series(out, index=seg.index)])
        H = H.loc[ahora - pd.Timedelta(hours=self.s["cache_h"]):]
        H.to_frame("B").to_parquet(self._f(f"bolas_{m}.parquet"))
        return H.reindex(C.index)
    def _pronostico(self, X, m):
        Mp = self.P[m]
        pr = ex.pronostico(Mp, X)
        out = pd.DataFrame({"PRONOSTICO_KW": pr["pronostico"]}, index=X.index)
        b_ahora = Mp["b0"] + sum(Mp["co"][k] * X[k] for k in Mp["feats"])
        a = np.log(pr["pronostico"] / b_ahora)
        for h in ("P60", "P120"):
            cols = {k: f"{k} {h}" for k in Mp["feats"]}
            if all(c in X.columns for c in cols.values()):
                b = Mp["b0"] + sum(Mp["co"][k] * X[c] for k, c in cols.items())
                out[f"PRONOSTICO_{h}_KW"] = b * np.exp(a)
        return out
    def _linea(self, C, m, ahora):
        import mineral
        C, proy = mineral.completar(C)
        cont = self._cont(m)
        cont.avanzar(C)
        Mt = gs.mt_ventana(C, m, self.reg, cont)
        B = self._bolas(C, m, ahora)
        X = hp.matriz(C, m, self.prm[m], B=B, Mt=Mt)
        for k in ("Axb P60", "Axb P120", "BWI P60", "BWI P120"):
            if k in C.columns:
                X[k] = C[k]
        q = float(self.banda[m])
        faltan = [c for c in (hp.FEAT_ANC if m == "SAG1" else self.E2["feats"]) if c in X and pd.isna(X[c].iloc[-1])]
        if faltan:
            logging.getLogger("potencia_rt").warning("%s: variables sin dato en el último minuto: %s", m, faltan)
        if m == "SAG1":
            pf = pd.Series(hp.fisica(X, self.M1["cal"]), index=X.index)
            a = hp.ancla_log(X["Potencia"], pf, X["excluir"])
            esp = hp.predecir(self.M1, X, True)
            o = pd.DataFrame({"FISICA_KW": pf, "ANCLA_LOG": a, "J": X["J"], "INVENTARIO_BOLAS_T": X["B"]}, index=X.index)
        else:
            S = ex.puntuar(self.E2, X)
            esp = S["esperado"]
            o = pd.DataFrame({"ANCLA_KW": S["ancla_kW"], "RETORNO_PEBBLES_TH": X["pebret"]}, index=X.index)
        if m in self.ME:
            try:
                o["ESPERADO_ESTADO_KW"] = self._hib_estado(X, m)
            except Exception as e:
                logging.getLogger("potencia_rt").warning("%s: híbrido con estado: %s", m, e)
        o["REAL_KW"] = X["Potencia"]
        o["ESPERADO_KW"] = esp
        o["BANDA_INF_KW"], o["BANDA_SUP_KW"] = esp - q, esp + q
        o["RESIDUO_KW"] = X["Potencia"] - esp
        o["DESVIACION_PCT"] = (X["Potencia"] / esp - 1) * 100
        o["FUERA_BANDA"] = (o["RESIDUO_KW"].abs() > q).astype(float).where(esp.notna())
        o["EXCLUIR"] = X["excluir"].astype(float)
        o["ARRANQUE"] = X["arranque"]
        o["D1_DIAS"] = X["d1"]
        o["MINERAL_PROYECTADO_MIN"] = proy.reindex(X.index)
        rk = C[f"{m}_recarga_kg"].fillna(0)
        o["BOLAS_PROVISIONAL"] = (rk.rolling("45min").sum() > 0).astype(float)
        return o.join(self._pronostico(X, m))
    def _hib_estado(self, X, m):
        E = pd.read_parquet(self.dir_em / f"estado_1min_{m}.parquet").reindex(X.index)
        X2 = X.copy()
        X2["W_fis"], X2["V_fis"], X2["D_fis"] = E["W_CARGA_T"], E["V_LIBRE_M3"], E["D_M"]
        X2["B"], X2["J"] = E["BOLAS_T"], E["J"]
        X2["NB"] = X2["RPM"] * X2["B"] / 1e3
        X2["dJ"] = X2["J"] - X2["J"].where(~X2["excluir"]).rolling("3D", min_periods=60).median()
        X2.attrs["geometria"] = "dinamica"
        return hp.predecir(self.ME[m], X2, True)
    def ciclo(self, ahora: pd.Timestamp, publicar: bool = True) -> pd.DataFrame:
        t0 = time.time()
        ahora = pd.Timestamp(ahora).floor("min")
        C = self._cache(ahora)
        pub = json.load(open(self._f("publicado.json")))
        ult = pd.Timestamp(pub["ultimo"])
        n = int(min(max((ahora - ult) / pd.Timedelta("1min"), self.s.get("republicar_min", 60)), self.s["publicar_max_min"]))
        cols = {}
        for m in self.LINEAS:
            o = self._linea(C, m, ahora).iloc[-n:]
            for c in o.columns:
                cols[f"{self.s['prefijo']}.{m}.{c}"] = o[c].astype(float)
        T = pd.DataFrame(cols)
        if publicar:
            from seeq import spy
            Tp = T.copy(); Tp.index = Tp.index.tz_localize(TZ)
            Tp = Tp.dropna(axis=1, how="all")
            spy.push(data=Tp, workbook=None, datasource=self.s["datasource"], quiet=True)
            json.dump({"ultimo": str(ahora)}, open(self._f("publicado.json"), "w"))
        sal = Path(AQUI / self.cfg["rutas"]["salida"]); sal.mkdir(exist_ok=True)
        ult_fila = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in T.iloc[-1].items()}
        json.dump({"ts": str(ahora), "segundos": round(time.time() - t0, 2), **ult_fila},
                  open(sal / "ahora.json", "w"), indent=1)
        json.dump({"latido": str(pd.Timestamp.now(tz=TZ)), "ts": str(ahora)}, open(sal / "latido.json", "w"))
        return T
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicializar", action="store_true")
    ap.add_argument("--sin-publicar", action="store_true")
    ap.add_argument("--config", default=str(AQUI / "config.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    _rutas(cfg)
    from fuente import FuenteSeeq
    dir_estado = AQUI / cfg["rutas"]["estado"]
    sv = Servicio(cfg, FuenteSeeq(cfg, dir_estado), dir_estado)
    ahora = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min") - pd.Timedelta("1min")
    if a.inicializar:
        sv.inicializar(ahora)
        print("inicializado hasta", ahora)
    else:
        T = sv.ciclo(ahora, publicar=not a.sin_publicar)
        print(T.tail(1).T.round(1).to_string())
if __name__ == "__main__":
    main()