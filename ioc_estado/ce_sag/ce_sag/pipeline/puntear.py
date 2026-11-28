from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import RAIZ, Config, cargar
from ..features import construir
from ..model import ModeloCE, ancla
from .contador_mt import ContadorMt
log = logging.getLogger("ce_sag.puntear")
def artefactos_actuales(raiz: Path = RAIZ) -> Path:
    v = (raiz / "artifacts" / "ACTUAL").read_text().strip()
    return raiz / "artifacts" / v
class Punteador:
    def __init__(self, fuente, cfg: Config | None = None, dir_estado: Path | None = None,
                 dir_artefactos: Path | None = None):
        self.cfg = cfg or cargar()
        self.fuente = fuente
        self.dir_estado = Path(dir_estado or RAIZ / "estado")
        art = Path(dir_artefactos or artefactos_actuales())
        self.modelos = {}
        for L in self.cfg.lineas:
            usar_ml = bool(self.cfg["ml"]["usar"].get(L, True))
            self.modelos[(L, "monitoreo")] = ModeloCE.cargar(art, L, "monitoreo", con_ml=usar_ml)
            self.modelos[(L, "pronostico")] = ModeloCE.cargar(art, L, "pronostico", con_ml=False)
        self.version = self.modelos[(self.cfg.lineas[0], "monitoreo")].version
        self.contadores = {L: ContadorMt(self.dir_estado / f"mt_sag{L}.json", self.cfg, L)
                           for L in self.cfg.lineas}
    def _ruta_buffer(self, L):
        return self.dir_estado / f"buffer_sag{L}.parquet"
    def _leer_buffer(self, L) -> pd.DataFrame:
        r = self._ruta_buffer(L)
        return pd.read_parquet(r) if r.exists() else pd.DataFrame(
            columns=["Mt", "r_monitoreo", "r_pronostico"], dtype=float)
    def _guardar_buffer(self, L, buf: pd.DataFrame, hasta: pd.Timestamp):
        h = self.cfg["scoring"]["buffer_residuos_h"]
        buf = buf.loc[buf.index > hasta - pd.Timedelta(hours=h)]
        buf.to_parquet(self._ruta_buffer(L))
    def inicializar(self, hasta: pd.Timestamp) -> None:
        h = self.cfg["scoring"]["buffer_residuos_h"]
        for L in self.cfg.lineas:
            rel = self.cfg.relineos(L)
            t0 = max(t for _, t in rel if t <= hasta)
            base = self.fuente.leer(t0, hasta, [f"SAG{L}_TPH", f"SAG{L}_Pebbles"])
            self.contadores[L].inicializar(base)
            ini = hasta - pd.Timedelta(hours=h)
            df = self.fuente.leer(ini - pd.Timedelta(minutes=30), hasta)
            inc = ((base[f"SAG{L}_TPH"].clip(lower=0).fillna(0)
                    + base[f"SAG{L}_Pebbles"].clip(lower=0).fillna(0)) / 60.0 / 1e6).cumsum()
            d = construir(df, self.cfg, L, Mt=inc.reindex(df.index))
            buf = self._residuos(L, d.loc[d.index > ini])
            self._guardar_buffer(L, buf, hasta)
            self.contadores[L].guardar()
            log.info("SAG%s inicializado: campaña %s, Mt=%.3f, buffer %d min",
                     L, self.contadores[L].estado["campana"], self.contadores[L].estado["Mt"], len(buf))
    def _residuos(self, L, d: pd.DataFrame) -> pd.DataFrame:
        ok = d[d.ok]
        buf = pd.DataFrame(index=d.index, data={"Mt": d.Mt})
        for var in ("monitoreo", "pronostico"):
            m = self.modelos[(L, var)]
            buf[f"r_{var}"] = np.nan
            if len(ok):
                buf.loc[ok.index, f"r_{var}"] = m.residuo_fisico(ok).to_numpy()
        return buf
    def correr(self, hasta: pd.Timestamp | None = None, publicar: bool = True) -> pd.DataFrame:
        sc = self.cfg["scoring"]
        atraso = pd.Timedelta(minutes=sc.get("retraso_min", 4))
        hasta = pd.Timestamp(hasta or (pd.Timestamp.now(tz="America/Lima").tz_localize(None) - atraso)).floor("min")
        ventana = pd.Timedelta(minutes=sc["ventana_pull_min"])
        ult_min = min(pd.Timestamp(c.estado["ultimo"]) for c in self.contadores.values())
        desde = min(hasta, ult_min) - ventana
        if hasta - ult_min > pd.Timedelta(hours=24):
            log.warning("atraso de %s: se recupera completo, pero revisar el programador", hasta - ult_min)
        df = self.fuente.leer(desde, hasta)
        salida = []
        for L in self.cfg.lineas:
            cont = self.contadores[L]
            buf = self._leer_buffer(L)
            mt_nuevo = cont.avanzar(df)
            if mt_nuevo.empty:
                continue
            mt = pd.concat([buf["Mt"], mt_nuevo])
            mt = mt[~mt.index.duplicated(keep="last")]
            d = construir(df, self.cfg, L, Mt=mt)
            nuevos = d.loc[mt_nuevo.index]
            buf = pd.concat([buf, self._residuos(L, nuevos)])
            buf = buf[~buf.index.duplicated(keep="last")].sort_index()
            salida.append(self._senales(L, nuevos, buf))
            self._guardar_buffer(L, buf, hasta)
            cont.guardar()
        if not salida:
            return pd.DataFrame()
        out = pd.concat(salida, axis=1)
        if publicar:
            self.fuente.escribir(out, self._metadata(out.columns))
        return out
    def _senales(self, L, d: pd.DataFrame, buf: pd.DataFrame) -> pd.DataFrame:
        p = self.cfg["scoring"]["prefijo_senal"] + str(L)
        ok = d[d.ok]
        out = pd.DataFrame(index=d.index)
        out[f"{p}_CE_obs"] = d.CE
        out[f"{p}_razon"] = d.razon
        out[f"{p}_Mt"] = d.Mt
        out[f"{p}_W"] = d.W
        out[f"{p}_phi_c"] = d.phi
        for c in ("CE_esperado", "p5", "p95", "desviacion_pct", "fuera_banda", "ancla", "CE_mineral"):
            out[f"{p}_{c}"] = np.nan
        if len(ok):
            mon = self.modelos[(L, "monitoreo")]
            a = ancla(buf["r_monitoreo"], mon.ventana_h, mon.rezago_h, mon.min_horas)
            r = mon.predecir(ok, anc=a.reindex(ok.index))
            for c in ("CE_esperado", "p5", "p95", "desviacion_pct", "fuera_banda", "ancla"):
                out.loc[ok.index, f"{p}_{c}"] = r[c].to_numpy()
            pro = self.modelos[(L, "pronostico")]
            a2 = ancla(buf["r_pronostico"], pro.ventana_h, pro.rezago_h, pro.min_horas)
            out.loc[ok.index, f"{p}_CE_mineral"] = pro.predecir(ok, anc=a2.reindex(ok.index),
                                                                 con_ml=False).CE_esperado.to_numpy()
        return out
    def _metadata(self, cols) -> pd.DataFrame:
        unidades = {"CE_obs": "kWh/t", "CE_esperado": "kWh/t", "p5": "kWh/t", "p95": "kWh/t",
                    "CE_mineral": "kWh/t", "desviacion_pct": "%", "W": "t", "Mt": "Mt",
                    "phi_c": "", "ancla": "", "fuera_banda": "", "razon": ""}
        filas = []
        for c in cols:
            suf = c.split("_", 2)[-1] if c.count("_") >= 2 else c
            suf = next((k for k in unidades if c.endswith(k)), suf)
            filas.append({"Name": c, "Type": "Signal", "Value Unit Of Measure": unidades.get(suf, ""),
                          "Description": f"Modelo CE SAG v{self.version}"})
        return pd.DataFrame(filas)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicializar", action="store_true")
    ap.add_argument("--hasta", default=None)
    ap.add_argument("--parquet", nargs="*", help="correr contra parquet en vez de Seeq")
    ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.parquet:
        from ..io.parquet import FuenteParquet
        fuente = FuenteParquet(a.parquet, salida=a.salida)
    else:
        from ..io.seeq import FuenteSeeq
        fuente = FuenteSeeq()
    p = Punteador(fuente)
    hasta = pd.Timestamp(a.hasta) if a.hasta else None
    if a.inicializar:
        p.inicializar(hasta or pd.Timestamp.now().floor("min"))
    else:
        out = p.correr(hasta)
        log.info("publicados %d minutos", len(out))
if __name__ == "__main__":
    main()