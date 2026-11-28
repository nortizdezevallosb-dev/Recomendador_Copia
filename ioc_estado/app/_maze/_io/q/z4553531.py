from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/estado_molino/servicio_estado.py'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import estado_molino as em
SRC = em.SRC
LINEAS = em.LINEAS
COLS = ("TPH", "Pebbles", "Potencia", "RPM", "Peso")
RELECTURA_H = 6
CACHE_H = 80
MAX_RECARGA_KG = 35000
def _fuente():
    sys.path.insert(0, str(SRC / "potencia_rt"))
    from fuente import FuenteSeeq
    cfg = yaml.safe_load(open(SRC / "potencia_rt" / "config.yaml", encoding="utf-8"))
    return FuenteSeeq(cfg, SRC / "potencia_rt" / "estado")
def _eventos() -> pd.DataFrame:
    f = SRC / "potencia_rt" / "estado" / "bolas_eventos.parquet"
    ev = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["molino", "inicio", "fin", "masa_kg", "estado"])
    return ev[ev["masa_kg"] <= MAX_RECARGA_KG]
class Servicio:
    def __init__(self, dir_estado: Path | None = None, fuente=None, leer_eventos=None):
        self.dir = Path(dir_estado or AQUI / "estado"); self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = em.cargar()
        self._fuente = fuente
        self._eventos = leer_eventos or _eventos
    @property
    def fuente(self):
        if self._fuente is None:
            self._fuente = _fuente()
        return self._fuente
    def _f(self, n):
        return self.dir / n
    def _df(self, d: pd.DataFrame, L: str) -> pd.DataFrame:
        out = pd.DataFrame({f"{L}_{c}": d.get(f"{L}_{c}") for c in COLS}, index=d.index)
        out[f"{L}_recarga_kg"] = em.recarga_desde_eventos(self._eventos(), L, out.index)
        return out
    @staticmethod
    def _extra(E, df, L):
        for c, k in (("TPH", "TPH"), ("RPM", "RPM"), ("POT_KW", "Potencia")):
            E[c] = df[f"{L}_{k}"].reindex(E.index)
        return E
    def _inicio(self, L, ahora):
        arr = self.cfg["arranques"][L]
        t = max(ta for ta, _ in arr if ta <= ahora)
        return t - pd.Timedelta("2h")
    def _diario(self, E: pd.DataFrame, df: pd.DataFrame, L: str) -> pd.DataFrame:
        rec = df[f"{L}_recarga_kg"].resample("1D").sum() / 1e3
        P = df[f"{L}_Potencia"].clip(lower=0).where(df[f"{L}_RPM"] > 6, 0).fillna(0)
        en = P.resample("1D").sum() / 60 / 1e3
        ton = df[f"{L}_TPH"].clip(lower=0).fillna(0).resample("1D").sum() / 60 / 1e3
        dd = pd.DataFrame({"inventario_t": E.BOLAS_T.resample("1D").mean(), "recarga_t": rec, "energia_mwh": en, "tonelaje_kt": ton})
        return self._consumos(dd)
    @staticmethod
    def _consumos(dd: pd.DataFrame) -> pd.DataFrame:
        r30 = lambda s: s.rolling(30, min_periods=7).sum()
        dd["consumo_g_kwh"] = 1e6 * r30(dd.recarga_t) / (1e3 * r30(dd.energia_mwh))
        if "tonelaje_kt" in dd:
            ok = dd.tonelaje_kt.notna() & (dd.tonelaje_kt > 0)
            dd["consumo_g_t"] = 1e6 * r30(dd.recarga_t.where(ok)) / (1e3 * r30(dd.tonelaje_kt.where(ok))).where(r30(ok.astype(float)) >= 7)
        return dd
    def inicializar(self, ahora=None):
        ahora = pd.Timestamp(ahora or pd.Timestamp.now(tz="America/Lima").tz_localize(None)).floor("min")
        res = {}
        for L in LINEAS:
            ini = self._inicio(L, ahora)
            d = self.fuente.leer(ini, ahora)
            df = self._df(d, L)
            E = self._extra(em.estado(df, L, self.cfg), df, L)
            self._guardar(L, E, df, ahora, completo=True)
            res[L] = dict(desde=str(ini), filas=len(E), bolas_t=round(float(E.BOLAS_T.iloc[-1]), 1), J=round(float(E.J.dropna().iloc[-1]), 3))
        return res
    def ciclo(self, ahora=None, publicar=False):
        ahora = pd.Timestamp(ahora or pd.Timestamp.now(tz="America/Lima").tz_localize(None)).floor("min")
        res = {}
        for L in LINEAS:
            f = self._f(f"estado_1min_{L}.parquet")
            if not f.exists():
                raise RuntimeError(f"{L}: falta inicializar")
            H = pd.read_parquet(f)
            a = min(ahora - pd.Timedelta(hours=RELECTURA_H), H.index.max() + pd.Timedelta("1min"))
            arr = self.cfg["arranques"][L]
            if any(a < ta <= ahora for ta, _ in arr) or H.CAMPANA.iloc[-1] != max(arr)[1]:
                res[L] = self.inicializar(ahora)[L]; continue
            prev = H[H.index < a]
            B0 = float(prev.BOLAS_T.iloc[-1]) if len(prev) else None
            ini = self._inicio(L, ahora)
            d = self.fuente.leer(max(ini, a - pd.Timedelta("1D")), ahora)
            df = self._df(d, L)
            mt0 = float(prev.MT.iloc[-1]) if len(prev) else None
            E = self._extra(em.estado(df.loc[a:], L, self.cfg, B0=B0, mt0=mt0), df, L)
            self._guardar(L, pd.concat([prev, E]), df, ahora)
            res[L] = dict(filas=len(E), bolas_t=round(float(E.BOLAS_T.iloc[-1]), 1), J=round(float(E.J.dropna().iloc[-1]), 3))
            if publicar:
                self._publicar(L, E)
        return res
    def _llenado(self, L, E):
        fl = self._f(f"llenado_campana_{L}.parquet")
        cols = ["J", "BOLAS_T", "V_LIBRE_M3", "PESO_T"]
        if not set(cols) <= set(E.columns) or not len(E):
            return
        N = E[cols].resample("1h").mean()
        if E.index.min() != E.index.min().floor("h"):
            N = N.iloc[1:]
        N["Jb"] = N["BOLAS_T"] / (N["V_LIBRE_M3"] * 0.6 * 7.8)
        if not len(N):
            return
        if fl.exists():
            Hc = pd.read_parquet(fl)
            N = pd.concat([Hc[~Hc.index.isin(N.index)], N[Hc.columns.intersection(N.columns)]]).sort_index()
        N.to_parquet(fl)
    def _guardar(self, L, E, df, ahora, completo=False):
        E = E[~E.index.duplicated(keep="last")].sort_index()
        self._llenado(L, E)
        E.loc[ahora - pd.Timedelta(hours=CACHE_H):].to_parquet(self._f(f"estado_1min_{L}.parquet"))
        fd = self._f(f"bolas_diario_{L}.parquet")
        nuevo = self._diario(E.reindex(df.index).ffill(), df, L)
        if fd.exists() and not completo:
            viejo = pd.read_parquet(fd)
            primer_dia_completo = df.index.min().ceil("D")
            nuevo = pd.concat([viejo[viejo.index < primer_dia_completo], nuevo[nuevo.index >= primer_dia_completo]])
            nuevo = self._consumos(nuevo)
        nuevo.to_parquet(fd)
        u = E.dropna(subset=["J"]).iloc[-1]
        ah = json.load(open(self._f("ahora.json"))) if self._f("ahora.json").exists() else {}
        ah[L] = {k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else str(v)))
                 for k, v in u.items()}
        ah[L]["ts"] = str(E.index.max())
        json.dump(ah, open(self._f("ahora.json"), "w"), indent=1, ensure_ascii=False)
    def _publicar(self, L, E):
        from seeq import spy
        cols = {"BOLAS_T": "BOLAS_T", "J": "J", "DESFASE_T": "DESFASE_T", "DPDW_KW_10T": "DPDW_KW_10T",
                "PESO_PMAX_T": "PESO_PMAX_T", "MARGEN_PESO_T": "MARGEN_PESO_T"}
        T = pd.DataFrame({f"IOC.EST.{L}.{v}": E[k] for k, v in cols.items() if k in E}).dropna(how="all")
        T.index = T.index.tz_localize("America/Lima")
        spy.push(data=T, workbook=None, datasource="IOC Modelos", quiet=True)
def ciclo(ahora, minutos=None, publicar=True, sesion=None):
    return Servicio().ciclo(ahora, publicar=publicar)