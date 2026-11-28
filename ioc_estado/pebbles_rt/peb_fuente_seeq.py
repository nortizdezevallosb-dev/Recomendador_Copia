from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import nucleo
TZ = "America/Lima"
def _ml():
    import os, sys
    p = os.path.join(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"), "mineral_local")
    if p not in sys.path:
        sys.path.insert(0, p)
    import mineral_local
    return mineral_local
def _exacta(spy, nombres, historian=None):
    nombres = [n for n in dict.fromkeys(nombres) if n]
    r = spy.search([{"Name": "/^" + re.escape(n) + "$/", "Type": "Signal"} for n in nombres],
                   all_properties=False, quiet=True)
    if not len(r) or "Name" not in r.columns:
        return pd.DataFrame(columns=["ID", "Name", "Type", "Datasource Name"])
    r = r[r["Name"].isin(nombres)]
    if historian and "Datasource Name" in r.columns:
        planta = r["Name"].str.startswith(("PCS.", "DOM."))
        r = r[~planta | (r["Datasource Name"] == historian)]
    return r.drop_duplicates("Name")
class FuenteSeeq:
    def __init__(self, cfg: dict, dir_estado: Path, sesion=None):
        from seeq import spy
        self.spy, self.cfg, self.sesion = spy, cfg, sesion
        self.dir = Path(dir_estado)
        self.historian = cfg.get("historian", "QVC-PHD-MES")
        self.pre = cfg.get("mineral_desde", "IOC.PILE31")
        self._items, self._ult_zv = {}, {}
    def _ids(self, nombres):
        faltan = [n for n in nombres if n not in self._items]
        if faltan:
            r = _exacta(self.spy, faltan, self.historian)
            for _, f in r.iterrows():
                self._items[f["Name"]] = f["ID"]
            perdidos = [n for n in faltan if n not in self._items]
            if perdidos:
                raise LookupError(f"tags no encontrados en Seeq: {perdidos[:6]}"
                                  + (" — ¿el stockpile ya publicó?" if any(p.startswith("IOC.") for p in perdidos) else ""))
        return {n: self._items[n] for n in nombres}
    def _pull(self, nombres, desde, hasta, grid="1min"):
        loc = [n for n in nombres if str(n).startswith("IOC.PILE")]
        otros = [n for n in nombres if n not in loc]
        d = self._pull_seeq(otros, desde, hasta, grid) if otros else None
        if loc:
            M = _ml().leer(loc, desde, hasta)
            d = M if d is None or not len(d.columns) else d.join(M, how="outer")
        return d if d is not None else pd.DataFrame()
    def _pull_seeq(self, nombres, desde, hasta, grid="1min"):
        if self.sesion:
            self.sesion.asegurar()
        ids = self._ids(nombres)
        it = pd.DataFrame([{"ID": i, "Type": "Signal", "Name": n} for n, i in ids.items()])
        d = self.spy.pull(it, start=pd.Timestamp(desde).tz_localize(TZ), end=pd.Timestamp(hasta).tz_localize(TZ),
                          grid=grid, header="Name", quiet=True)
        if len(d):
            d.index = d.index.tz_convert(TZ).tz_localize(None)
        return d.apply(pd.to_numeric, errors="coerce")
    def leer(self, linea: str, desde, hasta, columnas=None) -> pd.DataFrame:
        t = dict(self.cfg["tags"][linea])
        tot = t.pop("totalizador_bolas")
        t.update(self.cfg["tags_comunes"])
        if columnas:
            t = {k: v for k, v in t.items() if k in columnas}
        idx = pd.date_range(pd.Timestamp(desde).floor("min"), pd.Timestamp(hasta).floor("min"), freq="1min")
        crudo = self._pull(list(t.values()), idx[0], idx[-1]).reindex(idx) if t else pd.DataFrame(index=idx)
        out = pd.DataFrame(index=idx)
        for canon, tag in t.items():
            out[canon] = crudo[tag] if tag in crudo else np.nan
        out["Presion_A"] = np.nan
        if columnas and not any(c.endswith("_al") or c in ("publicable", "edad_pila") for c in columnas):
            return out.join(self._bolas(linea, tot, idx)) if "recarga_kg" in columnas else out[[c for c in columnas if c in out]]
        suf = self.cfg["mineral_sufijos"]
        pide = {c: f"{self.pre}.{s}" for c, s in suf.items() if not c.startswith("edad_pila")}
        pide["edad_pila"] = f"{self.pre}.{suf['edad_pila_' + linea]}"
        mi = self._pull(list(pide.values()), idx[0], idx[-1]).reindex(idx)
        for c, n in pide.items():
            out[c] = mi[n] if n in mi else np.nan
        out = self._completar_mineral(out)
        out = out.drop(columns=["Axb_P60"], errors="ignore")
        out = out.join(self._bolas(linea, tot, idx))
        return out[[c for c in nucleo.SENALES if c in out.columns]]
    def _completar_mineral(self, out: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in out.columns if c.endswith("_al")] + ["publicable", "edad_pila", "deficit"]
        if "Axb_al" not in out or out["Axb_al"].notna().sum() == 0:
            return out
        t0 = out["Axb_al"].last_valid_index()
        if t0 == out.index[-1] or not (out.at[t0, "publicable"] >= 0.5):
            return out
        cola = out.index[(out.index > t0) & (out.index <= t0 + pd.Timedelta(minutes=self.cfg["mineral_proyeccion_max_min"]))]
        if not len(cola):
            return out
        dt = ((cola - t0) / pd.Timedelta("1min")).to_numpy(float)
        p60 = out.at[t0, "Axb_P60"] if "Axb_P60" in out else np.nan
        for c in cols:
            if c in out and pd.notna(out.at[t0, c]):
                if c == "Axb_al" and pd.notna(p60):
                    out.loc[cola, c] = out.loc[cola, c].fillna(pd.Series(
                        float(out.at[t0, c]) + (float(p60) - float(out.at[t0, c])) / 60 * dt, index=cola))
                else:
                    out.loc[cola, c] = out.loc[cola, c].fillna(out.at[t0, c])
        return out
    def _bolas(self, linea, tag_tot, idx) -> pd.DataFrame:
        import peb_bolas_recargas as br
        molino = f"SAG {linea[-1]}"
        f_ev = self.dir / "bolas_eventos.parquet"
        hist = pd.read_parquet(f_ev) if f_ev.exists() else pd.DataFrame(columns=br.COLS)
        propio = hist[hist["molino"] == molino] if len(hist) else hist
        desde = idx[0] - pd.Timedelta("9D")
        if len(propio):
            t_ab, _ = br.inicio_ventana(propio, desde)
            desde = min(desde, pd.Timestamp(t_ab))
        raw = self._pull([tag_tot], desde, idx[-1], grid=None)
        s = raw[tag_tot].dropna() if tag_tot in raw else pd.Series(dtype=float)
        if len(s):
            hist = br.actualizar_eventos(hist, br.detectar_recargas(s, molino, ahora=idx[-1]))
            self.dir.mkdir(parents=True, exist_ok=True)
            _tmp = f_ev.with_suffix(".tmp"); hist.to_parquet(_tmp); _tmp.replace(f_ev)
        largo = pd.date_range(desde.floor("min"), idx[-1], freq="1min")
        p = f"SAG{linea[-1]}"
        propio = hist[hist["molino"] == molino] if len(hist) else hist
        if not len(propio):
            X = pd.DataFrame({f"{p}_recarga_kg": 0.0, f"{p}_kg_ult_24h": 0.0, f"{p}_kg_ult_168h": 0.0,
                              f"{p}_min_desde_recarga": np.nan}, index=largo)
        else:
            X = br.features_bolas(propio, largo, molino, ventanas_h=(24, 168), marca=br.MARCA_RECARGA)
        return pd.DataFrame({"recarga_kg": X[f"{p}_recarga_kg"], "kg_ult_24h": X[f"{p}_kg_ult_24h"],
                             "kg_ult_7d": X[f"{p}_kg_ult_168h"],
                             "min_desde_recarga": X[f"{p}_min_desde_recarga"]}).reindex(idx)
    def ultimo_minuto_disponible(self, linea: str, ahora) -> pd.Timestamp:
        ahora = pd.Timestamp(ahora).floor("min")
        tope = ahora - pd.Timedelta(minutes=1 + int(self.cfg["retraso_balanza_min"]))
        try:
            zv = self.cfg["tags"][linea]["ZV"]
            s = self._pull([zv], ahora - pd.Timedelta("30min"), ahora, grid=None)[zv].dropna()
            if len(s):
                return min(max(tope, s.index[-1].floor("min") - pd.Timedelta("1min")), ahora - pd.Timedelta("1min"))
        except Exception:
            pass
        return tope
    def publicar(self, linea: str, df: pd.DataFrame) -> int:
        if df is None or not len(df):
            return 0
        t = df.copy()
        t.columns = [self.cfg["prefijo_publicacion"].format(L=linea[-1]) + "." + c for c in t.columns]
        t = t.dropna(axis=1, how="all")
        if not t.shape[1]:
            return 0
        if self.sesion:
            self.sesion.asegurar()
        t.index = pd.DatetimeIndex(t.index).tz_localize(TZ)
        self.spy.push(data=t.astype(float), workbook=None,
                      datasource=self.cfg.get("datasource_publicacion", "IOC Modelos"), quiet=True)
        return t.shape[1]