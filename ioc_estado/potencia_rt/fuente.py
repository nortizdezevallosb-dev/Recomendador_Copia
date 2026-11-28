from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import bolas_recargas as br
TZ = "America/Lima"
FEEDERS = {"SAG1": [1, 2, 3, 4], "SAG2": [5, 6, 7, 8]}
def _ml():
    import os, sys
    p = os.path.join(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"), "mineral_local")
    if p not in sys.path:
        sys.path.insert(0, p)
    import mineral_local
    return mineral_local
def n_feeders_efectivos(d: pd.DataFrame) -> pd.DataFrame:
    for m, nums in FEEDERS.items():
        c = 0
        for n in nums:
            vel = pd.to_numeric(d.get(f"Feeder {n}"), errors="coerce")
            rs = pd.to_numeric(d.get(f"RunStop Feeder {n}"), errors="coerce").fillna(0) >= 0.5
            c = c + ((vel > 5) & rs).astype(int)
        d[f"n_feeders_efectivos_{m}"] = c
    return d
def _buscar(spy, nombres) -> pd.DataFrame:
    nombres = list(nombres)
    r = spy.search([{"Name": "/^" + re.escape(n) + "$/", "Type": "Signal"} for n in nombres], quiet=True)
    if not len(r) or "Name" not in r.columns:
        return pd.DataFrame(columns=["ID", "Name", "Type", "Datasource Name"])
    if "Datasource Name" not in r.columns:
        r["Datasource Name"] = None
    return r[r["Name"].isin(nombres)]
class FuenteParquet:
    def __init__(self, D: pd.DataFrame):
        self.D = D
    def leer(self, inicio, fin) -> pd.DataFrame:
        return self.D.loc[pd.Timestamp(inicio): pd.Timestamp(fin)].copy()
class FuenteSeeq:
    def __init__(self, cfg: dict, dir_estado: Path):
        from seeq import spy
        self.spy, self.cfg, self.dir = spy, cfg["fuente"], Path(dir_estado)
        self._items = None
        self.f_eventos = self.dir / "bolas_eventos.parquet"
    def _catalogo(self) -> pd.DataFrame:
        if self._items is None:
            tags = dict(self.cfg["tags"])
            it = _buscar(self.spy, set(tags.values()))
            it = it[it["Datasource Name"] == self.cfg["datasource_planta"]]
            falt = set(tags.values()) - set(it["Name"])
            if falt:
                raise LookupError(f"tags sin copia en {self.cfg['datasource_planta']}: {sorted(falt)}")
            it = it.drop_duplicates("Name")
            self._items = it
        return self._items
    def leer(self, inicio, fin) -> pd.DataFrame:
        a, b = pd.Timestamp(inicio).tz_localize(TZ), pd.Timestamp(fin).tz_localize(TZ)
        d = self.spy.pull(self._catalogo(), start=a, end=b, grid="1min", header="Name", quiet=True)
        d.index = d.index.tz_convert(TZ).tz_localize(None)
        inv = {}
        for k, v in self.cfg["tags"].items():
            inv.setdefault(v, []).append(k)
        out = pd.DataFrame(index=d.index)
        for col in d.columns:
            for k in inv.get(col, []):
                out[k] = pd.to_numeric(d[col], errors="coerce")
        pre = self.cfg["prefijo_pila"]
        M = _ml().leer([f"{pre}.{s}" for s in self.cfg["mineral"].values()], inicio, fin).reindex(out.index)
        for k, s in self.cfg["mineral"].items():
            out[k] = M[f"{pre}.{s}"]
        out = n_feeders_efectivos(out)
        return out.join(self._bolas(pd.Timestamp(inicio), pd.Timestamp(fin), out.index))
    def _bolas(self, inicio, fin, idx) -> pd.DataFrame:
        hist = pd.read_parquet(self.f_eventos) if self.f_eventos.exists() else pd.DataFrame(columns=br.COLS)
        desde = inicio - pd.Timedelta("1D")
        if len(hist):
            t_ab, _ = br.inicio_ventana(hist, desde)
            desde = min(desde, pd.Timestamp(t_ab))
        tags = self.cfg["bolas_totalizador"]
        it = _buscar(self.spy, tags.values())
        it = it[it["Datasource Name"] == self.cfg["datasource_planta"]].drop_duplicates("Name")
        raw = self.spy.pull(it, start=desde.tz_localize(TZ), end=fin.tz_localize(TZ), grid=None, header="Name", quiet=True)
        raw.index = raw.index.tz_convert(TZ).tz_localize(None)
        nuevos = []
        for molino, tag in tags.items():
            if tag in raw.columns:
                nuevos.append(br.detectar_recargas(raw[tag].dropna(), molino, ahora=fin))
        if nuevos:
            hist = br.actualizar_eventos(hist, pd.concat(nuevos, ignore_index=True))
            hist.to_parquet(self.f_eventos)
        feats = [br.features_bolas(hist, idx, mol, marca=br.MARCA_RECARGA)[[f"{mol.replace(' ', '')}_recarga_kg"]]
                 for mol in tags]
        return pd.concat(feats, axis=1)