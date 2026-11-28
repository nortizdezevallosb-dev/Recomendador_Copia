from __future__ import annotations
import re
from pathlib import Path
import pandas as pd
import yaml
from ..config import cargar_tags, RAIZ
from .base import FuenteDatos
from . import bolas_recargas as br
TZ = "America/Lima"
ES_ID = lambda r: len(str(r)) == 36 and str(r).count("-") == 4
def _ml():
    import os, sys
    p = os.path.join(os.environ.get("IOC_SRC", "/home/datalab/.ioc_estado"), "mineral_local")
    if p not in sys.path:
        sys.path.insert(0, p)
    import mineral_local
    return mineral_local
MINERAL = ("Axb alineado", "BWI alineado", "Cu alineado", "Cao alineado", "Cpy alineado", "publicable")
def _completar_mineral(d: pd.DataFrame, max_min: int = 60) -> pd.DataFrame:
    if "Axb alineado" not in d or d["Axb alineado"].notna().sum() == 0:
        return d
    t0 = d["Axb alineado"].last_valid_index()
    if t0 == d.index[-1] or ("publicable" in d and not (d.at[t0, "publicable"] >= 0.5)):
        return d
    cola = d.index[(d.index > t0) & (d.index <= t0 + pd.Timedelta(minutes=max_min))]
    d = d.copy()
    for c in MINERAL:
        if c in d and pd.notna(d.at[t0, c]):
            d.loc[cola, c] = d.loc[cola, c].fillna(d.at[t0, c])
    return d
class FuenteSeeq(FuenteDatos):
    def __init__(self, tags: dict[str, str] | None = None, datasource: str = "IOC Modelos",
                 lineas=(1, 2), dir_estado: Path | None = None):
        from seeq import spy
        self.spy = spy
        self.tags = tags or cargar_tags(lineas=lineas)
        pend = [k for k, v in self.tags.items() if str(v).upper() == "COMPLETAR"]
        if pend:
            raise ValueError(f"tags.yaml sin completar: {pend}")
        self.tags = {k: v for k, v in self.tags.items() if str(v).upper() != "OPCIONAL"}
        self.derivados = [k for k, v in self.tags.items() if str(v).upper() == "DERIVADO"]
        self.tags = {k: v for k, v in self.tags.items() if k not in self.derivados}
        self.locales = {k: v for k, v in self.tags.items() if str(v).startswith("IOC.PILE")}
        self.tags = {k: v for k, v in self.tags.items() if k not in self.locales}
        self.cs = yaml.safe_load(open(RAIZ / "config" / "config.yaml", encoding="utf-8")).get("seeq", {})
        self.ds_planta = self.cs.get("datasource_planta", "QVC-PHD-MES")
        self.datasource = datasource
        self.dir_estado = Path(dir_estado or RAIZ / "estado")
        self._items = None
        self._ids = {}
    def _buscar(self, ref: str) -> str:
        if ref in self._ids:
            return self._ids[ref]
        if ES_ID(ref):
            self._ids[ref] = ref
            return ref
        if " >> " in str(ref):
            r = self.spy.search({"Path": str(ref).rsplit(" >> ", 1)[0], "Name": str(ref).rsplit(" >> ", 1)[-1]}, quiet=True)
        else:
            r = self.spy.search({"Name": "/^" + re.escape(str(ref)) + "$/", "Type": "Signal"}, quiet=True)
            if len(r) and "Name" in r.columns:
                r = r[r["Name"] == str(ref)]
                if str(ref).startswith(("PCS.", "DOM.")) and "Datasource Name" in r.columns:
                    r = r[r["Datasource Name"] == self.ds_planta]
                r = r.drop_duplicates("ID")
        if len(r) == 0:
            pista = (" — es una señal del stockpile: publica al menos un ciclo del stockpile antes (PUBLICAR = True)"
                     if str(ref).startswith("IOC.") else "")
            raise LookupError(f"tag no encontrado en Seeq: '{ref}'{pista}")
        if len(r) > 1:
            raise LookupError(f"'{ref}' devolvió {len(r)} ítems en Seeq")
        self._ids[ref] = r.iloc[0]["ID"]
        return self._ids[ref]
    def _catalogo(self) -> pd.DataFrame:
        if self._items is None:
            self._items = pd.DataFrame([{"ID": self._buscar(ref), "Type": "Signal", "Name": canon}
                                        for canon, ref in self.tags.items()])
        return self._items
    def _pull(self, refs: dict[str, str], inicio, fin, grid="1min") -> pd.DataFrame:
        it = pd.DataFrame([{"ID": self._buscar(r), "Type": "Signal", "Name": n} for n, r in refs.items()])
        d = self.spy.pull(it, start=pd.Timestamp(inicio).tz_localize(TZ), end=pd.Timestamp(fin).tz_localize(TZ),
                          grid=grid, header="Name", quiet=True)
        d.index = d.index.tz_convert(TZ).tz_localize(None)
        return d.apply(pd.to_numeric, errors="coerce")
    def leer(self, inicio, fin, columnas=None):
        items = self._catalogo()
        if columnas:
            items = items[items.Name.isin(columnas)]
        d = self.spy.pull(items, start=pd.Timestamp(inicio).tz_localize(TZ),
                          end=pd.Timestamp(fin).tz_localize(TZ), grid="1min",
                          header="Name", quiet=True)
        d.index = d.index.tz_convert(TZ).tz_localize(None)
        pide = {k: v for k, v in self.locales.items() if not columnas or k in columnas}
        if pide:
            M = _ml().leer(list(pide.values()), inicio, fin).reindex(d.index)
            for k, v in pide.items():
                d[k] = M[v]
        d = _completar_mineral(d)
        pedidos = [c for c in self.derivados if not columnas or c in columnas]
        for c in pedidos:
            L = int(c[-1]) if c.startswith("n_feeders") else int(c[3])
            d[c] = (self._feeders(L, inicio, fin) if c.startswith("n_feeders") else self._kg24(L, inicio, fin)).reindex(d.index)
        return d
    def _feeders(self, L, inicio, fin) -> pd.Series:
        f = self.cs["feeders"][L]
        refs = {f"v{i}": t for i, t in enumerate(f["vel"])} | {f"r{i}": t for i, t in enumerate(f["runstop"])}
        d = self._pull(refs, inicio, fin)
        n = sum(((d[f"v{i}"] > 5) & (d[f"r{i}"].fillna(0) >= 0.5)).astype(int) for i in range(len(f["vel"])))
        return n.astype(float)
    def _kg24(self, L, inicio, fin) -> pd.Series:
        molino = f"SAG {L}"
        f_ev = self.dir_estado / "bolas_eventos.parquet"
        hist = pd.read_parquet(f_ev) if f_ev.exists() else pd.DataFrame(columns=br.COLS)
        desde = pd.Timestamp(inicio) - pd.Timedelta("26h")
        if len(hist):
            t_ab, _ = br.inicio_ventana(hist[hist["molino"] == molino], desde)
            desde = min(desde, pd.Timestamp(t_ab))
        raw = self._pull({"tot": self.cs["bolas_totalizador"][L]}, desde, fin, grid=None)["tot"].dropna()
        hist = br.actualizar_eventos(hist, br.detectar_recargas(raw, molino, ahora=pd.Timestamp(fin)))
        self.dir_estado.mkdir(parents=True, exist_ok=True)
        hist.to_parquet(f_ev)
        idx = pd.date_range(pd.Timestamp(inicio).floor("min") - pd.Timedelta("24h"), pd.Timestamp(fin).floor("min"), freq="1min")
        X = br.features_bolas(hist, idx, molino, ventanas_h=(24,), marca=br.MARCA_RECARGA)
        return X[f"SAG{L}_kg_ult_24h"].loc[pd.Timestamp(inicio):]
    def escribir(self, senales, metadata=None):
        d = senales.copy()
        d.index = pd.DatetimeIndex(d.index).tz_localize(TZ)
        md = metadata if metadata is not None else pd.DataFrame({"Name": d.columns, "Type": "Signal"})
        if isinstance(md, dict):
            md = pd.DataFrame(md)
        d = d.dropna(axis=1, how="all")
        md = md[md["Name"].isin(d.columns)]
        if d.shape[1] == 0:
            return
        self.spy.push(data=d, metadata=md.set_index("Name", drop=False),
                      datasource=self.datasource, quiet=True)