from __future__ import annotations
from pathlib import Path
import pandas as pd
from .base import FuenteDatos
class FuenteParquet(FuenteDatos):
    def __init__(self, rutas: list[str | Path], salida: str | Path | None = None, columnas=None):
        import pyarrow.parquet as pq
        partes = []
        for r in rutas:
            cols = None
            if columnas:
                esquema = pq.ParquetFile(r).schema_arrow.names
                cols = list(dict.fromkeys(c for c in columnas if c in esquema))
            d = pd.read_parquet(r, columns=cols)
            if "timestamp (hora Lima)" in d.columns:
                d = d.set_index("timestamp (hora Lima)")
            if getattr(d.index, "tz", None) is not None:
                d.index = d.index.tz_localize(None)
            d.index = pd.DatetimeIndex(d.index)
            partes.append(d)
        base = partes[0]
        for p in partes[1:]:
            solape = p.index.isin(base.index).mean() if len(p) else 0.0
            if solape < 0.5:
                base = pd.concat([base, p[~p.index.isin(base.index)]])
            else:
                nuevas = [c for c in p.columns if c not in base.columns]
                base = base.join(p[nuevas], how="outer")
        base = base[~base.index.duplicated(keep="last")].sort_index()
        base = base.loc[:, ~base.columns.duplicated()]
        self.df = base
        self.salida = Path(salida) if salida else None
    def leer(self, inicio, fin, columnas=None):
        d = self.df.loc[inicio:fin]
        return d[[c for c in columnas if c in d.columns]] if columnas else d
    def escribir(self, senales, metadata=None):
        if self.salida is None:
            raise NotImplementedError("FuenteParquet sin ruta de salida")
        self.salida.parent.mkdir(parents=True, exist_ok=True)
        if self.salida.exists():
            prev = pd.read_parquet(self.salida)
            senales = pd.concat([prev, senales])
            senales = senales[~senales.index.duplicated(keep="last")].sort_index()
        senales.to_parquet(self.salida)