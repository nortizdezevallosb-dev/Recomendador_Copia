from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import Config
from ..features import campana
class ContadorMt:
    def __init__(self, ruta: str | Path, cfg: Config, L: int):
        self.ruta, self.cfg, self.L = Path(ruta), cfg, L
        self.estado = json.load(open(self.ruta)) if self.ruta.exists() else None
    @property
    def inicializado(self) -> bool:
        return self.estado is not None
    def inicializar(self, df: pd.DataFrame) -> None:
        L = self.L
        camp = campana(df.index, self.cfg, L)
        actual = camp.dropna().iloc[-1]
        t0 = dict(self.cfg.relineos(L))[actual]
        if df.index.min() > t0 + pd.Timedelta("5min"):
            raise ValueError(f"SAG{L}: el histórico empieza {df.index.min()} y la campaña "
                             f"{actual} empezó {t0}. Traer datos desde el relineo.")
        d = df.loc[t0:]
        mt = float(((d[f"SAG{L}_TPH"].clip(lower=0).fillna(0)
                     + d[f"SAG{L}_Pebbles"].clip(lower=0).fillna(0)) / 60.0).sum() / 1e6)
        self.estado = {"campana": actual, "Mt": mt, "ultimo": str(d.index.max())}
        self.guardar()
    def avanzar(self, df: pd.DataFrame) -> pd.Series:
        if not self.inicializado:
            raise RuntimeError(f"Contador SAG{self.L} sin inicializar")
        L = self.L
        ult = pd.Timestamp(self.estado["ultimo"])
        nuevos = df.loc[df.index > ult]
        if nuevos.empty:
            return pd.Series(dtype=float)
        inc = ((nuevos[f"SAG{L}_TPH"].clip(lower=0).fillna(0)
                + nuevos[f"SAG{L}_Pebbles"].clip(lower=0).fillna(0)) / 60.0 / 1e6)
        camp = campana(nuevos.index, self.cfg, L)
        mt = pd.Series(np.nan, index=nuevos.index)
        acumulado, c_act = self.estado["Mt"], self.estado["campana"]
        for t, dx in inc.items():
            if camp[t] != c_act:
                c_act, acumulado = camp[t], 0.0
            acumulado += dx
            mt[t] = acumulado
        self.estado = {"campana": c_act, "Mt": acumulado, "ultimo": str(nuevos.index.max())}
        return mt
    def guardar(self) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        json.dump(self.estado, open(self.ruta, "w"), indent=1)