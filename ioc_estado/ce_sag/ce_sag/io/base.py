from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd
class FuenteDatos(ABC):
    @abstractmethod
    def leer(self, inicio: pd.Timestamp, fin: pd.Timestamp, columnas: list[str] | None = None) -> pd.DataFrame:
        pass
    def escribir(self, senales: pd.DataFrame, metadata: dict | None = None) -> None:
        raise NotImplementedError(f"{type(self).__name__} es de solo lectura")