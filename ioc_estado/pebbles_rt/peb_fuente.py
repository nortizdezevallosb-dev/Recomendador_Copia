from __future__ import annotations
import pandas as pd
import nucleo
MINS = nucleo.MINS
FEEDERS = {"SAG1": (1, 2, 3, 4), "SAG2": (5, 6, 7, 8)}
def mapa_parquet(linea: str) -> dict:
    k = linea[-1]; o = "2" if k == "1" else "1"
    m = {"TPH": f"SAG{k}_TPH", "RPM": f"SAG{k}_RPM", "Peso": f"SAG{k}_Peso", "Potencia": f"SAG{k}_Potencia",
         "Agua": f"SAG{k}_Agua", "Impactos": f"SAG{k}_Intensidad_Impactos", "Presion_A": f"SAG{k}_Presion_A",
         "P80": f"SAG{k}_P80", "Finos": f"SAG{k}_Finos", "Torque": f"SAG{k}_Torque",
         "ZV": f"ZV{k}_Pebbles", "Retorno": f"SAG{k}_Pebbles", "ZV_Agua": f"ZV{k}_Agua",
         "Trommel_Agua": f"Trommel{k}_Agua", "recarga_kg": f"SAG{k}_recarga_kg",
         "kg_ult_24h": f"SAG{k}_kg_ult_24h", "min_desde_recarga": f"SAG{k}_min_desde_recarga",
         "otra_RPM": f"SAG{o}_RPM", "Axb_al": "MIN_Axb alineado", "BWI_al": "MIN_BWI alineado",
         "publicable": "MIN_publicable", "edad_pila": f"MIN_edad salida SAG{k} p50 (min)",
         "nivel_pila": "Nivel Stock Pile", "deficit": "MIN_deficit (t)"}
    m |= {f"{x}_al": f"MIN_{x} alineado" for x in MINS}
    m |= {f"bomba{i}": f"Bomba{i}_Caudal" for i in (1, 2, 3, 4)}
    for j, f in enumerate(FEEDERS[linea], start=1):
        m[f"feeder{j}"] = f"Feeder {f}"; m[f"runstop{j}"] = f"RunStop Feeder {f}"
    return m
class FuenteParquet:
    def __init__(self, ruta: str, retraso_balanza_min: int = 0):
        self.ruta = ruta
        self.retraso = retraso_balanza_min
        self._cache = {}
    def leer(self, linea: str, desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.DataFrame:
        mp_ = mapa_parquet(linea)
        if linea not in self._cache:
            self._cache[linea] = pd.read_parquet(self.ruta, columns=sorted(set(mp_.values())))
        d = self._cache[linea].loc[desde:hasta]
        out = pd.DataFrame({k: d[v] for k, v in mp_.items()}, index=d.index)
        if self.retraso:
            out.loc[out.index > out.index.max() - pd.Timedelta(minutes=self.retraso), "ZV"] = float("nan")
        return out
    def ultimo_minuto_disponible(self, linea: str, ahora: pd.Timestamp) -> pd.Timestamp:
        return ahora.floor("min") - pd.Timedelta(minutes=1 + self.retraso)
class FuenteSeeq:
    def __init__(self, *a, **k):
        raise NotImplementedError("FuenteSeeq requiere el patrón de potencia_rt (adaptador + publicador + token)")