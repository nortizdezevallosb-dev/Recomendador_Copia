from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import yaml
RAIZ = Path(__file__).resolve().parents[1]
@dataclass(frozen=True)
class Config:
    raw: dict
    @property
    def version(self) -> str:
        return str(self.raw["version_modelo"])
    @property
    def lineas(self) -> list[int]:
        return [int(x) for x in self.raw["lineas"]]
    def relineos(self, linea: int) -> list[tuple[str, pd.Timestamp]]:
        r = self.raw["relineos"][linea]
        return sorted(((k, pd.Timestamp(v)) for k, v in r.items()), key=lambda x: x[1])
    def __getitem__(self, k):
        return self.raw[k]
def cargar(path: str | Path | None = None) -> Config:
    path = Path(path) if path else RAIZ / "config" / "config.yaml"
    raw = yaml.safe_load(open(path, encoding="utf-8"))
    _validar(raw)
    return Config(raw)
def _validar(c: dict) -> None:
    faltan = [k for k in ("version_modelo", "lineas", "relineos", "geometria",
                          "filtros", "ancla", "ml", "whatif", "entrenamiento", "scoring")
              if k not in c]
    if faltan:
        raise ValueError(f"config.yaml: faltan secciones {faltan}")
    for L in c["lineas"]:
        if L not in c["relineos"]:
            raise ValueError(f"config.yaml: sin fechas de relineo para SAG{L}")
        fechas = sorted(pd.Timestamp(v) for v in c["relineos"][L].values())
        if len(set(fechas)) != len(fechas):
            raise ValueError(f"config.yaml: fechas de relineo repetidas en SAG{L}")
        if L not in c["geometria"]["k_acero_t_por_mm"]:
            raise ValueError(f"config.yaml: falta k_acero para SAG{L}")
    if c["scoring"]["ventana_pull_min"] < c["filtros"]["arranque_max_min"] + 15:
        raise ValueError("config.yaml: scoring.ventana_pull_min debe superar "
                         "filtros.arranque_max_min + 15, o el scoring en línea no reproduce el batch")
    if c["ancla"]["ventana_h"] < c["ancla"]["min_horas"]:
        raise ValueError("config.yaml: ancla.ventana_h < ancla.min_horas")
def cargar_tags(path: str | Path | None = None, lineas=(1, 2)) -> dict[str, str]:
    path = Path(path) if path else RAIZ / "config" / "tags.yaml"
    raw = yaml.safe_load(open(path, encoding="utf-8"))
    out = {}
    for nombre, item in raw.items():
        if "{L}" in nombre:
            for L in lineas:
                out[nombre.replace("{L}", str(L))] = item
        else:
            out[nombre] = item
    return out