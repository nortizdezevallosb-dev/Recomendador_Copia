from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import deff_model as dm
VERSION = "1.0 (sep-2026)"
D_BOLA_M = 0.127
MASCARA = dict(rpm_min=7.0, potencia_min_kw=10000.0, peso_min_t=700.0)
VENTANA_REF_H = (24, 96)
@dataclass(frozen=True)
class Campana:
    molino: str
    nombre: str
    parada: pd.Timestamp | None
    arranque: pd.Timestamp
    estado: str
    bradken: str | None
class Registro:
    def __init__(self, ruta: str | Path = Path(__file__).with_name("relineos.yaml")):
        raw = yaml.safe_load(open(ruta, encoding="utf-8"))
        self.c: dict[str, list[Campana]] = {}
        for mol, camps in raw.items():
            lst = []
            for nom, r in camps.items():
                if not r.get("arranque") or r.get("estado") == "programado":
                    continue
                lst.append(Campana(mol, nom, pd.Timestamp(r["parada"]) if r.get("parada") else None,
                                   pd.Timestamp(r["arranque"]), r.get("estado", "declarado"), r.get("bradken")))
            lst.sort(key=lambda x: x.arranque)
            for a, b in zip(lst[:-1], lst[1:]):
                if b.parada is not None and b.parada < a.arranque:
                    raise ValueError(f"{mol}: la parada de {b.nombre} es anterior al arranque de {a.nombre}")
                if b.parada is not None and b.arranque < b.parada:
                    raise ValueError(f"{mol} {b.nombre}: arranque antes de la parada")
            self.c[mol] = lst
    def campanas(self, molino: str) -> list[Campana]:
        return self.c[molino]
    def actual(self, molino: str) -> Campana:
        return self.c[molino][-1]
    def vigente(self, molino: str, t) -> Campana:
        t = pd.Timestamp(t)
        previas = [c for c in self.c[molino] if c.arranque <= t]
        if not previas:
            raise ValueError(f"{molino}: no hay campaña con arranque antes de {t}")
        return previas[-1]
    def campana(self, idx, molino: str) -> tuple[pd.Series, pd.Series]:
        idx = pd.DatetimeIndex(idx)
        camp = pd.Series(None, index=idx, dtype=object)
        d1 = pd.Series(np.nan, index=idx)
        lst = self.c[molino]
        for i, c in enumerate(lst):
            fin = None
            if i + 1 < len(lst):
                fin = lst[i + 1].parada if lst[i + 1].parada is not None else lst[i + 1].arranque
            m = (idx >= c.arranque) & ((idx < fin) if fin is not None else True)
            camp[m] = c.nombre
            d1[m] = (idx[m] - c.arranque) / pd.Timedelta("1D")
        return camp, d1
    def para_ce(self) -> dict:
        return {int(m[-1]): {c.nombre: f"{c.arranque:%Y-%m-%d %H:%M}" for c in l} for m, l in self.c.items()}
    def para_potencia(self) -> dict:
        return {m: {c.nombre: f"{c.arranque:%Y-%m-%d %H:%M}" for c in l} for m, l in self.c.items()}
def detectar_relineo(df: pd.DataFrame, molino: str, cerca_de, dias: float = 5, min_parada_h: float = 24):
    t0 = pd.Timestamp(cerca_de)
    d = df.loc[t0 - pd.Timedelta(days=dias): t0 + pd.Timedelta(days=dias)]
    rpm = d[f"{molino}_RPM"]
    quieto = (rpm.fillna(0) <= 1.0).astype(int)
    g = (quieto.diff() != 0).cumsum()
    tramos = quieto.groupby(g).agg(["first", "size"])
    tramos = tramos[(tramos["first"] == 1) & (tramos["size"] >= min_parada_h * 60)]
    if tramos.empty:
        return None
    k = tramos["size"].idxmax()
    t = quieto.index[g == k]
    return t.min(), t.max() + pd.Timedelta("1min")
def _inc_mt(df: pd.DataFrame, molino: str) -> pd.Series:
    return (df[f"{molino}_TPH"].clip(lower=0).fillna(0) + df[f"{molino}_Pebbles"].clip(lower=0).fillna(0)) / 60 / 1e6
def mt_campana(df: pd.DataFrame, molino: str, reg: Registro) -> pd.Series:
    camp, _ = reg.campana(df.index, molino)
    inc = _inc_mt(df, molino).where(camp.notna())
    return inc.groupby(camp).cumsum().where(camp.notna())
class ContadorMt:
    def __init__(self, ruta: str | Path, reg: Registro, molino: str):
        self.ruta, self.reg, self.molino = Path(ruta), reg, molino
        self.estado = json.load(open(self.ruta)) if self.ruta.exists() else None
    def inicializar(self, df: pd.DataFrame) -> None:
        c = self.reg.vigente(self.molino, df.index.max())
        if df.index.min() > c.arranque + pd.Timedelta("5min"):
            raise ValueError(f"{self.molino}: la data empieza {df.index.min()} y {c.nombre} arrancó {c.arranque}")
        mt = mt_campana(df, self.molino, self.reg)
        self.estado = {"campana": c.nombre, "Mt": float(mt.dropna().iloc[-1]) if mt.notna().any() else 0.0,
                       "ultimo": str(df.index.max())}
        self.guardar()
    def avanzar(self, df: pd.DataFrame) -> pd.Series:
        ult = pd.Timestamp(self.estado["ultimo"])
        nuevos = df.loc[df.index > ult]
        out = pd.Series(np.nan, index=nuevos.index)
        if nuevos.empty:
            return out
        camp, _ = self.reg.campana(nuevos.index, self.molino)
        inc = _inc_mt(nuevos, self.molino)
        acum, c_act = self.estado["Mt"], self.estado["campana"]
        for t, dx in inc.items():
            c = camp[t]
            if pd.isna(c):
                continue
            if c != c_act:
                c_act, acum = c, 0.0
            acum += dx
            out[t] = acum
        self.estado = {"campana": c_act, "Mt": acum, "ultimo": str(nuevos.index.max())}
        self.guardar()
        return out
    def guardar(self) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        json.dump(self.estado, open(self.ruta, "w"), indent=1)
def geometria(Mt, molino: str) -> pd.DataFrame:
    g = dm.modelo(np.nan_to_num(np.asarray(Mt, float), nan=0.0))
    g.loc[np.isnan(np.asarray(Mt, float)), :] = np.nan
    g["N_crit_rpm"] = 42.3 / np.sqrt(g["D_placa_m"] - D_BOLA_M)
    g["curva"] = "SAG1 Bradken" if molino == "SAG1" else "SAG1 aplicada (sin escaneo SAG2)"
    return g
def senales(df: pd.DataFrame, molino: str, reg: Registro, Mt: pd.Series | None = None,
            inventario_ref: float | None = None) -> pd.DataFrame:
    Mt = mt_campana(df, molino, reg) if Mt is None else Mt.reindex(df.index)
    camp, d1 = reg.campana(df.index, molino)
    g = geometria(Mt.to_numpy(), molino); g.index = df.index
    peso, rpm, pot = df[f"{molino}_Peso"], df[f"{molino}_RPM"], df[f"{molino}_Potencia"]
    valido = (rpm > MASCARA["rpm_min"]) & (pot > MASCARA["potencia_min_kw"]) & (peso > MASCARA["peso_min_t"])
    out = pd.DataFrame(index=df.index)
    out["campana"], out["d1"], out["Mt"] = camp, d1, Mt
    for c in ["placa_mm", "alto_mm", "bajo_mm", "D_placa_m", "D_vol_m", "D_tope_lifter_m",
              "acero_perdido_t", "volumen_libre_m3", "N_crit_rpm", "curva"]:
        out[c] = g[c]
    out["phi_c"] = rpm / g["N_crit_rpm"]
    out["inventario_t"] = (peso + g["acero_perdido_t"]).where(valido)
    if inventario_ref is None:
        inventario_ref = inventario_referencia(out["inventario_t"], reg.vigente(molino, df.index.max()).arranque)
    out["inventario_ref_t"] = inventario_ref
    out["peso_ref_t"] = inventario_ref - g["acero_perdido_t"]
    out["peso_vs_ref_t"] = peso - out["peso_ref_t"]
    out["relineo"] = camp.isna()
    return out
def inventario_referencia(inv: pd.Series, arranque: pd.Timestamp, horas=VENTANA_REF_H) -> float:
    v = inv.loc[arranque + pd.Timedelta(hours=horas[0]): arranque + pd.Timedelta(hours=horas[1])].dropna()
    return float(v.median()) if len(v) >= 600 else np.nan
def geometria_fisica(df: pd.DataFrame, molino: str, reg: Registro, Mt: pd.Series | None = None) -> pd.DataFrame:
    Mt = mt_campana(df, molino, reg) if Mt is None else Mt.reindex(df.index)
    g = geometria(Mt.to_numpy(), molino); g.index = df.index
    return pd.DataFrame({"W_fis": df[f"{molino}_Peso"] + g["acero_perdido_t"],
                         "V_fis": g["volumen_libre_m3"], "D_fis": g["D_placa_m"]}, index=df.index)
def mt_ventana(df: pd.DataFrame, molino: str, reg: Registro, contador: "ContadorMt") -> pd.Series:
    camp, _ = reg.campana(df.index, molino)
    act = camp == contador.estado["campana"]
    inc = _inc_mt(df, molino).where(act, 0.0)
    return (contador.estado["Mt"] - inc[::-1].cumsum()[::-1].shift(-1, fill_value=0.0)).where(act)