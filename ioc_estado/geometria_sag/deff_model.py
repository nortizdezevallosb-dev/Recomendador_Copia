from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
VERSION = "1.0 (sep-2026)"
@dataclass(frozen=True)
class Geometria:
    D_casco: float = 12.192
    L: float = 7.62
    n_alto: int = 31
    n_bajo: int = 31
    w_alto: float = 0.320
    w_bajo: float = 0.381
    rho_acero: float = 7.75
    V_ref: float = 816.0
@dataclass(frozen=True)
class Coeficientes:
    placa: tuple = (128.0, 1.480213, 0.086448)
    alto: tuple = (375.0, 11.540395, 0.116582)
    bajo: tuple = (239.0, 6.023499, 0.146226)
G, C = Geometria(), Coeficientes()
def espesores(Mt, c: Coeficientes = C):
    Mt = np.asarray(Mt, float)
    f = lambda k: k[0] - (k[1] * Mt + k[2] * Mt ** 2)
    return f(c.placa), f(c.alto), f(c.bajo)
def area_revestimiento(placa, alto, bajo, g: Geometria = G):
    tp, ha, hb = np.asarray(placa) / 1000, np.asarray(alto) / 1000, np.asarray(bajo) / 1000
    D = g.D_casco
    return np.pi / 4 * (D ** 2 - (D - 2 * tp) ** 2) + g.n_alto * g.w_alto * (ha - tp) + g.n_bajo * g.w_bajo * (hb - tp)
A_NUEVO = float(area_revestimiento(*espesores(0.0)))
def modelo(Mt, g: Geometria = G, c: Coeficientes = C) -> pd.DataFrame:
    Mt = np.atleast_1d(np.asarray(Mt, float))
    p, a, b = espesores(Mt, c)
    A = area_revestimiento(p, a, b, g)
    D = g.D_casco
    return pd.DataFrame({
        "Mt": Mt, "placa_mm": p, "alto_mm": a, "bajo_mm": b,
        "D_placa_m": D - 2 * p / 1000,
        "D_vol_m": np.sqrt(D ** 2 - 4 * A / np.pi),
        "D_tope_lifter_m": D - 2 * a / 1000,
        "acero_perdido_t": (A_NUEVO - A) * g.L * g.rho_acero,
        "volumen_libre_m3": g.V_ref + (A_NUEVO - A) * g.L,
    })
def mt_acumulado(tph_fresco: pd.Series, tph_pebbles: pd.Series, inicio_campana) -> pd.Series:
    t = (tph_fresco.clip(lower=0).fillna(0) + tph_pebbles.clip(lower=0).fillna(0)).loc[inicio_campana:] / 60
    return t.cumsum() / 1e6
def inventario(peso: pd.Series, Mt: pd.Series, rpm=None, potencia=None) -> pd.Series:
    peso = peso.reindex(Mt.index)
    inv = pd.Series(peso.values + modelo(Mt.values).acero_perdido_t.values, index=Mt.index, name="inventario_t")
    if rpm is not None and potencia is not None:
        rpm, potencia = rpm.reindex(Mt.index), potencia.reindex(Mt.index)
        inv = inv.where((rpm > 7) & (potencia > 10000) & (peso > 700))
    return inv
def setpoint(Mt, inventario_objetivo: float) -> np.ndarray:
    return inventario_objetivo - modelo(Mt).acero_perdido_t.values
if __name__ == "__main__":
    print(f"deff_model {VERSION} | área de revestimiento nuevo {A_NUEVO:.4f} m²")
    print(modelo([0, 3, 6, 9, 12, 15, 18]).round(3).to_string(index=False))
    print("\nsetpoint para inventario 1.100 t:", np.round(setpoint([0, 6, 12, 15], 1100)))