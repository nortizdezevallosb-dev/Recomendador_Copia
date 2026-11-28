from __future__ import annotations
import numpy as np
import pandas as pd
from .config import Config
VARIABLES = {
    "monitoreo": ["Axb", "BWI", "F80", "g_fino", "g_grueso", "phi", "W", "nfeed", "sec"],
    "pronostico": ["Axb", "BWI", "F80", "g_fino", "g_grueso", "sec"],
}
LINEALES = ["reloj", "breakin"]
LINEALES_POR = {"monitoreo": LINEALES + ["pila_baja", "edad", "vaiven", "cortes60"], "pronostico": LINEALES}
RAZONES = {
    0: "ok",
    1: "molino detenido o bajo tonelaje",
    2: "zaranda baja o congelada",
    3: "trip de faja de pebbles",
    4: "mineral alineado no publicable",
    5: "CE fuera de rango físico",
    6: "entrada faltante o inválida",
    7: "pico puntual de TPH (1–3 min, la potencia no responde: medición)",
}
def pico_tph(t: pd.Series, z_max: float = 4.0, piso_th: float = 25.0, max_min: int = 3):
    med = t.rolling(11, center=True, min_periods=6).median()
    mad = (t - med).abs().rolling(61, center=True, min_periods=20).median() * 1.4826
    fuera = ((t - med) / mad.clip(lower=piso_th)).abs() > z_max
    g = (fuera != fuera.shift()).cumsum()
    pico = fuera & (fuera.groupby(g).transform("sum") <= max_min)
    tf = t.mask(pico, med).where(lambda x: x > 0)
    corte = tf < 0.85 * tf.rolling(120, min_periods=30).median()
    gc = (corte != corte.shift()).cumsum()
    corte = corte & (corte.groupby(gc).transform("sum") >= 5)
    cortes60 = corte.astype(float).rolling(60, min_periods=30).mean()
    vaiven = (tf.where(~corte).diff().abs().rolling(60, min_periods=30).median() * 1.4826
              / tf.rolling(60, min_periods=30).median()).clip(0, 0.5)
    return pico.fillna(False), tf, vaiven, cortes60
def placa_perdida(Mt, cfg: Config):
    g = cfg["geometria"]
    return g["placa_a"] * Mt + g["placa_b"] * Mt ** 2
def campana(idx: pd.DatetimeIndex, cfg: Config, L: int) -> pd.Series:
    rel = cfg.relineos(L)
    c = pd.Series(pd.NA, index=idx, dtype=object)
    for i, (lab, t0) in enumerate(rel):
        t1 = rel[i + 1][1] if i + 1 < len(rel) else pd.Timestamp.max
        c[(idx >= t0) & (idx < t1)] = lab
    return c
def mt_acumulado(df: pd.DataFrame, cfg: Config, L: int, camp: pd.Series) -> pd.Series:
    inc = ((df[f"SAG{L}_TPH"].clip(lower=0).fillna(0)
            + df[f"SAG{L}_Pebbles"].clip(lower=0).fillna(0)) / 60.0) / 1e6
    return inc.groupby(camp).cumsum()
def construir(df: pd.DataFrame, cfg: Config, L: int, Mt: pd.Series | None = None) -> pd.DataFrame:
    g, f = cfg["geometria"], cfg["filtros"]
    d = pd.DataFrame(index=df.index)
    d["P"] = df[f"SAG{L}_Potencia"]
    d["TPH"] = df[f"SAG{L}_TPH"]
    d["CE"] = d.P / d.TPH.where(d.TPH > 0)
    d["Axb"] = df["Axb alineado"]
    d["BWI"] = df["BWI alineado"]
    d["sec"] = sum(df[c] for c in ("Cc alineado", "Bn alineado", "Cv alineado")) \
        if all(c in df for c in ("Cc alineado", "Bn alineado", "Cv alineado")) else np.nan
    d["F80"] = df[f"SAG{L}_P80"]
    d["g_fino"] = df[f"Fracción pasante acumulada -1 SAG {L}"]
    d["g_grueso"] = 1.0 + df[f"Fracción pasante acumulada +6 SAG {L}"]
    d["g_i1"] = df.get(f"SAG{L}_Intermedio_1")
    d["g_i2"] = df.get(f"SAG{L}_Intermedio_2")
    d["tops"] = df.get(f"Top Size SAG {L}")
    d["camp"] = campana(df.index, cfg, L)
    d["Mt"] = Mt.reindex(df.index) if Mt is not None else mt_acumulado(df, cfg, L, d["camp"])
    perd = placa_perdida(d["Mt"], cfg)
    d["Deff"] = g["D_nuevo_m"] + 2 * perd / 1000.0
    d["Ncrit"] = 42.3 / np.sqrt(d["Deff"] - g["D_bola_m"])
    d["phi"] = df[f"SAG{L}_RPM"] / d["Ncrit"]
    d["acero"] = g["k_acero_t_por_mm"][L] * perd
    d["W"] = df[f"SAG{L}_Peso"] + d["acero"]
    d["reloj"] = d["Mt"] / 10.0
    d["pila_baja"] = np.clip(80.0 - df["Nivel Stock Pile"], 0, None) / 10.0 if "Nivel Stock Pile" in df else np.nan
    ed = df.get(f"edad salida SAG{L} p50 (min)")
    d["edad"] = ed / 60.0 if ed is not None else np.nan
    d["pico"], _, d["vaiven"], d["cortes60"] = pico_tph(df[f"SAG{L}_TPH"])
    d["breakin"] = np.exp(-d["Mt"] / g["mt_breakin"])
    d["peb"] = df.get(f"SAG{L}_Pebbles")
    d["imp"] = df.get(f"SAG{L}_Intensidad_Impactos")
    d["pile"] = df.get("Nivel Stock Pile")
    d["hopper"] = df.get("Nivel Hopper Pebbles")
    d["nfeed"] = df.get(f"n_feeders_efectivos_SAG{L}")
    kg = df.get(f"SAG{L}_kg_ult_24h")
    d["bolas24"] = kg / 1000.0 if kg is not None else np.nan
    tph = df[f"SAG{L}_TPH"]
    d["dTPH"] = tph.diff(10).abs()
    on = (tph > f["tph_min"]).astype(int)
    grp = (on.diff() != 0).cumsum()
    t_arr = on.groupby(grp).cumcount().where(on == 1, 0)
    d["arranque"] = np.where(t_arr < f["arranque_max_min"], np.exp(-t_arr / 15.0), 0.0)
    for c in ("FULL", "PLANTA_OK", "CHANCADO_OK"):
        if c in df:
            d[c] = df[c].astype(float)
    m = f["mineral"]
    mina_ok = ((df["Cu alineado"] > m["cu_min"]) & (df["Axb alineado"] > m["axb_min"])
               & (df["Cao alineado"] > m["cao_min"]) & (df["Cpy alineado"] > m["cpy_min"])
               & (df["publicable"] == m["publicable"]))
    zv = df[f"ZV{L}_Pebbles"]
    n = f["zv_congelada_min"]
    zv_ok = (zv > f["zv_min"]) & ((zv.rolling(n).max() - zv.rolling(n).min()).fillna(1) > 0)
    reglas = [
        (1, (df[f"SAG{L}_RPM"] > f["rpm_min"]) & (tph > f["tph_min"])),
        (2, zv_ok),
        (3, df["TPH Pebbles generado"] < f["pebbles_generado_max"]),
        (4, mina_ok),
        (5, (d.CE > f["ce_min"]) & (d.CE < f["ce_max"])),
        (6, (d.F80 > f["f80_min"]) & (d.g_fino > 0) & (d.phi > f["phi_min"])
            & (d.W > f["w_min"]) & (d.nfeed >= 1) & (d.sec > 0)
            & d[VARIABLES["monitoreo"] + LINEALES_POR["monitoreo"] + ["Mt"]].notna().all(axis=1)),
    ]
    reglas.append((7, ~d["pico"]))
    razon = pd.Series(0, index=d.index, dtype=int)
    for cod, ok in reversed(reglas):
        razon[~ok.fillna(False)] = cod
    d["razon"] = razon
    d["ok"] = razon == 0
    return d