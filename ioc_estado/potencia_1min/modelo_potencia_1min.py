import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import lsq_linear
DATOS = Path(".")
SALIDA = Path("modelos")
import geometria_sag as _gs
RELINES = {m: {c: f for c, f in camps.items() if c != "C2"} for m, camps in _gs.Registro().para_potencia().items()}
TRAIN_B = {"SAG1": ["C4", "C6"], "SAG2": ["C3", "C4", "C5", "C6"]}
LIMPIA = {"SAG1": "C6", "SAG2": "C6"}
BOMB = {"SAG1": ["Bomba1_Caudal", "Bomba2_Caudal"], "SAG2": ["Bomba3_Caudal", "Bomba4_Caudal"]}
DESDE = pd.Timestamp("2024-07-13")
TAU_BOLAS = 30
TAU_ARRANQUE = 15
ORE = ["NM", "NM2", "Axb", "P80", "arranque", "chancadoras"]
BOLAS_EN = {"SAG1": False, "SAG2": True}
DESGASTE = {"SAG1": "d1_limpia", "SAG2": "d1_limpia"}
COTAS = {"NM": (0, np.inf), "NB": (0, np.inf)}
MIN = ["Cu alineado", "Axb alineado", "Cao alineado", "Cpy alineado"]
def cargar(inicio=None, fin=None):
    cols = ["Nivel Stock Pile", "Potencia Pebble 1", "Potencia Pebble 2"] + [f"Bomba{i}_Caudal" for i in range(1, 5)]
    for L in ("1", "2"):
        m = f"SAG{L}"
        cols += [f"{m}_{k}" for k in ("RPM", "Potencia", "TPH", "Peso", "P80", "recarga_kg")]
        cols += [f"n_feeders_efectivos_{m}"]
        cols += [f"Fracción pasante acumulada {k} SAG {L}" for k in ("-1", "+1 a -3", "+3 a -6", "+6")]
    P = []
    for f in sorted(glob.glob(str(DATOS / "mina_planta_SIN_alineamiento_1min_*.parquet"))):
        have = [c for c in cols if c in pq.ParquetFile(f).schema_arrow.names]
        d = pd.read_parquet(f, columns=have)
        P.append(d.set_index("timestamp (hora Lima)") if "timestamp (hora Lima)" in d.columns else d)
    D = pd.concat(P).sort_index()
    D = D[~D.index.duplicated(keep="last")]
    m = pd.read_parquet(DATOS / "minerales_alineados_1min.parquet", columns=MIN + ["publicable"])
    m = m.set_index("timestamp (hora Lima)") if "timestamp (hora Lima)" in m.columns else m
    D = D.join(m, how="left")
    if "Potencia Pebble 2" not in D:
        D["Potencia Pebble 2"] = np.nan
    return D.loc[inicio:fin]
def asignar(idx, mill):
    r = pd.Series({k: pd.Timestamp(v) for k, v in RELINES[mill].items()}).sort_values()
    pos = np.searchsorted(r.values, idx.values, side="right") - 1
    camp = pd.Series(np.where(pos >= 0, r.index.values[pos.clip(0)], None), idx)
    d1 = pd.Series(np.where(pos >= 0, (idx.values - r.values[pos.clip(0)]) / np.timedelta64(1, "D"), np.nan), idx)
    return camp, d1
def _racha(s):
    ch = s.diff().abs().gt(0) | s.isna()
    return s.groupby(ch.cumsum()).transform("size").where(s.notna(), 0)
def mina_ok(D):
    ok = D[MIN].notna().all(axis=1) & (D[MIN[0]] > .30) & (D[MIN[1]] > 10) & (D[MIN[2]] > .1) & (D[MIN[3]] > .1)
    return ok & (D["publicable"].fillna(0) > 0)
def calidad(D, mill):
    rpm, tph, pot, peso, p80 = (D[f"{mill}_{k}"] for k in ("RPM", "TPH", "Potencia", "Peso", "P80"))
    Q = pd.DataFrame(index=D.index)
    Q["linea_detenida"] = ~((rpm > 6) & (tph > 1500))
    Q["potencia_congelada"] = _racha(pot) >= 10
    Q["peso_congelado"] = _racha(peso) >= 10
    Q["p80_invalido"] = ~(p80 > 0) | (_racha(p80) >= 30)
    Q["mina_no_ok"] = ~mina_ok(D)
    Q["fuera_de_periodo"] = D.index < DESDE
    return Q
def full_linea(D, mill):
    L = mill[-1]
    tph = D[f"{mill}_TPH"]
    ce = D[f"{mill}_Potencia"] / tph.where(tph > 0)
    g = [D[f"Fracción pasante acumulada {k} SAG {L}"] for k in ("-1", "+1 a -3", "+3 a -6", "+6")]
    chanc = (D["Potencia Pebble 1"] > 450) | (D["Potencia Pebble 2"].fillna(0) > 450)
    planta = ((ce > 0) & (tph > 2000) & (D[BOMB[mill]].min(axis=1) > 4500) & (D["Nivel Stock Pile"] > 60) & chanc
              & (D[f"n_feeders_efectivos_{mill}"] >= 2)
              & (g[0] > 5) & (g[1] > 25) & (g[2] > 5) & (g[3] > .5) & (D.index >= DESDE))
    return planta & mina_ok(D)
def _recarga_t(D, mill):
    R = D[f"{mill}_recarga_kg"].astype(float).fillna(0)
    return R.where(R <= 35000, 0.0) / 1000.0
def _energia(D, mill):
    P = D[f"{mill}_Potencia"].clip(lower=0).fillna(0)
    return P.where((D[f"{mill}_RPM"] > 6) & (P > 5000), 0.0)
def parametros_bolas(D, mill, tau_dias=TAU_BOLAS):
    R, E = _recarga_t(D, mill), _energia(D, mill)
    ini = max(R[R > 0].index.min(), DESDE)
    R, E = R.loc[ini:], E.loc[ini:]
    r_med = float(R.mean())
    e_med = float(E.mean())
    return dict(tau_dias=tau_dias, desde=str(ini), recarga_t_dia=r_med * 1440, energia_media_kW=e_med,
                B_ss_t=tau_dias * 1440 * r_med,
                consumo_g_kWh=1e6 * R.sum() / (E.sum() / 60), )
def inventario_bolas(D, mill, prm):
    R, E = _recarga_t(D, mill), _energia(D, mill)
    tau = prm["tau_dias"] * 1440
    lam = (E / (prm["energia_media_kW"] * tau)).to_numpy()
    Bss = prm["B_ss_t"]
    camp, _ = asignar(D.index, mill)
    r, c = R.to_numpy(), camp.to_numpy()
    out = np.full(len(r), np.nan)
    cortes = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1, len(c)]
    for i0, i1 in zip(cortes[:-1], cortes[1:]):
        la = np.cumsum(np.log1p(-lam[i0:i1]))
        out[i0:i1] = np.exp(la) * (Bss + np.cumsum(r[i0:i1] * np.exp(-la)))
    return pd.Series(out, index=D.index)
def matriz(D, mill, prm=None):
    prm = prm or parametros_bolas(D, mill)
    X = pd.DataFrame({"Potencia": D[f"{mill}_Potencia"], "RPM": D[f"{mill}_RPM"], "Peso": D[f"{mill}_Peso"],
                      "P80": D[f"{mill}_P80"], "Axb": D["Axb alineado"]})
    oper = (D[f"{mill}_RPM"] > 6) & (D[f"{mill}_TPH"] > 1500)
    g = (oper.astype(int).diff() != 0).cumsum()
    X["arranque"] = np.exp(-oper.astype(int).groupby(g).cumcount().where(oper) / TAU_ARRANQUE)
    X["chancadoras"] = ((D["Potencia Pebble 1"].fillna(0) > 450).astype(int)
                        + (D["Potencia Pebble 2"].fillna(0) > 450).astype(int))
    X["B"] = inventario_bolas(D, mill, prm)
    X["camp"], X["d1"] = asignar(X.index, mill)
    X["d1_2"] = X["d1"] ** 2
    X["NM"] = X["RPM"] * X["Peso"] / 1e3
    X["NM2"] = X["RPM"] * X["Peso"] ** 2 / 1e6
    X["NB"] = X["RPM"] * X["B"] / 1e3
    X["full"] = full_linea(D, mill)
    X["peso_muestra"] = np.where(X["full"], 2.0, 1.0)
    X["excluir"] = calidad(D, mill).any(axis=1)
    return X
def features(mill):
    return (ORE + (["NB"] if BOLAS_EN[mill] else [])
            + (["d1", "d1_2"] if DESGASTE[mill] in ("d1_comun", "d1_limpia") else []))
def ajustar(t, mill):
    F = features(mill)
    cs = sorted(t["camp"].unique())
    Dm = pd.get_dummies(t["camp"], prefix="c").astype(float)
    base = [f for f in F if not (DESGASTE[mill] == "d1_limpia" and f in ("d1", "d1_2"))]
    bloques, cols = [t[base].to_numpy(float)], list(base)
    if DESGASTE[mill] == "d1_limpia":
        for v in ("d1", "d1_2"):
            for c in cs:
                bloques.append((Dm[f"c_{c}"] * t[v]).to_numpy()[:, None]); cols.append(f"{v}_{c}")
    A = np.hstack(bloques + [Dm.to_numpy()])
    cols += list(Dm.columns)
    y = t["Potencia"].to_numpy(float)
    sw = np.sqrt(t["peso_muestra"].to_numpy(float))
    lo = [COTAS.get(c, (-np.inf, np.inf))[0] for c in cols]
    hi = [COTAS.get(c, (-np.inf, np.inf))[1] for c in cols]
    sol = lsq_linear(A * sw[:, None], y * sw, bounds=(lo, hi), lsmr_tol="auto", max_iter=500)
    co = dict(zip(cols, sol.x))
    res = y - A @ sol.x
    if DESGASTE[mill] == "d1_limpia":
        lim = LIMPIA[mill] if LIMPIA[mill] in cs else cs[-1]
        co["d1"], co["d1_2"] = co[f"d1_{lim}"], co[f"d1_2_{lim}"]
    return dict(mill=mill, features=F, coef=[float(co[k]) for k in F],
                intercept=float(np.median([co[f"c_{c}"] for c in cs])),
                efectos_fijos={c: float(co[f"c_{c}"]) for c in cs},
                sigma_entren=float(res.std()), n=int(len(y)))
def entrenar(D, mill, X=None):
    prm = parametros_bolas(D, mill)
    X = matriz(D, mill, prm) if X is None else X
    t = X[~X["excluir"] & X["camp"].isin(TRAIN_B[mill])].dropna(subset=features(mill) + ["Potencia"])
    M = ajustar(t, mill)
    rpm = float(t["RPM"].median())
    M.update(version="v3", campanas=TRAIN_B[mill], relines=RELINES[mill], axb="Axb alineado",
             desgaste=DESGASTE[mill],
             bolas=dict(prm, en_modelo=BOLAS_EN[mill],
                        dP_dB_kW_por_t=(M["coef"][M["features"].index("NB")] * rpm / 1e3) if BOLAS_EN[mill] else 0.0),
             ancla=dict(ventana="3D", rezago="1D"), filtro="todos los rangos + MINA_OK alineado; 2x FULL",
             entrenado_hasta=str(t.index.max()))
    S = puntuar(M, D, mill, X)
    r = S.loc[~S["excluir"] & S["camp"].isin(TRAIN_B[mill]), "residuo"].dropna()
    M["sigma_scoring_kW"] = float(r.std())
    M["banda_q95_kW"] = float(r.abs().quantile(.95))
    return M
def puntuar(M, D, mill, X=None):
    X = matriz(D, mill, M["bolas"]) if X is None else X
    base = pd.Series(X[M["features"]].to_numpy(float) @ np.asarray(M["coef"]) + M["intercept"], index=X.index)
    r = (np.log(X["Potencia"].where(X["Potencia"] > 0)) - np.log(base.where(base > 0))).where(~X["excluir"])
    a = (r.rolling(M["ancla"]["ventana"], min_periods=60).median()
          .shift(freq=M["ancla"]["rezago"]).reindex(X.index, method="ffill").fillna(0.0))
    esp = base * np.exp(a)
    q = M.get("banda_q95_kW", 2 * M["sigma_entren"])
    cb = M["coef"][M["features"].index("NB")] if "NB" in M["features"] else 0.0
    return pd.DataFrame({"Potencia": X["Potencia"], "esperado": esp, "residuo": X["Potencia"] - esp,
                         "banda_inf": esp - q, "banda_sup": esp + q, "ancla_log": a,
                         "inventario_bolas_t": X["B"],
                         "aporte_bolas_vs_regimen_kW": cb * X["RPM"] * (X["B"] - M["bolas"]["B_ss_t"]) / 1e3,
                         "full": X["full"], "excluir": X["excluir"], "camp": X["camp"], "d1": X["d1"]})
if __name__ == "__main__":
    D = cargar()
    SALIDA.mkdir(exist_ok=True)
    for mill in ("SAG1", "SAG2"):
        M = entrenar(D, mill)
        json.dump(M, open(SALIDA / f"potencia1m_v3_{mill}.json", "w"), indent=1, ensure_ascii=False)
        print(f"{mill}: n={M['n']:,} · σ_scoring={M['sigma_scoring_kW']:.0f} kW · banda ±{M['banda_q95_kW']:.0f} kW · "
              f"∂P/∂B={M['bolas']['dP_dB_kW_por_t']:.2f} kW/t · B_ss={M['bolas']['B_ss_t']:.0f} t · "
              + " ".join(f"{k}={v:.2f}" for k, v in zip(M["features"], M["coef"])))