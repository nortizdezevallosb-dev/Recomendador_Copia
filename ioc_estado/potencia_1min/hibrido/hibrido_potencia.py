import glob, json, pickle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingRegressor
import modelo_potencia_1min as mp
import geometria_sag as gs
EXTRA = ["SAG1_Pebbles", "SAG2_Pebbles", "SAG1_Agua", "SAG2_Agua", "SAG1_Finos", "SAG2_Finos", "SAG1_Grueso", "SAG2_Grueso",
         "BWI mina"]
MIN_AL = ["BWI alineado"]
G = 9.81
GEO = dict(D=11.9, L=7.2, eps=0.40, rb=7.8, ro=2.75, rp=1.90)
GEOMETRIA = "dinamica"
REG = gs.Registro()
FORMA = dict(th0=40.0, kJ2=0.028, kappa=0.525, kN=2.0)
FEAT_ANC = ["dRPM", "dPeso", "dJ", "Axb", "BWI", "P80", "Finos", "Grueso",
            "arranque", "chancadoras", "feeders"]
FEAT_SIN = ["RPM", "Peso", "J", "Axb", "BWI", "P80", "Finos", "Grueso",
            "arranque", "chancadoras", "feeders"]
FEAT = sorted(set(FEAT_ANC) | set(FEAT_SIN))
MONO = {"dRPM": 1, "RPM": 1, "Axb": -1, "BWI": 1, "P80": 1, "arranque": 1, "chancadoras": -1}
EXCLUIDAS_CONTROL = {"TPH / dTPH": "consigna del APC; efecto aprendido −260 kW (SAG1) y −580 kW (SAG2), causalidad inversa",
                     "Agua / dAgua": "consigna del APC; +130 kW (SAG1) y +470 kW (SAG2), sin sustento físico"}
EXCLUIDAS = {"SAGx_Torque": "es la potencia dividida por la velocidad",
             "SAGx_Intensidad_Impactos": "respuesta acústica de la carga, consecuencia de la potencia",
             "SAGx_Presion_A..D": "mide la masa (redundante con Peso)",
             "SAGx_Solidos": "tag calculado con el retorno de pebbles (fuga de información)",
             "ZVx_Pebbles / TPH Pebbles": "descarga del molino, aguas abajo de la potencia",
             "Bomba_Caudal": "descarga del molino, aguas abajo de la potencia",
             "Nivel Hopper Pebbles": "estado del circuito de pebbles, aguas abajo"}
def cargar(inicio=None, fin=None):
    D = mp.cargar(inicio, fin)
    P = []
    for f in sorted(glob.glob(str(mp.DATOS / "mina_planta_SIN_alineamiento_1min_*.parquet"))):
        have = [c for c in EXTRA if c in pq.ParquetFile(f).schema_arrow.names]
        d = pd.read_parquet(f, columns=have)
        P.append(d.set_index("timestamp (hora Lima)") if "timestamp (hora Lima)" in d.columns else d)
    E = pd.concat(P).sort_index(); E = E[~E.index.duplicated(keep="last")]
    m = pd.read_parquet(mp.DATOS / "minerales_alineados_1min.parquet", columns=MIN_AL)
    m = m.set_index("timestamp (hora Lima)") if "timestamp (hora Lima)" in m.columns else m
    return D.join(E, how="left").join(m, how="left")
_JS = np.linspace(0.02, 0.98, 961)
def _alfa(J):
    f = lambda a: (a - np.sin(a) * np.cos(a)) / np.pi - J
    return brentq(f, 1e-6, np.pi - 1e-6)
_A = np.array([_alfa(j) for j in _JS])
_DSEG = 2 * np.sin(_A) ** 3 / (3 * (_A - np.sin(_A) * np.cos(_A)))
def llenado(W, B, V=None, geo=GEO):
    V = np.pi / 4 * geo["D"] ** 2 * geo["L"] if V is None else np.asarray(V, float)
    Vb = B / (geo["rb"] * (1 - geo["eps"]))
    J = (W - B + Vb * (1 - geo["eps"]) * geo["ro"]) / (V * ((1 - geo["eps"]) * geo["ro"] + geo["eps"] * geo["rp"]))
    return np.clip(J, np.maximum(Vb / V, 0.05), 0.60)
def torque_rel(W, J, N, D=None, forma=FORMA, geo=GEO):
    R = (geo["D"] if D is None else np.asarray(D, float)) / 2
    d = np.interp(J, _JS, _DSEG); d0 = np.interp(0.30, _JS, _DSEG)
    brazo = R * d0 * (d / d0) ** forma["kappa"]
    x = (J - 0.30) * 100
    th = np.radians(forma["th0"] - forma["kJ2"] * np.clip(x, 0, None) ** 2 + forma["kN"] * (N - 9.0))
    return W * 1000 * G * brazo * np.sin(th) * 2 * np.pi * N / 60 / 1000
P0_KW = 1500.0
def _T(X):
    W = X["W_fis"] if "W_fis" in X else X["Peso"]
    D = X["D_fis"].to_numpy() if "D_fis" in X else None
    return torque_rel(np.asarray(W, float), np.asarray(X["J"], float), np.asarray(X["RPM"], float), D)
def calibrar_fisica(X):
    T = _T(X)
    w = X["peso_muestra"].to_numpy()
    K = float(np.sum(w * T * (X["Potencia"].to_numpy() - P0_KW)) / np.sum(w * T * T))
    return dict(P0=P0_KW, K=K, geometria=X.attrs.get("geometria", "fija"))
def fisica(X, cal):
    if cal.get("geometria", "fija") != X.attrs.get("geometria", "fija"):
        raise ValueError(f"modelo entrenado con geometría {cal.get('geometria', 'fija')} y matriz "
                         f"construida con {X.attrs.get('geometria', 'fija')}: reentrenar o cambiar GEOMETRIA")
    return cal["P0"] + cal["K"] * _T(X)
def matriz(D, mill, prm_bolas, B=None, Mt=None):
    X = mp.matriz(D, mill, prm_bolas)
    if B is not None:
        X["B"] = pd.Series(B).reindex(X.index)
        X["NB"] = X["RPM"] * X["B"] / 1e3
    n = mill[-1]
    X["BWI"] = D["BWI alineado"]
    X["Finos"] = D[f"{mill}_Finos"]; X["Grueso"] = D[f"{mill}_Grueso"]
    X["TPH"] = D[f"{mill}_TPH"]; X["Agua"] = D[f"{mill}_Agua"]
    X["feeders"] = D[f"n_feeders_efectivos_{mill}"]
    X["pebret"] = D[f"{mill}_Pebbles"].clip(0, 1500)
    if GEOMETRIA == "dinamica":
        X = X.join(gs.geometria_fisica(D, mill, REG, Mt=Mt))
    else:
        X["W_fis"], X["V_fis"], X["D_fis"] = X["Peso"], np.pi / 4 * GEO["D"] ** 2 * GEO["L"], GEO["D"]
    X.attrs["geometria"] = GEOMETRIA
    X["J"] = llenado(X["W_fis"].to_numpy(), X["B"].to_numpy(), X["V_fis"].to_numpy())
    for c in ("RPM", "Peso", "J", "TPH", "Agua"):
        X[f"d{c}"] = X[c] - X[c].where(~X["excluir"]).rolling("3D", min_periods=60).median()
    return X
def gbm(feats, fuerte=False):
    cst = [MONO.get(f, 0) for f in feats]
    return HistGradientBoostingRegressor(max_iter=300 if fuerte else 400, learning_rate=0.05,
                                         max_depth=3 if fuerte else 5, min_samples_leaf=5000 if fuerte else 2000,
                                         l2_regularization=5.0 if fuerte else 1.0, monotonic_cst=cst, random_state=0)
ANCLA = {"ventana": "24h", "rezago": "1h"}
def ancla_log(P, base, excluir, ventana=None, rezago=None):
    ventana = ventana or ANCLA["ventana"]; rezago = rezago or ANCLA["rezago"]
    r = (np.log(P.where(P > 0)) - np.log(base.where(base > 0))).where(~excluir)
    return r.rolling(ventana, min_periods=30).median().shift(freq=rezago).reindex(P.index, method="ffill").fillna(0.0)
def entrenar(X, mill, camps, mask=None):
    ok = ~X["excluir"] & X["camp"].isin(camps)
    if mask is not None:
        ok &= mask
    t = X[ok].dropna(subset=FEAT + ["Potencia"])
    cal = calibrar_fisica(t)
    pf = pd.Series(fisica(X, cal), index=X.index)
    af = ancla_log(X["Potencia"], pf, X["excluir"])
    e_anc = (X["Potencia"] - pf * np.exp(af)).loc[t.index]
    ml_anc = gbm(FEAT_ANC).fit(t[FEAT_ANC], e_anc, sample_weight=t["peso_muestra"])
    e_sin = (X["Potencia"] - pf).loc[t.index]
    ml_sin = gbm(FEAT_SIN, fuerte=True).fit(t[FEAT_SIN], e_sin, sample_weight=t["peso_muestra"])
    return dict(cal=cal, ml_anc=ml_anc, ml_sin=ml_sin, n=len(t),
                sigma_fisica=float(e_sin.std()), sigma_fisica_anc=float(e_anc.std()),
                sigma_hib_anc=float((e_anc - ml_anc.predict(t[FEAT_ANC])).std()),
                sigma_hib_sin=float((e_sin - ml_sin.predict(t[FEAT_SIN])).std()))
def _ml(model, X, feats):
    out = pd.Series(np.nan, index=X.index)
    ok = X[feats].notna().all(axis=1)
    if ok.any():
        out[ok] = model.predict(X.loc[ok, feats])
    return out
def predecir(M, X, ancla=True, solo_fisica=False):
    pf = pd.Series(fisica(X, M["cal"]), index=X.index)
    if ancla:
        base = pf * np.exp(ancla_log(X["Potencia"], pf, X["excluir"]))
        return base if solo_fisica else base + _ml(M["ml_anc"], X, FEAT_ANC)
    return pf if solo_fisica else pf + _ml(M["ml_sin"], X, FEAT_SIN)
APROBADO = {"SAG1": True, "SAG2": False}
def guardar(M, ruta):
    with open(ruta, "wb") as f:
        pickle.dump(dict(M, feat_anc=FEAT_ANC, feat_sin=FEAT_SIN, forma=FORMA, geo=GEO), f)
def leer(ruta):
    with open(ruta, "rb") as f:
        return pickle.load(f)
if __name__ == "__main__":
    import os
    D = cargar()
    os.makedirs("modelos", exist_ok=True)
    for mill in ("SAG1", "SAG2"):
        M3 = json.load(open(f"modelos/potencia1m_v3_{mill}.json"))
        X = matriz(D, mill, M3["bolas"])
        M = entrenar(X, mill, mp.TRAIN_B[mill])
        M.update(mill=mill, aprobado=APROBADO[mill], bolas=M3["bolas"])
        guardar(M, f"modelos/potencia1m_hibrido_{mill}.pkl")
        print(f"{mill}: n={M['n']:,} · K={M['cal']['K']:.3f} · σ física+ancla {M['sigma_fisica_anc']:.0f} → "
              f"híbrido {M['sigma_hib_anc']:.0f} kW · aprobado={APROBADO[mill]}")