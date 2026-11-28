import numpy as np, pandas as pd
from todo_lin import ajustar, base, anclado, ALL, F0
FEATS = {"SAG1": F0, "SAG2": F0 + ["pebret"]}
CONFIANZA = {"Peso": "cuantitativo", "RPM": "cuantitativo", "arranque": "cuantitativo (SAG2) / direccional (SAG1)",
             "Axb": "direccional (±55 %)", "P80": "direccional (±40–50 %)", "pebret": "cuantitativo en SAG2 (±40 %)",
             "d1": "no usar para what-if"}
GRUPOS = {"carga (peso)": ["Peso"], "velocidad": ["RPM"], "mineral": ["Axb", "P80"], "arranques": ["arranque"],
          "retorno pebbles": ["pebret"], "desgaste (d1)": ["d1"]}
def entrenar(X, mill):
    t = X[~X.excluir & X.camp.isin(ALL[mill])].dropna(subset=FEATS[mill] + ["d1", "Potencia"])
    M = ajustar(t, FEATS[mill], "comun"); M["mill"] = mill
    M["rangos"] = {c: (float(t[c].quantile(.05)), float(t[c].quantile(.95))) for c in ["Peso", "RPM", "Axb", "P80", "pebret"]}
    return M
def estructural(M, s):
    s = dict(s); s["NM"] = s["RPM"] * s["Peso"] / 1e3; s["NM2"] = s["RPM"] * s["Peso"] ** 2 / 1e6
    s["d1_2"] = s["d1"] ** 2
    return M["b0"] + sum(M["co"][k] * s[k] for k in M["feats"])
def atribucion(M, s0, s1, a0=0.0, a1=0.0):
    cur = dict(s0); P = estructural(M, cur) * np.exp(a0); out = {}
    for g, vs in GRUPOS.items():
        for v in vs:
            if v in s1: cur[v] = s1[v]
        Pn = estructural(M, cur) * np.exp(a0); out[g] = Pn - P; P = Pn
    out["nivel (ancla)"] = estructural(M, cur) * (np.exp(a1) - np.exp(a0))
    return out
VAR_EFECTO = {"Peso": "Peso (kW/t)", "RPM": "RPM (kW/rpm)", "Axb": "Axb (kW/u)", "P80": "P80 (kW/mm)",
              "arranque": "arranque (kW)", "pebret": "retorno (kW por t/h)"}
def whatif(M, s, cambios, ancla=0.0, estricto=True):
    rech = []
    if estricto:
        est = M.get("estabilidad", {})
        for k in list(cambios):
            info = est.get(VAR_EFECTO.get(k, ""), None)
            if k == "d1" or info is None or info["what-if"] != "acepta":
                rech.append(k); cambios = {kk: vv for kk, vv in cambios.items() if kk != k}
    s1 = dict(s); s1.update(cambios)
    avisos = [f"{k}={v:.1f} fuera del rango entrenado {M['rangos'][k][0]:.0f}–{M['rangos'][k][1]:.0f}"
              for k, v in s1.items() if k in M["rangos"] and not (M["rangos"][k][0] <= v <= M["rangos"][k][1])]
    d = atribucion(M, s, s1, ancla, ancla)
    return dict(delta_total_kW=sum(d.values()), por_causa=d, avisos=avisos, rechazadas=rech,
                confianza={k: CONFIANZA.get(k, "—") for k in cambios})
import json
def exportar(M, ruta):
    d = dict(mill=M["mill"], feats=M["feats"], coef={k: float(M["co"][k]) for k in M["feats"]}, b0=float(M["b0"]),
             efectos_fijos={k: float(v) for k, v in M["fe"].items()}, rangos=M["rangos"],
             banda_q95_kW=float(M.get("banda_q95_kW", np.nan)), ancla=dict(ventana="3D", rezago="1D"),
             campanas=ALL[M["mill"]], desgaste="d1 común (no usar en what-if)", confianza=CONFIANZA)
    json.dump(d, open(ruta, "w"), indent=1, ensure_ascii=False)
def leer(ruta):
    d = json.load(open(ruta)); d["co"] = d["coef"]; return d
def puntuar(M, X):
    b = pd.Series(X[M["feats"]].to_numpy(float) @ np.array([M["co"][k] for k in M["feats"]]) + M["b0"], index=X.index)
    r = (np.log(X["Potencia"].where(X["Potencia"] > 0)) - np.log(b.where(b > 0))).where(~X["excluir"])
    an = M.get("ancla", {"ventana": "24h", "rezago": "1h"})
    a = r.rolling(an["ventana"], min_periods=30).median().shift(freq=an["rezago"]).reindex(X.index, method="ffill")
    fe = M.get("efectos_fijos", {})
    if "camp" in X and fe:
        ini = X["camp"].map(lambda c: fe.get(c, M["b0"]) - M["b0"])
        a = a.fillna(np.log((b + ini).clip(lower=1) / b.clip(lower=1)))
    a = a.fillna(0.0)
    esp = b * np.exp(a); q = M["banda_q95_kW"]
    return pd.DataFrame({"Potencia": X["Potencia"], "esperado": esp, "esperado_sin_ancla": b, "ancla_kW": esp - b,
                         "residuo": X["Potencia"] - esp, "banda_inf": esp - q, "banda_sup": esp + q, "excluir": X["excluir"]})
def pronostico(Mp, X):
    b = pd.Series(X[Mp["feats"]].to_numpy(float) @ np.array([Mp["co"][k] for k in Mp["feats"]]) + Mp["b0"], index=X.index)
    r = (np.log(X["Potencia"].where(X["Potencia"] > 0)) - np.log(b.where(b > 0))).where(~X["excluir"])
    a = r.rolling("24h", min_periods=30).median().shift(freq="24h").reindex(X.index, method="ffill").fillna(0.0)
    esp = b * np.exp(a); q = Mp["banda_q95_kW"]
    return pd.DataFrame({"pronostico": esp, "banda_inf": esp - q, "banda_sup": esp + q})
def diagnostico(M, X, ventana_ref, ventana_ev):
    E = puntuar(dict(M, ancla={"ventana": "3D", "rezago": "1D"}), X); ok = ~X["excluir"]
    a = np.log(E["esperado"] / E["esperado_sin_ancla"])
    def est(sl):
        z = X.loc[sl][ok.loc[sl]]
        return ({k: float(z[k].median()) for k in ["Peso", "RPM", "Axb", "P80", "arranque", "pebret", "d1"]},
                float(a.loc[z.index].median()), float(z["Potencia"].median()))
    s0, a0, p0 = est(ventana_ref); s1, a1, p1 = est(ventana_ev)
    at = atribucion(M, s0, s1, a0, a1)
    anc = at.pop("nivel (ancla)"); causas = sum(at.values())
    return dict(causas=at, total_causas_kW=causas, no_modelado_lento_ancla_kW=anc,
                no_modelado_rapido_kW=(p1 - p0) - causas - anc, real_kW=p1 - p0)