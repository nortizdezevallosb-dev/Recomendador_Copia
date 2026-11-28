from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/balance_jk.py'
import numpy as np
DE_REL = {"258": .05, "274": .05, "292": .02, "241": .02, "289": .03, "288": .03}
SPLIT_TROMMEL = 916 / 3055
CRIT = {1: 3.84, 2: 5.99, 3: 7.81}
DISENO = {"253": 3532, "254": 4062, "258": 636, "267": 3532, "268": 4062, "274": 636, "292": 1272, "291": 1272, "293": 975,
          "302": 1272, "241": 1272, "289": 1272, "288": 1272}
def calcular(J: dict) -> dict:
    A = J.get("apc", {}).get("lineas", {})
    E = J.get("equipos", {})
    W = E.get("balanzas", {})
    k = ["258", "274", "292", "241", "289", "288"]
    m = np.array([A.get("SAG1", {}).get("pebbles", {}).get("pv"), A.get("SAG2", {}).get("pebbles", {}).get("pv"),
                  W.get("WIT018"), W.get("WIT148"), W.get("WIT149"), W.get("WIT178")], dtype=float)
    if not np.all(np.isfinite(m)):
        return {"error": "faltan mediciones", "medido": dict(zip(k, [None if not np.isfinite(v) else v for v in m]))}
    acc = (E.get("silo") or {}).get("acum_tph")
    acc = float(acc) if acc is not None and np.isfinite(acc) else 0.0
    Am = np.array([[-1, -1, 1, 0, 0, 0], [0, 0, -1, 1, 0, 0], [0, 0, 0, 1, -1, -1]], float)
    b = np.array([0.0, -acc, 0.0])
    sd = np.maximum([DE_REL[x] * v for x, v in zip(k, m)], 5.0)
    V = np.diag(sd ** 2)
    r = Am @ m - b
    S = Am @ V @ Am.T
    lam = np.linalg.solve(S, r)
    x = m - V @ Am.T @ lam
    chi = float(r @ lam)
    B = dict(zip(k, x))
    f1 = A.get("SAG1", {}).get("tph")
    f2 = A.get("SAG2", {}).get("tph")
    byp = bool((E.get("HV041") or {}).get("ch5"))
    if f1 is not None:
        B["253"] = f1
        B["254"] = f1 + B["289"]
        B["256"] = SPLIT_TROMMEL * B["254"]
        B["255"] = B["254"] - B["256"]
        B["257"] = B["255"] - B["258"]
    if f2 is not None:
        B["267"] = f2
        B["268"] = f2 + B["288"]
        B["269"] = SPLIT_TROMMEL * B["268"]
        B["270"] = B["268"] - B["269"]
        B["271"] = B["270"] - B["274"]
    B["302"] = B["292"] if byp else 0.0
    B["293"] = 0.0 if byp else B["292"] - acc
    B["291"] = B["292"] / 2 if (E.get("HV051") or {}).get("pos") == "CV-009 y CV-010" else B["292"]
    tipo = {z: "medido" for z in k} | {"253": "sin_redundancia", "267": "sin_redundancia"} | \
        {z: "calculado" for z in ("254", "268", "302", "293", "291")} | {z: "estimado" for z in ("255", "256", "257", "269", "270", "271")}
    aj = {z: round(B[z] - mv, 1) for z, mv in zip(k, m)}
    zz = {z: round((B[z] - mv) / s, 2) for z, mv, s in zip(k, m, sd)}
    cc = {"SAG1": round(100 * B["258"] / f1, 1) if f1 else None, "SAG2": round(100 * B["274"] / f2, 1) if f2 else None}
    pf = round(100 * (B["258"] + B["274"]) / (f1 + f2), 1) if f1 and f2 else None
    return {"ts": J.get("ts") or (J.get("diagnostico") or {}).get("ts"), "bal": {z: round(float(v), 0) for z, v in B.items()},
            "med": {z: round(float(v), 0) for z, v in zip(k, m)}, "de": {z: round(float(s), 1) for z, s in zip(k, sd)},
            "ajuste": aj, "ajuste_de": zz, "tipo": tipo, "chi2": round(chi, 2), "gl": 3, "critico": CRIT[3],
            "consistente": chi <= CRIT[3], "acum_silo_tph": round(acc, 0), "bypass": byp,
            "nodos": ["Colector de pebbles: 292 = 258 + 274", "Silo / bypass / chancado: 241 = 292 − acumulación del silo (%+.0f t/h)" % acc,
                      "Reparto CH-040: 241 = 289 + 288"],
            "carga_circulante": cc, "pebbles_pct_fresca": pf,
            "utilizacion": {z: round(100 * B[z] / d) for z, d in DISENO.items() if z in B and B[z] is not None}}