from __future__ import annotations
import csv, json, os
import numpy as np
import pandas as pd
import joblib
AQUI = os.path.dirname(os.path.abspath(__file__))
MOD_F = os.path.join(AQUI, "modelo_dinamico_pebbles_v2.joblib")
TPH_REF, RET3_MAX = 900.0, 1350.0
LOG_F = os.path.join(AQUI, "criterio_pebbles_log.csv")
HZ = 12
HOP_MAX, FAJA_MAX, HOP_ALERTA, HOP_HH = 84.0, 1375.0, 78.0, 90.0
MARGEN_FAJA = 100.0
ACCIONES = [("mantener", {}), ("subir FE-002 +100 t/h", {"dT2": 100}), ("subir FE-001 +100 t/h", {"dT1": 100}),
            ("subir FE-001 +200 t/h", {"dT1": 200}), ("cargar CR001", {"A1": 1.0, "dT1": 400}),
            ("−0.2 rpm SAG1", {"rpm1": -0.2}), ("−0.2 rpm SAG2", {"rpm2": -0.2}),
            ("+0.2 rpm SAG1", {"rpm1": 0.2}), ("+0.2 rpm SAG2", {"rpm2": 0.2}),
            ("subir FE-001 +100 t/h y −100 t/h SAG1", {"dT1": 100, "t1": -100}), ("subir FE-001 +100 t/h y −100 t/h SAG2", {"dT1": 100, "t2": -100}),
            ("−100 t/h SAG1", {"t1": -100}), ("−100 t/h SAG2", {"t2": -100}),
            ("subir FE-001 +100 t/h y −100 t/h cada SAG", {"dT1": 100, "t1": -100, "t2": -100}), ("−100 t/h cada SAG", {"t1": -100, "t2": -100}),
            ("−200 t/h cada SAG", {"t1": -200, "t2": -200}), ("−300 t/h cada SAG", {"t1": -300, "t2": -300}),
            ("−500 t/h cada SAG", {"t1": -500, "t2": -500})]
_M = None
G_TPH, TAU_TPH = 0.18, 60.0
def modelo():
    global _M
    if _M is None:
        _M = joblib.load(MOD_F)
    return _M
def _sim(H, i0, acc, mantto=None):
    M = modelo(); r0 = H.iloc[i0]
    G = {L: [float(H[f"G{L}"].iloc[i0 - 2]), float(H[f"G{L}"].iloc[i0 - 1]), float(H[f"G{L}"].iloc[i0])] for L in "12"}
    C, C1 = float(H.C.iloc[i0]), float(H.C.iloc[i0 - 1]); F1 = float(H.F.iloc[i0 - 1]); Hh, Hp = float(H.hopper.iloc[i0]), float(H.hopper.iloc[i0 - 1])
    A1, A2 = float(r0.A1b), float(r0.A2b); L1, L2 = float(r0.L1), float(r0.L2)
    if mantto:
        A1 = float(mantto.get("CR001", A1)); A2 = float(mantto.get("CR002", A2))
        if A1 == 0: L1 = 0.0; L2 = 1.0 if A2 else 0.0
        if A2 == 0: L2 = 0.0; L1 = 1.0 if A1 else 0.0
    A1 = acc.get("A1", A1) if A1 else A1; A2 = acc.get("A2", A2) if A2 else A2
    L1 = acc.get("L1", L1) if A1 else 0.0; L2 = acc.get("L2", L2) if A2 else 0.0
    d1 = float(acc.get("dT1", 0.0)) if A1 else 0.0; d2 = float(acc.get("dT2", 0.0)) if A2 else 0.0
    s1 = float(r0.s1m) if np.isfinite(r0.s1m) else 0.5
    hist = {L: {"rpm": [float(H[f"drpm{L}_0"].iloc[i0 - k]) for k in range(7)], "t": [float(H[f"t{L}d_0"].iloc[i0 - k]) for k in range(4)]} for L in "12"}
    tray = []
    for j in range(HZ):
        F = G["1"][-1] + G["2"][-1]; R = {"1": s1 * C, "2": (1 - s1) * C}; nxt = {}
        for L in "12":
            m = M["G" + L]; cols = m["cols"]; x = r0[cols].astype(float).copy()
            drp = acc.get(f"rpm{L}", 0.0) if j == 0 else 0.0; dtp = acc.get(f"t{L}", 0.0) if j == 0 else 0.0
            hist[L]["rpm"] = [drp] + hist[L]["rpm"][:-1] if j > 0 or drp else hist[L]["rpm"]
            hist[L]["t"] = [dtp] + hist[L]["t"][:-1] if j > 0 or dtp else hist[L]["t"]
            for k in range(7): x[f"drpm{L}_{k}"] = hist[L]["rpm"][k]
            for k in range(4): x[f"t{L}d_{k}"] = hist[L]["t"][k]
            x[f"rpm{L}"] = float(r0[f"rpm{L}"]) + acc.get(f"rpm{L}", 0.0); x[f"t{L}"] = float(r0[f"t{L}"]) + acc.get(f"t{L}", 0.0)
            x[f"R{L}"] = R[L]
            th = m["theta"]; xe = ((x.values[m["exo"]] - m["mu"]) / m["sd"]) @ th[3:-1]
            extra = G_TPH * acc.get(f"t{L}", 0.0) * (1 - np.exp(-10.0 * (j + 1) / TAU_TPH)) - G_TPH * acc.get(f"t{L}", 0.0) * (1 - np.exp(-10.0 * j / TAU_TPH))
            nxt[L] = max(0.0, th[0] * G[L][-1] + th[1] * G[L][-2] + th[2] * G[L][-3] + xe + th[-1] + extra)
        xc = np.array([[C, C1, F, F1, Hh, Hh - Hp, A1, A2, A1 * M["CAP"]["CR001"] + A2 * M["CAP"]["CR002"],
                        float(r0.taza1), float(r0.taza2), L1, L2]], dtype=float)
        Cn = float(M["C"].predict(xc)[0]) + ((d1 + d2) if j == 0 else 0.0)
        Cn = min(Cn, A1 * M["CAP"]["CR001"] + A2 * M["CAP"]["CR002"], RET3_MAX)
        Hn = float(np.clip(Hh + M["kH"] * (F - C), 0, 100))
        for L in "12": G[L] = G[L][1:] + [nxt[L]]
        C1, C, F1, Hp, Hh = C, Cn, F, Hh, Hn
        tray.append(dict(paso=j + 1, G1=G["1"][-1], G2=G["2"][-1], faja=G["1"][-1] + G["2"][-1], chancado=C, hopper=Hh))
    return pd.DataFrame(tray)
def recomendar(H, i0, mantto=None, lim=None):
    lim = lim or {}
    hop_max, faja_max, hop_al = float(lim.get("hop", HOP_MAX)), float(lim.get("faja", FAJA_MAX)), float(lim.get("alerta", HOP_ALERTA))
    peb = {"1": lim.get("peb1"), "2": lim.get("peb2")}
    filas = []
    for nom, acc in ACCIONES:
        r0 = H.iloc[i0]
        hol3 = RET3_MAX - float(r0.C)
        if nom == "cargar CR001" and (r0.A1b < 0.5 or float(r0.tf1) >= 100 or hol3 < 100 or (mantto and mantto.get("CR001") == 0)): continue
        if nom.startswith("subir FE-001") and (r0.A1b < 0.5 or float(r0.tf1) < 100 or float(r0.tf1) + acc["dT1"] > 900 or hol3 < acc["dT1"] / 2 or (mantto and mantto.get("CR001") == 0)): continue
        if nom.startswith("subir FE-002") and (r0.A2b < 0.5 or float(r0.tf2) + acc["dT2"] > 950 or hol3 < acc["dT2"] / 2 or (mantto and mantto.get("CR002") == 0)): continue
        T = _sim(H, i0, acc, mantto)
        perd = -(acc.get("t1", 0) + acc.get("t2", 0))
        filas.append(dict(accion=nom, hopper_max=T.hopper.iloc[2:].max(), hopper_60=T.hopper.iloc[5], hopper_2h=T.hopper.iloc[-1], faja_max=T.faja.max(), perdida_tph=perd,
                          g1_max=T.G1.iloc[2:].max(), g2_max=T.G2.iloc[2:].max(), g1_2h=T.G1.iloc[-1], g2_2h=T.G2.iloc[-1],
                          min_a_78=(int(T.paso[T.hopper >= 78].iloc[0]) * 10 if (T.hopper >= 78).any() else None),
                          min_a_recirc=(int(T.paso[T.hopper >= 81].iloc[0]) * 10 if (T.hopper >= 81).any() else None)))
    A = pd.DataFrame(filas)
    h0 = float(H.hopper.iloc[i0])
    A["factible"] = (A.faja_max + MARGEN_FAJA <= faja_max) & ((A.hopper_max <= hop_max) | ((h0 > hop_max) & (A.hopper_2h <= h0 - 5)))
    for n in ("1", "2"):
        if peb[n]:
            g0 = float(H[f"G{n}"].iloc[i0])
            A["factible"] &= (A[f"g{n}_max"] <= float(peb[n])) | ((g0 > float(peb[n])) & (A[f"g{n}_2h"] <= g0 - 20))
    base = A.iloc[0]
    if bool(base.factible):
        nivel = "alerta" if base.hopper_max >= hop_al else "normal"
        eleg = base
    elif A.factible.any():
        nivel = "actuar"; eleg = A[A.factible].sort_values("perdida_tph", kind="stable").iloc[0]
    else:
        nivel = "crítico"; eleg = A.sort_values(["hopper_60", "perdida_tph"]).iloc[0]
    return dict(ts=str(H.index[i0]), nivel=nivel, recomendacion=eleg.accion, hopper_ahora=float(H.hopper.iloc[i0]),
                hopper_max_sin_accion=float(base.hopper_max), faja_max_sin_accion=float(base.faja_max),
                hopper_max_con_accion=float(eleg.hopper_max), min_a_78_sin_accion=base.min_a_78, alternativas=A,
                min_a_recirc_sin_accion=(None if pd.isna(base.min_a_recirc) else int(base.min_a_recirc)),
                limites=dict(faja=faja_max, hop=hop_max, alerta=hop_al, peb1=peb["1"], peb2=peb["2"]))
COLS_LOG = ["ts", "nivel", "recomendacion", "hopper_ahora", "hopper_max_sin_accion", "faja_max_sin_accion", "hopper_max_con_accion",
            "min_a_78_sin_accion", "hop_lim", "faja_lim", "alerta"]
def registrar(rec, f=LOG_F):
    if os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            cab = fh.readline().strip().split(",")
        if cab != COLS_LOG:
            os.replace(f, f.replace(".csv", "_v1.csv"))
    nuevo = not os.path.exists(f)
    L = rec.get("limites") or {}
    fila = {**rec, "hop_lim": L.get("hop"), "faja_lim": L.get("faja"), "alerta": L.get("alerta")}
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if nuevo:
            w.writerow(COLS_LOG)
        w.writerow([fila.get(k) for k in COLS_LOG])