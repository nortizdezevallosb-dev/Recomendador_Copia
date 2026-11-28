from __future__ import annotations
import numpy as np
import pandas as pd
import criterio_pebbles as CP
HZ = 12
EXO_LVL = ["t1", "t2", "rpm1", "rpm2", "w1", "w2", "Axb", "Cpy", "f1", "f2"]
def preparar(H: pd.DataFrame) -> dict:
    M = CP.modelo()
    P = {"n": len(H)}
    for L in "12":
        m = M["G" + L]; X = H[m["cols"]].astype(float).values; th = m["theta"]
        xe = ((X[:, m["exo"]] - m["mu"]) / m["sd"]) @ th[3:-1]
        pred = np.maximum(0.0, th[0] * X[:, 0] + th[1] * X[:, 1] + th[2] * X[:, 2] + xe + th[-1])
        g = H[f"G{L}"].astype(float).values
        e = np.full(len(H), np.nan); e[:-1] = g[1:] - pred[:-1]
        P[f"e{L}"] = e
    P["dF"] = (H.F - H.G1 - H.G2).astype(float).values
    for c in EXO_LVL:
        P[c] = H[c].astype(float).values
    for L in "12":
        P[f"drpm{L}"] = H[f"drpm{L}_0"].astype(float).values; P[f"td{L}"] = H[f"t{L}d_0"].astype(float).values
    P["hop"] = H.hopper.astype(float).values; P["F"] = H.F.astype(float).values
    on = ((H.t1 > 2500) & (H.t2 > 2500)).values
    arr = np.column_stack([P["e1"], P["e2"], P["dF"]] + [P[c] for c in EXO_LVL] + [P[f"{a}{L}"] for a in ("drpm", "td") for L in "12"])
    fin = np.isfinite(arr).all(1)
    ok = on & fin
    v = np.zeros(len(H), bool)
    for k in range(7, len(H) - HZ - 1):
        v[k] = ok[k:k + HZ + 1].all()
    P["valido"] = v
    return P
def bloques(P, i0, N, rng, excluir=None, hop0=None, F0=None):
    k = np.where(P["valido"])[0]
    k = k if excluir is None else k[np.abs(k - i0) > excluir]
    if not len(k):
        return None
    w = np.ones(len(k))
    if hop0 is not None and np.isfinite(hop0):
        w *= np.exp(-0.5 * ((P["hop"][k] - hop0) / 5.0) ** 2)
    if F0 is not None and np.isfinite(F0):
        w *= np.exp(-0.5 * ((P["F"][k] - F0) / 100.0) ** 2)
    w = w + 1e-6; w /= w.sum()
    return rng.choice(k, size=N, p=w)
def simular(H, P, i0, N=200, seed=0, excluir=None, ruido=True):
    M = CP.modelo(); rng = np.random.default_rng(seed); r0 = H.iloc[i0]
    K = bloques(P, i0, N, rng, excluir, float(H.hopper.iloc[i0]), float(H.F.iloc[i0]))
    if K is None:
        return None
    G = {L: np.tile([float(H[f"G{L}"].iloc[i0 - 2]), float(H[f"G{L}"].iloc[i0 - 1]), float(H[f"G{L}"].iloc[i0])], (N, 1)) for L in "12"}
    C = np.full(N, float(H.C.iloc[i0])); C1 = np.full(N, float(H.C.iloc[i0 - 1])); F1 = np.full(N, float(H.F.iloc[i0 - 1]))
    Hh = np.full(N, float(H.hopper.iloc[i0])); Hp = np.full(N, float(H.hopper.iloc[i0 - 1]))
    A1, A2, L1, L2 = float(r0.A1b), float(r0.A2b), float(r0.L1), float(r0.L2)
    cap = A1 * M["CAP"]["CR001"] + A2 * M["CAP"]["CR002"]
    s1 = float(r0.s1m) if np.isfinite(r0.s1m) else 0.5
    lvl0 = {c: float(r0[c]) for c in EXO_LVL}
    hd = {L: {"rpm": [float(H[f"drpm{L}_0"].iloc[i0 - k]) for k in range(7)], "t": [float(H[f"t{L}d_0"].iloc[i0 - k]) for k in range(4)]} for L in "12"}
    X0 = {L: np.tile(r0[M["G" + L]["cols"]].astype(float).values, (N, 1)) for L in "12"}
    ci = {L: {c: i for i, c in enumerate(M["G" + L]["cols"])} for L in "12"}
    DR = {L: np.tile(hd[L]["rpm"], (N, 1)) for L in "12"}; DT = {L: np.tile(hd[L]["t"], (N, 1)) for L in "12"}
    faja, gen, hop = np.zeros((N, HZ)), np.zeros((N, HZ)), np.zeros((N, HZ))
    for j in range(HZ):
        F = G["1"][:, -1] + G["2"][:, -1]; R = {"1": s1 * C, "2": (1 - s1) * C}; nxt = {}
        kj = K + j
        for L in "12":
            m = M["G" + L]; X = X0[L].copy(); c = ci[L]
            if j > 0:
                DR[L] = np.c_[P[f"drpm{L}"][kj], DR[L][:, :-1]]; DT[L] = np.c_[P[f"td{L}"][kj], DT[L][:, :-1]]
                for v in EXO_LVL:
                    if v in c:
                        X[:, c[v]] = lvl0[v] + (P[v][kj] - P[v][K])
            for k in range(7): X[:, c[f"drpm{L}_{k}"]] = DR[L][:, k]
            for k in range(4): X[:, c[f"t{L}d_{k}"]] = DT[L][:, k]
            X[:, c[f"R{L}"]] = R[L]
            th = m["theta"]; xe = ((X[:, m["exo"]] - m["mu"]) / m["sd"]) @ th[3:-1]
            g = th[0] * G[L][:, -1] + th[1] * G[L][:, -2] + th[2] * G[L][:, -3] + xe + th[-1]
            if ruido:
                g = g + P[f"e{L}"][kj]
            nxt[L] = np.maximum(0.0, g)
        xc = np.c_[C, C1, F, F1, Hh, Hh - Hp, np.full(N, A1), np.full(N, A2), np.full(N, cap),
                   np.full(N, float(r0.taza1)), np.full(N, float(r0.taza2)), np.full(N, L1), np.full(N, L2)]
        Cn = np.minimum(np.minimum(M["C"].predict(xc), cap), CP.RET3_MAX)
        Hn = np.clip(Hh + M["kH"] * (F - C), 0, 100)
        for L in "12": G[L] = np.c_[G[L][:, 1:], nxt[L]]
        C1, C, F1, Hp, Hh = C, Cn, F, Hh, Hn
        gen[:, j] = G["1"][:, -1] + G["2"][:, -1]
        faja[:, j] = gen[:, j] + (P["dF"][kj + 1] if ruido else 0.0)
        hop[:, j] = Hh
    return {"faja": faja, "gen": gen, "hopper": hop, "bloques": K}
def resumen(S, lim_faja=None, n_tray=5, seed=1):
    f = S["faja"]; q = np.quantile(f, [.1, .5, .9], axis=0)
    o = {"p10": np.round(q[0]).tolist(), "p50": np.round(q[1]).tolist(), "p90": np.round(q[2]).tolist(), "n": int(len(f))}
    if lim_faja:
        o["prob_lim"] = float(np.mean(f.max(1) > lim_faja)); o["lim"] = float(lim_faja)
    rng = np.random.default_rng(seed); idx = rng.choice(len(f), size=min(n_tray, len(f)), replace=False)
    o["tray"] = [np.round(f[i]).tolist() for i in idx]
    hq = np.quantile(S["hopper"], [.1, .5, .9], axis=0)
    o["hop_p10"], o["hop_p50"], o["hop_p90"] = [np.round(x, 1).tolist() for x in hq]
    return o