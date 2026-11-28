import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
B = Path('/home/datalab/.ioc_estado')
sys.path[:0] = [str(B / 'app'), str(B / 'granulometria')]
import sesion
ses = sesion.Sesion(B / '.seeq_token.json'); ses.asegurar()
from seeq import spy
import sombra_pebbles as SP, criterio_pebbles as CP
OUT = B / 'analisis' / 'bt_peb_exo.json'
t0 = time.time()
DIAS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
fin = pd.Timestamp.now(tz=SP.TZ).tz_localize(None).floor('10min')
d = SP.leer(spy, fin, horas=24 * DIAS)
H = SP.construir(d).ffill()
P = 'IOC.PILE31.'
cols = [P + c for c in ('AXB_ALINEADO', 'AXB_P60', 'AXB_P120', 'CPY_ALINEADO', 'CPY_P60', 'CPY_P120',
                        'FINOS_SAG1_P60', 'FINOS_SAG1_P120', 'FINOS_SAG2_P60', 'FINOS_SAG2_P120')]
Mn = pd.read_parquet(B / 'mineral_local' / 'mineral_1min.parquet', columns=cols)
Mn = Mn.resample('10min').mean().reindex(H.index).ffill()
info = {'n': len(H), 'ini': str(H.index[0]), 'fin': str(H.index[-1]),
        'f1_med': float(H.f1.median()), 'fin1_p60_med': float(Mn[P + 'FINOS_SAG1_P60'].median()),
        'f2_med': float(H.f2.median()), 'fin2_p60_med': float(Mn[P + 'FINOS_SAG2_P60'].median()),
        'mineral_cobertura': float(Mn[P + 'AXB_P60'].notna().mean())}
M = CP.modelo()
def sim(i0, ov=None):
    r0 = H.iloc[i0]
    G = {L: [float(H[f"G{L}"].iloc[i0 - 2]), float(H[f"G{L}"].iloc[i0 - 1]), float(H[f"G{L}"].iloc[i0])] for L in "12"}
    C, C1 = float(H.C.iloc[i0]), float(H.C.iloc[i0 - 1]); F1 = float(H.F.iloc[i0 - 1]); Hh, Hp = float(H.hopper.iloc[i0]), float(H.hopper.iloc[i0 - 1])
    A1, A2 = float(r0.A1b), float(r0.A2b); L1, L2 = float(r0.L1), float(r0.L2)
    s1 = float(r0.s1m) if np.isfinite(r0.s1m) else 0.5
    hist = {L: {"rpm": [float(H[f"drpm{L}_0"].iloc[i0 - k]) for k in range(7)], "t": [float(H[f"t{L}d_0"].iloc[i0 - k]) for k in range(4)]} for L in "12"}
    tray = []
    for j in range(12):
        F = G["1"][-1] + G["2"][-1]; R = {"1": s1 * C, "2": (1 - s1) * C}; nxt = {}
        o = ov(j) if ov else {}
        for L in "12":
            m = M["G" + L]; x = r0[m["cols"]].astype(float).copy()
            if j > 0:
                hist[L]["rpm"] = [0.0] + hist[L]["rpm"][:-1]; hist[L]["t"] = [0.0] + hist[L]["t"][:-1]
            for k in range(7): x[f"drpm{L}_{k}"] = hist[L]["rpm"][k]
            for k in range(4): x[f"t{L}d_{k}"] = hist[L]["t"][k]
            x[f"R{L}"] = R[L]
            for c, v in o.items():
                if c in x.index and np.isfinite(v):
                    x[c] = v
            th = m["theta"]; xe = ((x.values[m["exo"]] - m["mu"]) / m["sd"]) @ th[3:-1]
            nxt[L] = max(0.0, th[0] * G[L][-1] + th[1] * G[L][-2] + th[2] * G[L][-3] + xe + th[-1])
        xc = np.array([[C, C1, F, F1, Hh, Hh - Hp, A1, A2, A1 * M["CAP"]["CR001"] + A2 * M["CAP"]["CR002"],
                        float(r0.taza1), float(r0.taza2), L1, L2]], dtype=float)
        Cn = float(M["C"].predict(xc)[0]); Cn = min(Cn, A1 * M["CAP"]["CR001"] + A2 * M["CAP"]["CR002"])
        Hn = float(np.clip(Hh + M["kH"] * (F - C), 0, 100))
        for L in "12": G[L] = G[L][1:] + [nxt[L]]
        C1, C, F1, Hp, Hh = C, Cn, F, Hh, Hn
        tray.append(G["1"][-1] + G["2"][-1])
    return np.array(tray)
def tr(a, d60, d120):
    return np.array([a + (d60 * j / 6 if j <= 6 else d60 + (d120 - d60) * (j - 6) / 6) for j in range(1, 13)])
EXO = ['Axb', 'Cpy', 'f1', 'f2', 'w1', 'w2']
res = {k: [] for k in ('ok', 'cte', 'min', 'ofi_min', 'ofi_todo', 'pers')}
idx = range(20, len(H) - 13, 3)
for i0 in idx:
    w = H.iloc[i0 - 3:i0 + 13]
    if not ((w.t1 > 2500).all() and (w.t2 > 2500).all()):
        continue
    fut = H.iloc[i0 + 1:i0 + 13]
    yF, yG = fut.F.values, (fut.G1 + fut.G2).values
    if not (np.isfinite(yF).all() and np.isfinite(yG).all()):
        continue
    m0 = Mn.iloc[i0]
    try:
        a0 = float(H.Axb.iloc[i0]); c0 = float(H.Cpy.iloc[i0])
        dA60, dA120 = m0[P + 'AXB_P60'] - m0[P + 'AXB_ALINEADO'], m0[P + 'AXB_P120'] - m0[P + 'AXB_ALINEADO']
        dC60, dC120 = m0[P + 'CPY_P60'] - m0[P + 'CPY_ALINEADO'], m0[P + 'CPY_P120'] - m0[P + 'CPY_ALINEADO']
        if not np.isfinite([dA60, dA120, dC60, dC120]).all():
            continue
        f10, f20 = float(H.f1.iloc[i0]), float(H.f2.iloc[i0])
        TA, TC = tr(a0, dA60, dA120), tr(c0, dC60, dC120)
        TF1 = tr(f10, m0[P + 'FINOS_SAG1_P60'] - f10, m0[P + 'FINOS_SAG1_P120'] - f10) if np.isfinite(m0[P + 'FINOS_SAG1_P60']) else None
        TF2 = tr(f20, m0[P + 'FINOS_SAG2_P60'] - f20, m0[P + 'FINOS_SAG2_P120'] - f20) if np.isfinite(m0[P + 'FINOS_SAG2_P60']) else None
        def ov_min(j):
            if j == 0: return {}
            o = {'Axb': TA[j - 1], 'Cpy': TC[j - 1]}
            if TF1 is not None: o['f1'] = TF1[j - 1]
            if TF2 is not None: o['f2'] = TF2[j - 1]
            return o
        ofm = lambda j: {c: float(H[c].iloc[i0 + j]) for c in EXO}
        todo = [c for c in set(M['G1']['cols']) | set(M['G2']['cols']) if not c.startswith(('G1', 'G2', 'R1', 'R2'))]
        oft = lambda j: {c: float(H[c].iloc[i0 + j]) for c in todo}
        p = {'cte': sim(i0), 'min': sim(i0, ov_min), 'ofi_min': sim(i0, ofm), 'ofi_todo': sim(i0, oft)}
    except Exception as e:
        info.setdefault('err', str(e)[:200]); continue
    res['ok'].append({'t': str(H.index[i0]), 'F0': float(H.F.iloc[i0]), 'G0': float(H.G1.iloc[i0] + H.G2.iloc[i0]), 'yF': yF.tolist(), 'yG': yG.tolist(),
                      'dA120': float(dA120)})
    for k, v in p.items():
        res[k].append(v.tolist())
    res['pers'].append([float(H.G1.iloc[i0] + H.G2.iloc[i0])] * 12)
    if len(res['ok']) % 100 == 0:
        info['progreso'] = len(res['ok']); OUT.write_text(json.dumps({'info': info}))
ok = res['ok']; yG = np.array([o['yG'] for o in ok]); G0 = np.array([o['G0'] for o in ok])
S = {}
for k in ('cte', 'min', 'ofi_min', 'ofi_todo', 'pers'):
    p = np.array(res[k])
    S[k] = {'mae60': float(np.mean(np.abs(p[:, 5] - yG[:, 5]))), 'mae120': float(np.mean(np.abs(p[:, 11] - yG[:, 11]))),
            'sesgo120': float(np.mean(p[:, 11] - yG[:, 11])),
            'sd_d120_pred': float(np.std(p[:, 11] - G0)), 'sd_d120_real': float(np.std(yG[:, 11] - G0)),
            'corr_d120': float(np.corrcoef(p[:, 11] - G0, yG[:, 11] - G0)[0, 1]),
            'corr_d60': float(np.corrcoef(p[:, 5] - G0, yG[:, 5] - G0)[0, 1])}
dA = np.array([o['dA120'] for o in ok]); m = np.abs(dA) >= 2
S['n'] = int(len(ok)); S['n_cambio_axb'] = int(m.sum())
if m.sum() > 10:
    for k in ('cte', 'min', 'ofi_min'):
        p = np.array(res[k])[m]
        S[k + '_cambio'] = {'mae120': float(np.mean(np.abs(p[:, 11] - yG[m, 11]))), 'corr_d120': float(np.corrcoef(p[:, 11] - G0[m], yG[m, 11] - G0[m])[0, 1])}
info['seg'] = round(time.time() - t0)
OUT.write_text(json.dumps({'info': info, 'S': S}, indent=1))
pd.to_pickle(res, B / 'analisis' / 'bt_peb_exo.pkl')
print('listo')