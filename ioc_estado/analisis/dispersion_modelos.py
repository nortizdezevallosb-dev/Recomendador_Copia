import json, sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
B = Path('/home/datalab/.ioc_estado'); sys.path[:0] = [str(B / 'granulometria'), str(B / 'app')]
import joblib, peso_v2 as pv
pv.extra = lambda: pd.read_parquet(pv.FE)
rng = np.random.default_rng(3)
OUT = {}
X = pv.base5(); M = joblib.load(B / 'modelos' / 'peso_v2.joblib')
for L in pv.L2:
    F = pv.feats(X, L); w = X[f'{L}.peso']; on = X[f'{L}.tph'] > 2500
    for h in (60,):
        st = h // 5; y = w.shift(-st) - w
        te = on & on.shift(-st, fill_value=False) & y.notna() & F['w'].notna() & F['ss_w'].notna() & (X.index >= pv.CORTE)
        mm = M[(L, h)]['m']
        p50 = mm['q50'].predict(F[te]); p10 = mm['q10'].predict(F[te]); p90 = mm['q90'].predict(F[te]); yt = y[te].values
        k = rng.choice(len(yt), min(900, len(yt)), replace=False)
        OUT[f'peso_{L}'] = dict(n=int(len(yt)), periodo=f'{X.index[te][0]:%d-%b-%Y} – {X.index[te][-1]:%d-%b-%Y}',
                               mae=round(float(np.abs(p50 - yt).mean()), 1), mae_pers=round(float(np.abs(yt).mean()), 1),
                               r=round(float(np.corrcoef(p50, yt)[0, 1]), 2), cob=round(100 * float(((yt >= p10) & (yt <= p90)).mean())),
                               x=np.round(p50[k], 1).tolist(), y=np.round(yt[k], 1).tolist())
P = pickle.load(open(B / 'analisis' / 'bt_peb_exo.pkl', 'rb'))
ok = P['ok']; C = np.array([np.asarray(c, float) for c in P['cte']], dtype=object)
xs, ys = [], []
for o, c in zip(ok, P['cte']):
    yF = np.asarray(o['yF'], float); c = np.asarray(c, float)
    j = min(len(yF), len(c)) - 1
    if j >= 6 and np.isfinite(yF[j]) and np.isfinite(c[j]):
        xs.append(c[j] - o['F0']); ys.append(yF[j] - o['F0'])
xs, ys = np.array(xs), np.array(ys)
k = rng.choice(len(xs), min(900, len(xs)), replace=False)
OUT['pebbles'] = dict(n=int(len(xs)), mae=round(float(np.abs(xs - ys).mean()), 1), mae_pers=round(float(np.abs(ys).mean()), 1),
                      r=round(float(np.corrcoef(xs, ys)[0, 1]), 2), x=np.round(xs[k], 1).tolist(), y=np.round(ys[k], 1).tolist(),
                      horiz_pasos=int(j), cob_mc=json.load(open(B / 'analisis' / 'bt_mc_peb.json'))['cobertura80_mc'])
H = pd.read_csv(B / 'granulometria' / 'criterio_pebbles_backtest.csv').dropna(subset=['hopper_max_sin_accion', 'Hmax_real'])
H = H[H.recomendacion == 'mantener']
xh, yh = H.hopper_max_sin_accion.values, H.Hmax_real.values
k = rng.choice(len(xh), min(900, len(xh)), replace=False)
OUT['hopper'] = dict(n=int(len(xh)), mae=round(float(np.abs(xh - yh).mean()), 1), r=round(float(np.corrcoef(xh, yh)[0, 1]), 2),
                     mae_pers=round(float(np.abs(H.hopper_ahora.values - yh).mean()), 1),
                     x=np.round(xh[k], 1).tolist(), y=np.round(yh[k], 1).tolist())
json.dump(OUT, open(B / 'analisis' / 'dispersion_modelos.json', 'w'))
print(json.dumps({k: {a: b for a, b in v.items() if a not in ('x', 'y')} for k, v in OUT.items()}, default=str))