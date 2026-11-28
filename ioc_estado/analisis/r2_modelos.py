import json, sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
B = Path('/home/datalab/.ioc_estado'); sys.path[:0] = [str(B / 'granulometria'), str(B / 'app')]
import joblib, peso_v2 as pv
pv.extra = lambda: pd.read_parquet(pv.FE)
def r2(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float); m = np.isfinite(p) & np.isfinite(y); p, y = p[m], y[m]
    return round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 2)
O = {}
X = pv.base5(); M = joblib.load(B / 'modelos' / 'peso_v2.joblib')
for L in pv.L2:
    F = pv.feats(X, L); w = X[f'{L}.peso']; on = X[f'{L}.tph'] > 2500
    for h in (15, 30, 60, 120):
        st = h // 5; y = w.shift(-st) - w
        te = on & on.shift(-st, fill_value=False) & y.notna() & F['w'].notna() & F['ss_w'].notna() & (X.index >= pv.CORTE)
        p = M[(L, h)]['m']['q50'].predict(F[te]); yt = y[te].values; w0 = w[te].values
        if h == 60:
            rng = np.random.default_rng(5); k = rng.choice(len(yt), 220, replace=False); O[f'pts_peso_{L}'] = [np.round(w0[k] + p[k]).tolist(), np.round(w0[k] + yt[k]).tolist()]
        O[f'peso_{L}_{h}'] = {'R2_nivel': r2(w0 + p, w0 + yt), 'R2_cambio': r2(p, yt), 'R2_nivel_persistencia': r2(w0, w0 + yt)}
P = pickle.load(open(B / 'analisis' / 'bt_peb_exo.pkl', 'rb'))
pl, yl, pd_, yd = [], [], [], []
for o, c in zip(P['ok'], P['cte']):
    yF = np.asarray(o['yF'], float); c = np.asarray(c, float); j = min(len(yF), len(c)) - 1
    if j >= 6 and np.isfinite(yF[j]) and np.isfinite(c[j]):
        pl.append(c[j]); yl.append(yF[j]); pd_.append(c[j] - o['F0']); yd.append(yF[j] - o['F0'])
rng = np.random.default_rng(5); k = rng.choice(len(pl), 220, replace=False); O['pts_pebbles'] = [np.round(np.array(pl)[k]).tolist(), np.round(np.array(yl)[k]).tolist()]
O['pebbles_120'] = {'R2_nivel': r2(pl, yl), 'R2_cambio': r2(pd_, yd)}
H = pd.read_csv(B / 'granulometria' / 'criterio_pebbles_backtest.csv').dropna(subset=['hopper_max_sin_accion', 'Hmax_real'])
H = H[H.recomendacion == 'mantener']
O['hopper_max_2h'] = {'R2_nivel': r2(H.hopper_max_sin_accion, H.Hmax_real), 'R2_nivel_persistencia': r2(H.hopper_ahora, H.Hmax_real)}
json.dump(O, open(B / 'analisis' / 'r2_modelos.json', 'w')); print(json.dumps({k: v for k, v in O.items() if k.startswith('pts')}, separators=(',', ':')))