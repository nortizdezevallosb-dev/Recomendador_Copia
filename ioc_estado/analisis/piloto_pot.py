import json
import numpy as np, pandas as pd
D = '/home/datalab/.ioc_estado/analisis/'
cols = [f'{L}.{k}' for L in ('SAG1', 'SAG2') for k in ('tph', 'peso', 'w_slot', 'w_delta', 'modo', 'status')]
X = pd.read_parquet(D + 'restr_1min_base.parquet', columns=cols).sort_index()
X = X[~X.index.duplicated()].asfreq('1min'); X = X[X.index >= '2026-05-07']
for c in X.columns:
    if any(k in c for k in ('w_slot', 'w_delta', 'modo', 'status')):
        X[c] = X[c].ffill(limit=1440)
Z = 2 * (1.96 + 0.84) ** 2
OUT = {}
gidx = (X.index - pd.Timedelta(hours=7)).floor('12h')
for L in ('SAG1', 'SAG2'):
    g = lambda k: X[f'{L}.{k}'].values
    tph, peso = g('tph'), g('peso'); hi = g('w_slot') - np.nan_to_num(g('w_delta'))
    on = (tph > 2500) & (np.round(g('modo')) == 1) & (np.round(g('status')) == 1)
    c = (peso >= hi) & on
    prev = pd.Series(c.astype(float)).shift(1).rolling(30, min_periods=30).max().values
    toque = c & (prev == 0)
    G = pd.DataFrame({'h': on.astype(float) / 60, 'min_lim': c.astype(float), 'toques': toque.astype(float)}, index=gidx).groupby(level=0).sum()
    G = G[G.h >= 10]
    G['min_lim_pct'] = 100 * G.min_lim / (G.h * 60)
    O = {'guardias': len(G)}
    for k in ('toques', 'min_lim_pct'):
        m, s = G[k].mean(), G[k].std()
        O[k] = dict(media=round(float(m), 2), sd=round(float(s), 2),
                    **{f'guardias_brazo_red{int(r * 100)}': int(np.ceil(Z * s ** 2 / (r * m) ** 2)) for r in (0.3, 0.5)})
    O['autocorr_toques'] = round(float(G.toques.autocorr(1)), 2)
    OUT[L] = O
json.dump(OUT, open(D + 'piloto_pot.json', 'w'), indent=1)
print(json.dumps(OUT))