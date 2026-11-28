import sys, json, time
import numpy as np, pandas as pd, yaml, joblib
from sklearn.ensemble import HistGradientBoostingRegressor
import os
from pathlib import Path
R = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, R); sys.path.insert(0, f'{R}/_modelo')
import alimentacion as al
import modelo_pebbles_1min as mp
CFG = yaml.safe_load(open(f'{R}/config.yaml'))
T_VAL, T_TEST, FIN = pd.Timestamp('2026-07-01'), pd.Timestamp('2026-08-15'), pd.Timestamp('2026-09-15 07:00')
FIS = ['fen_log', 'M_log', 'kd', 'kb', 'clasif', 'fc']
LAGS = [1, 2, 3, 5, 8, 12, 20, 30]
MONO = {'lRPM': 1, 'lTPH': 1, 'lAxb': -1}
KW = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0, early_stopping=False)
def es_nivel(c, p):
    return c in (p, f'{p}_m15', f'{p}_m60', f'{p}_0') or any(c == f'{p}_l{L}' for L in LAGS)
def mono(cols):
    return [next((v for k, v in MONO.items() if es_nivel(c, k)), 0) for c in cols]
def columnas(L, var):
    base = list(json.load(open(f'{R}/modelos/v3/features_v3.json'))[L])
    if var == 'A':
        return base
    extra = ([c for c in ['edad_pila', 'nivel_pila'] if c not in base] if var in ('B', 'C') else []) + al.COLUMNAS
    return base[:-len(FIS)] + extra + FIS
def cargar(L, var):
    return pd.read_parquet(f'X_{L}_{"f" if var in ("C", "D") else "b"}.parquet')
def gb(it, cols):
    return HistGradientBoostingRegressor(max_iter=it, monotonic_cst=mono(cols), **KW)
PESOS = None
def _w(X, mask):
    return None if PESOS is None else PESOS.reindex(X.index)[mask].iloc[::4].values
def ajustar(X, cols, mask, it):
    tgt = X.y - X.fen_log
    return gb(it, cols).fit(X.loc[mask, cols].iloc[::4], tgt[mask].iloc[::4], sample_weight=_w(X, mask))
def predecir(mdl, X, cols):
    v = X[['lTPH', 'lRPM', 'lAxb']].notna().all(axis=1) & (X.lTPH > np.log(1500)) & (X.lRPM > np.log(6))
    p = pd.Series(np.nan, index=X.index)
    p[v] = mdl.predict(X.loc[v, cols]) + X.fen_log[v]
    return p
def kalman(y, p, idx_val, r_hasta):
    res = y - p
    rh = res.resample('1h').mean()
    r = float((rh - rh.rolling('7D').mean()).loc[:r_hasta].var())
    best = None
    for q in (3e-4, 1e-3, 3e-3, 1e-2):
        pa = p + mp.deriva(res, q, r, 1)
        e = np.nanmean(np.abs(np.exp(pa[idx_val] - y[idx_val]) - 1))
        if best is None or e < best[0]:
            best = (e, q)
    return p + mp.deriva(res, best[1], r, 1), best[1], r
def metr(y, p, gen, m):
    y, p = y[m], p[m]
    ok = y.notna() & p.notna()
    y, p = y[ok], p[ok]
    pr, re = np.exp(p), np.exp(y)
    H = pd.DataFrame({'r': re, 'p': pr}).resample('1h').mean().dropna()
    D = pd.DataFrame({'r': re, 'p': pr}).resample('D').mean().dropna()
    return dict(n=int(ok.sum()), R2_min=1 - np.mean((y - p) ** 2) / np.var(y),
                err_min=100 * float(np.median(np.abs(pr / re - 1))),
                err_hora=100 * float(np.mean(np.abs(H.p / H.r - 1))), err_dia=100 * float(np.mean(np.abs(D.p / D.r - 1))))
def correr(L, var):
    global PESOS
    t0 = time.time()
    if var.endswith('w'):
        PESOS = pd.read_parquet('pesos.parquet')[L]
    tag = var; var = var.rstrip('w')
    X = cargar(L, var); cols = columnas(L, var)
    op = X.op.astype(bool) & X.y.notna()
    tr = op & (X.index < T_VAL); va = op & (X.index >= T_VAL) & (X.index < T_TEST)
    te = op & (X.index >= T_TEST) & (X.index <= FIN)
    mdl = HistGradientBoostingRegressor(max_iter=150, warm_start=True, monotonic_cst=mono(cols), **KW)
    tgt = X.y - X.fen_log; curva = []
    for it in [150, 300, 500, 700]:
        mdl.set_params(max_iter=it); mdl.fit(X.loc[tr, cols].iloc[::4], tgt[tr].iloc[::4], sample_weight=_w(X, tr))
        pv = mdl.predict(X.loc[va, cols]); curva.append((it, float(np.sqrt(np.mean((tgt[va] - pv) ** 2)))))
    best = min(curva, key=lambda c: c[1])[0]
    p_tr = predecir(mdl if best == 700 else ajustar(X, cols, tr, best), X, cols)
    mdl2 = ajustar(X, cols, tr | va, best)
    p_te = predecir(mdl2, X, cols)
    p = p_tr.where(X.index < T_TEST - pd.Timedelta(days=7), p_te)
    y = X.y.where(op)
    pk, q, r = kalman(y, p, va, T_VAL)
    filas = []
    sub = {'todo': te, 'pila<70': te & (X.nivel_pila < 70), 'con cortes': te & (X.cortes60 > 0.02),
           'vaivén alto': te & (X.vaiven > X.vaiven[te].quantile(0.9)), 'minuto con pico TPH': te & (cargar(L, 'C').pico.astype(bool) if var not in ("C", "D") else X.pico.astype(bool))}
    for nombre, m in sub.items():
        for mod, pp in [('sin ancla', p), ('con ancla', pk)]:
            filas.append(dict(molino=L, variante=tag, subconjunto=nombre, modelo=mod, **metr(y, pp, X.gen, m)))
    lo, hi = np.nanpercentile((y - pk)[va], [2.5, 97.5]); ban = max(abs(lo), abs(hi))
    en_banda = float(((y - pk)[te].abs() <= ban).mean() * 100)
    json.dump(dict(curva=curva, best=best, q=q, r=r, banda=ban, en_banda_test=en_banda, n_cols=len(cols)),
              open(f'meta_{L}_{tag}.json', 'w'))
    pd.DataFrame(filas).to_csv(f'met_{L}_{tag}.csv', index=False)
    pd.DataFrame({'p': p, 'pk': pk}).astype('float32').to_parquet(f'pred_{L}_{tag}.parquet')
    joblib.dump(dict(model=mdl2, features=cols, tipo=f'HIBR_v4{var}', iter=best), f'gb_{L}_{tag}.joblib')
    print(L, tag, 'iter', best, 'q', q, f'{time.time() - t0:.0f}s')
    print(pd.DataFrame(filas).query("subconjunto=='todo'").round(3).to_string(index=False))
if __name__ == '__main__':
    correr(sys.argv[1], sys.argv[2])