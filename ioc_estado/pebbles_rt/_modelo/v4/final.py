import json, joblib, numpy as np, pandas as pd
import train as T
anc = {}
for L in ['SAG1', 'SAG2']:
    X = T.cargar(L, 'D'); cols = T.columnas(L, 'D'); meta = json.load(open(f'meta_{L}_D.json'))
    op = X.op.astype(bool) & X.y.notna()
    mdl = T.ajustar(X, cols, op & (X.index <= T.FIN), meta['best'])
    joblib.dump(dict(model=mdl, features=cols, tipo='HIBR_v4', iter=meta['best'], version='2026.09.26',
                     entrenado_hasta=str(T.FIN), filtrar_picos_tph=True), f'final_modelo_HIBR_v4_{L}.joblib', compress=3)
    P = pd.read_parquet(f'pred_{L}_D.parquet'); y = X.y.where(op)
    va = op & (X.index >= T.T_VAL) & (X.index < T.T_TEST)
    lo, hi = np.nanpercentile((y - P.pk)[va], [5, 95]); b = float(max(abs(lo), abs(hi)))
    anc[L] = dict(q=meta['q'], r=meta['r'], banda=[-b, b])
    print(L, len(cols), meta['best'], anc[L])
json.dump(anc, open('final_ancla.json', 'w'), indent=2)