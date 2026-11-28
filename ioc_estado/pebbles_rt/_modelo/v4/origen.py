import sys, json
import numpy as np, pandas as pd
import train as T
CORTES = ['2026-05-01', '2026-06-01', '2026-07-01', '2026-08-01']
def correr(L, var):
    X = T.cargar(L, var); cols = T.columnas(L, var)
    meta = json.load(open(f'meta_{L}_{var}.json'))
    op = X.op.astype(bool) & X.y.notna(); y = X.y.where(op)
    filas = []
    for c in CORTES:
        c0 = pd.Timestamp(c); c1 = c0 + pd.offsets.MonthBegin(1)
        mdl = T.ajustar(X, cols, op & (X.index < c0), meta['best'])
        w = (X.index >= c0 - pd.Timedelta(days=10)) & (X.index < c1)
        Xw = X.loc[w]; p = T.predecir(mdl, Xw, cols)
        import modelo_pebbles_1min as mp
        pk = p + mp.deriva(y[w] - p, meta['q'], meta['r'], 1)
        te = op[w] & (Xw.index >= c0)
        for mod, pp in [('sin ancla', p), ('con ancla', pk)]:
            filas.append(dict(molino=L, variante=var, ventana=c[:7], modelo=mod, **T.metr(y[w], pp, Xw.gen, te)))
    R = pd.DataFrame(filas); R.to_csv(f'om_{L}_{var}.csv', index=False)
    print(R.round(3).to_string(index=False))
if __name__ == '__main__':
    correr(sys.argv[1], sys.argv[2])