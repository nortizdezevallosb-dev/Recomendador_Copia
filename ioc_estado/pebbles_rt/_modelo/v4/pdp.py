import sys, joblib, numpy as np, pandas as pd
import train as T
out={}
for L in ['SAG1','SAG2']:
    J=joblib.load(f'gb_{L}_D.joblib'); cols=J['features']; m=J['model']
    X=T.cargar(L,'D'); op=X.op.astype(bool)
    S=X.loc[op & (X.index>='2026-01-01'), cols].sample(15000, random_state=0)
    base=m.predict(S)
    print(L)
    for v, vals in [('pila_baja',[0,0.5,1.0,1.5,2.0]),('deficit_kt',[0,2,4,6,9]),('cortes60',[0,0.05,0.1,0.2]),
                    ('vaiven',[0.005,0.01,0.02,0.04]),('pos_ext',[0.2,0.4,0.5,0.6,0.8]),('n_feeders_linea',[2,3,4])]:
        r=[]
        for x in vals:
            Z=S.copy(); Z[v]=x
            if v=='n_feeders_linea': Z['n_feeders_linea_m15']=x
            r.append(100*(np.exp(np.mean(m.predict(Z)-base))-1))
        r=np.array(r)-r[0]
        print(f'  {v:16s}', dict(zip(vals, np.round(r,1))))