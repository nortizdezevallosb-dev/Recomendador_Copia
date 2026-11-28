import numpy as np, pandas as pd, json, os, joblib
AQUI=os.path.dirname(__file__)
LINEAS={1:[1,2,3,4],2:[5,6,7,8]}
HORIZ=(6,12)
def finos_chancado(d):
    c1,c2='Fracción pasante acumulada -1 Faja 1 CH Prim','Fracción pasante acumulada -1 Faja 2 CH Prim'
    w1=d['Ton CH Prim 1'].astype(float).clip(lower=0); w2=d['Ton CH Prim 2'].astype(float).clip(lower=0)
    f1=d[c1].astype(float).where(lambda s:(s>1)&(s<95)); f2=d[c2].astype(float).where(lambda s:(s>1)&(s<95))
    num=(f1*w1).fillna(0)+(f2*w2).fillna(0); den=(w1*f1.notna()).fillna(0)+(w2*f2.notna()).fillna(0)
    return (num/den.replace(0,np.nan)).ffill(limit=30).rename('finos_ch')
def estado_chancado(d):
    qin=d['Ton CH Prim Tot'].astype(float).clip(lower=0).rolling(10,min_periods=1).mean()
    off=(qin<300).astype(float)
    tst=off.groupby(off.diff().fillna(0).ne(0).cumsum()).cumcount().astype(float)
    return off, np.where(off>0,-1,1)*np.minimum(tst,600)
def malla(d, M, ftr, D, L):
    fs=LINEAS[L]
    S=M[fs].sum(axis=1).replace(0,np.nan)
    off,tst=estado_chancado(d)
    Z=pd.DataFrame({f'sh{i}':M[i]/S for i in fs}|{
        'ftr':ftr,'D':D/1e4,'q':d[f'SAG{L}_TPH'].astype(float)/1e3,'off':off,'tst':tst,
        'y':d[f'SAG{L}_Finos'].astype(float).where(lambda s:(s>5)&(s<80))},index=d.index)
    return Z.resample('10min').mean()
def features(Z, L, H, plan=True):
    fs=LINEAS[L]; F=pd.DataFrame(index=Z.index)
    F['y_dev']=Z.y-Z.y.rolling(144,min_periods=36).mean()
    F['q']=Z.q; F['D']=Z.D; F['dD1h']=Z.D-Z.D.shift(6); F['off']=Z.off; F['tst']=Z.tst
    F['dftr_fut']=Z.ftr.shift(-H)-Z.ftr
    for i in fs:
        F[f'sh{i}']=Z[f'sh{i}']
        for k in (1,3,6,12): F[f'd{i}_{k}']=Z[f'sh{i}']-Z[f'sh{i}'].shift(k)
        F[f'plan{i}']=(Z[f'sh{i}'].shift(-H)-Z[f'sh{i}']) if plan else 0.0
    return F
def entrenar(mallas, corte='2026-01-01'):
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    modelos={}; informe={}
    for L,Z in mallas.items():
        ok=Z.q>1.5
        for H in HORIZ:
            F=features(Z,L,H); t=Z.y.shift(-H)-Z.y
            K=pd.concat([F,t.rename('t')],axis=1)[ok].dropna(subset=['t','y_dev'])
            tr=K.index<corte; te=~tr
            m=HGB(max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=80,l2_regularization=1.0,random_state=0)
            m.fit(K.drop(columns='t')[tr],K.t[tr])
            p=m.predict(K.drop(columns='t')[te])
            informe[f'SAG{L}+{H*10}']={'persistencia':float(np.sqrt((K.t[te]**2).mean())),
                                        'gbm':float(np.sqrt(((p-K.t[te])**2).mean()))}
            m.fit(K.drop(columns='t'),K.t)
            modelos[(L,H)]=(m,list(K.columns[:-1]))
    return modelos, informe
def predecir(modelos, Z, L, plan=True):
    out=pd.DataFrame(index=Z.index)
    for H in HORIZ:
        m,cols=modelos[(L,H)]; F=features(Z,L,H,plan)[cols]
        ok=F['y_dev'].notna()
        p=pd.Series(np.nan,index=Z.index); p[ok]=m.predict(F[ok])
        out[f'SAG{L} finos +{H*10} min']=Z.y+p
    return out
def ganancias(d, M, desde='2024-09-15'):
    G={}
    for L,fs in LINEAS.items():
        S=M[fs].sum(axis=1).replace(0,np.nan)
        Z=pd.DataFrame({i:M[i]/S for i in fs}|{'y':d[f'SAG{L}_Finos'].astype(float).where(lambda s:(s>5)&(s<80)),
                        'q':d[f'SAG{L}_TPH'].astype(float)},index=d.index)[d.index>=desde]
        Z=Z.rolling(5,min_periods=3).mean().iloc[::5]
        dZ=(Z-Z.shift(6)).where((Z.q>1500)&(Z.q.shift(6)>1500)).dropna()
        dZ=dZ[dZ[fs].abs().sum(axis=1)>0.05]
        A=np.column_stack([dZ[fs[:-1]].values,np.ones(len(dZ))])
        co,*_=np.linalg.lstsq(A,dZ['y'].values,rcond=None)
        g=np.append(co[:-1],0.0); g=g-g.mean(); G[L]={i:float(v) for i,v in zip(fs,g)}
    return G
def que_pasa_si(G, L, reparto_actual, reparto_nuevo):
    return sum(G[L][i]*(reparto_nuevo.get(i,0)-reparto_actual.get(i,0)) for i in LINEAS[L])