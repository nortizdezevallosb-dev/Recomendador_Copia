import numpy as np, pandas as pd, json, os
CAL=json.load(open(os.path.join(os.path.dirname(__file__),'artefactos','calibracion_v31.json')))
def actividad(y_alineado):
    return y_alineado.rolling(15,min_periods=5).mean().diff(30).abs().rolling(360,min_periods=120).mean()
def confianza(act, cov, D, nivel, nivel_minimo=60, cob_min=0.6):
    q1,q2,q3=CAL['actividad_q']
    c=pd.Series('media',index=act.index,dtype=object)
    c[act>=q3]='alta'; c[act<q1]='baja (señal plana)'
    c[D>=CAL['deficit_p95']]='baja (cráteres abiertos)'
    c[cov<0.9]='baja (cobertura)'
    c[(nivel<nivel_minimo)|(cov<cob_min)]='no publicable'
    return c
def estado_crateres(D):
    e=pd.Series('pila llenándose',index=D.index,dtype=object)
    e[D>0]='balanceada'; e[D>=CAL['deficit_p90']]='cráteres abriéndose'; e[D>=CAL['deficit_p95']]='cráteres abiertos'
    return e
def balance_masa(d, ventana='7D'):
    q=d['SAG1_TPH'].astype(float).clip(lower=0)+d['SAG2_TPH'].astype(float).clip(lower=0)
    qin=d['Ton CH Prim Tot'].astype(float).clip(lower=0)
    niv=d['Nivel Stock Pile'].astype(float).where(lambda z:(z>=5)&(z<=100))
    dh=niv.rolling(15,center=True,min_periods=5).mean().diff(180)
    dm=(qin-q).rolling(180,min_periods=160).sum()/60
    s=dh.notna()&dm.notna()&(niv>30)&(niv<98)
    X,Y=dm.where(s),dh.where(s); mp=3000
    mx,my=X.rolling(ventana,min_periods=mp).mean(),Y.rolling(ventana,min_periods=mp).mean()
    cxy=(X*Y).rolling(ventana,min_periods=mp).mean()-mx*my
    vx=(X*X).rolling(ventana,min_periods=mp).mean()-mx**2
    vy=(Y*Y).rolling(ventana,min_periods=mp).mean()-my**2
    tpp=vx/cxy; r=cxy/np.sqrt(vx*vy)
    lo,hi=CAL['t_por_punto_banda']
    salto=niv.diff().abs()>10
    alarma=(r<0.4)|(tpp<lo)|(tpp>hi)|salto.rolling(60,min_periods=1).max().astype(bool)
    return pd.DataFrame({'t_por_punto':tpp,'r_balance':r,'alarma_balance':alarma.astype('int8')})
def pronostico_residuo(res, H):
    c=CAL['ar1min'][str(H)]
    r5=res.rolling(5,min_periods=3).mean()
    F={'r5':r5,'s15':r5-r5.shift(15),'s60':r5-r5.shift(60),
       'm3h':res.rolling(180,min_periods=60).mean(),'m12h':res.rolling(720,min_periods=200).mean()}
    return sum(c[k]*F[k] for k in F)+c['c']