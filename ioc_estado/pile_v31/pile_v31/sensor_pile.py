import numpy as np, pandas as pd
from scipy.stats import gamma
MINA=['Cu mina','Axb mina','BWI mina','CuS mina','Mont mina','Cao mina','CuCN mina',
      'Fe mina','Bn mina','Cc mina','Cpy mina','Cv mina','Py mina']
LINEA={1:1,2:1,3:1,4:1,5:2,6:2,7:2,8:2}
POS={1:1,2:2,3:3,4:4,5:1,6:2,7:3,8:4}
PARAMS=dict(I_pos={1:2500,2:3500,3:4000,4:2500}, kappa={1:1.0,2:1.30},
            N=3.0, alpha=0.35, nodos=15, a=0.798, b=0.121, cob_min=0.6,
            h_bar=89.6,
            k_def=0.2, def_ref=1e4,
            f_min=0.3, halflife_def='180min')
def deficit(d, halflife='180min'):
    q=d['SAG1_TPH'].astype(float).clip(lower=0).fillna(0)+d['SAG2_TPH'].astype(float).clip(lower=0).fillna(0)
    qin=d['Ton CH Prim Tot'].astype(float).clip(lower=0).fillna(0)
    net=(q-qin)/60.0
    D=net.ewm(halflife=pd.Timedelta(halflife),times=d.index).mean()*360
    return D.rename('deficit_t')
def preparar(d, suav_ch=10):
    p=pd.DataFrame(index=d.index)
    dt_h=pd.Series(d.index).diff().dt.total_seconds().median()/3600
    for L in (1,2):
        p[f'Q{L}']=d[f'SAG{L}_TPH'].astype(float).clip(lower=0).ffill(limit=5).fillna(0)
    w=max(1,int(round(suav_ch/60/dt_h)))
    p['Qin']=d['Ton CH Prim Tot'].astype(float).clip(lower=0).rolling(w,min_periods=1).mean().fillna(0)
    p['nivel']=d['Nivel Stock Pile'].astype(float).where(lambda z:(z>=5)&(z<=100)).ffill()
    for i in range(1,9):
        p[f'v{i}']=d[f'Feeder {i} efectivo'].astype(float).clip(lower=0).fillna(0)
    return p, dt_h
def reparto_tonelaje(p):
    M=pd.DataFrame(index=p.index)
    for L,fs in ((1,[1,2,3,4]),(2,[5,6,7,8])):
        S=p[[f'v{i}' for i in fs]].sum(axis=1)
        for i in fs:
            M[i]=np.where(S>1, p[f'Q{L}']*p[f'v{i}']/S.replace(0,np.nan), 0.0)
    return M.fillna(0)
def nucleo(d, params=PARAMS, D=None):
    p,dt=preparar(d); M=reparto_tonelaje(p)
    hbar=params['h_bar'] or float(p['nivel'].median())
    if D is None: D=deficit(d, params['halflife_def'])
    fdef=np.clip(1-params['k_def']*np.clip(D.values,0,None)/params['def_ref'], params['f_min'], 1)
    u=gamma.ppf((np.arange(params['nodos'])+0.5)/params['nodos'], a=params['N'], scale=1/params['N'])
    t=np.arange(len(p),dtype=float); Z={}
    for i in range(1,9):
        mt=M[i].values+params['alpha']*p['Qin'].values/8*(M[i].values<50)
        Bs=np.cumsum(mt*dt)+np.arange(len(p))*1e-9
        I=params['I_pos'][POS[i]]*params['kappa'][LINEA[i]]*(p['nivel'].values/hbar)*fdef
        th=np.empty((len(u),len(p)),dtype=np.int32)
        for k,uk in enumerate(u):
            tk=np.interp(Bs-np.nan_to_num(I)*uk, Bs, t, left=np.nan); tk[np.isnan(I)]=np.nan
            th[k]=np.where(np.isfinite(tk),np.floor(tk),-1)
        Z[i]=(th,I)
    return dict(M=M,Z=Z,p=p,dt=dt,hbar=hbar,u=u,D=D)
def alinear(d, col, nuc):
    x=d[col].astype(float).where(lambda s:s>0).values
    M=nuc['M']; num=np.zeros(len(x)); den=np.zeros(len(x)); tot=np.zeros(len(x))
    for i in range(1,9):
        th=nuc['Z'][i][0]
        vals=np.where(th>=0, x[np.maximum(th,0)], np.nan)
        kn=np.isfinite(vals); c=kn.mean(axis=0)
        y=np.where(kn.any(axis=0), np.nansum(vals,axis=0)/np.maximum(kn.sum(axis=0),1), np.nan)
        m=M[i].values; ok=np.isfinite(y)
        num+=np.where(ok,m*c*y,0); den+=np.where(ok,m*c,0); tot+=m
    ok=(tot>50)&(den>0)
    yh=pd.Series(np.where(ok,num/np.where(ok,den,1),np.nan),index=d.index)
    cov=pd.Series(np.where(tot>50,den/np.where(tot>50,tot,1),0),index=d.index)
    return yh, cov
def residencia(nuc, N=PARAMS['N']):
    M=nuc['M']; tau=pd.DataFrame(index=M.index)
    for i in range(1,9):
        I=nuc['Z'][i][1]; tau[i]=np.where(M[i]>50,60*I/M[i].replace(0,np.nan),np.nan)
    w=M.where(M>50); tbar=(tau*w).sum(axis=1,min_count=1)/w.sum(axis=1,min_count=1)
    q=lambda qq: gamma.ppf(qq,a=N,scale=1/N)
    return pd.DataFrame({'residencia p10 (min)':tbar*q(.1),'residencia p50 (min)':tbar*q(.5),
                         'residencia p90 (min)':tbar*q(.9)})
def corregir(y, params=PARAMS):
    return params['a']*y+params['b']
def proyectar(d, col, H, params=PARAMS, D=None, nuc=None):
    p,dt=preparar(d); M=reparto_tonelaje(p) if nuc is None else nuc['M']
    hbar=params['h_bar'] or float(p['nivel'].median())
    if D is None: D=deficit(d, params['halflife_def'])
    fdef=np.clip(1-params['k_def']*np.clip(D.values,0,None)/params['def_ref'], params['f_min'], 1)
    u=gamma.ppf((np.arange(params['nodos'])+0.5)/params['nodos'], a=params['N'], scale=1/params['N'])
    n=len(p); t=np.arange(n,dtype=float)
    x=d[col].astype(float).where(lambda s_:s_>0)
    xv=x.values; xff=x.ffill(limit=180).values
    pasos=H/60.0/dt
    num=np.zeros(n); den=np.zeros(n); tot=np.zeros(n); dentro=np.zeros(n)
    for i in range(1,9):
        mt=M[i].values+params['alpha']*p['Qin'].values/8*(M[i].values<50)
        Bs=np.cumsum(mt*dt)+np.arange(n)*1e-9
        I=params['I_pos'][POS[i]]*params['kappa'][LINEA[i]]*(p['nivel'].values/hbar)*fdef
        m=M[i].values; Bf=Bs+m*H/60.0
        acc=np.zeros(n); cnt=np.zeros(n); ya=np.zeros(n)
        for uk in u:
            tk=np.interp(Bf-np.nan_to_num(I)*uk,Bs,t,left=np.nan)
            ok=np.isfinite(tk)&(tk<=t)
            fut=np.isfinite(tk)&(tk>t)
            v=np.where(ok,xv[np.clip(np.floor(np.nan_to_num(tk)).astype(int),0,n-1)],np.nan)
            v=np.where(fut,xff,v)
            k=np.isfinite(v); acc+=np.where(k,v,0); cnt+=k; ya+=ok
        yi=np.where(cnt>0,acc/np.maximum(cnt,1),np.nan); c=cnt/len(u)
        okk=np.isfinite(yi)
        num+=np.where(okk,m*c*yi,0); den+=np.where(okk,m*c,0); tot+=m; dentro+=m*ya/len(u)
    ok=(tot>50)&(den>0)
    y=pd.Series(np.where(ok,num/np.where(ok,den,1),np.nan),index=d.index)
    f=pd.Series(np.where(tot>50,dentro/np.where(tot>50,tot,1),0),index=d.index)
    return y, f
def edad_salida(nuc):
    M=nuc['M']; dtm=nuc['dt']*60.0; n=len(M)
    idx=np.arange(n)
    acc={q:np.zeros(n) for q in (1,7,13)}; w=np.zeros(n)
    lin={1:[np.zeros(n),np.zeros(n)],2:[np.zeros(n),np.zeros(n)]}
    for i in range(1,9):
        th=nuc['Z'][i][0]; m=M[i].values.copy(); m[m<=50]=0
        for q in (1,7,13):
            a=np.where(th[q]>=0,(idx-th[q])*dtm,np.nan)
            ok=np.isfinite(a)
            acc[q]+=np.where(ok,a*m,0)
            if q==7:
                lin[LINEA[i]][0]+=np.where(ok,a*m,0); lin[LINEA[i]][1]+=np.where(ok,m,0)
        w+=np.where(np.isfinite(np.where(th[7]>=0,1.0,np.nan)),m,0)
    div=lambda a,b: np.where(b>0,a/np.where(b>0,b,1),np.nan)
    return pd.DataFrame({'edad salida p10 (min)':div(acc[1],w),'edad salida p50 (min)':div(acc[7],w),
                         'edad salida p90 (min)':div(acc[13],w),
                         'edad salida SAG1 p50 (min)':div(*lin[1]),'edad salida SAG2 p50 (min)':div(*lin[2])},index=M.index)