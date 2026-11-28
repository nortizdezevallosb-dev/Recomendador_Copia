import os, sys, argparse, gc, numpy as np, pandas as pd
AQUI=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,AQUI)
from pile_v31 import sensor_pile as sp, indicadores as ind
from pile_v31.columnas import preparar_entrada
from pile_v31.limpieza import hampel
from fuente_parquet import FuenteParquet
VARS=[c.replace(' mina','') for c in sp.MINA]
TS='timestamp (hora Lima)'
def generar(carpeta, desde=None, hasta=None, proyecciones=True, salida=None, log=print):
    f=FuenteParquet(carpeta); f._cargar(); d=f._d
    if hasta: d=d.loc[:hasta]
    d=preparar_entrada(d)
    log(f'datos: {len(d):,} filas {d.index.min()} → {d.index.max()}')
    D=sp.deficit(d); nuc=sp.nucleo(d,D=D)
    out=pd.DataFrame(index=d.index)
    for v in VARS:
        out[f'{v} chancado']=d[f'{v} mina'].where(d[f'{v} mina']>0).astype('float32')
    for v in VARS:
        y,c=sp.alinear(d,f'{v} mina',nuc); out[f'{v} alineado']=y.astype('float32')
        if v=='Cu': out['cobertura']=c.astype('float32')
        gc.collect()
    out['Cu alineado corregido']=sp.corregir(out['Cu alineado']).astype('float32')
    cp,_=hampel(d['Cu planta']); out['Cu planta']=cp.astype('float32')
    r=sp.residencia(nuc)
    for q in ('p10','p50','p90'): out[f'ETA {q} (min)']=r[f'residencia {q} (min)'].astype('float32')
    out=out.join(sp.edad_salida(nuc).astype('float32'))
    niv=d['Nivel Stock Pile'].where((d['Nivel Stock Pile']>=5)&(d['Nivel Stock Pile']<=100)).ffill()
    out['deficit (t)']=D.astype('float32')
    act=ind.actividad(out['Cu alineado'].astype(float))
    conf=ind.confianza(act,out['cobertura'],D,niv)
    out['confianza']=conf.astype('category'); out['publicable']=(conf!='no publicable').astype('int8')
    for L in (1,2): out[f'SAG{L} TPH']=d[f'SAG{L}_TPH'].astype('float32')
    for i in range(1,9): out[f'F{i} t/h']=nuc['M'][i].astype('float32')
    M=nuc['M']; del nuc; gc.collect()
    if proyecciones:
        for v in VARS:
            for H in (60,120):
                y,fp=sp.proyectar(d,f'{v} mina',H,D=D)
                out[f'{v} +{H} min']=y.astype('float32')
                if v=='Cu': out[f'fraccion en pila +{H} min']=fp.astype('float32')
                gc.collect()
            log(f'  proyección {v} lista')
    if desde: out=out.loc[desde:]
    out.index.name=TS
    if salida: out.to_parquet(salida,compression='zstd'); log(f'guardado {salida}: {out.shape}')
    return out
def cargar(ruta, columnas=None):
    return pd.read_parquet(ruta,columns=columnas)
def ver(ds, ts, imprimir=True):
    t=pd.Timestamp(ts).floor('min'); r=ds.loc[t]
    filas=[]
    for v in VARS:
        filas.append({'variable':v,'chancado ahora':r.get(f'{v} chancado'),'llega al molino ahora':r.get(f'{v} alineado'),
                      'llegará en 60 min':r.get(f'{v} +60 min'),'llegará en 120 min':r.get(f'{v} +120 min')})
    T=pd.DataFrame(filas).set_index('variable')
    extra={k:r[k] for k in ['Cu alineado corregido','Cu planta','cobertura','confianza','ETA p10 (min)','ETA p50 (min)','ETA p90 (min)',
                             'edad salida p10 (min)','edad salida p50 (min)','edad salida p90 (min)',
                             'edad salida SAG1 p50 (min)','edad salida SAG2 p50 (min)','deficit (t)'] if k in r.index}
    if imprimir:
        print(f'\n{t}'); print(T.round(3).to_string()); print()
        for k,v in extra.items(): print(f'  {k:28s} {v:.3f}' if isinstance(v,(float,np.floating)) else f'  {k:28s} {v}')
    return T, extra
def rango(ds, desde, hasta, variables=None, malla=None, solo_publicable=True, csv=None, grafico=None):
    variables=variables or VARS
    cols=[c for v in variables for c in (f'{v} chancado',f'{v} alineado',f'{v} +60 min',f'{v} +120 min') if c in ds.columns]
    cols+=[c for c in ['Cu planta','Cu alineado corregido','cobertura','ETA p50 (min)','edad salida p50 (min)','publicable'] if c in ds.columns and ('Cu' in variables or 'Cu' not in c)]
    x=ds.loc[desde:hasta,cols].copy()
    if solo_publicable and 'publicable' in x:
        ley=[c for c in x.columns if c.split(' ')[0] in VARS]
        x.loc[x['publicable']==0,ley]=np.nan
    if malla: x=x.resample(malla).mean(numeric_only=True)
    if csv: x.to_csv(csv,float_format='%.4f')
    if grafico:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,axs=plt.subplots(len(variables),1,figsize=(13,2.8*len(variables)),sharex=True,squeeze=False)
        for ax,v in zip(axs[:,0],variables):
            if f'{v} chancado' in x: ax.plot(x.index,x[f'{v} chancado'],color='#9aa5a1',lw=.7,label='chancado')
            ax.plot(x.index,x[f'{v} alineado'],color='#1F6F66',lw=1.8,label='alineado al molino')
            if v=='Cu' and 'Cu planta' in x: ax.plot(x.index,x['Cu planta'].rolling(10 if not malla else 1,min_periods=1).mean(),color='#B4552A',lw=1.1,label='analizador de planta')
            ax.set_ylabel(v); ax.grid(alpha=.25); ax.legend(fontsize=8,loc='upper right',frameon=False)
        fig.tight_layout(); fig.savefig(grafico,dpi=120); plt.close(fig)
    return x
def _ventana(carpeta, t0, antes_h=48, despues_h=0):
    f=FuenteParquet(carpeta)
    d=f.leer(t0+pd.Timedelta(hours=despues_h),antes_h+despues_h)
    d=preparar_entrada(d); nuc=sp.nucleo(d)
    return d, nuc
def origen(carpeta, ts, imprimir=True):
    t=pd.Timestamp(ts).floor('min'); d,nuc=_ventana(carpeta,t)
    k=d.index.get_loc(t); x=d['Cu mina'].where(d['Cu mina']>0).values
    filas=[]
    for i in range(1,9):
        m=float(nuc['M'][i].iloc[k]); th=nuc['Z'][i][0][:,k]
        if m<=50 or th[7]<0: filas.append({'feeder':f'F{i}','SAG':sp.LINEA[i],'t/h':round(m),'estado':'detenido'}); continue
        ent=lambda q: d.index[th[q]] if th[q]>=0 else None
        cu=np.nanmean([x[j] for j in th if j>=0])
        filas.append({'feeder':f'F{i}','SAG':sp.LINEA[i],'t/h':round(m),'estado':'en marcha',
                      'entró p90 (más antiguo)':ent(13),'entró p50':ent(7),'entró p10 (más reciente)':ent(1),
                      'edad p50 (min)':int(k-th[7]),'Cu con que entró':round(float(cu),3)})
    T=pd.DataFrame(filas).set_index('feeder')
    if imprimir: print(f'\nLo que sale en {t} entró a la pila:'); print(T.to_string())
    return T
def destino(carpeta, ts, media_h=0.25, imprimir=True):
    t=pd.Timestamp(ts).floor('min'); d,nuc=_ventana(carpeta,t,antes_h=6,despues_h=30)
    k=d.index.get_loc(t); h=int(media_h*60); n=len(d)
    w=np.zeros(n); porF=np.zeros(9)
    for i in range(1,9):
        th=nuc['Z'][i][0]; m=nuc['M'][i].values
        for s in range(k,n):
            if m[s]<=50: continue
            nodos=th[:,s]; ok=nodos>=0
            if not ok.any(): continue
            edades=(s-nodos[ok]).astype(float); niveles=(np.arange(15)[ok]+.5)/15
            P=lambda a: float(np.interp(a,edades,niveles,left=niveles[0]*max(a,0)/max(edades[0],1e-9),right=1.0))
            fr=max(0.0,P(s-(k-h))-P(max(0,s-(k+h))))
            if fr>0: w[s]+=m[s]*fr; porF[i]+=m[s]*fr
    tot=w.sum()
    if tot<=0:
        print('esa descarga no sale dentro de las 30 h siguientes con datos'); return None
    c=np.cumsum(w)/tot; q={p:d.index[int(np.searchsorted(c,p))] for p in (.1,.5,.9)}
    R={'descarga':f'{t-pd.Timedelta(minutes=h)} → {t+pd.Timedelta(minutes=h)}',
       'Cu chancado':float(d['Cu mina'].loc[t-pd.Timedelta(minutes=h):t+pd.Timedelta(minutes=h)].where(lambda s:s>0).mean()),
       'sale p10':q[.1],'sale p50':q[.5],'sale p90':q[.9],
       'al SAG 1 (%)':float(round(100*porF[1:5].sum()/tot,1)),'al SAG 2 (%)':float(round(100*porF[5:9].sum()/tot,1)),
       'por feeder (%)':{f'F{i}':float(round(100*porF[i]/tot,1)) for i in range(1,9) if porF[i]/tot>0.01}}
    if imprimir:
        print(f'\nDescarga del chancado {R["descarga"]} (Cu {R["Cu chancado"]:.3f}):')
        print(f'  sale entre {q[.1]} y {q[.9]}, la mitad fuera a las {q[.5]} ({int((q[.5]-t).total_seconds()/60)} min después)')
        print(f'  SAG 1 {R["al SAG 1 (%)"]} %  ·  SAG 2 {R["al SAG 2 (%)"]} %  ·  {R["por feeder (%)"]}')
    return R
def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    s=a.add_subparsers(dest='cmd',required=True)
    g=s.add_parser('generar'); g.add_argument('--datos',required=True); g.add_argument('--salida',default='minerales_alineados_1min.parquet')
    g.add_argument('--desde'); g.add_argument('--hasta'); g.add_argument('--sin-proyecciones',action='store_true')
    v=s.add_parser('ver'); v.add_argument('--dataset',required=True); v.add_argument('--ts',required=True)
    r=s.add_parser('rango'); r.add_argument('--dataset',required=True); r.add_argument('--desde',required=True); r.add_argument('--hasta',required=True)
    r.add_argument('--vars',default='Cu'); r.add_argument('--malla'); r.add_argument('--csv'); r.add_argument('--grafico'); r.add_argument('--incluir-no-publicable',action='store_true')
    o=s.add_parser('origen'); o.add_argument('--datos',required=True); o.add_argument('--ts',required=True)
    t=s.add_parser('destino'); t.add_argument('--datos',required=True); t.add_argument('--ts',required=True); t.add_argument('--media-h',type=float,default=0.25)
    x=a.parse_args()
    if x.cmd=='generar': generar(x.datos,x.desde,x.hasta,not x.sin_proyecciones,x.salida)
    elif x.cmd=='ver': ver(cargar(x.dataset),x.ts)
    elif x.cmd=='rango':
        y=rango(cargar(x.dataset),x.desde,x.hasta,x.vars.split(','),x.malla,not x.incluir_no_publicable,x.csv,x.grafico)
        print(y.describe().T[['mean','min','max']].round(3).to_string())
    elif x.cmd=='origen': origen(x.datos,x.ts)
    elif x.cmd=='destino': destino(x.datos,x.ts,x.media_h)
if __name__=='__main__': main()