import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np, json, gc, glob, pyarrow.parquet as pq
from pile_v31 import sensor_pile as sp, indicadores as ind
TS='timestamp (hora Lima)'
C=sp.MINA[:1]+['Cu planta','Nivel Stock Pile','SAG1_TPH','SAG2_TPH','Ton CH Prim Tot','SAG1_Finos','SAG2_Finos']+[f'Feeder {i} efectivo' for i in range(1,9)]
d=pd.concat([pq.read_table(f,columns=C+[TS]).to_pandas() for f in sorted(glob.glob('/mnt/user-data/uploads/*.parquet'))])
d=d[~d.index.duplicated(keep='last')].sort_index().astype('float32')
o=pd.read_parquet('salida/stockpile_v31_1min.parquet',columns=['Cu mina alineado','Cu mina alineado corregido','Cu planta limpio','cobertura','confianza','deficit_t','residencia p50 (min)'])
nuc=sp.nucleo(d); M=nuc['M']
x=d['Cu mina'].astype(float).where(lambda s:s>0).values
tidx=np.arange(len(d))
VENT={'crateres':('2026-02-14 12:00','2026-02-18 06:00'),'normal':('2026-06-10 00:00','2026-06-14 00:00')}
PASO=5
CONF={'alta':0,'media':1,'baja (cráteres abiertos)':2,'baja (señal plana)':3,'baja (cobertura)':3,'no publicable':4}
out={}
for nom,(a,b) in VENT.items():
    i0=d.index.get_loc(pd.Timestamp(a)); i1=d.index.get_loc(pd.Timestamp(b))
    sel=np.arange(i0,i1+1,PASO)
    W=dict(t0=str(d.index[i0]),paso=PASO,n=len(sel))
    sm=lambda s,w=PASO: pd.Series(s).rolling(w,min_periods=1,center=True).mean().values
    r3=lambda v: [None if not np.isfinite(z) else round(float(z),3) for z in v]
    r1=lambda v: [None if not np.isfinite(z) else round(float(z),1) for z in v]
    W['cm']=r3(d['Cu mina'].where(d['Cu mina']>0).values[sel])
    W['y']=r3(o['Cu mina alineado corregido'].values[sel])
    W['cp']=r3(sm(o['Cu planta limpio'].values,10)[sel])
    W['qin']=r1(sm(d['Ton CH Prim Tot'].clip(lower=0).values,10)[sel])
    W['niv']=r1(d['Nivel Stock Pile'].where((d['Nivel Stock Pile']>=5)&(d['Nivel Stock Pile']<=100)).ffill().values[sel])
    W['D']=r1(o['deficit_t'].values[sel])
    W['f1']=r1(sm(d['SAG1_Finos'].where((d['SAG1_Finos']>5)&(d['SAG1_Finos']<80)).values,10)[sel])
    W['f2']=r1(sm(d['SAG2_Finos'].where((d['SAG2_Finos']>5)&(d['SAG2_Finos']<80)).values,10)[sel])
    W['q1']=r1(d['SAG1_TPH'].values[sel]); W['q2']=r1(d['SAG2_TPH'].values[sel])
    W['conf']=[CONF.get(str(c),4) for c in o['confianza'].values[sel]]
    W['tau']=r1(o['residencia p50 (min)'].values[sel])
    W['m']={}; W['yi']={}; W['age']={}
    for i in range(1,9):
        th=nuc['Z'][i][0][:,sel]
        age=np.where(th>=0, sel[None,:]-th, -1).astype(int)
        vals=np.where(th>=0, x[np.maximum(th,0)], np.nan)
        yi=np.nanmean(vals,axis=0)
        W['m'][i]=r1(M[i].values[sel]); W['yi'][i]=r3(sp.corregir(yi))
        W['age'][i]=age.T.tolist()
    out[nom]=W
fotos=['2026-02-15 07:04','2026-02-15 09:06','2026-02-15 14:19','2026-02-16 06:49','2026-02-16 22:07',
       '2026-02-17 00:09','2026-02-17 00:30','2026-02-17 00:45','2026-02-17 18:06']
out['crateres']['fotos']=fotos
js=json.dumps(out,separators=(',',':'),allow_nan=False)
open('anim_data.json','w').write(js); print(len(js)/1e6,'MB')