import sys, time, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pile_v31 import ciclo
from fuente_parquet import FuenteParquet
f=FuenteParquet('/mnt/user-data/uploads')
H=pd.read_parquet('/home/claude/pile_v31/salida/stockpile_v31_1min.parquet')
rng=np.random.default_rng(1)
ts=sorted(pd.to_datetime(rng.choice(H.loc['2026-01-05':'2026-09-14'].index.values,30,replace=False)))
filas=[]; T=time.time()
for t in ts:
    out=ciclo.calcular(f.leer(t,ciclo.VENTANA_H),con_finos=True)
    r=out.iloc[-1]; h=H.loc[t]
    filas.append(dict(ts=t,cu_prod=r['Cu alineado'],cu_hist=h['Cu mina alineado'],axb_prod=r['Axb alineado'],axb_hist=h['Axb mina alineado'],
                      eta_prod=r['ETA p50 (min)'],eta_hist=h['residencia p50 (min)'],def_prod=r['deficit (t)'],def_hist=h['deficit_t'],
                      conf=r['confianza'],fin=r.get('SAG1 finos +60 min')))
R=pd.DataFrame(filas).set_index('ts')
print('tiempo medio por ciclo: %.2f s'%((time.time()-T)/len(ts)))
for a,b in (('cu_prod','cu_hist'),('axb_prod','axb_hist'),('eta_prod','eta_hist'),('def_prod','def_hist')):
    s=R[a].notna()&R[b].notna(); e=(R[a]-R[b])[s].abs()
    print(f'{a[:-5]:4s}: n={s.sum():2d}  dif abs media={e.mean():.4f}  máx={e.max():.4f}  (valor típico {R[b][s].abs().mean():.3f})')
print('finos +60 disponibles:',R.fin.notna().sum(),'/',len(R))