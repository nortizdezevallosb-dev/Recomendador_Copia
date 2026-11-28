import sys, numpy as np, pandas as pd, gc
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pile_v31 import sensor_pile as sp
from pile_v31.columnas import preparar_entrada
from fuente_parquet import FuenteParquet
d=preparar_entrada(FuenteParquet('/mnt/user-data/uploads').leer(pd.Timestamp('2026-09-15 07:00'),24*300))
H=pd.read_parquet('/home/claude/pile_v31/salida/stockpile_v31_1min.parquet').reindex(d.index)
D=sp.deficit(d); nuc=sp.nucleo(d,D=D)
q=d.SAG1_TPH+d.SAG2_TPH
hp=lambda x: x-x.rolling('24h',center=True,min_periods=60).mean()
filas=[]
for col in sp.MINA:
    ali=H[col.replace(' mina',' mina alineado')].astype(float)
    base=(d.index>='2026-01-01')&(q>3000)&(H['cobertura']>=.9)
    row={'variable':col.replace(' mina','')}
    for Hm in (60,120):
        p,_=sp.proyectar(d,col,Hm,D=D,nuc=nuc)
        tgt=ali.shift(-Hm); m=base&p.notna()&tgt.notna()
        A=hp(p.where(m)); B=hp(tgt.where(m)); s=A.notna()&B.notna()
        naive=ali; An=hp(naive.where(m)); sn=An.notna()&B.notna()
        row[f'r desv +{Hm}']=A[s].corr(B[s]); row[f'r persist +{Hm}']=An[sn].corr(B[sn])
        row[f'err rel +{Hm} %']=100*((p-tgt)[m].abs().mean()/tgt[m].abs().mean())
    filas.append(row); gc.collect()
T=pd.DataFrame(filas).set_index('variable')
print(T.round(3).to_string()); T.to_csv('validacion_proyecciones.csv')