import pandas as pd, numpy as np, pyarrow.parquet as pq
import os
U=os.environ.get('PEB_DATOS','/mnt/user-data/uploads/')
PL=[U+'mina_planta_SIN_alineamiento_1min_20240112.parquet',U+'mina_planta_SIN_alineamiento_1min_20252026.parquet',U+'mina_planta_SIN_alineamiento_1min_20260109.parquet']
parts=[]
for f in PL:
    e=pq.ParquetFile(f).schema_arrow.names; parts.append(pd.read_parquet(f,columns=[c for c in ['Potencia Pebble 1','Potencia Pebble 2'] if c in e]))
d=pd.concat(parts); d=d[~d.index.duplicated(keep='last')].sort_index()
B=pd.read_parquet('base_1min.parquet')
d=d.reindex(B.index)
chanc=(d['Potencia Pebble 1']>450)|(d.get('Potencia Pebble 2',pd.Series(0,index=d.index))>450)
mina=(B['MIN_Cu alineado']>0.3)&(B['MIN_Axb alineado']>10)&(B['MIN_Cao alineado']>0.1)&(B['MIN_Cpy alineado']>0.1)&(B['MIN_publicable'].fillna(0)>0)
bom=B[[f'Bomba{i}_Caudal' for i in range(1,5)]].min(axis=1)
W={}
for k,fs in ((1,(1,2,3,4)),(2,(5,6,7,8))):
    nfe=sum(((B[f'RunStop Feeder {i}']==1)&(B[f'Feeder {i}']>5)).astype(float) for i in fs)
    full=mina&(B[f'SAG{k}_TPH']>2000)&(bom>4500)&(B['Nivel Stock Pile']>60)&chanc&(nfe>=2)
    W[f'SAG{k}']=np.where(full,2.0,1.0)
    print(k, 'FULL %', round(100*full.loc['2025-08-22':].mean(),1))
pd.DataFrame(W,index=B.index).astype('float32').to_parquet('pesos.parquet')