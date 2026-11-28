import pandas as pd, numpy as np, pyarrow.parquet as pq, sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from peb_fuente import mapa_parquet
import os
U=os.environ.get('PEB_DATOS','/mnt/user-data/uploads/')
PL=[U+'mina_planta_SIN_alineamiento_1min_20240112.parquet',U+'mina_planta_SIN_alineamiento_1min_20252026.parquet',U+'mina_planta_SIN_alineamiento_1min_20260109.parquet']
need=set()
for L in ('SAG1','SAG2'): need|=set(mapa_parquet(L).values())
need|={'Feeder 5','Feeder 6','Feeder 7','Feeder 8','RunStop Feeder 5','RunStop Feeder 6','RunStop Feeder 7','RunStop Feeder 8','CHANCADO_OK'}
raw=[c for c in need if not c.startswith('MIN_')]
parts=[]
for f in PL:
    e=pq.ParquetFile(f).schema_arrow.names; c=[x for x in raw if x in e]
    parts.append(pd.read_parquet(f,columns=c))
d=pd.concat(parts); d=d[~d.index.duplicated(keep='last')].sort_index().loc['2025-05-01':'2026-09-15 07:00']
print('faltan', sorted(set(raw)-set(d.columns)))
m=pd.read_parquet(U+'minerales_alineados_1min.parquet')
if 'timestamp (hora Lima)' in m: m=m.set_index('timestamp (hora Lima)')
m=m[~m.index.duplicated()]
mc={c:'MIN_'+c for c in m.columns if c.endswith('alineado') or c.startswith('edad salida') or c in ('publicable','deficit (t)')}
d=d.join(m[list(mc)].rename(columns=mc),how='left')
print('faltan MIN', sorted({c for c in need if c.startswith('MIN_')}-set(d.columns)))
CAMP={'SAG1':[('C5','2025-08-22 12:29'),('C6','2026-03-16 18:59')],'SAG2':[('C5','2025-05-09 04:48'),('C6','2025-12-11 04:33'),('C7','2026-07-08 08:10')]}
for L,cs in CAMP.items():
    s=pd.Series('C4',index=d.index,dtype=object)
    for c,t in cs: s[d.index>=pd.Timestamp(t)]=c
    d[f'{L}_campana']=s
d.index.name='t'
d.to_parquet('base_1min.parquet')
print(d.shape,d.index.min(),d.index.max())