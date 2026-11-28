import pandas as pd, numpy as np
from .sensor_pile import MINA
CH_PSD=[f'Fracción pasante acumulada -1 Faja {k} CH Prim' for k in (1,2)]
BASE=['Cu planta','Nivel Stock Pile','SAG1_TPH','SAG2_TPH','Ton CH Prim Tot','Ton CH Prim 1','Ton CH Prim 2',
      'SAG1_Finos','SAG2_Finos']+CH_PSD
FEED=[f'Feeder {i}' for i in range(1,9)]+[f'RunStop Feeder {i}' for i in range(1,9)]
REQUERIDAS=MINA+BASE+FEED
def preparar_entrada(d):
    falt=[c for c in REQUERIDAS if c not in d.columns and not (c.startswith(('Feeder','RunStop')) and all(f'Feeder {i} efectivo' in d.columns for i in range(1,9)))]
    if falt: raise KeyError(f'faltan columnas: {falt}')
    d=d.copy(); d.index=pd.DatetimeIndex(d.index)
    if d.index.tz is not None: d.index=d.index.tz_convert('America/Lima').tz_localize(None)
    d=d[~d.index.duplicated(keep='last')].sort_index()
    d=d.reindex(pd.date_range(d.index.min().floor('min'),d.index.max().floor('min'),freq='1min'))
    num=d.select_dtypes(exclude='object').columns
    d[num]=d[num].astype('float64')
    for i in range(1,9):
        if f'Feeder {i} efectivo' not in d.columns:
            rs=(d[f'RunStop Feeder {i}'].ffill(limit=5)>0.5).astype(float)
            d[f'Feeder {i} efectivo']=d[f'Feeder {i}'].ffill(limit=5).clip(lower=0)*rs
    for c in ['SAG1_TPH','SAG2_TPH','Nivel Stock Pile']: d[c]=d[c].ffill(limit=5)
    return d