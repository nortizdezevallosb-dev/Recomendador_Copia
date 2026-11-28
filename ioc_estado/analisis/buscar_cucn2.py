import sys,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import pandas as pd
pd.set_option('display.width',250)
q=spy.search({'Name':'/^LIMS\\.3310\\.SA301\\.SA25\\./'},quiet=True,all_properties=False)
n=['IOC.PILECAM.SAG1.CUCN','IOC.PILECAM.SAG2.CUCN','IOC.PILECAM.SAG1.CU','IOC.PILECAM.SAG2.CU','IOC.PILECAM.SAG1.AXB','IOC.PILECAM.SAG2.AXB']
q2=spy.search(pd.DataFrame({'Name':n}),quiet=True,all_properties=False); q2=q2[q2.Name.isin(n)].drop_duplicates('Name')
lims=q[q.Name.str.contains('CUCN|CUT|CU4H|CUT4H|\\.CU[0-9H]',regex=True)].sort_values('Datasource Name').drop_duplicates('Name')
it=pd.concat([q2,lims]).reset_index(drop=True)
d=spy.pull(it,start='2026-01-01T00:00:00-05:00',end='2026-11-10T15:00:00-05:00',grid='1d',header='Name',quiet=True)
for c in d.columns:
    s=d[c].dropna(); print(c, 'dias', len(s), 'desde', s.index.min(), 'hasta', s.index.max(), 'med', round(float(s.median()),3) if len(s) else None)