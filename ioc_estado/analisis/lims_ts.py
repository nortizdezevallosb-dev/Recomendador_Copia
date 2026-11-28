import sys,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import pandas as pd
N=['LIMS.3310.SA301.SA25.CUCNH.LAB','LIMS.3310.SA301.SA25.CUCN1.LAB','LIMS.3310.SA301.SA25.CUAAH.LAB','LIMS.3310.SA301.SA25.CUAA1.LAB','LIMS.3310.SA301.SA25.CUCN4H.LAB','LIMS.3310.SA301.SA25.CUAA4H.LAB']
q=spy.search(pd.DataFrame({'Name':N}),quiet=True,all_properties=False); q=q[q.Name.isin(N)].drop_duplicates('Name').reset_index(drop=True)
d=spy.pull(q,start='2026-03-01T00:00:00-05:00',end='2026-03-04T00:00:00-05:00',grid=None,header='Name',quiet=True)
d.index=d.index.tz_convert('America/Lima')
for c in d.columns:
    s=d[c].dropna(); print(c.split('.')[-2], len(s), [(i.strftime('%d %H:%M'),round(float(v),3)) for i,v in s.items()][:12])