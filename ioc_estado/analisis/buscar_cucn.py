import sys,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import pandas as pd
pd.set_option('display.width',250)
q=spy.search({'Name':'/(?i)cucn|cu_cn|cuscn/'},quiet=True,all_properties=False)
print('NAME',len(q)); print(q[['Name','Datasource Name','Type']].drop_duplicates('Name').head(80).to_string())
q2=spy.search({'Description':'/(?i)cianur|cucn|cu cn/'},quiet=True,all_properties=False)
print('DESC',len(q2)); print(q2[['Name','Description','Datasource Name']].drop_duplicates('Name').head(60).to_string())