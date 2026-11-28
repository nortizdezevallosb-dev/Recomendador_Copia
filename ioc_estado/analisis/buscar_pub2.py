import sys,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
q=spy.search({'Name':'PUB_AQP'},quiet=True,all_properties=False)
q[['Name','Description','Datasource Name','ID']].to_csv('/home/datalab/.ioc_estado/analisis/pub_aqp_tags.csv',index=False)
m=q[q.Name.str.contains('SGML|CUCN|CUS|CUT|GRNDP_FLTTNP|PBBL|CN', regex=True)].drop_duplicates(['Name','Datasource Name'])
print(len(q),len(m)); print(m[['Name','Description','Datasource Name']].sort_values('Name').to_string())