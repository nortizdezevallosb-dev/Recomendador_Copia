import sys,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/datalab/.ioc_estado/app')
from sesion import Sesion
Sesion('/home/datalab/.ioc_estado/.seeq_token.json').asegurar()
from seeq import spy
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
q=spy.search({'Name':'/PUB_AQP/'},quiet=True,all_properties=False)
print(len(q)); print(q[['Name','Description','Datasource Name','Type']].drop_duplicates('Name').head(80).to_string())