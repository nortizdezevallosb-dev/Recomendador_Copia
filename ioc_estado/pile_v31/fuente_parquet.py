import pandas as pd, pyarrow.parquet as pq, glob, os
from pile_v31.columnas import REQUERIDAS
TS='timestamp (hora Lima)'
class FuenteParquet:
    def __init__(self, carpeta):
        self.arch=sorted(glob.glob(os.path.join(carpeta,'*.parquet')))
        self._d=None
    def _cargar(self):
        cols=None; dfs=[]
        for f in self.arch:
            nombres=pq.ParquetFile(f).schema_arrow.names
            c=[x for x in REQUERIDAS if x in nombres]
            dfs.append(pq.read_table(f,columns=c+[TS]).to_pandas())
        d=pd.concat(dfs); self._d=d[~d.index.duplicated(keep='last')].sort_index()
    def leer(self, fin, horas, malla='1min', **kw):
        if self._d is None: self._cargar()
        return self._d.loc[fin-pd.Timedelta(hours=horas):fin]